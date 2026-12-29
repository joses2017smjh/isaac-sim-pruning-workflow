"""Isaac-free checks for the GPU recorder's schedule and JSON contract."""

from __future__ import annotations

import ast
import importlib.util
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


def _runner():
    path = Path(__file__).resolve().parents[1] / "hpc/inner/render_pruning_workflow.py"
    spec = importlib.util.spec_from_file_location("pruning_workflow_recorder", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_capture_schedule_approaches_and_returns_without_teleport():
    runner = _runner()
    sequence = [runner.episode_command(index, 140) for index in range(140)]
    phases = {phase for phase, _ in sequence}
    assert phases == {"observe", "approach", "align", "inspect_at_standoff", "retreat"}
    positions = np.asarray([position for _, position in sequence])
    np.testing.assert_allclose(positions[0], 0.0)
    np.testing.assert_allclose(positions[-1], 0.0, atol=1.0e-12)
    assert positions[:, 1].max() == pytest.approx(0.25)
    assert np.linalg.norm(np.diff(positions, axis=0), axis=1).max() < 0.014


@pytest.mark.parametrize("index,count", [(-1, 140), (140, 140), (0, 29)])
def test_capture_schedule_rejects_invalid_indices(index, count):
    with pytest.raises(ValueError):
        _runner().episode_command(index, count)


def test_raw_missing_sensor_samples_are_strict_json_nulls():
    values = {"range_m": np.array([[0.10, np.inf], [np.nan, 0.30]]), "valid": [True, False]}
    encoded = json.dumps(_runner()._json_safe(values), allow_nan=False)
    assert json.loads(encoded) == {"range_m": [[0.10, None], [None, 0.30]], "valid": [True, False]}


def test_exterior_wrist_mount_is_fixed_and_looks_toward_initial_fixture():
    runner = _runner()
    offset = np.asarray(runner.WRIST_POSITION_IN_TOOL_M)
    # The prior optical center at [0, 0, -0.025] was inside the mock-pruner.
    assert abs(offset[1]) >= 0.09
    initial_target = np.array([0.0, 0.0, 0.35])
    rotation = runner.optical_rotation_from_forward(initial_target - offset)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1.0e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0)
    target_optical = rotation.T @ (initial_target - offset)
    np.testing.assert_allclose(target_optical[:2], 0.0, atol=1.0e-12)
    # It stays in the 480x320 image at 0.10 m standoff without retargeting.
    final_optical = rotation.T @ (np.array([0.0, 0.0, 0.10]) - offset)
    pixels = final_optical[:2] / final_optical[2] * 320.0 + [240, 160]
    assert 0 < pixels[0] < 480 and 0 < pixels[1] < 320


def test_manual_render_boundary_excludes_every_physical_capture_step():
    interval = _runner().manual_capture_interval(240, 200, 12)
    assert interval == 2641
    assert not any(step % interval == 0 for step in range(241, 2641))


@pytest.mark.parametrize("values", [(0, 0, 12), (-1, 200, 12), (0, 200, 0), (0, 2.5, 12)])
def test_manual_render_boundary_requires_bounded_integer_counts(values):
    with pytest.raises(ValueError):
        _runner().manual_capture_interval(*values)


@pytest.mark.parametrize("direction", [[0, 0, 0], [0, np.inf, 1], [0, 1, 0], [1, 0]])
def test_camera_mount_rejects_degenerate_directions(direction):
    with pytest.raises(ValueError):
        _runner().optical_rotation_from_forward(direction)


def test_live_tof_stop_gate_records_loss_without_inventing_measurements():
    runner = _runner()
    assert runner.sensor_guard([0.1, 0.3], [True, True], 3) == (None, 0)
    assert runner.sensor_guard([0.04, 0.3], [True, True], 0) == ("tof_minimum_clearance", 0)
    assert runner.sensor_guard([0.04, 0.3], [False, True], 0) == (None, 0)
    assert runner.sensor_guard([np.inf, np.nan], [False, False], 2) == (None, 3)
    assert runner.sensor_guard([np.inf, np.nan], [False, False], 3) == ("both_tof_missing_4_frames", 4)


@pytest.mark.parametrize(
    "measured,expected,visible", [(0.344, 0.35, True), (0.037, 0.35, False), (np.inf, 0.35, False)]
)
def test_seed_visibility_rejects_tool_occlusion_before_tracking(measured, expected, visible):
    result = _runner().seed_visibility(np.full((320, 480), measured), [240, 160], expected)
    assert result["visible"] is visible


def test_seed_visibility_rejects_out_of_frame_projection():
    assert not _runner().seed_visibility(np.ones((10, 10)), [12, 5], 1.0)["visible"]


def test_stopped_capture_measures_held_action_not_continuing_schedule():
    runner = _runner()
    # Execute the recorder's actual telemetry assignment without starting Kit.
    # A translated root with a 90-degree yaw catches both frame and stop errors.
    assignment = next(
        node
        for node in ast.walk(ast.parse(inspect.getsource(runner.main)))
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "error_m" for target in node.targets)
    )
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    root = np.array([1.0, -2.0, 0.7])
    held_position_b = np.array([0.2, 0.3, 0.4])
    held_position_w = root + rotation @ held_position_b
    scheduled_offset = np.array([0.0, 0.25, 0.0])
    namespace = {
        "command_tracking_error_m": runner.command_tracking_error_m,
        "tool": np.r_[held_position_w + [0.0004, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
        "action": torch.tensor([np.r_[held_position_b, [1.0, 0.0, 0.0, 0.0]].tolist()]),
        "root_pose_now": torch.tensor([np.r_[root, [0.0, 0.0, 2**-0.5, 2**-0.5]].tolist()]),
        "matrix_from_quat": lambda _: torch.from_numpy(rotation).unsqueeze(0),
        # Keep the former expression's inputs so reverting the call produces
        # the incorrect scheduled-path error rather than just a NameError.
        "initial_tool": torch.tensor([np.r_[held_position_w, [1.0, 0.0, 0.0, 0.0]].tolist()]),
        "offset": scheduled_offset,
        "root_rotation_w": rotation,
        "np": np,
    }
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), "<tracking assignment>", "exec"), namespace)
    assert namespace["error_m"] == pytest.approx(0.0004, abs=1.0e-7)


@pytest.mark.parametrize("invalid", [[0.0, np.nan, 0.0], [0.0, 0.0]])
def test_tracking_error_rejects_invalid_positions(invalid):
    with pytest.raises(ValueError):
        _runner().command_tracking_error_m(invalid, [0, 0, 0], [0, 0, 0], np.eye(3))


def _capture_loop():
    return next(
        node
        for node in ast.walk(ast.parse(inspect.getsource(_runner().main)))
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id == "index"
    )


def _calls(node, name):
    return any(
        isinstance(child, ast.Call)
        and (
            isinstance(child.func, ast.Name)
            and child.func.id == name
            or isinstance(child.func, ast.Attribute)
            and child.func.attr == name
        )
        for child in ast.walk(node)
    )


def _execute_capture_nodes(nodes, namespace):
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<actual capture loop>", "exec"), namespace)


def _live_gate_fixture(range_m, *, permit_detach=True):
    events = []

    class Demo:
        stopped_reason = None
        cut_step = SimpleNamespace(phase="closing", detach_event=False)

        def stop(self, reason):
            events.append("stop")
            self.stopped_reason = reason

        def observe(self, *args, **kwargs):
            events.append("observe")
            self.cut_step = SimpleNamespace(
                phase="stopped" if self.stopped_reason else "closing",
                stopped_reason=self.stopped_reason,
                detach_event=permit_detach and self.stopped_reason is None,
            )
            return {"cut": {"detached": self.cut_step.detach_event}}

    def guard(*args):
        events.append("range_gate")
        return _runner().sensor_guard(*args)

    def detach():
        events.append("detach")
        return True

    valid = bool(np.isfinite(range_m))
    env = SimpleNamespace(
        tof0=torch.tensor([[range_m]]),
        tof1=torch.tensor([[range_m]]),
        tof0_valid=torch.tensor([[valid]]),
        tof1_valid=torch.tensor([[valid]]),
        blender_scene=SimpleNamespace(detach=detach),
    )
    namespace = {
        "np": np,
        "env": env,
        "demo": Demo(),
        "sensor_guard": guard,
        "missing_sensor_frames": 0,
        "stopped_reason": None,
        # In-process run: the ROS 2 loop is off (PRUNING_ROS2_LOOP=0).
        "ros_bridge": None,
        "sim_stop_reason": None,
        "report": {},
        "index": 9,
        "fps": 10,
        "wrist": np.zeros((2, 2, 3), dtype=np.uint8),
        "depth": np.ones((2, 2)),
        "camera_matrix": np.eye(3),
        "optical_transform": lambda *args: np.eye(4),
        # Without PRUNING_LATE_IMAGES the recorder's helper hands on what it is given.
        "as_given": lambda rgb, depth, transform, *state: ((rgb, depth, None, transform), {}),
        "proxy_closure": 0.0,
        "camera_position": np.zeros(3),
        "camera_rotation": np.eye(3),
        "tool": np.array([0, 0, 0, 1, 0, 0, 0]),
        "contact_force_n": 0.0,
        "detach_requested": False,
    }
    return namespace, events


@pytest.mark.parametrize("range_m,expected_detach", [(0.03, False), (0.08, True)])
def test_fresh_capture_tof_gate_precedes_closure_observation_and_detachment(range_m, expected_detach):
    # Execute the actual renderer block, not a second implementation of its
    # ordering. The fake cut gate is ready to detach unless stopped first.
    live_block = next(node for node in _capture_loop().body if isinstance(node, ast.If) and _calls(node, "observe"))
    namespace, events = _live_gate_fixture(range_m)
    _execute_capture_nodes([live_block], namespace)
    assert events[0] == "range_gate"
    assert namespace["detach_requested"] is expected_detach
    if expected_detach:
        assert events == ["range_gate", "observe", "detach"]
    else:
        assert events == ["range_gate", "stop", "observe"]
        assert namespace["stopped_reason"] == "tof_minimum_clearance"
        assert namespace["report"]["sensor_stop_frame"] == 9


def test_missing_tof_count_advances_once_per_live_capture_after_startup():
    loop = _capture_loop()
    pre_guard = next(
        node
        for node in loop.body
        if isinstance(node, ast.If) and _calls(node, "sensor_guard") and not _calls(node, "observe")
    )
    live_block = next(node for node in loop.body if isinstance(node, ast.If) and _calls(node, "observe"))
    namespace, events = _live_gate_fixture(float("inf"), permit_detach=False)
    for index in range(1, 5):
        namespace["index"] = index
        _execute_capture_nodes([pre_guard, live_block], namespace)
        assert namespace["missing_sensor_frames"] == index
        assert events.count("range_gate") == index
        assert namespace["stopped_reason"] == ("both_tof_missing_4_frames" if index == 4 else None)
    assert "detach" not in events


@pytest.mark.parametrize("fail_step", [None, 2])
def test_renderer_acknowledges_applied_vision_only_after_physics_steps(fail_step):
    loop = _capture_loop()
    physics = next(node for node in loop.body if isinstance(node, ast.For) and _calls(node, "step"))
    acknowledge = next(node for node in loop.body if isinstance(node, ast.If) and _calls(node, "command_applied"))
    assert loop.body.index(physics) < loop.body.index(acknowledge)
    events = []

    def step(action):
        events.append("step")
        if len(events) == fail_step:
            raise RuntimeError("physical step failed")

    namespace = {
        "steps_per_frame": 3,
        "action": "issued action",
        "previous_action": "previous action",
        "delayed": False,
        "ros2_delay_steps": 0,
        "env": SimpleNamespace(step=step),
        "demo": SimpleNamespace(command_applied=lambda *args: events.append("applied")),
        "phase": "vision_approach",
        "vision_decision": {"state": "tracking"},
    }
    if fail_step:
        with pytest.raises(RuntimeError, match="physical step failed"):
            _execute_capture_nodes([physics, acknowledge], namespace)
        assert events == ["step", "step"]
    else:
        _execute_capture_nodes([physics, acknowledge], namespace)
        assert events == ["step", "step", "step", "applied"]


def test_ros2_loop_skips_the_in_process_tof_guard_and_records_the_gates_stop():
    """With PRUNING_ROS2_LOOP=1 the C++ gate checks ToF; the recorder only forwards the measured sensors."""
    live_block = next(node for node in _capture_loop().body if isinstance(node, ast.If) and _calls(node, "observe"))
    namespace, events = _live_gate_fixture(0.03)
    sensors = {"tof": "measured with this frame"}

    class GateDemo:
        timed_out = None
        last_result = {"decision": {"tof_missing_frames": 0}}
        next_sensors = None

        def stop(self, reason):
            events.append("stop")

        def observe(self, *args, **kwargs):
            events.append("observe")
            assert self.next_sensors is sensors
            self.cut_step = SimpleNamespace(phase="stopped", stopped_reason="tof_minimum_clearance", detach_event=False)
            return {"cut": {"detached": False}}

    asked = []

    def snapshot(tool_pose_wxyz, closure_progress):
        asked.append((tool_pose_wxyz, closure_progress))
        return sensors

    namespace.update(ros_bridge=object(), demo=GateDemo(), ros_sensor_snapshot=snapshot, proxy_closure=0.4)
    _execute_capture_nodes([live_block], namespace)
    assert events == ["observe"], "the recorder's own ToF guard must not run in the ROS 2 loop"
    assert namespace["stopped_reason"] == "tof_minimum_clearance"
    assert namespace["report"]["sensor_stop_frame"] == 9
    # The sensors, the jaw reading among them, are taken once per frame at this frame's measured tool pose and
    # the jaw closure drawn in it, and the same snapshot is kept for the frame record.
    assert len(asked) == 1 and asked[0][0] is namespace["tool"] and asked[0][1] == 0.4
    assert namespace["frame_sensors"] is sensors


def test_ros2_delay_keeps_the_previous_command_for_the_first_steps():
    physics = next(node for node in _capture_loop().body if isinstance(node, ast.For) and _calls(node, "step"))
    applied = []
    namespace = {
        "steps_per_frame": 6,
        "action": "new",
        "previous_action": "old",
        "delayed": True,
        "ros2_delay_steps": 2,
        "env": SimpleNamespace(step=applied.append),
    }
    _execute_capture_nodes([physics], namespace)
    assert applied == ["old", "old", "new", "new", "new", "new"]


def test_live_return_error_uses_home_before_first_command_not_first_captured_pose():
    assignment = next(
        node
        for node in ast.walk(ast.parse(inspect.getsource(_runner().main)))
        if isinstance(node, ast.Assign)
        and any(ast.unparse(target) == "report['metrics']['retreat_return_error_m']" for target in node.targets)
    )
    home = np.array([0.2, 0.3, 0.8])
    positions = np.array([home + [0.004, 0, 0], home + [0.10, 0, 0], home])
    namespace = {
        "np": np,
        "report": {"metrics": {}},
        "positions": positions,
        "displacements": np.linalg.norm(positions - positions[0], axis=1),
        "initial_tool": torch.tensor([np.r_[home, [1, 0, 0, 0]].tolist()], dtype=torch.float64),
    }
    _execute_capture_nodes([assignment], namespace)
    assert namespace["report"]["metrics"]["retreat_return_error_m"] == pytest.approx(0.0, abs=1e-12)


def _main_body():
    return ast.parse(inspect.getsource(_runner().main)).body[0].body


def test_renderer_reads_both_jaw_flags_strictly_and_defaults_them_off():
    body = _main_body()
    start = next(
        index
        for index, node in enumerate(body)
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "jaw_self_mask" for t in node.targets)
    )
    nodes = body[start : start + 5]
    assert [type(node).__name__ for node in nodes] == ["Assign", "If", "Assign", "If", "If"]

    def read(environ, blender_mode=True):
        namespace = {"os": SimpleNamespace(environ=environ), "blender_mode": blender_mode}
        _execute_capture_nodes(nodes, namespace)
        return namespace["jaw_self_mask"], namespace["closure_hold"]

    assert read({}) == ("0", "0")
    assert read({"PRUNING_JAW_SELF_MASK": "1", "PRUNING_CLOSURE_HOLD": "1"}) == ("1", "1")
    assert read({"PRUNING_JAW_SELF_MASK": "1"}) == ("1", "0")
    for bad in ({"PRUNING_JAW_SELF_MASK": "true"}, {"PRUNING_CLOSURE_HOLD": "2"}, {"PRUNING_CLOSURE_HOLD": ""}):
        with pytest.raises(ValueError):
            read(bad)
    with pytest.raises(ValueError, match="blender_vision"):
        read({"PRUNING_JAW_SELF_MASK": "1"}, blender_mode=False)
    assert read({}, blender_mode=False) == ("0", "0")


def test_renderer_reads_the_closing_point_strictly_and_defaults_to_the_old_one():
    from isaaclab_pruning.sim.vision_demo_controller import CLOSING_POINTS

    body = _main_body()
    start = next(
        index
        for index, node in enumerate(body)
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "closing_point" for t in node.targets)
    )

    def read(environ, blender_mode=True):
        namespace = {
            "os": SimpleNamespace(environ=environ),
            "blender_mode": blender_mode,
            "CLOSING_POINTS": CLOSING_POINTS,
        }
        _execute_capture_nodes(body[start : start + 2], namespace)
        return namespace["closing_point"]

    assert read({}) == "surface" == read({}, blender_mode=False)
    assert read({"PRUNING_CLOSING_POINT": "middle"}) == "middle"
    for environ, blender in (({"PRUNING_CLOSING_POINT": "1"}, True), ({"PRUNING_CLOSING_POINT": "middle"}, False)):
        with pytest.raises(ValueError, match="PRUNING_CLOSING_POINT"):
            read(environ, blender)
    calls = [node for node in ast.walk(ast.parse(inspect.getsource(_runner().main))) if isinstance(node, ast.Call)]
    demo_call = next(call for call in calls if getattr(call.func, "id", None) == "VisionPruningDemo")
    assert "closing_point" in {keyword.arg for keyword in demo_call.keywords}


def test_renderer_reads_the_image_fault_and_the_same_picture_rule_strictly_and_defaults_them_off():
    from isaaclab_pruning.sim.late_images import ImageFault

    body = _main_body()
    start = next(
        index
        for index, node in enumerate(body)
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "image_fault" for t in node.targets)
    )

    def read(environ, blender_mode=True):
        namespace = {
            "os": SimpleNamespace(environ=environ),
            "blender_mode": blender_mode,
            "ImageFault": ImageFault,
        }
        _execute_capture_nodes(body[start : start + 4], namespace)
        return namespace["image_fault"], namespace["same_picture_is_old"]

    assert read({}) == (None, "0") == read({}, blender_mode=False)
    assert read({"PRUNING_LATE_IMAGES": "delay:2:now"}) == (ImageFault("delay", 2, "now"), "0")
    assert read({"PRUNING_SAME_PICTURE_IS_OLD": "1"}) == (None, "1")
    for environ, blender in (
        ({"PRUNING_LATE_IMAGES": "2"}, True),
        ({"PRUNING_SAME_PICTURE_IS_OLD": "yes"}, True),
        ({"PRUNING_LATE_IMAGES": "delay:2:now"}, False),
        ({"PRUNING_SAME_PICTURE_IS_OLD": "1"}, False),
    ):
        with pytest.raises(ValueError):
            read(environ, blender)
    source = inspect.getsource(_runner().main)
    calls = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)]
    demo_call = next(call for call in calls if getattr(call.func, "id", None) == "VisionPruningDemo")
    assert "same_picture_is_old" in {keyword.arg for keyword in demo_call.keywords}
    # The controller sees nothing but what as_given hands it, at the start and in every frame.
    observed = [call for call in calls if getattr(call.func, "attr", None) == "observe" and call.args]
    observed = [call for call in observed if getattr(call.func.value, "id", None) == "demo"]
    assert len(observed) == 2
    assert all(isinstance(call.args[0], ast.Starred) and call.args[0].value.id == "image" for call in observed)


def test_renderer_reads_the_repairs_and_the_early_end_strictly_and_defaults_them_off():
    from isaaclab_pruning.perception.repair_sets import REPAIR_SETS

    body = _main_body()
    start = next(
        index
        for index, node in enumerate(body)
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "tracker_repairs" for t in node.targets)
    )
    nodes = body[start : start + 7]
    assert [type(node).__name__ for node in nodes] == ["Assign", "If", "If", "Assign", "If", "Assign", "If"]

    def read(environ, blender_mode=True, mask="1", depth="0"):
        namespace = {
            "os": SimpleNamespace(environ=environ),
            "blender_mode": blender_mode,
            "jaw_self_mask": mask,
            "depth_appearance": depth,
            "REPAIR_SETS": REPAIR_SETS,
        }
        _execute_capture_nodes(nodes, namespace)
        return namespace["tracker_repairs"], namespace["end_after_final"], namespace["time_sections"]

    assert read({}) == ("0", 0, "0") and read({}, blender_mode=False, mask="0") == ("0", 0, "0")
    asked = {
        "PRUNING_TRACKER_REPAIRS": "live_v1",
        "PRUNING_END_AFTER_FINAL_FRAMES": "10",
        "PRUNING_TIME_SECTIONS": "1",
    }
    assert read(asked) == ("live_v1", 10, "1")
    for name, bad in (
        ("PRUNING_TRACKER_REPAIRS", "1"),
        ("PRUNING_TRACKER_REPAIRS", ""),
        ("PRUNING_END_AFTER_FINAL_FRAMES", "-1"),
        ("PRUNING_END_AFTER_FINAL_FRAMES", "soon"),
        ("PRUNING_TIME_SECTIONS", "yes"),
    ):
        with pytest.raises(ValueError):
            read({name: bad})
    for other in ({"mask": "0"}, {"depth": "1"}, {"blender_mode": False}):
        with pytest.raises(ValueError, match="needs blender_vision and the jaw self-mask"):
            read({"PRUNING_TRACKER_REPAIRS": "live_v1"}, **other)
    calls = [node for node in ast.walk(ast.parse(inspect.getsource(_runner().main))) if isinstance(node, ast.Call)]
    demo_call = next(call for call in calls if getattr(call.func, "id", None) == "VisionPruningDemo")
    keywords = {keyword.arg: ast.unparse(keyword.value) for keyword in demo_call.keywords}
    assert keywords["tracker_repairs"] == "None if tracker_repairs == '0' else tracker_repairs"


def test_renderer_passes_the_flags_and_the_preview_camera_and_pose_to_the_controller():
    calls = [node for node in ast.walk(ast.parse(inspect.getsource(_runner().main))) if isinstance(node, ast.Call)]
    demo_call = next(call for call in calls if getattr(call.func, "id", None) == "VisionPruningDemo")
    assert {"jaw_self_mask", "closure_hold"} <= {keyword.arg for keyword in demo_call.keywords}
    initialize = next(call for call in calls if isinstance(call.func, ast.Attribute) and call.func.attr == "initialize")
    keywords = {keyword.arg: ast.unparse(keyword.value) for keyword in initialize.keywords}
    assert keywords == {
        "camera_matrix": "camera_matrix",
        "world_from_optical": "optical_transform(position, rotation)",
        "tool_pose_wxyz": "initial_tool[0].detach().cpu().numpy()",
    }


@pytest.mark.parametrize("flags", [("0", "0"), ("1", "1")])
def test_renderer_reports_both_arms_with_the_registered_constants(flags):
    from isaaclab_pruning.perception import jaw_self_mask as jsm
    from isaaclab_pruning.task.simulated_cut import CLOSURE_HOLD_WAIVED_CHECKS

    blocks = [
        node
        for node in ast.walk(ast.parse(inspect.getsource(_runner().main)))
        if isinstance(node, ast.Assign)
        and any(ast.unparse(target) in ("report['jaw_self_mask']", "report['closure_hold']") for target in node.targets)
    ]
    assert len(blocks) == 2
    namespace = {
        "report": {},
        "jaw_self_mask": flags[0],
        "closure_hold": flags[1],
        "registered_jaw_self_mask": jsm.registered_jaw_self_mask,
        "registered_closure_hold": jsm.registered_closure_hold,
        "MODEL_LABEL": jsm.MODEL_LABEL,
        "CLOSURE_HOLD_EXPLAINED_BRANCHES": jsm.CLOSURE_HOLD_EXPLAINED_BRANCHES,
        "CLOSURE_HOLD_WAIVED_CHECKS": CLOSURE_HOLD_WAIVED_CHECKS,
    }
    _execute_capture_nodes(blocks, namespace)
    jaw, hold = namespace["report"]["jaw_self_mask"], namespace["report"]["closure_hold"]
    assert jaw["enabled"] is (flags[0] == "1") and hold["enabled"] is (flags[1] == "1")
    assert jaw["constants"] == jsm.registered_jaw_self_mask() and jaw["model"] == jsm.MODEL_LABEL
    assert hold["thresholds"] == jsm.registered_closure_hold()
    assert hold["waived_checks"] == list(CLOSURE_HOLD_WAIVED_CHECKS) and len(hold["explained_branches"]) == 3
    assert "cut-gate change" in hold["label"] and "vision_source=closure_hold" in hold["label"]
    json.dumps(namespace["report"], allow_nan=False)


def test_renderer_reads_the_depth_flag_strictly_and_refuses_it_with_the_jaw_arms():
    body = _main_body()
    start = next(
        index
        for index, node in enumerate(body)
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "depth_appearance" for t in node.targets)
    )
    nodes = body[start : start + 4]
    assert [type(node).__name__ for node in nodes] == ["Assign", "If", "If", "Assign"]

    def read(environ, blender_mode=True, jaw=("0", "0")):
        namespace = {
            "os": SimpleNamespace(environ=environ),
            "blender_mode": blender_mode,
            "jaw_self_mask": jaw[0],
            "closure_hold": jaw[1],
        }
        _execute_capture_nodes(nodes, namespace)
        return namespace["depth_appearance"], namespace["depth_appearance_arm"]

    assert read({}) == ("0", "strict") and read({}, blender_mode=False) == ("0", "strict")
    assert read({"PRUNING_DEPTH_APPEARANCE": "1"}) == ("1", "strict")
    assert read({"PRUNING_DEPTH_APPEARANCE": "agreement"}) == ("agreement", "agreement")
    for bad in (
        {"PRUNING_DEPTH_APPEARANCE": "true"},
        {"PRUNING_DEPTH_APPEARANCE": ""},
        {"PRUNING_DEPTH_APPEARANCE": "2"},
    ):
        with pytest.raises(ValueError):
            read(bad)
    for value in ("1", "agreement"):
        with pytest.raises(ValueError, match="blender_vision"):
            read({"PRUNING_DEPTH_APPEARANCE": value}, blender_mode=False)
        for jaw in (("1", "0"), ("0", "1")):
            with pytest.raises(ValueError):
                read({"PRUNING_DEPTH_APPEARANCE": value}, jaw=jaw)
    calls = [node for node in ast.walk(ast.parse(inspect.getsource(_runner().main))) if isinstance(node, ast.Call)]
    demo_call = next(call for call in calls if getattr(call.func, "id", None) == "VisionPruningDemo")
    keywords = {keyword.arg: ast.unparse(keyword.value) for keyword in demo_call.keywords}
    assert keywords["depth_appearance"] == "depth_appearance != '0'"
    assert keywords["depth_appearance_arm"] == "depth_appearance_arm"


@pytest.mark.parametrize("flag", ["0", "1", "agreement"])
def test_renderer_reports_the_depth_arm_with_its_registered_constants(flag):
    from isaaclab_pruning.perception import depth_appearance as da

    blocks = [
        node
        for node in ast.walk(ast.parse(inspect.getsource(_runner().main)))
        if isinstance(node, ast.Assign) and any(ast.unparse(t) == "report['depth_appearance']" for t in node.targets)
    ]
    assert len(blocks) == 1
    arm = "agreement" if flag == "agreement" else "strict"
    namespace = {
        "report": {},
        "depth_appearance": flag,
        "depth_appearance_arm": arm,
        "registered_depth_appearance": da.registered_depth_appearance,
        "SIMULATOR_DEPTH_LABEL": da.SIMULATOR_DEPTH_LABEL,
        "ARM_LABELS": da.ARM_LABELS,
    }
    _execute_capture_nodes(blocks, namespace)
    block = namespace["report"]["depth_appearance"]
    assert block["enabled"] is (flag != "0") and block["constants"] == da.registered_depth_appearance(arm)
    assert "0.35" in block["label"] and "never pooled" in block["scope"]
    # The strict arm's label is what the depth closed-loop reports recorded; the agreement arm adds its own.
    assert (block["label"] == da.SIMULATOR_DEPTH_LABEL) is (arm == "strict")
    assert ("confidence gate's input" in block["label"]) is (arm == "agreement")
    json.dumps(namespace["report"], allow_nan=False)
