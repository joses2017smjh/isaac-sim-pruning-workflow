"""A preview from another start than home: the recorder's switch, the job loop's early stop, and the two judges."""

from __future__ import annotations

import ast
import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "source/isaaclab_pruning")]

import preview_chosen_starts as starts  # noqa: E402
import queue_preview_sweep as queue  # noqa: E402
import run_preview_sweep as loop  # noqa: E402
import run_vision_experiment as runner  # noqa: E402

from isaaclab_pruning.sim import start_pose  # noqa: E402
from isaaclab_pruning.sim.start_pose import ChosenStart  # noqa: E402

JOINTS = "0.1,-0.7,1.2,-0.5,-0.7,0"


def test_without_the_variables_a_recording_is_as_it_always_was():
    assert ChosenStart.from_environment({}, preview_only=False) is None


def test_the_recorder_does_not_load_torch_before_the_simulator_because_of_it():
    code = "import sys; import isaaclab_pruning.sim.start_pose; sys.exit('torch' in sys.modules)"
    environment = {**os.environ, "PYTHONPATH": str(ROOT / "source/isaaclab_pruning")}
    assert subprocess.run([sys.executable, "-c", code], env=environment, check=False).returncode == 0


def test_a_start_is_read_and_is_for_a_preview_or_a_planned_run():
    asked = {"PRUNING_START_JOINTS_RAD": JOINTS, "PRUNING_MAP_ERROR_M": "0.01,0,-0.02"}
    assert ChosenStart.from_environment(asked, True) == ChosenStart(
        (0.1, -0.7, 1.2, -0.5, -0.7, 0.0), (0.01, 0.0, -0.02)
    )
    at_home = ChosenStart.from_environment({"PRUNING_MAP_ERROR_M": "0.01,0,0"}, True)
    assert at_home.joints_rad is None and at_home.map_error_m == (0.01, 0.0, 0.0)
    for one in asked:
        with pytest.raises(ValueError, match="planned approach"):
            ChosenStart.from_environment({one: asked[one]}, preview_only=False)
        assert ChosenStart.from_environment({one: asked[one]}, preview_only=False, planned=True)


CAMERA = np.array([[320.0, 0, 240], [0, 320, 160], [0, 0, 1]])


def upright_shoot(x_px=200, depth_m=0.30, behind_m=np.inf, half_px=5):
    """A picture of nothing but a 10 mm shoot that stands upright, 0.3 m away."""
    picture = np.full((320, 480), behind_m)
    picture[60:260, x_px - half_px : x_px + half_px + 1] = depth_m
    return picture


def tracker_numbers(window_px=1):
    """The tracker's configuration, as the recorder writes it into a report."""
    from dataclasses import asdict

    from isaaclab_pruning.perception.visual_servo import VisualServoConfig

    return asdict(VisualServoConfig(depth_radius_px=window_px))


def first_seed(picture, told, axis, window_px=1):
    return start_pose.first_seed(picture, CAMERA, told, axis, tracker_numbers(window_px))


def the_tracker(picture, window_px=1):
    """The tracker's own answer to whether it can begin at a pixel."""
    from isaaclab_pruning.perception.visual_servo import VisualServoConfig, VisualServoTracker

    tracker = VisualServoTracker(VisualServoConfig(depth_radius_px=window_px))
    tracker._previous_gray = np.zeros(picture.shape, np.uint8)
    return lambda pixel: tracker._depth_sample(picture, np.asarray(pixel, float))[1]["depth_reason"] is None


def in_camera(x_px, y_px, depth_m):
    return depth_m * np.linalg.inv(CAMERA) @ np.array([x_px, y_px, 1.0])


def test_a_run_begins_on_the_wood_the_picture_shows_and_not_where_the_map_points():
    told = in_camera(200, 160, 0.30) + [0.012, 0, 0]
    seed = first_seed(upright_shoot(), told, [0, 1, 0])
    assert "refused" not in seed and seed["off_the_map_deg"] < 5
    assert 195 <= seed["pixel_xy"][0] <= 205 and seed["point_optical_m"][2] == pytest.approx(0.30)
    assert 0.005 < seed["gap_to_map_m"] < 0.012
    json.dumps(seed, allow_nan=False)


def test_a_run_does_not_begin_on_nothing_or_on_wood_that_runs_another_way():
    told = in_camera(200, 160, 0.30)
    assert first_seed(np.full((320, 480), np.inf), told, [0, 1, 0])["refused"]
    across = first_seed(upright_shoot(), told, [1, 0, 0])
    assert "another way" in across["refused"] and across["off_the_map_deg"] > 80
    # The direction of a shoot has no sign.
    assert "refused" not in first_seed(upright_shoot(), told, [0, -1, 0])


@pytest.mark.parametrize("window_px", (1, 2))
@pytest.mark.parametrize("behind_m", (np.inf, 2.3))
@pytest.mark.parametrize("side_m", (-0.012, 0.0, 0.012))
def test_the_tracker_can_begin_where_a_run_begins(window_px, behind_m, side_m):
    """The first recorded run from a chosen start stopped at its first picture, on the edge of the shoot."""
    picture = upright_shoot(behind_m=behind_m)
    seed = first_seed(picture, in_camera(200, 160, 0.30) + [side_m, 0, 0], [0, 1, 0], window_px)
    begins = the_tracker(picture, window_px)
    assert begins(seed["pixel_xy"]) and seed["point_optical_m"][2] == pytest.approx(0.30)
    # Towards the middle of the shoot, which is 11 pixels wide, and not along it.
    assert abs(seed["pixel_xy"][0] - 200) <= 1 and seed["pixel_xy"][1] == seed["nearest_pixel_xy"][1]
    assert seed["moved_into_the_wood_m"] <= seed["radius_m"]
    if side_m:
        # The wood nearest to a point beside the shoot is its edge, and there the tracker does not begin.
        assert seed["nearest_pixel_xy"][0] in (195, 205) and seed["moved_into_the_wood_m"] > 0.003
        assert not begins(seed["nearest_pixel_xy"])
    else:
        assert seed["nearest_pixel_xy"][0] == 200


def test_a_run_does_not_begin_on_wood_too_thin_for_the_tracker():
    told = in_camera(200, 160, 0.30) + [0.012, 0, 0]
    assert "refused" not in first_seed(upright_shoot(half_px=2), told, [0, 1, 0], window_px=2)
    thin = first_seed(upright_shoot(half_px=1), told, [0, 1, 0], window_px=2)
    assert "cannot begin" in thin["refused"] and "pixel_xy" not in thin and thin["nearest_pixel_xy"] == [201, 160]
    json.dumps(thin, allow_nan=False)


def test_the_first_pixel_is_tested_as_the_tracker_tests_it():
    """``tracker_begins`` repeats the tracker's test of the depth around a pixel. This holds the two together."""
    draw = np.random.default_rng(3)
    picture = upright_shoot(behind_m=2.3) + draw.normal(0, 0.004, (320, 480))
    picture[draw.random(picture.shape) < 0.08] = np.inf
    picture[150:170, 190:196] = 0.01  # nearer than the tracker takes
    for window_px in (0, 1, 2):
        begins, numbers = the_tracker(picture, window_px), tracker_numbers(window_px)
        answers = [
            (start_pose.tracker_begins(picture, (x, y), numbers), begins((x, y)))
            for y in range(140, 180)
            for x in range(185, 215)
        ]
        assert all(mine == its for mine, its in answers) and 100 < sum(its for _, its in answers) < len(answers) - 100
    edges = [(0, 160), (479, 160), (200, 0), (200, 319)]
    assert [start_pose.tracker_begins(picture, pixel, tracker_numbers()) for pixel in edges] == [False] * 4


def test_the_recorder_takes_the_true_place_only_for_a_preview_or_a_run_from_home():
    """The recorder cannot be imported without the simulator, so this reads it."""
    source = (ROOT / "hpc/inner/render_pruning_workflow.py").read_text()
    seeding = source[source.index("optical_target = rotation.T") : source.index('report["initial_live_vision"]')]
    assert seeding.count('if chosen_start and preview_only != "1":') == 1
    asked = seeding[seeding.index("map_seed = first_seed(") : seeding.index('report["map_seed"]')]
    assert "told_position" in asked and "target_position" not in asked
    assert 'report["tracker_config"],' in asked
    assert 'raise ValueError("a chosen start runs without the ROS 2 loop")' in source


@pytest.mark.parametrize("joints", ("1,2,3", "a,0,0,0,0,0", "nan,0,0,0,0,0", "9,0,0,0,0,0", ""))
def test_a_start_that_is_none_is_refused(joints):
    with pytest.raises(ValueError, match="PRUNING_START_JOINTS_RAD"):
        ChosenStart.from_environment({"PRUNING_START_JOINTS_RAD": joints}, True)


def test_the_weight_is_carried_for_every_joint_when_the_simulator_names_them_with_a_slice():
    """Isaac Lab gives ``slice(None)`` for all joints. The first version read that as a list and stopped the run."""
    torch = pytest.importorskip("torch")

    class Robot:
        num_base_dofs, num_joints = 0, 6
        data = type("Data", (), {"gravity_compensation_forces": torch.arange(6.0)[None]})

        def set_joint_effort_target(self, torque, joint_ids):
            self.sent = torque, joint_ids

    robot = Robot()
    start_pose.carry_the_weight(robot, slice(None), lambda value: value)
    assert robot.sent[0].tolist() == [[0, 1, 2, 3, 4, 5]] and robot.sent[1] == slice(None)


def constants(path):
    """The literal assignments of a file that cannot be imported without the simulator."""
    found = {}
    for node in ast.parse((ROOT / path).read_text()).body:
        if isinstance(node, ast.Assign):
            targets, values = node.targets[0], node.value
            pairs = zip(targets.elts, values.elts) if isinstance(targets, ast.Tuple) else [(targets, values)]
            for name, value in pairs:
                with contextlib.suppress(ValueError, AttributeError):
                    found[name.id] = ast.literal_eval(value)
    return found


def test_the_two_repairs_of_the_check_are_off_unless_asked_for():
    text = (ROOT / "hpc/inner/check_start_pose.py").read_text()
    assert constants("hpc/inner/check_start_pose.py")["FRAMES"] == 200
    assert 'PICTURES = int(os.environ.get("PRUNING_FRAMES", str(FRAMES)))' in text
    assert 'AFTER_THE_CUT = os.environ.get("PRUNING_RANGE_AFTER_THE_CUT", "stops")' in text
    # Only a reading that is too near is passed over, and only once the arm has let go.
    assert 'reason == "tof_minimum_clearance" and AFTER_THE_CUT == "goes_on" and demo.cut_step.detached' in text


def test_the_check_stands_where_the_recorder_stands_unless_asked_for_another_side():
    text = (ROOT / "hpc/inner/check_start_pose.py").read_text()
    assert 'YAW = float(os.environ.get("PRUNING_ORCHARD_YAW_DEG", str(YAW_DEGREES)))' in text
    assert "yaw_degrees=YAW," in text and '"orchard_yaw_deg": YAW,' in text
    # The recorder has no such word: a recording is always from the one side.
    assert "PRUNING_ORCHARD_YAW_DEG" not in (ROOT / "hpc/inner/render_pruning_workflow.py").read_text()


def test_the_check_without_a_gpu_uses_the_recorders_own_numbers():
    recorder, check = constants("hpc/inner/render_pruning_workflow.py"), constants("hpc/inner/check_start_pose.py")
    assert check["HOME_JOINTS_RAD"] == recorder["INITIAL_JOINT_POSITION_RAD"]
    assert check["TARGET_POSITION_M"] == recorder["TARGET_POSITION_M"]
    text = (ROOT / "hpc/inner/render_pruning_workflow.py").read_text()
    for part in ("base_height = 0.70", "yaw_degrees=150.0", "for _ in range(120):", "if initial_contact_n > 5.0:"):
        assert part in text
    assert [check[name] for name in ("BASE_HEIGHT_M", "YAW_DEGREES", "SETTLE_STEPS", "CONTACT_LIMIT_N")] == [
        0.7,
        150,
        120,
        5,
    ]
    assert starts.CONTACT_N == loop.STARTUP_CONTACT_LIMIT_N == check["CONTACT_LIMIT_N"]


def register():
    return json.loads(starts.REGISTER.read_text())


def test_the_job_runs_under_its_own_protocol_and_every_row_carries_its_start(tmp_path):
    listed = register()
    assert queue.rules_for(listed) == (queue.CHOSEN_STARTS_PROTOCOL, 30)
    plan = queue.preview_plan(listed["targets"], *queue.rules_for(listed))
    assert [bool(row.get("smoke")) for row in plan["runs"]] == [True] * 2 + [False] * 58
    row = plan["runs"][2]
    env = runner.run_environment(plan, row, tmp_path, tmp_path / "out", {})
    read = ChosenStart.from_environment(env, env["PRUNING_PREVIEW_ONLY"] == "1")
    assert list(read.joints_rad) == row["chosen_start"]["joints_rad"]
    assert list(read.map_error_m) == row["chosen_start"]["map_error_m"]
    with pytest.raises(ValueError, match="only a preview"):
        runner.run_environment(plan, {**row, "preview_only": False}, tmp_path, tmp_path / "out", {})
    # A run goes on from there only with an approach planned from there, and without the live gate.
    way = {"mode": "planned_pose_standoff", "standoff_m": 0.06, "max_step_m": 0.004}
    way |= {"name": "way", "planned_tool_quat_wxyz": [1.0, 0.0, 0.0, 0.0]}
    run = {**row, "preview_only": False, "strategy": way}
    asked = runner.run_environment(plan, run, tmp_path, tmp_path / "out", {})
    assert "PRUNING_PREVIEW_ONLY" not in asked and asked["PRUNING_START_JOINTS_RAD"] == env["PRUNING_START_JOINTS_RAD"]
    assert ChosenStart.from_environment(asked, False, planned=True) == read
    with pytest.raises(ValueError, match="only a preview"):
        no_plan = {**run, "strategy": {**way, "planned_tool_quat_wxyz": None}}
        runner.run_environment(plan, no_plan, tmp_path, tmp_path / "out", {"PRUNING_PLANNED_TOOL_QUAT": "1,0,0,0"})
    with pytest.raises(ValueError, match="live loop"):
        runner.run_environment(plan, {**run, "ros2_loop": {"delay_steps": 0}}, tmp_path, tmp_path / "out", {})


def test_the_list_is_what_the_study_and_the_seed_give():
    rows, listed = starts.study(), register()["targets"][2:]
    refused = {f"tree{row['target_tree_index']}_{row['component_first_vertex']}" for row in listed[:17]}
    names = [f"tree{row['target_tree_index']}_{row['component_first_vertex']}" for row in listed]
    assert names == [row["target"] for row in starts.picked(rows, refused)]
    assert len({row["shoot"] for row in listed}) == 58 and all(row["home_room_mm"] < 5 for row in listed)
    assert json.loads(starts.STARTS.read_text())["starts"] == starts.starts_to_check(rows)


def sweep(tmp_path, monkeypatch, reports):
    """The job loop over smoke, smoke and two scored spurs; ``reports`` is what the recorder leaves for each."""
    targets = register()["targets"][:4]
    plan = queue.preview_plan(targets, *queue.rules_for(register()))
    (tmp_path / "plan.json").write_text(json.dumps({**plan, "code_revision": "x", "external_assets_sha256": {}}))
    monkeypatch.setattr(loop, "verify_snapshot", lambda *a: None)
    monkeypatch.setattr(loop, "verify_assets", lambda *a: None)
    left = iter(reports)

    def run(command, env, timeout_s, log_path):
        report = next(left)
        if report:
            for name in loop.PREVIEW_FILES:
                (log_path.parent / name).write_bytes(b"x")
            (log_path.parent / "report.json").write_text(json.dumps(report))
        return 0, False

    return loop.sweep(tmp_path, 3000.0, clock=lambda: 1000.0, run=run, environment={})


def preview(row, moved_m=0.0, turned=0.0):
    told = row["expected"]
    tool = [told["tool_position_m"][0] + moved_m, *told["tool_position_m"][1:], 1, 0, 0, 0]
    turn = [[value + turned for value in line] for line in told["camera_turn_in_tool"]]
    camera = {"wrist_position_in_tool_m": told["camera_in_tool_m"], "wrist_rotation_in_tool_ros": turn}
    seed = {"pixel_xy": [240, 160], "visibility": {"visible": True}}
    report = {"stage": "preview_only", "startup_contact_force_n": 0.0, "vision_initialization": seed}
    return {**report, "initial_tool_pose_wxyz": [tool], "camera": camera}


def test_the_job_goes_on_after_two_good_smoke_spurs(tmp_path, monkeypatch):
    rows = register()["targets"][:4]
    # A scored spur without a picture is a result and stops nothing.
    found = sweep(tmp_path, monkeypatch, [preview(rows[0]), preview(rows[1]), None, preview(rows[3])])
    assert found["stopped"] == {"reason": "list_exhausted"} and found["fallback"] is None
    assert [spur["preview_complete"] for spur in found["spurs"]] == [True, True, False, True]


@pytest.mark.parametrize("wrong, says", (({"moved_m": 0.01}, "tool rests 10.0 mm"), ({"turned": 0.02}, "camera")))
def test_the_job_stops_at_a_smoke_spur_that_is_not_where_the_plan_says(tmp_path, monkeypatch, wrong, says):
    found = sweep(tmp_path, monkeypatch, [preview(register()["targets"][0], **wrong)])
    assert len(found["spurs"]) == 1 and found["stopped"]["reason"] == "smoke" and says in found["stopped"]["problem"]


def test_the_job_stops_at_a_smoke_spur_without_a_picture(tmp_path, monkeypatch):
    found = sweep(tmp_path, monkeypatch, [None])
    assert found["stopped"] == {"reason": "smoke", "at_index": 0, "problem": "no preview"}


def report(refused=False, off=0.0, ok=True):
    one = {"ok": ok, "refused": refused, "startup_contact_force_n": 9.0 * refused, "largest_joint_error_deg": off}
    return {**one, "largest_contact_on_the_way_n": 9.0 * refused}


def test_the_arm_is_judged_by_shoot_and_a_missing_run_is_no_start():
    room = {"home": [{"room_mm": -5.0}]}
    rows = [{"target": f"tree0_{k}", "shoot": f"s{k}", "start": {}, **room} for k in range(40)]
    rows.append({"target": "tree0_99", "shoot": "s99", **room})  # no chosen start
    reports = {(row["target"], start): report(refused=True) for row in rows for start in ("home", "home_held")}
    reports.update({(row["target"], "chosen"): report() for row in rows[:40]})
    summary, _ = starts.judge_arm(reports, rows)
    assert all(summary["statements"].values()) and summary["starts_where_chosen"]["mean"] == pytest.approx(40 / 41)
    assert summary["home_as_the_model_said"] == {"spurs": 41, "of": 41}
    for k in range(2):
        del reports[f"tree0_{k}", "chosen"]
    reports["tree0_5", "chosen"] = report(off=0.7)
    summary, _ = starts.judge_arm(reports, rows)
    assert list(summary["statements"].values()) == [False, False, True] and summary["without_a_result"] == 2


def test_the_picture_judge_leaves_out_smoke_and_counts_a_missing_picture_as_not_good(tmp_path, monkeypatch):
    """The geometry is replaced. With the orchard's own, and modelled pictures, the judge gave back the study's rows."""
    import numpy as np

    from isaaclab_pruning.perception import map_seed

    listed = register()
    plan = queue.preview_plan(listed["targets"][:5], *queue.rules_for(listed))
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    names = [f"tree{row['target_tree_index']}_{row['component_first_vertex']}" for row in listed["targets"][:5]]
    spurs = []
    for k in range(5):
        (tmp_path / str(k)).mkdir()
        camera = {"wrist_position_in_tool_m": [0, 0, 0], "wrist_rotation_in_tool_ros": np.eye(3).tolist()}
        start = {"map_error_m": [0.01, 0, 0], "told_target_w_m": [0, 0, 1], "joints_at_rest_rad": [0] * 6}
        report = {"initial_tool_pose_wxyz": [[0, 0, 0, 1, 0, 0, 0]], "camera": camera, "chosen_start": start}
        (tmp_path / str(k) / "report.json").write_text(json.dumps(report))
        np.save(tmp_path / str(k) / "preview_depth.npy", np.full((4, 4), 0.401 if k < 4 else 0.41, np.float32))
        spur = {"index": k, "output": str(k), "preview_complete": k != 3, "error": None, "oracle_visible": True}
        spurs.append({**spur, "passed_startup_check": k != 3})
    (tmp_path / "preview_sweep_results.json").write_text(json.dumps({"spurs": spurs}))

    class Place:
        def __init__(self, *given):
            pass

        def depth(self, joints, shift):
            assert shift[0] == 0.01
            return np.full((4, 4), 0.4, np.float32)

    class Planner:
        K_CAM = np.eye(3)
        quat_wxyz_to_R = staticmethod(lambda quat: np.eye(3))

    on = {"on": "right", "angle_deg": 3.0}
    monkeypatch.setattr(starts.view, "Place", Place)
    monkeypatch.setattr(starts.view, "Judge", lambda wood, shoot: lambda place, where, facing, found: dict(on))
    monkeypatch.setattr(starts.sms, "read_wood", lambda: (None, None, {name: ("shoot", None) for name in names}))
    monkeypatch.setattr(map_seed, "seed_from_map", lambda depth, camera, told: {"told": told})
    arm = [{"target": name, "chosen": {"starts": True}} for name in names]
    summary, rows = starts.judge_pictures(tmp_path, (Planner, None, None, None), arm)
    assert [row["target"] for row in rows] == names[2:] and summary["pictures"] == 2
    assert [row["good"] for row in rows] == [True, False, True] and rows[1]["on"] == "no picture"
    assert [row.get("depth_off_mm") for row in rows] == [1.0, None, 10.0] and summary["start_as_part_a_said"] == 2
    assert not summary["enough_pictures"]
