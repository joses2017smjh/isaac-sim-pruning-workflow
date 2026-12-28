"""Repeats on the corrected arm: the rule that picks them, the forecast, the launcher and the scorer."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ROBOT = {"name": "light_frames_v1", "asset_id": "ur5e_mock_pruner_light_frames_v1"}


@pytest.fixture
def tools(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    found = {}
    for name in ("plan_arm_repeats", "score_arm_repeats", "queue_vision_robustness", "run_vision_experiment"):
        spec = importlib.util.spec_from_file_location(name, ROOT / f"tools/{name}.py")
        found[name] = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, found[name])
        spec.loader.exec_module(found[name])
    return found


def _strategy(tools, name, quat=None):
    row = {k: v for k, v in tools["queue_vision_robustness"].STRATEGIES[name].items() if k != "frames"}
    return {**row, "planned_tool_quat_wxyz": quat} if row["mode"] == "planned_pose_standoff" else row


def _run(tools, strategy, tree, vertex, failed=(), name="r", outcome="done", reason=None):
    return {
        "run": name,
        "tree": tree,
        "first_vertex": vertex,
        "strategy": strategy,
        "outcome": outcome,
        "stopped_reason": reason,
        "checks_passed": 17 - len(failed),
        "checks_total": 17,
        "checks_failed": sorted(failed),
    }


# ------------------------------------------------------------------------------------------- the rule
def test_the_rule_takes_the_most_repeated_spur_whose_runs_all_agree(tools):
    plan = tools["plan_arm_repeats"]
    ground, plain = _strategy(tools, "baseline_ground"), _strategy(tools, "baseline")
    rows = [
        # tree0 1: three runs, one of them different. tree0 2: two that agree. tree1 3: one. tree0 9: beneath.
        *[_run(tools, ground, 0, 1), _run(tools, plain, 0, 1), _run(tools, plain, 0, 1, ["x"])],
        *[_run(tools, ground, 0, 2), _run(tools, plain, 0, 2)],
        _run(tools, ground, 1, 3),
        *[_run(tools, ground, 0, 9)] * 4,
        # Another tracker is another setting, and a spur with no run under the present ToF setting is not eligible.
        *[_run(tools, _strategy(tools, "similarity_tracker"), 1, 3)] * 5,
        *[_run(tools, plain, 1, 4)] * 6,
        _run(tools, ground, 1, 5, ["piece_dropped_after_release"]),
    ]
    chosen, groups = plan.select_known(rows, beneath={(0, 9)})
    assert [(c["approach"], c["kind"], c["spur"]) for c in chosen] == [
        ("straight", "full_marks", "tree0_2"),
        ("straight", "not_full_marks", "tree1_5"),
    ]
    assert len(chosen[0]["runs_of_this_setting"]) == 2
    assert {e["spur"]: e["all_the_same"] for e in groups["straight/full_marks"]}["tree0_1"] is False


def test_a_tie_goes_to_the_lower_tree_and_vertex(tools):
    plan, ground = tools["plan_arm_repeats"], _strategy(tools, "baseline_ground")
    chosen, _ = plan.select_known(
        [_run(tools, ground, 1, 2), _run(tools, ground, 0, 7), _run(tools, ground, 0, 5)], set()
    )
    assert chosen[0]["spur"] == "tree0_5"


def test_a_target_the_recorder_never_placed_is_not_a_result(tools, tmp_path):
    plan = tools["plan_arm_repeats"]
    condition = {"daylight": "source", "photometric_normalization": "raw", "target_tree_index": 1}
    cases = {
        "a": ({"component_first_vertex": 1}, "runtime_failure", {"stopped_reason": None}),
        "b": ({"component_first_vertex": 2}, "runtime_failure", {"startup_contact_force_n": 60.0}),
        "c": ({"component_first_vertex": 3}, "vision_stopped_failure", {"stopped_reason": "hazard_contact"}),
        "d": ({"component_first_vertex": 4, "ros2_loop": {"delay_steps": 0}}, "done", {}),
        "e": ({"component_first_vertex": 5, "robot": ROBOT}, "done", {}),
    }
    for name, (extra, outcome, report) in cases.items():
        run = tmp_path / "batch" / f"run_{name}"
        run.mkdir(parents=True)
        result = {"condition": {**condition, **extra}, "task_outcome": outcome}
        (run / "experiment_result.json").write_text(json.dumps(result))
        (run / "report.json").write_text(json.dumps(report))
        (run / "sequence_grade.json").write_text(json.dumps({"checks": {"one": True, "two": False}}))
    rows = plan.recorded_runs(tmp_path)
    assert [(r["first_vertex"], r["outcome"], r["stopped_reason"]) for r in rows] == [
        (2, "refused_at_start", "startup_contact"),
        (3, "vision_stopped_failure", "hazard_contact"),
    ]
    assert rows[0]["checks_failed"] == ["two"]


def _unit(layout, old, new, runs=1, agrees=True, **extra):
    return {
        "layout": layout,
        "tree": 0,
        "first_vertex": 1,
        "kind": "straight",
        "old": {"expected": old, "ground": "clear"},
        "new": {"expected": new, "ground": "clear"},
        "runs": ["r"] * runs,
        "all_the_same": True,
        "old_agrees": agrees,
        **extra,
    }


def test_part_two_wants_a_change_the_planner_has_earned(tools):
    pick = tools["plan_arm_repeats"].select_forecast_change
    assert pick([_unit("a", "clear", "clear", runs=9)]) is None
    assert pick([_unit("a", "clear", "tof", runs=2), _unit("b", "tof", "clear", runs=5)]) == "b"
    # A model that had the old pose wrong, runs that disagree, and two words for one stop do not count.
    assert pick([_unit("a", "clear", "tof", runs=9, agrees=False), _unit("b", "tof", "clear")]) == "b"
    assert pick([_unit("a", "clear", "tof", runs=9, all_the_same=False)]) is None
    assert pick([_unit("a", "contact", "target_contact", runs=9)]) is None
    beneath = _unit("a", "clear", "tof", runs=9)
    beneath["new"]["ground"] = "beneath_from_home"
    assert pick([beneath]) is None


@pytest.mark.parametrize(
    "expected,reasons,fits",
    [
        ("tof", ["tof_minimum_clearance"], True),
        ("tof", ["vision_invalid"], False),
        ("target_contact", ["hazard_contact"], True),
        ("clear", [None, "vision_invalid"], True),
        ("clear", ["hazard_contact"], False),
        ("clear", ["startup_contact"], False),
        ("los", ["vision_invalid"], True),
        ("refused_at_start", ["startup_contact"], True),
        ("not_visible_at_start", ["initial_target_not_visible"], True),
        ("not_visible_at_start", [None], False),
    ],
)
def test_when_the_planner_fits_the_record(tools, expected, reasons, fits):
    assert tools["plan_arm_repeats"].agrees_with_record(expected, reasons) is fits


def test_layouts_keep_a_spurs_paths_apart(tools):
    plan = tools["plan_arm_repeats"]
    quat = [1.0, 0.0, 0.0, 0.0]
    rows = [
        _run(tools, _strategy(tools, "baseline"), 0, 1),
        _run(tools, _strategy(tools, "baseline_ground"), 0, 1),
        _run(tools, _strategy(tools, "planned_pose", quat), 0, 1),
        _run(tools, _strategy(tools, "planned_pose_jaw_hold_ground", quat), 0, 1),
        _run(tools, _strategy(tools, "planned_pose_jaw_hold_gen_s100", quat), 0, 1),
        _run(tools, _strategy(tools, "planned_pose", None), 0, 1),
        _run(tools, _strategy(tools, "tool_axis_standoff"), 0, 1),
        _run(tools, _strategy(tools, "mount_side"), 0, 1),
    ]
    assert [(e["layout"], len(e["runs"])) for e in plan.layouts(rows)] == [
        ("tree0_1/planned/60mm", 2),
        ("tree0_1/planned/100mm", 1),
        ("tree0_1/straight", 2),
    ]


def test_the_rest_poses_come_from_the_recorders_own_start(tools):
    plan = tools["plan_arm_repeats"]
    old, new = plan.rest_joints("default"), plan.rest_joints(plan.ROBOT)
    assert old[1] == pytest.approx(-0.5279, abs=1e-4) and new[1] == pytest.approx(-0.5856, abs=1e-4)
    evidence = json.loads((ROOT / plan.STEP_TEST).read_text())
    evidence["runs"]["default__working"]["joints_rad"][1] = -0.6
    with pytest.raises(ValueError, match="start pose"):
        plan.rest_joints("default", evidence)


def _part(plan, units):
    return {
        "units": units,
        "layouts": len(units),
        "rest_joints_rad": {"old": [0.0], "new": [1.0]},
        "code_revision": "c",
        "inputs_sha256": {},
    }


def test_the_control_comes_before_the_new_pose(tools):
    plan = tools["plan_arm_repeats"]
    found = {"clearance_m": 0.01, "tof_m": 0.08, "first_event": None, "expected": "clear", "ground": "clear"}
    unit = {
        "layout": "tree0_1/straight",
        "tree": 0,
        "first_vertex": 1,
        "kind": "straight",
        "standoff_m": 0.0,
        "quat_wxyz": None,
        "runs": ["batch/run"],
        "stopped_reasons": [None],
        "all_the_same": True,
        "old": found,
        "new": {**found, "expected": "tof"},
    }
    replay = {
        "first": {},
        "worst_clear_approach": [0.01],
        "worst_clear_retreat": [0.02],
        "worst_tof_approach": [0.08],
        "worst_tof_retreat": [0.09],
    }
    acceptance = {"units": {"replays": {"1": {"run": "batch/run", "replay": replay}}}}
    good = plan.assemble([_part(plan, [dict(unit)])], {"units": {}}, acceptance)
    assert good["outcome"] == "forecast" and good["expected_to_change"] == ["tree0_1/straight"]
    assert good["chosen_by_part_2"] == "tree0_1/straight" and good["old_pose_agrees_with_record"] == 1
    replay["worst_tof_approach"] = [0.0801]
    bad = plan.assemble([_part(plan, [dict(unit)])], {"units": {}}, acceptance)
    assert bad["outcome"] == "control_failed" and "units" not in bad and "expected_to_change" not in bad
    # A stored answer that started somewhere else is compared from there, and is never skipped.
    elsewhere = {"batch/run": [0.5]}
    with pytest.raises(ValueError, match="pose of its own"):
        plan.assemble([_part(plan, [dict(unit)])], {"units": {}}, acceptance, None, elsewhere)
    for tof, outcome in ((0.0801, "forecast"), (0.08, "control_failed")):
        answer = {"run": "batch/run", "start_joints_rad": [0.5], "found": {**found, "tof_m": tof}}
        got = plan.assemble([_part(plan, [dict(unit)])], {"units": {}}, acceptance, {"units": [answer]}, elsewhere)
        assert got["outcome"] == outcome and got["control"]["rows"][0]["from"] == "the run's own start"
    with pytest.raises(ValueError, match="hold 1 of 2"):
        plan.assemble([{**_part(plan, [dict(unit)]), "layouts": 2}], {"units": {}}, acceptance)


# ------------------------------------------------------------------------------------------- the launcher
def test_a_row_can_name_the_robot_and_every_other_row_is_as_before(tools, tmp_path):
    queue, run = tools["queue_vision_robustness"], tools["run_vision_experiment"]
    target = [{"target_tree_index": 0, "component_first_vertex": 8235}]
    plain = queue.experiment_plan(target, strategy="baseline_ground")
    named = queue.experiment_plan(target, strategy="baseline_ground", robot=ROBOT)
    assert "robot" not in plain["runs"][0] and named["runs"][0]["robot"] == ROBOT
    assert named["protocol"] == queue.ARM_REPEATS_PROTOCOL != plain["protocol"]
    inherited = {"PRUNING_ROBOT": "left over", "PATH": "/bin"}
    before = run.run_environment(plain, plain["runs"][0], tmp_path, tmp_path / "o", inherited)
    after = run.run_environment(named, named["runs"][0], tmp_path, tmp_path / "o", inherited)
    assert "PRUNING_ROBOT" not in before
    assert after == {**before, "PRUNING_ROBOT": "light_frames_v1"}
    assert run.run_label(0, named["runs"][0]) == run.run_label(0, plain["runs"][0]) + "_light_frames_v1"
    with pytest.raises(ValueError, match="needs a registered target file"):
        queue.experiment_plan(robot=ROBOT)


def test_the_robot_a_run_was_told_to_use_must_be_the_plans(tools):
    matches = tools["run_vision_experiment"].robot_matches
    assert matches({}, None) and matches({"robot_name": None, "asset_id": "old"}, None)
    assert not matches({"robot_name": "light_frames_v1"}, None)
    assert matches({"robot_name": ROBOT["name"], "asset_id": ROBOT["asset_id"]}, ROBOT)
    assert not matches({"robot_name": ROBOT["name"], "asset_id": "old"}, ROBOT)
    assert not matches({}, ROBOT)


def test_the_launcher_script_resolves_the_named_robot():
    script = (ROOT / "hpc/inner/render_pruning_workflow.sh").read_text()
    start = script.index("readarray -t asset_fields")
    lines = script[start : script.index('"$PY" tools/check_isaac_render_stack.py')]
    end = 'printf "%s\\n" "$PRUNING_ASSET_ID" "$PRUNING_USD" "$PRUNING_USD_EVIDENCE"\n'
    base = {k: v for k, v in os.environ.items() if not k.startswith("PRUNING_")}
    base.update(PY=sys.executable, PYTHONPATH=os.pathsep.join([str(ROOT / "source/isaaclab_pruning"), *sys.path]))

    def resolve(**extra):
        return subprocess.run(
            ["bash", "-c", "set -euo pipefail\n" + lines + end], env={**base, **extra}, capture_output=True, text=True
        )

    default, named = resolve().stdout.split(), resolve(PRUNING_ROBOT="light_frames_v1").stdout.split()
    assert default[0].endswith("_urdf6b02ce9330be") and default[2].endswith("urdf_import_21136450.json")
    assert named[0] == ROBOT["asset_id"] and named[1].endswith("ur5e_mock_pruner_light_frames_v1.usda")
    assert named[2].endswith("corrected_arm_asset_2026-12-27.json")
    unknown = resolve(PRUNING_ROBOT="no_such_arm")
    assert unknown.returncode != 0 and unknown.stdout == ""


def test_the_named_robots_files_are_pinned_too(tools):
    from importlib import import_module

    assets = import_module("vision_experiment_assets")
    assert assets.named_robot(ROOT, "light_frames_v1")["asset_id"] == ROBOT["asset_id"]
    with pytest.raises(ValueError, match="no robot is called"):
        assets.named_robot(ROOT, "no_such_arm")


def _forecast(expected="clear", ground="clear", quat=None, kind="straight", standoff=0.0):
    unit = {
        "layout": "tree0_1/x",
        "tree": 0,
        "first_vertex": 1,
        "kind": kind,
        "standoff_m": standoff,
        "quat_wxyz": quat,
        "new": {"expected": expected, "ground": ground, "tool_at_rest_m": [0.0, 0.0, 0.03]},
        "old": {"expected": "clear", "tool_at_rest_m": [0.0, 0.0, 0.0]},
    }
    return {"robot": "light_frames_v1", "outcome": "forecast", "units": [unit], "chosen_by_part_2": None}


def test_a_named_robot_runs_only_on_paths_the_forecast_followed(tools, tmp_path):
    queue, path = tools["queue_vision_robustness"], tmp_path / "forecast.json"
    straight, planned = queue.STRATEGIES["baseline_ground"], queue.STRATEGIES["planned_pose_jaw_hold_ground"]
    target = {"target_tree_index": 0, "component_first_vertex": 1}

    def ask(document, strategy=straight, targets=(target,), robot="light_frames_v1", **kwargs):
        path.write_text(json.dumps(document))
        return queue.forecast_for_robot(list(targets), strategy, robot, forecast_path=path, **kwargs)

    assert ask(_forecast("tof"))["targets"] == [{"layout": "tree0_1/x", "expected": "tof", "ground": "clear"}]
    quat = [1.0, 0.0, 0.0, 0.0]
    turned = {**target, "planned_final_tool_quat_wxyz": quat}
    assert ask(_forecast(quat=quat, kind="planned", standoff=0.06), planned, [turned])["targets"]
    for document, strategy, targets in (
        (_forecast(), straight, [{**target, "component_first_vertex": 2}]),
        (_forecast(), planned, [turned]),
        (_forecast(quat=[0.0, 1.0, 0.0, 0.0], kind="planned", standoff=0.06), planned, [turned]),
        (_forecast(quat=quat, kind="planned", standoff=0.1), planned, [turned]),
    ):
        with pytest.raises(ValueError, match="did not follow"):
            ask(document, strategy, targets)
    with pytest.raises(ValueError, match="beneath"):
        ask(_forecast(ground="beneath_along_path"))
    assert ask(_forecast(ground="beneath_along_path"), allow_beneath=True)
    assert ask(_forecast("refused_at_start"))["targets"][0]["expected"] == "refused_at_start"
    with pytest.raises(ValueError, match="no forecast"):
        ask(_forecast(), robot="another")
    with pytest.raises(ValueError, match="no forecast"):
        ask({**_forecast(), "outcome": "control_failed"})


def test_a_preview_register_can_be_for_the_corrected_arm(tools):
    spec = importlib.util.spec_from_file_location("queue_preview_sweep", ROOT / "tools/queue_preview_sweep.py")
    preview = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preview)
    register = json.loads((ROOT / "docs/evidence/eval_targets_arm_repeats_start_2026-12-28.json").read_text())
    note, minutes = preview.rules_for(register)
    assert note == tools["plan_arm_repeats"].PROTOCOL and minutes == 10
    plan = preview.preview_plan(register["targets"], note, minutes, ROBOT)
    assert [(r["component_first_vertex"], r["list_part"]) for r in plan["runs"]] == [
        (15004, "smoke"),
        (19145, "repeat"),
    ]
    assert all(r["robot"] == ROBOT and r["preview_only"] for r in plan["runs"])
    assert "robot" not in preview.preview_plan(register["targets"])["runs"][0]


# ------------------------------------------------------------------------------------------- the forecast on file
def test_the_forecast_on_file_covers_every_registered_repeat(tools):
    plan, queue = tools["plan_arm_repeats"], tools["queue_vision_robustness"]
    evidence = ROOT / "docs/evidence"
    forecast = json.loads((evidence / "arm_repeats_forecast_2026-12-28.json").read_text())
    assert forecast["outcome"] == "forecast" and len(forecast["control"]["rows"]) == 42
    assert all(row["ok"] for row in forecast["control"]["rows"])
    assert forecast["chosen_by_part_2"] == "tree1_19145/straight"
    registers = {
        "eval_targets_fresh_closures_straight_2026-12-16.json": "baseline_ground",
        "eval_targets_arm_repeats_hold_2026-12-28.json": "planned_pose_jaw_hold_ground",
        "eval_targets_arm_repeats_start_2026-12-28.json": "baseline_ground",
    }
    for name, strategy in registers.items():
        targets = json.loads((evidence / name).read_text())["targets"]
        assert queue.forecast_for_robot(targets, queue.STRATEGIES[strategy], plan.ROBOT)


def test_the_jaw_count_stops_at_the_first_closing_frame(tools):
    plan = tools["plan_arm_repeats"]

    def frame(kept, closing=0.0):
        return {
            "visual_jaw_closure_progress": closing,
            "live_vision": {"measurement": {"jaw_mask_patch_unmasked": kept}},
        }

    assert plan.approach_counts([frame(None), frame(169), frame(150), frame(100, 0.2)]) == ([169, 150], True)
    assert plan.approach_counts([frame(139)]) == ([139], False)
    counts = json.loads((ROOT / "docs/evidence/arm_repeats_jaw_counts_2026-12-28.json").read_text())
    assert (counts["runs_short_of_the_count"], counts["of_those_the_jaw_started_to_close"]) == (9, 0)


# ------------------------------------------------------------------------------------------- the re-plan
def _search_part(names, **changes):
    units = {n: {"excluded": None, "qualifies": q, "home_min_clear_m": 0.01, "variants": v} for n, q, v in names}
    part = {
        "kind": "search_part",
        "pool": {"targets_after_exclusion": len(names)},
        "provenance": {"slurm_job_id": "1", "code_sha256": {}, "inputs_sha256": {}},
        "units": units,
        "rest_joints_rad": [1.0],
        "arm": "light_frames_v1",
    }
    return {**part, **changes}


def test_the_replan_uses_the_planners_rule_and_only_the_new_pose(tools):
    plan = tools["plan_arm_repeats"]
    good = [{"conditions": {"qualifies": True}, "standoff_m": 0.06}]
    part = _search_part([("tree0_1", True, good), ("tree0_2", False, []), ("tree1_3", True, good)])
    before = {"candidates": [{"target": "tree0_1"}, {"target": "tree0_2"}], "outcome_counts": {}}
    found = plan.replan([part], {"code_revision": "c"}, before)
    against = found["against_the_stored_search"]
    assert against["qualify_from_both"] == ["tree0_1"]
    assert against["qualify_only_from_the_old_pose"] == ["tree0_2"]
    assert against["qualify_only_from_the_new_pose"] == ["tree1_3"]
    assert "variants" not in found["units"]["tree0_1"] and len(found["candidates"]) == 2
    with pytest.raises(ValueError, match="corrected arm's rest pose"):
        plan.replan([{**part, "arm": "default"}], {"code_revision": "c"}, before)


# ------------------------------------------------------------------------------------------- the scorer
def _capture(tools, output, row, plan, rest_z=0.0301, failed=(), reason=None, contact=0.0, named=ROBOT):
    output.mkdir(parents=True)
    report = {
        "photometric_normalization": "raw",
        "frame_count": plan["frames"],
        "stopped_reason": reason,
        "startup_contact_force_n": contact,
        "initial_tool_pose_wxyz": [[0.0, 0.0, rest_z, 1.0, 0.0, 0.0, 0.0]],
        "approach_strategy": {k: row["strategy"][k] for k in ("mode", "standoff_m", "max_step_m")},
        "blender_scene": {
            "daylight": {"preset": "source"},
            "target": {"id": "tree0_SPUR_component_1"},
            "tof_ground_mesh_paths": ["/ground"],
        },
        "provenance": {"robot_name": named["name"], "asset_id": named["asset_id"]},
    }
    outcome = "runtime_failure" if contact > 5 else "done"
    if contact > 5:
        report.update(frame_count=0)
    (output / "report.json").write_text(json.dumps(report))
    (output / "experiment_result.json").write_text(json.dumps({"task_outcome": outcome}))
    checks = {f"c{i}": f"c{i}" not in failed for i in range(17)}
    (output / "sequence_grade.json").write_text(
        json.dumps({"checks": checks, "metrics": {"detach_event_frame_indexes": [80], "final_home_error_m": 0.0}})
    )


@pytest.mark.parametrize(
    "capture,verdict",
    [
        ({}, "unchanged"),
        ({"failed": ["c3"]}, "changed"),
        ({"reason": "hazard_contact"}, "changed"),
        ({"contact": 60.0}, "changed"),
        ({"rest_z": 0.0}, "not_measured"),
        ({"rest_z": 0.015}, "not_measured"),
        ({"named": {**ROBOT, "asset_id": "old"}}, "not_measured"),
        (None, "not_measured"),
    ],
)
def test_one_repeat_against_its_originals(tools, tmp_path, capture, verdict):
    queue, score = tools["queue_vision_robustness"], tools["score_arm_repeats"]
    target = [{"target_tree_index": 0, "component_first_vertex": 1}]
    plan = queue.experiment_plan(target, strategy="baseline_ground", robot=ROBOT)
    row, unit = plan["runs"][0], _forecast()["units"][0]
    originals = [_run(tools, _strategy(tools, "baseline"), 0, 1, name="original")]
    if capture is not None:
        _capture(tools, tmp_path / "run", row, plan, **capture)
    found = score.score_run(plan, 0, tmp_path / "run", originals, unit)
    assert found["verdict"] == verdict, found
    if capture == {}:
        assert found["numbers"]["detach_frame"] == 80 and found["forecast_fits"] is True


def test_only_registered_repeats_are_scored(tools, tmp_path, monkeypatch):
    queue, score = tools["queue_vision_robustness"], tools["score_arm_repeats"]
    target = [{"target_tree_index": 0, "component_first_vertex": 1}]
    plan = {**queue.experiment_plan(target, strategy="baseline_ground", robot=ROBOT), "code_revision": "c"}
    batch, row = tmp_path / "batch", plan["runs"][0]
    label = tools["run_vision_experiment"].run_label(0, row)
    _capture(tools, batch / label, row, plan)
    recorded = [_run(tools, _strategy(tools, "baseline"), 0, 1, name="old/run")]
    (tmp_path / "old/run").mkdir(parents=True)
    (tmp_path / "old/run/sequence_grade.json").write_text(json.dumps({"checks": {}, "metrics": {}}))
    monkeypatch.setattr(score, "verify_snapshot", lambda *args: None)
    forecast = _forecast()
    forecast["units"][0]["layout"] = "tree0_1/straight"

    def ask(selection, **changes):
        (batch / "plan.json").write_text(json.dumps({**plan, **changes}))
        return score.score([batch], selection, forecast, recorded, tmp_path)

    chosen = {
        "chosen": [{"spur": "tree0_1", "approach": "straight"}, {"spur": "tree0_2", "approach": "planned_with_hold"}]
    }
    found = ask(chosen)
    assert found["tally"] == {"unchanged": 1, "changed": 0, "not_measured": 0}
    assert found["registered_but_not_run"] == ["tree0_2/planned/60mm"]
    with pytest.raises(ValueError, match="not registered"):
        ask({"chosen": []})
    with pytest.raises(ValueError, match="recorded runs"):
        ask(chosen, preview_sweep={"array": False})
    with pytest.raises(ValueError, match="protocol"):
        ask(chosen, protocol="another")
    with pytest.raises(ValueError, match="does not name the corrected arm"):
        ask(chosen, runs=[{k: v for k, v in row.items() if k != "robot"}])


@pytest.mark.parametrize(
    "contact,visible,rest_z,start,verdict,fits",
    [
        (60.0, None, 0.0301, "refused_at_start", "unchanged", False),
        (60.0, None, 0.0102, "refused_at_start", "unchanged", False),  # held off its rest pose by the wood
        (0.0, False, 0.0301, "not_visible_at_start", "changed", True),
        (0.0, True, 0.0301, "clear", "changed", False),
        (0.0, False, 0.0, None, "not_measured", None),
        (None, None, 0.0301, None, "not_measured", None),
    ],
)
def test_a_start_decides_a_spur_that_was_always_refused(
    tools, tmp_path, contact, visible, rest_z, start, verdict, fits
):
    queue, score = tools["queue_vision_robustness"], tools["score_arm_repeats"]
    target = [{"target_tree_index": 0, "component_first_vertex": 1}]
    row = queue.experiment_plan(target, strategy="baseline_ground", robot=ROBOT)["runs"][0]
    originals = [_run(tools, _strategy(tools, "baseline"), 0, 1, outcome="refused_at_start", reason="startup_contact")]
    report = {
        "startup_contact_force_n": contact,
        "initial_tool_pose_wxyz": [[0.0, 0.0, rest_z, 1.0, 0.0, 0.0, 0.0]],
        "provenance": {"robot_name": ROBOT["name"], "asset_id": ROBOT["asset_id"]},
        "vision_initialization": {"visibility": {"visible": visible}} if visible is not None else {},
    }
    (tmp_path / "report.json").write_text(json.dumps(report))
    unit = _forecast("not_visible_at_start")["units"][0]
    found = score.score_preview(row, tmp_path, originals, unit)
    assert (found["verdict"], found.get("start"), found.get("forecast_fits")) == (verdict, start, fits)
    with pytest.raises(ValueError, match="always refused"):
        score.score_preview(row, tmp_path, [_run(tools, _strategy(tools, "baseline"), 0, 1)], unit)


def test_a_preview_batch_is_scored_from_its_folder(tools, tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("queue_preview_sweep", ROOT / "tools/queue_preview_sweep.py")
    preview = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preview)
    plan_tool, score = tools["plan_arm_repeats"], tools["score_arm_repeats"]
    run_label = tools["run_vision_experiment"].run_label
    targets = [
        {"target_tree_index": 0, "component_first_vertex": 7, "list_part": "smoke"},
        {"target_tree_index": 0, "component_first_vertex": 1, "list_part": "repeat"},
    ]
    plan = {**preview.preview_plan(targets, plan_tool.PROTOCOL, 10, ROBOT), "code_revision": "c"}
    assert "never-recorded" not in plan["scope"] and "never-recorded" in preview.preview_plan(targets)["scope"]
    unit = {**_forecast("not_visible_at_start")["units"][0], "layout": "tree0_1/straight"}
    forecast = {
        "chosen_by_part_2": "tree0_1/straight",
        "units": [{**unit, "first_vertex": 7, "layout": "tree0_7/straight"}, unit],
    }
    originals = [_run(tools, _strategy(tools, "baseline"), 0, 1, outcome="refused_at_start", reason="startup_contact")]
    monkeypatch.setattr(score, "verify_snapshot", lambda *args: None)

    def ask(smoke_z=0.0301, **changes):
        for index, row in enumerate(plan["runs"]):
            output = tmp_path / "previews" / run_label(index, row)
            output.mkdir(parents=True, exist_ok=True)
            report = {
                "stage": "preview_only",
                "startup_contact_force_n": 0.0,
                "initial_tool_pose_wxyz": [[0.0, 0.0, 0.0301 if index else smoke_z, 1.0, 0.0, 0.0, 0.0]],
                "provenance": {"robot_name": ROBOT["name"], "asset_id": ROBOT["asset_id"]},
                "vision_initialization": {"visibility": {"visible": False}},
            }
            (output / "report.json").write_text(json.dumps(report))
        (tmp_path / "plan.json").write_text(json.dumps(plan))
        return score.score([], {"chosen": []}, {**forecast, **changes}, originals, previews=[tmp_path])

    found = ask()
    assert [row["layout"] for row in found["rows"]] == ["tree0_1/straight"]  # the smoke run gets no verdict
    assert found["tally"] == {"unchanged": 0, "changed": 1, "not_measured": 0}
    assert found["smoke"][0]["passed"] is True and ask(smoke_z=0.0)["smoke"][0]["passed"] is False
    with pytest.raises(ValueError, match="not registered as a preview"):
        ask(chosen_by_part_2=None)


def test_why_the_tracker_stopped_is_the_first_refusal_and_not_the_last_state(tools):
    score = tools["score_arm_repeats"]

    def frame(index, state, kept=None, closing=0.0):
        seen = {"state": state, "jaw_mask_patch_unmasked": kept}
        return {"index": index, "visual_jaw_closure_progress": closing, "live_vision": {"measurement": seen}}

    frames = [frame(66, "tracking", 150), frame(67, "jaw_mask_occluded", 120), frame(68, "tracking_lost")]
    assert score.first_tracker_refusal(frames) == {
        "frame": 67,
        "state": "jaw_mask_occluded",
        "patch_elements_left": 120,
        "jaw_was_closing": False,
    }
    assert score.first_tracker_refusal(frames[:1]) is None
