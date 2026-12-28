"""The corrected arm: what it changes, that nothing uses it by accident, and the rule that reads its runs."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "source/isaaclab_pruning"))

import make_corrected_arm as asset  # noqa: E402
import queue_corrected_arm as submit  # noqa: E402
import score_corrected_arm as rule  # noqa: E402

from isaaclab_pruning.robot import (  # noqa: E402
    assert_runtime_usd_ready,
    imported_usd_path,
    load_ur5e_pruner_config,
    robot_environment,
)

EVIDENCE = json.loads((ROOT / asset.EVIDENCE).read_text())
IMPORTED = json.loads((ROOT / asset.IMPORT_EVIDENCE).read_text())
GPU = json.loads((ROOT / rule.GPU_RECORD).read_text())["rung_reports"]["1"]
REST = json.loads((ROOT / rule.REST_RECORD).read_text())["start_pose"]
PREDICTIONS = json.loads((ROOT / rule.PREDICTIONS).read_text())
#: The robot files are artifacts of the machine that runs the simulator, not files of the repository.
needs_robot = pytest.mark.skipif(not (ROOT / EVIDENCE["output"]["root_layer"]).is_file(), reason="needs the robot")


def constant(path, name):
    tree = ast.parse((ROOT / path).read_text())
    return next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name
    )


# ---- the robot


def test_only_the_eight_empty_frames_weigh_something_else():
    before, after = EVIDENCE["masses_kg"]["before"], EVIDENCE["masses_kg"]["after"]
    changed = {name for name in before if before[name] != after[name]}
    assert changed == set(asset.FRAMES) == set(EVIDENCE["frames"]) and len(changed) == 8
    assert all(before[name] is None and after[name] == pytest.approx(0.001) for name in changed)
    assert after["ur5e__base_link"] is None  # fixed to the world; left as it was


def test_the_model_and_the_asset_name_the_same_frames():
    assert constant("tools/model_step_response.py", "MASSLESS_FRAMES") == asset.FRAMES


def test_every_file_but_the_top_layer_is_the_imported_one():
    imported = {item["path"]: item["sha256"] for item in IMPORTED["output"]["files"]}
    own = [item for item in EVIDENCE["output"]["files"] if item["unchanged_copy_of"] is None]
    assert [item["path"] for item in own] == [EVIDENCE["output"]["root_layer"]]
    for item in EVIDENCE["output"]["files"]:
        if item["unchanged_copy_of"] is not None:
            assert imported[item["unchanged_copy_of"]] == item["sha256"]


def test_the_evidence_names_the_import_it_comes_from():
    source = EVIDENCE["derived_from"]
    assert source["asset_id"] == IMPORTED["asset_id"] == load_ur5e_pruner_config()["usd"]["asset_id"]
    assert source["import_evidence"]["sha256"] == asset.sha256(ROOT / asset.IMPORT_EVIDENCE)
    assert EVIDENCE["asset_id"] != source["asset_id"]


# ---- choosing it by name


def test_no_name_is_the_default_robot():
    assert robot_environment(None) == {}
    assert submit.robot_environment("default", ROOT) == {}


def test_an_unknown_name_is_refused():
    with pytest.raises(ValueError, match="light_frames_v1"):
        robot_environment("light_frames_v2")


@needs_robot
def test_the_loader_takes_the_corrected_robot_only_when_it_is_named(monkeypatch):
    default = imported_usd_path()
    for name, value in robot_environment("light_frames_v1").items():
        monkeypatch.setenv(name, value)
    assert_runtime_usd_ready()
    assert imported_usd_path() == ROOT / EVIDENCE["output"]["root_layer"] != default


@needs_robot
def test_the_files_on_disk_are_the_ones_in_the_evidence():
    assert len(submit.corrected_files(ROOT)) == len(EVIDENCE["output"]["files"])


def test_a_changed_robot_file_is_refused(tmp_path):
    evidence = {"output": {"files": [{"path": "robot.usda", "sha256": hashlib.sha256(b"as made").hexdigest()}]}}
    (tmp_path / "docs/evidence").mkdir(parents=True)
    (tmp_path / submit.ASSET_EVIDENCE).write_text(json.dumps(evidence))
    (tmp_path / "robot.usda").write_bytes(b"as made")
    assert len(submit.corrected_files(tmp_path)) == 1
    (tmp_path / "robot.usda").write_bytes(b"edited")
    with pytest.raises(ValueError, match=r"robot\.usda"):
        submit.corrected_files(tmp_path)


# ---- the runs


def test_the_poses_are_the_training_start_and_the_recorders():
    poses = constant("hpc/inner/measure_corrected_arm.py", "POSES")
    recorder = constant("hpc/inner/render_pruning_workflow.py", "INITIAL_JOINT_POSITION_RAD")
    assert poses["working"]["joints_rad"] == recorder == tuple(REST["commanded_joints_rad"])
    assert set(poses["zero"]["joints_rad"]) == {0.0} and set(poses) == set(rule.POSES)


def test_rest_is_measured_before_any_torque_is_sent():
    """A reset does not clear the last torque sent, so an arm that has been controlled would be held up."""
    text = (ROOT / "hpc/inner/measure_corrected_arm.py").read_text()
    assert text.index('report["rest"] = {') < text.index("vector = PruningVecEnv(env)") < text.index("step_response(v")


def test_the_job_asks_for_no_gpu():
    text = (ROOT / "hpc/slurm/corrected_arm.sbatch").read_text()
    assert (
        "gres" not in text and "--nv" not in text and "gpu" not in text.split("set -euo")[0].lower().split("#sbatch")[1]
    )
    assert "--array=0-3" in text
    assert [run["name"] for run in submit.plan_runs(ROOT)] == [
        "default__zero",
        "default__working",
        "light_frames_v1__zero",
        "light_frames_v1__working",
    ]


# ---- the rule


def steps(patterns, share=None, after_mm=None):
    """A step report in the runner's shape, from the GPU record, with some figures replaced."""
    report = copy.deepcopy(patterns)
    for entry in rule.moving(report["patterns"]).values():
        if share is not None:
            entry["ratio_steady_out"]["median"] = share
        if after_mm is not None:
            entry["after_zero_m"]["median"] = after_mm / 1e3
    return report


def run(held=(None, None), measured=(None, None), rest=None):
    return {
        "ok": True,
        "body_mass": dict(GPU["body_mass"]["kg_first_copy"]),
        "rest": rest or {"tool_drop_mm": 63.4, "joints_rad": list(REST["recorded_rest_joints_rad"])},
        "gravity": {"torque_nm": [0.0] * 6},
        "step_response": steps(GPU["step_response"], *measured),
        "step_response_held": steps(GPU["step_response_held"], *held),
    }


def runs(**light):
    light = {"held": (1.0, 2.0), **light}
    return {
        "default__zero": run(),
        "default__working": run(),
        "light_frames_v1__zero": run(**light),
        "light_frames_v1__working": run(**light),
    }


def control_ok(found):
    return all(row["ok"] for row in rule.control(found, GPU, REST))


def test_the_record_passes_its_own_control():
    rows = rule.control(runs(), GPU, REST)
    assert all(row["ok"] for row in rows) and len(rows) == 2 * 7 * 4 + len(GPU["body_mass"]["kg_first_copy"]) + 7


@pytest.mark.parametrize(
    "break_it",
    [
        lambda found: found.pop("default__zero"),
        lambda found: found["default__working"].update(ok=False),
        lambda found: found["default__working"]["rest"].update(tool_drop_mm=61.0),
        lambda found: found["default__zero"]["body_mass"].update(ur5e__flange=0.001),
        lambda found: found["default__zero"]["step_response_held"]["patterns"]["+z"]["after_zero_m"].update(
            median=0.004
        ),
        lambda found: found["default__zero"]["step_response"]["patterns"]["+x"].update(ratio_steady_out=None),
    ],
)
def test_a_control_that_fails_leaves_the_choice_undecided(break_it):
    found = runs()
    break_it(found)
    assert not control_ok(found)
    assert rule.choose(found, control_ok(found))[0] == "undecided"


def test_the_choice():
    assert rule.choose(runs(), True)[0] == "held"
    assert rule.choose(runs(held=(1.06, 2.0)), True)[0] == "neither"
    assert rule.choose(runs(held=(0.89, 2.0)), True)[0] == "neither"
    assert rule.choose(runs(held=(1.0, 3.1)), True)[0] == "neither"
    # The default wins when both do, and when only it does.
    assert rule.choose(runs(measured=(1.0, 2.0)), True)[0] == "measured"
    assert rule.choose(runs(measured=(1.0, 2.0), held=(1.2, 5.0)), True)[0] == "measured"


def test_one_pose_is_not_enough_and_a_missing_run_decides_nothing():
    found = runs()
    found["light_frames_v1__working"] = run(held=(1.0, 3.5))
    assert rule.choose(found, True)[0] == "neither"
    del found["light_frames_v1__working"]
    assert rule.choose(found, True)[0] == "undecided"


def test_a_pattern_that_ended_early_does_not_pass():
    found = runs()
    found["light_frames_v1__zero"]["step_response_held"]["patterns"]["-y"]["after_zero_m"] = None
    assert rule.choose(found, True)[0] == "neither"


def test_the_old_arm_would_not_have_passed():
    """The rule can say no: on the arm every recorded run had, neither version meets the limits."""
    assert rule.choose(runs(), True, "default")[0] == "neither"


def test_the_models_figures_are_expectations_and_do_not_choose():
    found = runs()
    outcomes = {key: value["outcome"] for key, value in rule.against_the_model(found, PREDICTIONS).items()}
    assert outcomes["masses"] == outcomes["rest"] == outcomes["torque"] == "not_held"
    assert rule.choose(found, True)[0] == "held"
    empty = rule.against_the_model({}, PREDICTIONS)
    assert {value["outcome"] for value in empty.values()} == {"not_measured"}


def test_a_batch_is_scored_from_its_files(tmp_path):
    """The whole path from the files to the choice. The first scoring stopped here, on a lookup no test had run."""
    (tmp_path / "runs").mkdir()
    for name, found in runs().items():
        (tmp_path / "runs" / f"{name}.json").write_text(json.dumps(found))
    result, read = rule.score(tmp_path)
    assert result["control"]["ok"] and result["choice"] == "held" and set(read) == set(runs())
    (tmp_path / "runs/default__working.json").unlink()
    result, _ = rule.score(tmp_path)
    assert result["choice"] == "undecided" and "against_the_model" not in result


# ---- the recorded result and the GPU check


RESULT = json.loads((ROOT / rule.RESULT).read_text())


def test_the_recorded_choice_follows_from_the_recorded_runs():
    rows = rule.control(RESULT["runs"], GPU, REST)
    assert len(rows) == 83 and all(row["ok"] for row in rows)
    choice, table = rule.choose(RESULT["runs"], True)
    assert choice == RESULT["choice"] == "held" and table == RESULT["corrected_arm"]
    assert rule.choose(RESULT["runs"], True, "default")[0] == "neither"
    outcomes = {key: value["outcome"] for key, value in RESULT["against_the_model"].items()}
    assert [key for key, outcome in outcomes.items() if outcome != "held"] == ["rest"] and len(outcomes) == 7


def test_the_note_gives_the_recorded_figures():
    note = (ROOT / rule.NOTE).read_text().split("## Result")[1]
    held = {pose: RESULT["corrected_arm"]["held"][pose]["figures"] for pose in rule.POSES}
    for pose in rule.POSES:
        share, after = held[pose]["steady_share"].values(), held[pose]["after_zero_mm"].values()
        assert f"**{min(share):.2f} to {max(share):.2f}**" in note and f"**{max(after):.1f} mm**" in note
    assert f"**{max(max(f['steps_to_stop'].values()) for f in held.values()):.0f} steps**" in note
    assert f"{RESULT['runs']['light_frames_v1__zero']['rest']['tool_drop_mm']:.1f} mm down" in note


def gpu_rung(copies):
    cpu = copy.deepcopy(RESULT["runs"]["light_frames_v1__zero"])
    return {**cpu, "copies": copies, "body_mass": {"kg_first_copy": cpu["body_mass"]}}


def test_the_gpu_check_can_say_yes_no_and_not_measured():
    cpu = RESULT["runs"]["light_frames_v1__zero"]
    assert rule.confirm({1: gpu_rung(1), 16: gpu_rung(16)}, cpu)[0] == "confirmed"
    assert rule.confirm({1: gpu_rung(1)}, cpu)[0] == "not_measured"
    other = gpu_rung(1)
    other["step_response"]["patterns"]["+y"]["after_zero_m"]["median"] += 2e-4
    outcome, table = rule.confirm({1: other, 16: gpu_rung(16)}, cpu)
    assert outcome == "not_confirmed" and not table["checks"]["same_as_the_cpu"]
    # One copy of a pattern over the limit is enough, though its median is inside.
    many = gpu_rung(16)
    many["step_response_held"]["patterns"]["+y"]["after_zero_m"]["max"] = 0.0031
    outcome, table = rule.confirm({1: gpu_rung(1), 16: many}, cpu)
    assert outcome == "not_confirmed" and not table["checks"]["holds_with_many_copies"]


def test_the_gpu_check_reads_a_real_jobs_reports():
    """The old arm's own job against its CPU run: the same figures, and over the limits with ``HeldSteps``."""
    record = json.loads((ROOT / rule.GPU_RECORD).read_text())["rung_reports"]
    rungs = {int(copies): report for copies, report in record.items()}
    outcome, table = rule.confirm(rungs, RESULT["runs"]["default__zero"])
    assert outcome == "not_confirmed" and len(table["rows"]) == 2 * 7 * 4 + 20
    assert table["checks"] == {"same_as_the_cpu": True, "holds_with_many_copies": False}


def test_the_recorded_gpu_check_follows_from_its_reports():
    record = json.loads((ROOT / "docs/evidence/corrected_arm_gpu_check_2026-12-27.json").read_text())
    rungs = {int(copies): report for copies, report in record["rung_reports"].items()}
    outcome, table = rule.confirm(rungs, RESULT["runs"]["light_frames_v1__zero"])
    assert outcome == record["outcome"] == "confirmed" and table["rows"] == record["rows"]
    # It was the corrected arm that ran: 1 g on each frame, in every copy.
    for report in rungs.values():
        assert report["body_mass"]["same_in_every_copy"]
        assert all(report["body_mass"]["kg_first_copy"][name] == pytest.approx(0.001) for name in asset.FRAMES)


def test_the_recorded_check_of_the_shown_target():
    found = json.loads((ROOT / "docs/evidence/step_target_observation_2026-12-27.json").read_text())
    known = found["known_steps"]
    assert found["ok"] and found["asset_id"] == EVIDENCE["asset_id"] and known["steps"] == 120
    assert known["largest_miss_of_the_rebuilt_command_m"] == 0.0
    assert known["largest_miss_if_the_target_were_not_shown_m"] == pytest.approx(0.0027, abs=5e-5)
    assert found["iterations"]["observation_widths"] == {"policy": 278, "step_target": 3}
    assert found["iterations"]["actor_first_layer_inputs"] == 281 and not found["iterations"]["checkpoint_written"]


def test_what_the_policy_could_know_of_its_own_command():
    found = json.loads((ROOT / "docs/evidence/step_target_observation_2026-12-27_second.json").read_text())[
        "known_steps"
    ]
    seen = found["miss_with_the_speed_the_policy_sees_m"]
    assert seen["largest"] == pytest.approx(0.00019, abs=5e-6) and seen["median"] == pytest.approx(0.00008, abs=5e-6)
    assert found["largest_miss_of_the_rebuilt_command_m"] == 0.0
    assert found["largest_miss_if_the_target_were_not_shown_m"] > 10 * seen["largest"]
