"""Protect experiment isolation, failure accounting and scheduler scope."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def scripts(monkeypatch):
    tools = Path(__file__).resolve().parents[1] / "tools"
    monkeypatch.syspath_prepend(str(tools))
    modules = []
    for name in ("queue_vision_robustness", "run_vision_experiment"):
        spec = importlib.util.spec_from_file_location(name, tools / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules.append(module)
    return modules


def test_submission_strips_inherited_allocation_and_experiment_overrides(scripts):
    queue, _ = scripts
    env = queue.submission_environment(
        {
            "SLURM_JOB_ID": "old",
            "SLURMD_NODENAME": "old-node",
            "SBATCH_ARRAY_INX": "0-90",
            "SBATCH_DEPENDENCY": "afterok:old",
            "PRUNING_RENDER_FRAMES": "30",
            "PATH": "/bin",
            "USER": "tester",
        }
    )
    assert env == {"PATH": "/bin", "USER": "tester"}


def _frozen_fixture(tmp_path, queue):
    batch = tmp_path / "batch"
    (batch / "code").mkdir(parents=True)
    (batch / "code/runner.py").write_text("original")
    plan = queue.experiment_plan()
    plan.update(
        code_revision="test-revision",
        source_sha256={"runner.py": hashlib.sha256(b"original").hexdigest()},
        external_assets_sha256={str(batch / "code/runner.py"): hashlib.sha256(b"original").hexdigest()},
    )
    (batch / "plan.json").write_text(json.dumps(plan))
    return batch, plan


@pytest.mark.parametrize("capture_code,grade_ok", [(0, True), (0, False), (1, True)])
def test_task_grade_is_independent_and_failures_are_preserved(tmp_path, monkeypatch, scripts, capture_code, grade_ok):
    queue, runner = scripts
    batch, plan = _frozen_fixture(tmp_path, queue)

    def capture(command, *, env, check):
        assert command == ["bash", str(batch / "code/hpc/inner/render_pruning_workflow.sh")]
        assert env["PRUNING_RENDER_FRAMES"] == "200"
        assert env["PRUNING_DAYLIGHT"] == "morning"
        assert env["PRUNING_PHOTOMETRIC_NORMALIZATION"] == "clahe"
        assert "PRUNING_SMOKE_ONLY" not in env
        output = Path(env["PRUNING_RENDER_DIR"])
        (output / "report.json").write_text(
            json.dumps(
                {
                    "frame_count": 200,
                    "photometric_normalization": "clahe",
                    "blender_scene": {"daylight": {"preset": "morning"}},
                }
            )
        )
        (output / "frames.json").write_text('{"frames": []}')
        return SimpleNamespace(returncode=capture_code)

    monkeypatch.setenv("PRUNING_SMOKE_ONLY", "1")
    monkeypatch.setattr(runner.subprocess, "run", capture)
    monkeypatch.setattr(runner, "grade_sequence", lambda *_: {"ok": grade_ok})
    assert runner.execute(batch, 3) == (0 if capture_code == 0 and grade_ok else 1)
    output = batch / "run_03_morning_clahe"
    result = json.loads((output / "experiment_result.json").read_text())
    assert result["sequence_ok"] == grade_ok
    assert result["capture_exit_code"] == capture_code
    assert json.loads((output / "sequence_grade.json").read_text())["ok"] == grade_ok
    with pytest.raises(FileExistsError):
        runner.execute(batch, 3)


def test_changed_frozen_source_fails_before_launch(tmp_path, monkeypatch, scripts):
    queue, runner = scripts
    batch, _ = _frozen_fixture(tmp_path, queue)
    (batch / "code/runner.py").write_text("changed")
    monkeypatch.setattr(runner.subprocess, "run", lambda *_args, **_kw: pytest.fail("Must not launch changed code"))
    assert runner.execute(batch, 0) == 1
    result = json.loads((batch / "run_00_source_raw/experiment_result.json").read_text())
    assert "Frozen source changed" in result["traceback"]


def test_freeze_excludes_uncommitted_work_and_survives_worktree_edits(tmp_path, scripts):
    queue, _ = scripts
    root = tmp_path / "repository"
    root.mkdir()
    subprocess.run(["git", "init", str(root)], check=True, capture_output=True)
    (root / "source.py").write_text("committed")
    subprocess.run(["git", "-C", str(root), "add", "source.py"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-m",
            "fixture",
        ],
        check=True,
        capture_output=True,
    )
    (root / "source.py").write_text("uncommitted edit")
    (root / "private.txt").write_text("not in the snapshot")
    snapshot = tmp_path / "snapshot"
    hashes = queue.freeze_source(root, snapshot, "HEAD")
    assert (snapshot / "source.py").read_text() == "committed"
    assert not (snapshot / "private.txt").exists()
    assert hashes == {"source.py": hashlib.sha256(b"committed").hexdigest()}


def test_queue_refuses_duplicate_batch_before_calling_sbatch(tmp_path, monkeypatch, scripts):
    queue, _ = scripts
    (tmp_path / "artifacts/vision_robustness/reused").mkdir(parents=True)
    monkeypatch.setattr(queue, "_git", lambda _root, *args: b"" if args[0] == "diff" else b"abc123")
    monkeypatch.setattr(queue.subprocess, "check_output", lambda *_args, **_kw: b"old-job|name|PENDING|Priority\n")
    monkeypatch.setattr(queue.subprocess, "run", lambda *_args, **_kw: pytest.fail("Must not submit duplicates"))
    with pytest.raises(FileExistsError):
        queue.queue_batch(tmp_path, "reused")


def test_plan_without_targets_is_unchanged_six_run_lighting_pilot(scripts):
    queue, _ = scripts
    plan = queue.experiment_plan()
    assert len(plan["runs"]) == 6
    assert plan["maximum_gpu_minutes"] == 150
    assert "target_tree_index" not in plan["runs"][0]
    assert sorted({run["photometric_normalization"] for run in plan["runs"]}) == ["clahe", "raw"]


def test_target_sweep_plan_registers_every_target_and_scales_the_budget(scripts):
    queue, _ = scripts
    targets = [
        {"target_tree_index": 0, "component_first_vertex": 530},
        {"target_tree_index": 1, "component_first_vertex": 1012},
    ]
    plan = queue.experiment_plan(targets, daylight="source", photometric_normalization="raw")
    assert len(plan["runs"]) == len(targets)
    assert plan["maximum_gpu_minutes"] == queue.MINUTES_PER_TRIAL * len(targets)
    assert plan["max_concurrent_gpus"] == 1
    assert [run["component_first_vertex"] for run in plan["runs"]] == [530, 1012]
    assert {run["daylight"] for run in plan["runs"]} == {"source"}
    # A dropped target would silently shrink the denominator.
    assert [run["index"] for run in plan["runs"]] == list(range(len(targets)))


def test_repeated_target_is_refused_before_any_submission(scripts):
    queue, _ = scripts
    repeated = [
        {"target_tree_index": 0, "component_first_vertex": 530},
        {"target_tree_index": 0, "component_first_vertex": 530},
    ]
    with pytest.raises(ValueError, match="unique"):
        queue.experiment_plan(repeated)


def test_target_register_must_agree_with_its_own_count(tmp_path, scripts):
    queue, _ = scripts
    register = tmp_path / "targets.json"
    register.write_text(
        json.dumps({"target_count": 3, "targets": [{"target_tree_index": 0, "component_first_vertex": 1}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="disagrees with its own target_count"):
        queue.load_targets(register)


def test_target_sweep_forwards_the_spur_to_the_renderer(tmp_path, scripts):
    _, run = scripts
    plan = {"render_samples": 64, "overview_width": 1280, "frames": 200}
    row = {
        "index": 0,
        "daylight": "source",
        "photometric_normalization": "raw",
        "target_tree_index": 1,
        "component_first_vertex": 37796,
    }
    env = run.run_environment(plan, row, tmp_path, tmp_path / "out", {})
    assert env["PRUNING_TARGET_TREE"] == "1"
    assert env["PRUNING_COMPONENT_VERTEX"] == "37796"
    # A lighting row must not inject a target and change the renderer's default.
    lighting = run.run_environment(
        plan, {"daylight": "source", "photometric_normalization": "raw"}, tmp_path, tmp_path, {}
    )
    assert "PRUNING_COMPONENT_VERTEX" not in lighting
    assert "PRUNING_TARGET_TREE" not in lighting


def test_run_label_identifies_the_target_it_recorded(scripts):
    _, run = scripts
    sweep = {
        "daylight": "morning",
        "photometric_normalization": "raw",
        "target_tree_index": 1,
        "component_first_vertex": 42,
    }
    assert run.run_label(7, sweep) == "run_07_morning_tree1_v42"
    lighting = {"daylight": "evening", "photometric_normalization": "clahe"}
    assert run.run_label(5, lighting) == "run_05_evening_clahe"


def test_capture_of_the_wrong_spur_fails_configuration_match(scripts):
    _, run = scripts
    plan = {"frames": 200}
    row = {
        "daylight": "source",
        "photometric_normalization": "raw",
        "target_tree_index": 0,
        "component_first_vertex": 530,
    }

    def report(target_id):
        return {
            "photometric_normalization": "raw",
            "frame_count": 200,
            "blender_scene": {"daylight": {"preset": "source"}, "target": {"id": target_id}},
        }

    assert run.configuration_matches(report("tree0_SPUR_component_530"), row, plan) is True
    assert run.configuration_matches(report("tree0_SPUR_component_8235"), row, plan) is False
    assert run.configuration_matches(report("tree1_SPUR_component_530"), row, plan) is False


def test_dependency_is_optional_and_only_constrains_the_new_job(scripts):
    queue, _ = scripts
    assert queue.dependency_option(None) == []
    assert queue.dependency_option("21360571") == ["--dependency", "afterany:21360571"]
    # afterany, not afterok: a failed earlier batch must still release this one.
    assert "afterok" not in " ".join(queue.dependency_option(123))


def test_dependency_refuses_anything_that_is_not_a_job_id(scripts):
    queue, _ = scripts
    for bad in ("afterok:1", "1;scancel 2", "", "abc", "-1"):
        with pytest.raises(ValueError, match="numeric Slurm job id"):
            queue.dependency_option(bad)


def _manifest(listed_tree1):
    return {
        "branch_geometry_candidates": {
            "tree1_SPUR": {"candidates": [{"component_first_vertex": v} for v in listed_tree1]}
        }
    }


def test_tree1_components_resolve_and_only_constructive_refusals_remain(scripts):
    queue, _ = scripts
    targets = [
        {"target_tree_index": 0, "component_first_vertex": 530, "max_radius_m": 0.005},
        {"target_tree_index": 1, "component_first_vertex": 15004, "max_radius_m": 0.0067},
        # An unlisted tree1 component: refused before September 26, resolved at run time since.
        {"target_tree_index": 1, "component_first_vertex": 1012, "max_radius_m": 0.006},
        {"target_tree_index": 2, "component_first_vertex": 7, "max_radius_m": 0.006},
        {"target_tree_index": 0, "component_first_vertex": 9, "max_radius_m": 0.02},
    ]
    refused = queue.unpresentable_targets(targets, _manifest([15004, 14944]))
    assert [item["component_first_vertex"] for item in refused] == [7, 9]


def test_register_with_unpresentable_targets_is_refused(tmp_path, scripts):
    queue, _ = scripts
    register = tmp_path / "targets.json"
    register.write_text(
        json.dumps(
            {
                "target_count": 1,
                "targets": [{"target_tree_index": 0, "component_first_vertex": 12, "max_radius_m": 0.03}],
            }
        ),
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(_manifest([15004])), encoding="utf-8")
    with pytest.raises(ValueError, match="would be refused by the renderer before recording"):
        queue.load_targets(register, manifest)
    # The Sept 23 register's ten unlisted tree1 targets now load.
    targets, _ = queue.load_targets(Path(__file__).resolve().parents[1] / "docs/evidence/eval_targets_2026-09-23.json")
    assert sum(1 for item in targets if item["target_tree_index"] == 1) == 10


def test_strategy_rows_forward_the_approach_and_are_checked_against_the_capture(tmp_path, scripts):
    launcher, run = scripts
    targets = [
        {"target_tree_index": 0, "component_first_vertex": 530},
        {"target_tree_index": 0, "component_first_vertex": 7524},
    ]
    plan = launcher.experiment_plan(targets, "source", "raw", "tool_axis_standoff")
    assert plan["frames"] == 200 and plan["strategy"]["standoff_m"] == 0.06
    assert plan["maximum_gpu_minutes"] == launcher.MINUTES_PER_TRIAL * 2
    assert plan["protocol"].endswith("STRATEGIES_2026-09-23.md")
    row = plan["runs"][0]
    assert row["strategy"] == {
        "name": "tool_axis_standoff",
        "mode": "tool_axis_standoff",
        "standoff_m": 0.06,
        "max_step_m": 0.004,
    }
    env = run.run_environment(plan, row, tmp_path, tmp_path / "out", {})
    assert env["PRUNING_APPROACH_MODE"] == "tool_axis_standoff"
    assert env["PRUNING_STANDOFF_M"] == "0.06" and env["PRUNING_MAX_STEP_M"] == "0.004"
    assert run.run_label(3, row) == "run_03_source_tree0_v530_tool_axis_standoff"
    # The fine step doubles the episode and the reserved minutes with it.
    fine = launcher.experiment_plan(targets, "source", "raw", "fine_step")
    assert fine["frames"] == 400 and fine["maximum_gpu_minutes"] == launcher.MINUTES_PER_TRIAL * 4
    # A plan without a strategy row forwards nothing new.
    baseline = launcher.experiment_plan(targets, "source", "raw")
    assert "strategy" not in baseline["runs"][0]
    assert "PRUNING_APPROACH_MODE" not in run.run_environment(baseline, baseline["runs"][0], tmp_path, tmp_path, {})

    def report(strategy):
        return {
            "photometric_normalization": "raw",
            "frame_count": 200,
            "approach_strategy": strategy,
            "blender_scene": {"daylight": {"preset": "source"}, "target": {"id": "tree0_SPUR_component_530"}},
        }

    assert run.configuration_matches(
        report({"mode": "tool_axis_standoff", "standoff_m": 0.06, "max_step_m": 0.004}), row, plan
    )
    assert not run.configuration_matches(
        report({"mode": "straight", "standoff_m": 0.0, "max_step_m": 0.004}), row, plan
    )
    assert not run.configuration_matches(report(None), row, plan)
    with pytest.raises(ValueError):
        launcher.experiment_plan(None, "source", "raw", "fine_step")
    with pytest.raises(ValueError):
        launcher.experiment_plan(targets, "source", "raw", "teleport")


def test_trial_time_limit_scales_with_the_episode(scripts):
    launcher, _ = scripts
    assert launcher.trial_time_limit({"frames": 200}) == "00:25:00"
    assert launcher.trial_time_limit({"frames": 400}) == "00:50:00"
    assert launcher.trial_time_limit({"frames": 140}) == "00:25:00"


def test_perception_variants_forward_tracker_and_mount_and_are_checked_against_the_capture(tmp_path, scripts):
    launcher, run = scripts
    targets = [{"target_tree_index": 0, "component_first_vertex": 590}]
    plan = launcher.experiment_plan(targets, "source", "raw", "similarity_mount")
    row = plan["runs"][0]
    assert row["strategy"]["motion_model"] == "similarity" and row["strategy"]["mount_side_rule"] == "mirror_if_end_on"
    assert plan["frames"] == 200 and plan["maximum_gpu_minutes"] == launcher.MINUTES_PER_TRIAL
    env = run.run_environment(plan, row, tmp_path, tmp_path / "out", {})
    assert env["PRUNING_MOTION_MODEL"] == "similarity" and env["PRUNING_MOUNT_SIDE_RULE"] == "mirror_if_end_on"
    assert env["PRUNING_APPROACH_MODE"] == "straight"
    tracker_only = launcher.experiment_plan(targets, "source", "raw", "similarity_tracker")["runs"][0]
    assert "PRUNING_MOUNT_SIDE_RULE" not in run.run_environment(plan, tracker_only, tmp_path, tmp_path, {})

    def report(motion_model, rule):
        return {
            "photometric_normalization": "raw",
            "frame_count": 200,
            "approach_strategy": {"mode": "straight", "standoff_m": 0.0, "max_step_m": 0.004},
            "tracker_config": {"motion_model": motion_model},
            "camera_mount_selection": {"rule": rule},
            "blender_scene": {"daylight": {"preset": "source"}, "target": {"id": "tree0_SPUR_component_590"}},
        }

    assert run.configuration_matches(report("similarity", "mirror_if_end_on"), row, plan)
    assert not run.configuration_matches(report("translation", "mirror_if_end_on"), row, plan)
    assert not run.configuration_matches(report("similarity", "fixed"), row, plan)
    assert run.run_label(0, row) == "run_00_source_tree0_v590_similarity_mount"


def test_vision_storage_preflight_scales_with_runs_and_frames_and_refuses_over_the_line(tmp_path, scripts):
    queue, _ = scripts
    targets = [{"target_tree_index": 0, "component_first_vertex": v} for v in (530, 590)]
    plan = queue.experiment_plan(targets, "source", "raw", "fine_step")
    assert queue.estimated_output_bytes(plan) == 2 * queue.BYTES_PER_200_FRAME_RUN * 2
    report = queue.vision_storage_preflight(tmp_path, plan, share_used_bytes=1_000_000_000_000)
    assert report["ok"] and json.loads((tmp_path / "storage_preflight.json").read_text())["ok"]
    with pytest.raises(RuntimeError):
        queue.vision_storage_preflight(tmp_path, plan, share_used_bytes=2_198_000_000_000)
    with pytest.raises(ValueError):
        queue.vision_storage_preflight(tmp_path, plan)
    empty = tmp_path / "du.txt"
    empty.write_text("")
    with pytest.raises(ValueError, match="empty"):
        queue.vision_storage_preflight(tmp_path, plan, share_du_file=empty)


def test_planned_rows_carry_each_targets_own_orientation_and_are_checked(tmp_path, scripts):
    launcher, run = scripts
    quat = [0.6104, -0.3641, -0.5968, -0.3724]
    targets = [
        {"target_tree_index": 1, "component_first_vertex": 19444, "planned_final_tool_quat_wxyz": quat},
        {"target_tree_index": 1, "component_first_vertex": 14944, "planned_final_tool_quat_wxyz": None},
    ]
    plan = launcher.experiment_plan(targets, "source", "raw", "planned_pose")
    first, second = plan["runs"]
    assert first["strategy"]["planned_tool_quat_wxyz"] == quat and second["strategy"]["planned_tool_quat_wxyz"] is None
    env = run.run_environment(plan, first, tmp_path, tmp_path / "out", {})
    assert env["PRUNING_APPROACH_MODE"] == "planned_pose_standoff" and env["PRUNING_MAX_ROTATION_DEG"] == "1.5"
    assert [float(v) for v in env["PRUNING_PLANNED_TOOL_QUAT"].split(",")] == quat
    assert "PRUNING_PLANNED_TOOL_QUAT" not in run.run_environment(plan, second, tmp_path, tmp_path, {})

    def report(recorded_quat):
        return {
            "photometric_normalization": "raw",
            "frame_count": 200,
            "approach_strategy": {
                "mode": "planned_pose_standoff",
                "standoff_m": 0.06,
                "max_step_m": 0.004,
                "planned_tool_quat_wxyz": recorded_quat,
            },
            "blender_scene": {"daylight": {"preset": "source"}, "target": {"id": "tree1_SPUR_component_19444"}},
        }

    assert run.configuration_matches(report(quat), first, plan)
    assert not run.configuration_matches(report(None), first, plan)
    assert not run.configuration_matches(report([1.0, 0.0, 0.0, 0.0]), first, plan)


def test_placement_overrides_are_validated_and_ordered_after_the_defaults(scripts):
    queue, _ = scripts
    assert queue.placement_options(None) == []
    options = queue.placement_options({"partition": "gpu,ampere", "constraint": "a40|rtx8000", "minutes_per_task": 45})
    assert options == ["--partition", "gpu,ampere", "--constraint", "a40|rtx8000", "--time", "00:45:00"]
    assert queue.placement_options({"minutes_per_task": 90}) == ["--time", "01:30:00"]
    for bad in (
        {"partition": "gpu; rm -rf"},
        {"constraint": "a40 || x"},
        {"minutes_per_task": 0},
        {"minutes_per_task": 4.5},
    ):
        with pytest.raises(ValueError):
            queue.placement_options(bad)


def test_jaw_shadow_counterfactual_is_forwarded_and_the_readback_decides_the_arm(tmp_path, scripts):
    launcher, run = scripts
    targets = [{"target_tree_index": 1, "component_first_vertex": 14944}]
    plan = launcher.experiment_plan(targets, "evening", "raw", "jaw_no_shadow")
    row = plan["runs"][0]
    assert row["strategy"]["jaw_casts_shadow"] is False and row["strategy"]["mode"] == "straight"
    assert run.run_environment(plan, row, tmp_path, tmp_path / "out", {})["PRUNING_JAW_CASTS_SHADOW"] == "0"
    baseline = launcher.experiment_plan(targets, "evening", "raw", "baseline")
    assert "PRUNING_JAW_CASTS_SHADOW" not in run.run_environment(baseline, baseline["runs"][0], tmp_path, tmp_path, {})

    def report(shadow):
        scene = {"daylight": {"preset": "evening"}, "target": {"id": "tree1_SPUR_component_14944"}}
        if shadow is not None:
            scene["jaw_proxy_shadow"] = shadow
        return {
            "photometric_normalization": "raw",
            "frame_count": 200,
            "approach_strategy": {"mode": "straight", "standoff_m": 0.0, "max_step_m": 0.004},
            "blender_scene": scene,
        }

    off = {"casts_shadow_requested": False, "do_not_cast_shadows_readback": [True, True]}
    assert run.configuration_matches(report(off), row, plan)
    # The primvar must be on both cubes; a request without the readback is not the arm.
    assert not run.configuration_matches(report({**off, "do_not_cast_shadows_readback": [True, None]}), row, plan)
    assert not run.configuration_matches(report(None), row, plan)
    assert run.run_label(0, row) == "run_00_evening_tree1_v14944_jaw_no_shadow"


def _jaw_hold_report(target_id, quat, jaw_block, hold_block, tracker_minimum=140):
    report = {
        "photometric_normalization": "raw",
        "frame_count": 200,
        "approach_strategy": {
            "mode": "planned_pose_standoff",
            "standoff_m": 0.06,
            "max_step_m": 0.004,
            "planned_tool_quat_wxyz": quat,
        },
        "blender_scene": {"daylight": {"preset": "source"}, "target": {"id": target_id}},
        "tracker_config": {"min_unmasked_patch_elements": tracker_minimum},
    }
    if jaw_block is not None:
        report["jaw_self_mask"] = jaw_block
    if hold_block is not None:
        report["closure_hold"] = hold_block
    return json.loads(json.dumps(report))


HOLD_GEN_STRATEGIES = {"planned_pose_jaw_hold_gen": 0.06, "planned_pose_jaw_hold_gen_s100": 0.10}
HOLD_SWEEP_PROTOCOL = "docs/EVAL_PROTOCOL_HOLD_SWEEP_2026-10-06.md"


CONTROL_RERUN_STRATEGIES = ("planned_pose_jaw_hold_ctl", "planned_pose_jaw_hold_ctl_tof_ground")
CONTROL_RERUN_PROTOCOL = "docs/EVAL_PROTOCOL_CONTROL_RERUN_2026-11-25.md"


def test_the_control_rerun_strategies_are_the_jaw_hold_arm_and_only_one_adds_the_tof_ground(tmp_path, scripts):
    from isaaclab_pruning.perception.jaw_self_mask import registered_closure_hold, registered_jaw_self_mask

    launcher, run = scripts
    reference = {k: v for k, v in launcher.STRATEGIES["planned_pose_jaw_hold"].items() if k != "name"}
    plain = {k: v for k, v in launcher.STRATEGIES["planned_pose_jaw_hold_ctl"].items() if k != "name"}
    ground = {k: v for k, v in launcher.STRATEGIES["planned_pose_jaw_hold_ctl_tof_ground"].items() if k != "name"}
    assert plain == reference and ground == {**reference, "tof_ground": True}
    quat = [-0.4821, 0.0582, 0.6579, 0.5756]
    targets = [{"target_tree_index": 0, "component_first_vertex": 21386, "planned_final_tool_quat_wxyz": quat}]
    jaw = {"enabled": True, "constants": registered_jaw_self_mask(), "model": "two-box visual surrogate"}
    hold = {"enabled": True, "thresholds": registered_closure_hold()}
    for name in CONTROL_RERUN_STRATEGIES:
        assert launcher.STRATEGY_PROTOCOLS[name] == CONTROL_RERUN_PROTOCOL
        plan = launcher.experiment_plan(targets, "source", "raw", name)
        row = plan["runs"][0]
        assert plan["protocol"] == CONTROL_RERUN_PROTOCOL and plan["frames"] == 200
        env = run.run_environment(plan, row, tmp_path, tmp_path / "out", {"PRUNING_TOF_GROUND": "1"})
        assert env["PRUNING_JAW_SELF_MASK"] == "1" and env["PRUNING_CLOSURE_HOLD"] == "1"
        assert run.run_label(0, row) == f"run_00_source_tree0_v21386_{name}"
        report = _jaw_hold_report("tree0_SPUR_component_21386", quat, jaw, hold)
        with_ground = json.loads(json.dumps(report))
        with_ground["blender_scene"]["tof_ground_mesh_paths"] = ["/World/Orchard/ground/ground_mesh"]
        if name.endswith("tof_ground"):
            assert env["PRUNING_TOF_GROUND"] == "1"
            # The capture must show the ground among the ToF meshes, or it did not run the registered condition.
            assert run.configuration_matches(with_ground, row, plan) and not run.configuration_matches(
                report, row, plan
            )
        else:
            # The plain arm turns the ground off, whatever the caller's environment carries, because the
            # recorder's own default is now on. A capture that used the ground is not this condition.
            assert env["PRUNING_TOF_GROUND"] == "0"
            assert run.configuration_matches(report, row, plan) and not run.configuration_matches(
                with_ground, row, plan
            )
    # No strategy registered before the default changed asks for the ground, and none of them names the key.
    assert not [name for name in launcher.TREES_ONLY_STRATEGIES if "tof_ground" in launcher.STRATEGIES[name]]


FRESH_CLOSURES_PROTOCOL = "docs/EVAL_PROTOCOL_FRESH_CLOSURES_2026-12-16.md"


def test_every_strategy_states_the_tof_ground_or_is_frozen_trees_only(tmp_path, scripts):
    launcher, run = scripts
    # A strategy is either on the frozen list of arms that recorded against the trees alone, or it says itself
    # whether the ground is among the ToF targets. Nothing relies on the recorder's default.
    for name, row in launcher.STRATEGIES.items():
        assert (name in launcher.TREES_ONLY_STRATEGIES) != ("tof_ground" in row), name
    assert not launcher.TREES_ONLY_STRATEGIES - set(launcher.STRATEGIES)
    # A plan with no strategy at all (the lighting pilot) also records against the trees alone.
    pilot = launcher.experiment_plan()
    assert run.run_environment(pilot, pilot["runs"][0], tmp_path, tmp_path / "out", {})["PRUNING_TOF_GROUND"] == "0"


def test_the_fresh_closure_strategies_are_two_earlier_arms_plus_the_ground(tmp_path, scripts):
    launcher, run = scripts
    hold = {k: v for k, v in launcher.STRATEGIES["planned_pose_jaw_hold_ground"].items() if k != "name"}
    straight = {k: v for k, v in launcher.STRATEGIES["baseline_ground"].items() if k != "name"}
    reference_hold = {k: v for k, v in launcher.STRATEGIES["planned_pose_jaw_hold"].items() if k != "name"}
    reference_straight = {k: v for k, v in launcher.STRATEGIES["baseline"].items() if k != "name"}
    assert hold == {**reference_hold, "tof_ground": True}
    assert straight == {**reference_straight, "tof_ground": True}
    targets = [{"target_tree_index": 0, "component_first_vertex": 8235}]
    for name in ("planned_pose_jaw_hold_ground", "baseline_ground"):
        assert launcher.STRATEGY_PROTOCOLS[name] == FRESH_CLOSURES_PROTOCOL
        plan = launcher.experiment_plan(targets, "source", "raw", name)
        env = run.run_environment(plan, plan["runs"][0], tmp_path, tmp_path / "out", {"PRUNING_TOF_GROUND": "0"})
        assert plan["protocol"] == FRESH_CLOSURES_PROTOCOL and env["PRUNING_TOF_GROUND"] == "1"


def test_the_launcher_refuses_a_target_that_puts_the_robot_beneath_the_ground(tmp_path, scripts):
    launcher, _ = scripts
    screen = tmp_path / "screen.json"
    screen.write_text(
        json.dumps(
            {
                "rows": [
                    {"tree": 0, "first_vertex": 530, "any_beneath": True},
                    {"tree": 0, "first_vertex": 21386, "any_beneath": False},
                    {"tree": 1, "first_vertex": 530, "any_beneath": False},
                ]
            }
        )
    )
    above = [{"target_tree_index": 0, "component_first_vertex": 21386}]
    beneath = [{"target_tree_index": 0, "component_first_vertex": 530}]
    same_vertex_other_tree = [{"target_tree_index": 1, "component_first_vertex": 530}]
    assert launcher.refuse_beneath_ground(above, False, screen)["beneath_ground"] == []
    assert launcher.refuse_beneath_ground(same_vertex_other_tree, False, screen)["beneath_ground"] == []
    with pytest.raises(ValueError, match="beneath the orchard's ground for: tree0 530"):
        launcher.refuse_beneath_ground(beneath, False, screen)
    record = launcher.refuse_beneath_ground(beneath, True, screen)
    assert record["beneath_ground"] == [[0, 530]] and record["allowed"] is True
    # The committed screen: control 530 is refused, and the November control rerun's spur is not.
    assert launcher.beneath_ground_targets(beneath) == [(0, 530)]
    assert launcher.beneath_ground_targets(above) == []


def test_the_launcher_refuses_a_path_that_goes_beneath_the_ground_on_the_way(tmp_path, scripts):
    launcher, _ = scripts
    check = tmp_path / "path_ground.json"
    check.write_text(
        json.dumps(
            {
                "straight": {
                    "rows": [
                        {"tree": 0, "first_vertex": 100, "class": "clear"},
                        {"tree": 0, "first_vertex": 200, "class": "beneath_along_path"},
                        {"tree": 0, "first_vertex": 530, "class": "beneath_from_home"},
                    ]
                },
                "planned": {
                    "rows": [
                        {
                            "tree": 0,
                            "first_vertex": 100,
                            "standoff_m": 0.06,
                            "short_m": 0.0,
                            "class": "beneath_along_path",
                        },
                        {"tree": 1, "first_vertex": 300, "standoff_m": 0.06, "short_m": 0.0, "class": "clear"},
                        {"tree": 1, "first_vertex": 400, "standoff_m": 0.06, "short_m": 0.008, "class": "clear"},
                    ]
                },
            }
        )
    )

    def spur(tree, vertex, planned=False):
        target = {"target_tree_index": tree, "component_first_vertex": vertex}
        if planned:
            target["planned_final_tool_quat_wxyz"] = [1.0, 0.0, 0.0, 0.0]
        return target

    straight, planned = launcher.STRATEGIES["baseline"], launcher.STRATEGIES["planned_pose"]
    clear = launcher.refuse_path_beneath_ground([spur(0, 100)], straight, False, check)
    assert (clear["beneath_along_path"], clear["not_checked"], clear["checked"]) == ([], [], 1)
    with pytest.raises(ValueError, match="beneath the orchard's ground on the way for: tree0 200"):
        launcher.refuse_path_beneath_ground([spur(0, 100), spur(0, 200)], straight, False, check)
    allowed = launcher.refuse_path_beneath_ground([spur(0, 200)], straight, True, check)
    assert allowed["beneath_along_path"] == [[0, 200]] and allowed["allowed"] is True
    # A robot that starts beneath the ground is the home screen's finding, not this one's.
    assert launcher.refuse_path_beneath_ground([spur(0, 530)], straight, False, check)["beneath_along_path"] == []
    # The path depends on the strategy: the same spur is clear straight and beneath the ground as planned.
    with pytest.raises(ValueError, match="tree0 100"):
        launcher.refuse_path_beneath_ground([spur(0, 100, planned=True)], planned, False, check)
    # Not checked is not clear, and it is not refused either: the plan says which paths the check did not model.
    for targets, strategy in (
        ([spur(1, 999)], straight),  # a spur the check has no row for
        ([spur(1, 300)], planned),  # a planned approach with no planned orientation
        ([spur(1, 300, planned=True)], {**planned, "standoff_m": 0.1}),  # another standoff than the one checked
        ([spur(0, 100)], launcher.STRATEGIES["tool_axis_standoff"]),  # a path the check does not model
        ([spur(0, 100)], launcher.STRATEGIES["mount_side"]),  # straight, with the mount mirrored
        ([spur(0, 100)], launcher.STRATEGIES["fine_step"]),  # straight, at another step
        ([spur(0, 100)], {**straight, "a_new_field": 1}),  # a field nobody has called path-neutral
        ([spur(1, 400, planned=True)], planned),  # modelled stopping short, which a run cannot state
        ([spur(1, 300, planned=True)], {**planned, "max_rotation_deg": 3.0}),  # another rotation limit
    ):
        record = launcher.refuse_path_beneath_ground(targets, strategy, False, check)
        assert record["not_checked"] == [[targets[0]["target_tree_index"], targets[0]["component_first_vertex"]]]
        assert (record["checked"], record["beneath_along_path"]) == (0, [])
    assert launcher.refuse_path_beneath_ground([spur(1, 300, planned=True)], planned, False, check)["checked"] == 1
    # Fields that leave the path alone do not make it unchecked: the tracker, the scene, the jaw rules.
    for name in ("baseline_ground", "similarity_tracker", "jaw_no_shadow", "baseline_depth_agreement"):
        assert launcher.modelled_path(launcher.STRATEGIES[name]) == "straight", name
    for name in ("planned_pose_jaw_hold", "planned_pose_jaw_hold_ground", "planned_pose_jaw_hold_gen_s100"):
        assert launcher.modelled_path(launcher.STRATEGIES[name]) == "planned", name
    for name in ("mount_side", "similarity_mount", "fine_step", "tool_axis_standoff", "horizontal_standoff"):
        assert launcher.modelled_path(launcher.STRATEGIES[name]) is None, name
    # The check's own step and rotation limit are the planner's.
    planner = (Path(__file__).resolve().parents[1] / "tools/known_map_planner.py").read_text()
    assert f"STEP_M = {launcher.PATH_GROUND_STEP_M}\n" in planner
    assert f"MAX_ROTATION_RAD = math.radians({launcher.PATH_GROUND_MAX_ROTATION_DEG})\n" in planner
    # A plan with no strategy is the straight baseline.
    assert launcher.path_ground_findings([spur(0, 200)], None, check) == ([(0, 200)], [])


def test_the_committed_path_check_refuses_nothing_today_and_names_what_it_did_not_check(scripts):
    launcher, _ = scripts
    evidence = Path(__file__).resolve().parents[1] / "docs/evidence"
    document = json.loads((evidence / "path_ground_2026-12-26.json").read_text())
    rows = document["straight"]["rows"] + document["planned"]["rows"]
    assert len(rows) == 478 and not any(row["class"] == "beneath_along_path" for row in rows)
    pool = [{"target_tree_index": row["tree"], "component_first_vertex": row["first_vertex"]} for row in rows[:444]]
    record = launcher.refuse_path_beneath_ground(pool, launcher.STRATEGIES["baseline"], False)
    assert (record["checked"], record["beneath_along_path"], record["not_checked"]) == (444, [], [])
    # The planned register of September 27: the planned path to tree1 19444 is one the check did not model.
    register = json.loads((evidence / "eval_targets_planned_pose_2026-09-27.json").read_text())["targets"]
    planned = launcher.refuse_path_beneath_ground(register, launcher.STRATEGIES["planned_pose"], False)
    assert planned["beneath_along_path"] == [] and [1, 19444] in planned["not_checked"]
    assert planned["checked"] + len(planned["not_checked"]) == len(register)
    # Three of the 34 planned paths were modelled stopping 8 mm short of the target; a run cannot state that.
    short = [row for row in document["planned"]["rows"] if row["short_m"]]
    assert sorted((row["tree"], row["first_vertex"]) for row in short) == [(1, 22182), (1, 22242), (1, 34185)]
    stopped_short = [
        {
            "target_tree_index": 1,
            "component_first_vertex": row["first_vertex"],
            "planned_final_tool_quat_wxyz": [1, 0, 0, 0],
        }
        for row in short
    ]
    record = launcher.refuse_path_beneath_ground(stopped_short, launcher.STRATEGIES["planned_pose"], False)
    assert record["checked"] == 0 and len(record["not_checked"]) == 3
    # The spurs of the live-loop designs run straight, and their paths are checked and clear.
    live = [
        {"target_tree_index": tree, "component_first_vertex": vertex}
        for tree, vertex in ((1, 14944), (1, 14884), (0, 8235))
    ]
    record = launcher.refuse_path_beneath_ground(live, launcher.STRATEGIES["baseline"], False)
    assert (record["checked"], record["beneath_along_path"]) == (3, [])
    assert launcher.beneath_ground_targets(live) == []


def test_the_hold_sweep_strategy_is_the_jaw_hold_arm_under_its_own_protocol(scripts):
    launcher, _ = scripts
    reference = {k: v for k, v in launcher.STRATEGIES["planned_pose_jaw_hold"].items() if k != "name"}
    sweep = {k: v for k, v in launcher.STRATEGIES["planned_pose_jaw_hold_sweep"].items() if k != "name"}
    assert sweep == reference
    assert launcher.STRATEGY_PROTOCOLS["planned_pose_jaw_hold_sweep"] == HOLD_SWEEP_PROTOCOL


def test_hold_generalization_strategies_are_the_jaw_hold_arm_under_their_own_protocol(tmp_path, scripts):
    launcher, run = scripts
    quat = [-0.4821, 0.0582, 0.6579, 0.5756]
    targets = [{"target_tree_index": 0, "component_first_vertex": 3721, "planned_final_tool_quat_wxyz": quat}]
    reference = {k: v for k, v in launcher.STRATEGIES["planned_pose_jaw_hold"].items() if k != "name"}
    for name, standoff in HOLD_GEN_STRATEGIES.items():
        assert launcher.STRATEGY_PROTOCOLS[name] == "docs/EVAL_PROTOCOL_HOLD_GENERALIZATION_2026-10-04.md"
        strategy = {k: v for k, v in launcher.STRATEGIES[name].items() if k != "name"}
        assert strategy == {**reference, "standoff_m": standoff}  # only the standoff may differ
        plan = launcher.experiment_plan(targets, "source", "raw", name)
        row = plan["runs"][0]
        assert plan["protocol"] == "docs/EVAL_PROTOCOL_HOLD_GENERALIZATION_2026-10-04.md"
        assert row["strategy"]["planned_tool_quat_wxyz"] == quat
        env = run.run_environment(plan, row, tmp_path, tmp_path / "out", {})
        assert env["PRUNING_JAW_SELF_MASK"] == "1" and env["PRUNING_CLOSURE_HOLD"] == "1"
        assert env["PRUNING_APPROACH_MODE"] == "planned_pose_standoff"
        assert float(env["PRUNING_STANDOFF_M"]) == standoff
        assert run.run_label(0, row) == f"run_00_source_tree0_v3721_{name}"


def test_jaw_hold_strategy_forwards_both_flags_and_the_capture_must_show_them(tmp_path, scripts):
    from isaaclab_pruning.perception.jaw_self_mask import registered_closure_hold, registered_jaw_self_mask

    launcher, run = scripts
    quat = [-0.0037, -0.3524, 0.3494, 0.8682]
    targets = [
        {"target_tree_index": 0, "component_first_vertex": 530, "planned_final_tool_quat_wxyz": quat},
        {"target_tree_index": 1, "component_first_vertex": 14944, "planned_final_tool_quat_wxyz": None},
    ]
    plan = launcher.experiment_plan(targets, "source", "raw", "planned_pose_jaw_hold")
    assert plan["frames"] == 200 and plan["maximum_gpu_minutes"] == launcher.MINUTES_PER_TRIAL * 2
    row = plan["runs"][0]
    assert row["strategy"]["jaw_self_mask"] is True and row["strategy"]["closure_hold"] is True
    assert row["strategy"]["mode"] == "planned_pose_standoff" and row["strategy"]["planned_tool_quat_wxyz"] == quat
    env = run.run_environment(plan, row, tmp_path, tmp_path / "out", {"PRUNING_JAW_SELF_MASK": "0"})
    assert env["PRUNING_JAW_SELF_MASK"] == "1" and env["PRUNING_CLOSURE_HOLD"] == "1"
    assert env["PRUNING_APPROACH_MODE"] == "planned_pose_standoff"
    assert run.run_label(0, row) == "run_00_source_tree0_v530_planned_pose_jaw_hold"
    # Every earlier strategy forwards neither flag, so the renderer keeps its default (off).
    for name in launcher.STRATEGIES:
        if name in (
            "planned_pose_jaw_hold",
            "planned_pose_jaw_hold_sweep",
            "planned_pose_jaw_hold_ground",
            "planned_pose_jaw_hold_ground_live_v1",
            "planned_pose_jaw_hold_ground_middle",
            *HOLD_GEN_STRATEGIES,
            *CONTROL_RERUN_STRATEGIES,
        ):
            continue
        other = launcher.experiment_plan(targets, "source", "raw", name)
        other_env = run.run_environment(other, other["runs"][0], tmp_path, tmp_path, {})
        assert "PRUNING_JAW_SELF_MASK" not in other_env and "PRUNING_CLOSURE_HOLD" not in other_env

    jaw = {"enabled": True, "constants": registered_jaw_self_mask(), "model": "two-box visual surrogate"}
    hold = {"enabled": True, "thresholds": registered_closure_hold()}
    target_id = "tree0_SPUR_component_530"
    assert run.configuration_matches(_jaw_hold_report(target_id, quat, jaw, hold), row, plan)
    refused = [
        (None, None),
        ({**jaw, "enabled": False}, hold),
        (jaw, {**hold, "enabled": False}),
        (jaw, None),
        (None, hold),
        ({**jaw, "constants": {**registered_jaw_self_mask(), "mask_margin_px": 1.0}}, hold),
        ({**jaw, "constants": {**registered_jaw_self_mask(), "min_unmasked_patch_elements": 60}}, hold),
        (jaw, {**hold, "thresholds": {"max_translation_m": 0.001, "max_rotation_deg": 0.25}}),
        ({**jaw, "enabled": "true"}, hold),
    ]
    for jaw_block, hold_block in refused:
        assert not run.configuration_matches(_jaw_hold_report(target_id, quat, jaw_block, hold_block), row, plan)
    # The tracker that ran must have used the registered minimum too.
    assert not run.configuration_matches(_jaw_hold_report(target_id, quat, jaw, hold, tracker_minimum=60), row, plan)
    # A planned-pose capture without the arms still matches its own (flagless) strategy row.
    planned = launcher.experiment_plan(targets, "source", "raw", "planned_pose")
    assert run.configuration_matches(_jaw_hold_report(target_id, quat, None, None), planned["runs"][0], planned)
    # ...but a flagless row refuses a capture that ran with either arm enabled.
    assert not run.configuration_matches(_jaw_hold_report(target_id, quat, jaw, None), planned["runs"][0], planned)
    assert not run.configuration_matches(_jaw_hold_report(target_id, quat, None, hold), planned["runs"][0], planned)


def test_jaw_hold_per_batch_registers_split_the_planned_pose_register(scripts):
    launcher, _ = scripts
    evidence = Path(__file__).resolve().parents[1] / "docs/evidence"
    source = json.loads((evidence / "eval_targets_planned_pose_2026-09-27.json").read_text())
    by_vertex = {item["component_first_vertex"]: item for item in source["targets"]}
    seen = []
    for name, partner in (("a", 19444), ("b", 14944), ("c", 15004)):
        path = evidence / f"eval_targets_jaw_hold_{name}_2026-09-30.json"
        targets, provenance = launcher.load_targets(path)
        assert [item["component_first_vertex"] for item in targets] == [530, partner]
        assert all(item == by_vertex[item["component_first_vertex"]] for item in targets)
        derived = json.loads(path.read_text())["derived_from"][0]
        expected = hashlib.sha256((evidence / "eval_targets_planned_pose_2026-09-27.json").read_bytes()).hexdigest()
        assert derived["sha256"] == expected and provenance["targets_sha256"]
        plan = launcher.experiment_plan(targets, "source", "raw", "planned_pose_jaw_hold")
        assert [run["strategy"]["planned_tool_quat_wxyz"] for run in plan["runs"]] == [
            by_vertex[530]["planned_final_tool_quat_wxyz"],
            by_vertex[partner]["planned_final_tool_quat_wxyz"],
        ]
        seen.append(partner)
    assert sorted(seen) == [14944, 15004, 19444]


DEPTH_STRATEGIES = {
    "baseline_depth_appearance": "straight",
    "planned_pose_depth_appearance": "planned_pose_standoff",
    "tool_axis_standoff_depth_appearance": "tool_axis_standoff",
}
AGREEMENT_STRATEGIES = {
    "baseline_depth_agreement": "straight",
    "planned_pose_depth_agreement": "planned_pose_standoff",
    "tool_axis_standoff_depth_agreement": "tool_axis_standoff",
}


def _depth_report(block, mode="straight", standoff=0.0):
    report = {
        "photometric_normalization": "raw",
        "frame_count": 200,
        "approach_strategy": {"mode": mode, "standoff_m": standoff, "max_step_m": 0.004},
        "blender_scene": {"daylight": {"preset": "evening"}, "target": {"id": "tree1_SPUR_component_14944"}},
    }
    if block is not None:
        report["depth_appearance"] = block
    return json.loads(json.dumps(report))


def test_depth_strategies_forward_only_their_flag_and_the_capture_must_show_the_registered_constants(tmp_path, scripts):
    from isaaclab_pruning.perception.depth_appearance import registered_depth_appearance

    launcher, run = scripts
    targets = [{"target_tree_index": 1, "component_first_vertex": 14944, "planned_final_tool_quat_wxyz": None}]
    for name, mode in DEPTH_STRATEGIES.items():
        assert launcher.STRATEGY_PROTOCOLS[name] == "docs/EVAL_PROTOCOL_DEPTH_APPEARANCE_CLOSED_LOOP_2026-10-01.md"
        plan = launcher.experiment_plan(targets, "evening", "raw", name)
        row = plan["runs"][0]
        assert row["strategy"]["depth_appearance"] is True and row["strategy"]["mode"] == mode
        assert "jaw_casts_shadow" not in row["strategy"]
        env = run.run_environment(plan, row, tmp_path, tmp_path / "out", {"PRUNING_DEPTH_APPEARANCE": "0"})
        assert env["PRUNING_DEPTH_APPEARANCE"] == "1"
        assert not {"PRUNING_JAW_SELF_MASK", "PRUNING_CLOSURE_HOLD", "PRUNING_JAW_CASTS_SHADOW"} & set(env)
        assert run.run_label(0, row) == f"run_00_evening_tree1_v14944_{name}"
    for name in launcher.STRATEGIES:
        if name not in DEPTH_STRATEGIES and name not in AGREEMENT_STRATEGIES:
            other = launcher.experiment_plan(targets, "evening", "raw", name)
            assert "PRUNING_DEPTH_APPEARANCE" not in run.run_environment(
                other, other["runs"][0], tmp_path, tmp_path, {}
            )

    plan = launcher.experiment_plan(targets, "evening", "raw", "baseline_depth_appearance")
    row = plan["runs"][0]
    good = {"enabled": True, "constants": registered_depth_appearance()}
    assert run.configuration_matches(_depth_report(good), row, plan)
    for bad in (
        None,
        {**good, "enabled": False},
        {**good, "enabled": "true"},
        {**good, "constants": {**registered_depth_appearance(), "max_near_fraction": 0.1}},
    ):
        assert not run.configuration_matches(_depth_report(bad), row, plan)
    baseline = launcher.experiment_plan(targets, "evening", "raw", "baseline")
    assert run.configuration_matches(_depth_report(None), baseline["runs"][0], baseline)
    assert run.configuration_matches(_depth_report({**good, "enabled": False}), baseline["runs"][0], baseline)
    assert not run.configuration_matches(_depth_report(good), baseline["runs"][0], baseline)


def test_agreement_strategies_launch_the_agreement_arm_and_the_capture_must_show_its_constants(tmp_path, scripts):
    from isaaclab_pruning.perception.depth_appearance import registered_depth_appearance

    launcher, run = scripts
    targets = [{"target_tree_index": 1, "component_first_vertex": 14944, "planned_final_tool_quat_wxyz": None}]
    for name, mode in AGREEMENT_STRATEGIES.items():
        assert launcher.STRATEGY_PROTOCOLS[name] == "docs/EVAL_PROTOCOL_AGREEMENT_ARM_CLOSED_LOOP_2026-10-03.md"
        plan = launcher.experiment_plan(targets, "evening", "raw", name)
        row = plan["runs"][0]
        strategy = row["strategy"]
        assert strategy["depth_appearance"] is True and strategy["depth_appearance_arm"] == "agreement"
        assert strategy["mode"] == mode
        env = run.run_environment(plan, row, tmp_path, tmp_path / "out", {"PRUNING_DEPTH_APPEARANCE": "1"})
        assert env["PRUNING_DEPTH_APPEARANCE"] == "agreement"
        assert not {"PRUNING_JAW_SELF_MASK", "PRUNING_CLOSURE_HOLD", "PRUNING_JAW_CASTS_SHADOW"} & set(env)
    plan = launcher.experiment_plan(targets, "evening", "raw", "baseline_depth_agreement")
    row = plan["runs"][0]
    agreement = {"enabled": True, "constants": registered_depth_appearance("agreement")}
    strict = {"enabled": True, "constants": registered_depth_appearance()}
    assert run.configuration_matches(_depth_report(agreement), row, plan)
    assert not run.configuration_matches(_depth_report(strict), row, plan)  # a strict capture is refused
    strict_plan = launcher.experiment_plan(targets, "evening", "raw", "baseline_depth_appearance")
    assert run.configuration_matches(_depth_report(strict), strict_plan["runs"][0], strict_plan)
    assert not run.configuration_matches(_depth_report(agreement), strict_plan["runs"][0], strict_plan)
    off = {**row, "strategy": {**row["strategy"], "depth_appearance": False}}
    assert run.run_environment(plan, off, tmp_path, tmp_path / "out", {})["PRUNING_DEPTH_APPEARANCE"] == "0"
    unknown = {**row, "strategy": {**row["strategy"], "depth_appearance_arm": "lenient"}}
    with pytest.raises(ValueError, match="depth_appearance_arm"):
        run.run_environment(plan, unknown, tmp_path, tmp_path / "out", {})


def test_agreement_registers_copy_their_sources_unchanged(scripts):
    launcher, _ = scripts
    evidence = Path(__file__).resolve().parents[1] / "docs/evidence"
    expected = {
        "14944": ("eval_targets_tree1_listed_2026-09-23.json", "baseline_depth_agreement"),
        "19444": ("eval_targets_planned_pose_2026-09-27.json", "planned_pose_depth_agreement"),
        "12142": ("eval_targets_tree0_2026-09-23.json", "tool_axis_standoff_depth_agreement"),
    }
    for name, (source, strategy) in expected.items():
        path = evidence / f"eval_targets_agreement_{name}_2026-10-03.json"
        targets, _ = launcher.load_targets(path)
        by_vertex = {t["component_first_vertex"]: t for t in json.loads((evidence / source).read_text())["targets"]}
        assert [t["component_first_vertex"] for t in targets] == [int(name)]
        assert targets[0] == by_vertex[int(name)]
        derived = json.loads(path.read_text())["derived_from"][0]
        assert derived["sha256"] == hashlib.sha256((evidence / source).read_bytes()).hexdigest()
        plan = launcher.experiment_plan(targets, "evening" if name == "14944" else "source", "raw", strategy)
        assert all(r["strategy"]["depth_appearance_arm"] == "agreement" for r in plan["runs"])


def test_depth_loop_registers_copy_their_sources_unchanged(scripts):
    launcher, _ = scripts
    evidence = Path(__file__).resolve().parents[1] / "docs/evidence"
    expected = {
        "tree1": ("eval_targets_tree1_listed_2026-09-23.json", [14944, 15004], "baseline_depth_appearance"),
        "15004": ("eval_targets_tree1_listed_2026-09-23.json", [15004], "baseline_depth_appearance"),
        "19444": ("eval_targets_planned_pose_2026-09-27.json", [19444], "planned_pose_depth_appearance"),
        "12142": ("eval_targets_tree0_2026-09-23.json", [12142], "tool_axis_standoff_depth_appearance"),
    }
    for name, (source, vertices, strategy) in expected.items():
        path = evidence / f"eval_targets_depth_loop_{name}_2026-10-01.json"
        targets, _ = launcher.load_targets(path)
        by_vertex = {t["component_first_vertex"]: t for t in json.loads((evidence / source).read_text())["targets"]}
        assert [t["component_first_vertex"] for t in targets] == vertices
        assert all(t == by_vertex[t["component_first_vertex"]] for t in targets)
        derived = json.loads(path.read_text())["derived_from"][0]
        assert derived["sha256"] == hashlib.sha256((evidence / source).read_bytes()).hexdigest()
        plan = launcher.experiment_plan(targets, "source", "raw", strategy)
        assert all(r["strategy"]["depth_appearance"] is True for r in plan["runs"])
    planned = launcher.experiment_plan(
        launcher.load_targets(evidence / "eval_targets_depth_loop_19444_2026-10-01.json")[0],
        "source",
        "raw",
        "planned_pose_depth_appearance",
    )
    assert planned["runs"][0]["strategy"]["planned_tool_quat_wxyz"] is not None


def _ros2_row(delay_steps, hold_after=None):
    return {
        "daylight": "source",
        "photometric_normalization": "raw",
        "target_tree_index": 1,
        "component_first_vertex": 14944,
        "strategy": {"name": "baseline", "mode": "straight", "standoff_m": 0.0, "max_step_m": 0.004},
        "ros2_loop": {"delay_steps": delay_steps, "operator_hold_after_cycles": hold_after},
    }


def test_ros2_loop_rows_turn_the_live_loop_on_and_name_their_delay(scripts, tmp_path):
    _, run = scripts
    plan = {"render_samples": 64, "overview_width": 1280, "frames": 200}
    env = run.run_environment(plan, _ros2_row(4), tmp_path, tmp_path / "out", {"PRUNING_ROS2_LOOP": "stale"})
    assert (env["PRUNING_ROS2_LOOP"], env["PRUNING_ROS2_DELAY_STEPS"]) == ("1", "4")
    without = {k: v for k, v in _ros2_row(0).items() if k != "ros2_loop"}
    assert "PRUNING_ROS2_LOOP" not in run.run_environment(plan, without, tmp_path, tmp_path / "p", {})
    assert run.run_label(3, _ros2_row(6)) == "run_03_source_tree1_v14944_baseline_ros2_delay6"
    assert run.run_label(12, _ros2_row(0, 60)).endswith("_ros2_delay0_panel_hold")


def test_ros2_loop_capture_must_show_the_loop_and_its_delay(scripts):
    _, run = scripts
    plan = {"frames": 200}

    def report(loop):
        return {
            "photometric_normalization": "raw",
            "frame_count": 200,
            "blender_scene": {"daylight": {"preset": "source"}, "target": {"id": "tree1_SPUR_component_14944"}},
            "approach_strategy": {"mode": "straight", "standoff_m": 0.0, "max_step_m": 0.004},
            **({"ros2_loop": loop} if loop is not None else {}),
        }

    # A live run's gate says which per-sensor ToF limit it decided with; a row that states none expects the default.
    first = {"initial_cycle": {"gate_decision": {"tof_sensor_missing_limit": 4}}}
    assert run.configuration_matches(report({"enabled": True, "delay_steps": 2, **first}), _ros2_row(2), plan) is True
    assert run.configuration_matches(report({"enabled": True, "delay_steps": 0, **first}), _ros2_row(2), plan) is False
    assert run.configuration_matches(report({"enabled": True, "delay_steps": 2}), _ros2_row(2), plan) is False
    assert run.configuration_matches(report(None), _ros2_row(0), plan) is False
    in_process = {k: v for k, v in _ros2_row(0).items() if k != "ros2_loop"}
    assert run.configuration_matches(report({"enabled": True, "delay_steps": 0, **first}), in_process, plan) is False
    # A run without the loop has no gate and shows no limit.
    assert run.configuration_matches(report(None), in_process, plan) is True


def test_ros2_live_loop_plans_stay_inside_the_approved_gpu_budget(monkeypatch):
    tools = Path(__file__).resolve().parents[1] / "tools"
    monkeypatch.syspath_prepend(str(tools))
    spec = importlib.util.spec_from_file_location("queue_ros2_live_loop", tools / "queue_ros2_live_loop.py")
    queue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(queue)
    smoke, sweep = queue.experiment_plan("smoke"), queue.experiment_plan("delay_sweep")
    # The user approved about 500 GPU-minutes on 2026-11-05; the time limits bound the worst case.
    assert smoke["maximum_gpu_minutes"] + sweep["maximum_gpu_minutes"] <= 500
    loops = [run["ros2_loop"] for run in sweep["runs"]]
    delays = [loop["delay_steps"] for loop in loops if loop["operator_hold_after_cycles"] is None]
    assert sorted(delays) == [0, 0, 0, 2, 2, 2, 4, 4, 4, 6, 6, 6]
    assert delays[:4] == [0, 2, 4, 6], "delays interleave so none runs at a different queue position"
    assert [run["ros2_loop"]["operator_hold_after_cycles"] for run in sweep["runs"]].count(60) == 1
    assert all(run["component_first_vertex"] == 14944 for run in sweep["runs"])
    assert all(run["strategy"]["name"] == "baseline" for run in sweep["runs"])


def test_long_episode_design_changes_only_the_episode_and_fits_the_approved_budget(monkeypatch):
    tools = Path(__file__).resolve().parents[1] / "tools"
    monkeypatch.syspath_prepend(str(tools))
    spec = importlib.util.spec_from_file_location("queue_ros2_live_loop_long", tools / "queue_ros2_live_loop.py")
    queue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(queue)
    plan, sweep = queue.experiment_plan("long_episode"), queue.experiment_plan("delay_sweep")
    # The user approved about 240 GPU-minutes for this on 2026-11-24.
    assert plan["maximum_gpu_minutes"] <= 240
    assert plan["frames"] == 300 and sweep["frames"] == 200
    # Like-for-like with November 5 (all A40), and a 300-frame run fits 40 minutes only on an A40.
    assert queue.design_settings("long_episode")["constraint"] == "a40"
    assert queue.design_settings("delay_sweep")["constraint"] == "a40|rtx8000"
    assert plan["protocol"] == "docs/EVAL_PROTOCOL_DELAY_EPISODE_2026-11-25.md"
    assert [run["ros2_loop"]["delay_steps"] for run in plan["runs"]] == [4, 6, 4, 6, 4, 6]
    assert all(run["ros2_loop"]["operator_hold_after_cycles"] is None for run in plan["runs"])
    keep = ("daylight", "photometric_normalization", "target_tree_index", "component_first_vertex", "strategy")
    assert all({k: run[k] for k in keep} == {k: sweep["runs"][0][k] for k in keep} for run in plan["runs"])
    assert {k: plan[k] for k in ("fps", "render_samples", "overview_width")} == {
        k: sweep[k] for k in ("fps", "render_samples", "overview_width")
    }


def _jaw_row(tree=1, vertex=14944, centre_max_mm=8.0):
    return {
        "daylight": "source",
        "photometric_normalization": "raw",
        "target_tree_index": tree,
        "component_first_vertex": vertex,
        "strategy": {
            "name": "baseline_ground",
            "mode": "straight",
            "standoff_m": 0.0,
            "max_step_m": 0.004,
            "tof_ground": True,
        },
        "ros2_loop": {
            "delay_steps": 0,
            "operator_hold_after_cycles": None,
            "jaw_reading": {"centre_max_mm": centre_max_mm},
        },
    }


def test_jaw_reading_rows_turn_the_sensor_on_and_state_the_limit(scripts, tmp_path):
    _, run = scripts
    plan = {"render_samples": 64, "overview_width": 1280, "frames": 200}
    stale = {"PRUNING_JAW_READING": "stale", "PRUNING_JAW_CENTRE_MAX_MM": "99"}
    env = run.run_environment(plan, _jaw_row(), tmp_path, tmp_path / "out", stale)
    assert (env["PRUNING_ROS2_LOOP"], env["PRUNING_JAW_READING"], env["PRUNING_JAW_CENTRE_MAX_MM"]) == ("1", "1", "8.0")
    assert env["PRUNING_TOF_GROUND"] == "1"
    assert (
        run.run_environment(plan, _jaw_row(centre_max_mm=6), tmp_path, tmp_path / "o", {})["PRUNING_JAW_CENTRE_MAX_MM"]
        == "6.0"
    )
    # A live-loop row that does not ask for the reading leaves both switches unset, whatever was inherited.
    plain = run.run_environment(plan, _ros2_row(0), tmp_path, tmp_path / "p", stale)
    assert "PRUNING_JAW_READING" not in plain and "PRUNING_JAW_CENTRE_MAX_MM" not in plain
    assert run.run_label(1, _jaw_row(0, 8235)) == "run_01_source_tree0_v8235_baseline_ground_ros2_delay0_jaw8mm"
    assert run.run_label(0, _ros2_row(0)) == "run_00_source_tree1_v14944_baseline_ros2_delay0"


def test_a_jaw_reading_capture_must_show_the_sensor_the_limit_and_the_gate_reading_it(scripts):
    _, run = scripts
    plan = {"frames": 200}

    def report(sensor=None, sent=None, decided=None, ground=True):
        loop = {"enabled": True, "delay_steps": 0, "config": {}}
        if sensor is not None:
            loop["jaw_range_sensor"] = sensor
        if sent is not None:
            loop["config"]["jaw_reading"] = sent
        # Every live run's gate names the per-sensor ToF limit it decided with; these rows state none.
        loop["initial_cycle"] = {"gate_decision": {"tof_sensor_missing_limit": 4}}
        if decided is not None:
            loop["initial_cycle"]["gate_decision"]["jaw_reading_enabled"] = decided
        scene = {"daylight": {"preset": "source"}, "target": {"id": "tree1_SPUR_component_14944"}}
        if ground:
            scene["tof_ground_mesh_paths"] = ["/World/Orchard/ground/ground_mesh"]
        return {
            "photometric_normalization": "raw",
            "frame_count": 200,
            "blender_scene": scene,
            "approach_strategy": {"mode": "straight", "standoff_m": 0.0, "max_step_m": 0.004},
            "ros2_loop": loop,
        }

    on = {"enabled": True, "centre_max_m": 0.008}
    assert run.configuration_matches(report(on, on, True), _jaw_row(), plan) is True
    # Each of the three records is needed: the recorder's sensor, the limits it sent, the gate's own word.
    assert run.configuration_matches(report(None, on, True), _jaw_row(), plan) is False
    assert run.configuration_matches(report(on, None, True), _jaw_row(), plan) is False
    assert run.configuration_matches(report(on, on, False), _jaw_row(), plan) is False
    assert run.configuration_matches(report(on, on, None), _jaw_row(), plan) is False
    # The limit must be the row's, in both records.
    six = {"enabled": True, "centre_max_m": 0.006}
    assert run.configuration_matches(report(six, on, True), _jaw_row(), plan) is False
    assert run.configuration_matches(report(on, six, True), _jaw_row(), plan) is False
    assert run.configuration_matches(report(six, six, True), _jaw_row(centre_max_mm=6.0), plan) is True
    # The ground relief is part of the row.
    assert run.configuration_matches(report(on, on, True, ground=False), _jaw_row(), plan) is False
    # And the other direction: a row that does not ask for the reading must not have run with any part of it.
    plain = {**_jaw_row(), "ros2_loop": {"delay_steps": 0, "operator_hold_after_cycles": None}}
    assert run.configuration_matches(report({"enabled": False}), plain, plan) is True
    assert run.configuration_matches(report(on, None, None), plain, plan) is False
    assert run.configuration_matches(report(None, on, None), plain, plan) is False
    assert run.configuration_matches(report(None, None, True), plain, plan) is False


def test_jaw_reading_designs_name_their_spurs_and_fit_the_approved_budget(monkeypatch):
    tools = Path(__file__).resolve().parents[1] / "tools"
    monkeypatch.syspath_prepend(str(tools))
    spec = importlib.util.spec_from_file_location("queue_ros2_live_loop_jaw", tools / "queue_ros2_live_loop.py")
    queue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(queue)
    smoke, plan = queue.experiment_plan("jaw_reading_smoke"), queue.experiment_plan("jaw_reading")
    # The user approved 150 GPU-minutes for this on 2026-12-25; the time limits bound the worst case, with
    # room left for one repeat of the smoke run.
    assert smoke["maximum_gpu_minutes"] * 2 + plan["maximum_gpu_minutes"] <= 150
    assert [(r["target_tree_index"], r["component_first_vertex"]) for r in plan["runs"]] == [(1, 14944), (0, 8235)]
    assert [(r["target_tree_index"], r["component_first_vertex"]) for r in smoke["runs"]] == [(1, 14884)]
    registered = {(r["target_tree_index"], r["component_first_vertex"]) for r in plan["runs"]}
    assert not registered & {(r["target_tree_index"], r["component_first_vertex"]) for r in smoke["runs"]}
    for run in smoke["runs"] + plan["runs"]:
        assert run["strategy"] == queue.BASELINE_GROUND and run["strategy"]["tof_ground"] is True
        assert run["ros2_loop"]["jaw_reading"] == {"centre_max_mm": 8.0}
        assert run["ros2_loop"]["delay_steps"] == 0 and run["ros2_loop"]["operator_hold_after_cycles"] is None
    assert plan["protocol"] == "docs/EVAL_PROTOCOL_JAW_READING_LIVE_2026-12-26.md"
    assert "not part of the registered result" in smoke["protocol"]
    # A40 only: an RTX 8000 renders about 1.8x slower, too close to the 35-minute limit for a registered run.
    assert plan["frames"] == 200
    assert queue.design_settings("jaw_reading")["constraint"] == "a40"
    assert queue.design_settings("jaw_reading_smoke")["constraint"] == "a40"
    assert queue.design_settings("delay_sweep")["constraint"] == "a40|rtx8000"
    # The earlier designs are unchanged: no row of theirs asks for the reading.
    for design in ("smoke", "delay_sweep", "long_episode"):
        assert all("jaw_reading" not in run["ros2_loop"] for run in queue.experiment_plan(design)["runs"])
    with pytest.raises(ValueError, match="Unknown design"):
        queue.experiment_plan("jaw_reading_everything")


def _option_row(extra, tree=1, vertex=14944):
    row = _jaw_row(tree, vertex)
    row["ros2_loop"].update({"answer_wait_s": 30.0, **extra})
    return row


def test_live_option_rows_state_the_limit_and_the_wait_and_name_what_they_change(scripts, tmp_path):
    _, run = scripts
    plan = {"render_samples": 64, "overview_width": 1280, "frames": 200}
    stale = {"PRUNING_TOF_SENSOR_MISSING_FRAMES": "9", "PRUNING_ROS2_WAIT_S": "999"}
    env = run.run_environment(plan, _option_row({"tof_sensor_missing_frames": 4}), tmp_path, tmp_path / "out", stale)
    assert (env["PRUNING_TOF_SENSOR_MISSING_FRAMES"], env["PRUNING_ROS2_WAIT_S"]) == ("4", "30.0")
    assert (env["PRUNING_JAW_READING"], env["PRUNING_TOF_GROUND"]) == ("1", "1")
    # The kill travels in the plan to the bring-up (hpc/slurm/ros2_live_loop.sbatch), not to the recorder.
    killed = run.run_environment(plan, _option_row({"gate_kill_after_decisions": 40}), tmp_path, tmp_path / "k", stale)
    assert "PRUNING_TOF_SENSOR_MISSING_FRAMES" not in killed and killed["PRUNING_ROS2_WAIT_S"] == "30.0"
    assert not any("KILL" in key for key in killed)
    # A row that states neither leaves both unset, whatever was inherited: the recorder's defaults apply.
    plain = run.run_environment(plan, _jaw_row(), tmp_path, tmp_path / "p", stale)
    assert "PRUNING_TOF_SENSOR_MISSING_FRAMES" not in plain and "PRUNING_ROS2_WAIT_S" not in plain
    assert run.run_label(0, _option_row({"tof_sensor_missing_frames": 4})) == (
        "run_00_source_tree1_v14944_baseline_ground_ros2_delay0_jaw8mm_tofeach4"
    )
    # 0 is a statement and travels like any other limit: the rule off, named in the label.
    off = _option_row({"tof_sensor_missing_frames": 0})
    assert run.run_environment(plan, off, tmp_path, tmp_path / "z", stale)["PRUNING_TOF_SENSOR_MISSING_FRAMES"] == "0"
    assert run.run_label(0, off).endswith("_jaw8mm_tofeach0")
    assert run.run_label(1, _option_row({"gate_kill_after_decisions": 40}, vertex=14884)) == (
        "run_01_source_tree1_v14884_baseline_ground_ros2_delay0_jaw8mm_gatekill40"
    )
    assert run.run_label(0, _jaw_row()) == "run_00_source_tree1_v14944_baseline_ground_ros2_delay0_jaw8mm"


def test_a_per_sensor_capture_must_show_the_limit_sent_and_the_gate_running_with_it(scripts):
    _, run = scripts
    plan = {"frames": 200}
    on = {"enabled": True, "centre_max_m": 0.008}

    def report(sent=None, decided="absent", wait=30.0):
        decision = {"jaw_reading_enabled": True}
        if decided != "absent":
            decision["tof_sensor_missing_limit"] = decided
        loop = {
            "enabled": True,
            "delay_steps": 0,
            "config": {"jaw_reading": on},
            "jaw_range_sensor": on,
            "initial_cycle": {"gate_decision": decision},
        }
        if sent is not None:
            loop["config"]["tof_sensor_missing_frames"] = sent
        if wait is not None:
            loop["answer_wait_s"] = wait
        scene = {"daylight": {"preset": "source"}, "target": {"id": "tree1_SPUR_component_14944"}}
        scene["tof_ground_mesh_paths"] = ["/World/Orchard/ground/ground_mesh"]
        return {
            "photometric_normalization": "raw",
            "frame_count": 200,
            "blender_scene": scene,
            "approach_strategy": {"mode": "straight", "standoff_m": 0.0, "max_step_m": 0.004},
            "ros2_loop": loop,
        }

    row = _option_row({"tof_sensor_missing_frames": 4})
    assert run.configuration_matches(report(4, 4), row, plan) is True
    # Both records are needed, at the row's limit: what was sent, and the gate's own first decision.
    assert run.configuration_matches(report(None, 4), row, plan) is False
    assert run.configuration_matches(report(4, 0), row, plan) is False
    assert run.configuration_matches(report(4), row, plan) is False
    assert run.configuration_matches(report(3, 3), row, plan) is False
    # The wait the row states is the wait the run had.
    assert run.configuration_matches(report(4, 4, wait=120.0), row, plan) is False
    assert run.configuration_matches(report(4, 4, wait=None), row, plan) is False
    # A row that states no limit sends none, and its gate must have decided with the gate's own default.
    assert run.GATE_TOF_SENSOR_MISSING_FRAMES_DEFAULT == 4
    killed = _option_row({"gate_kill_after_decisions": 40})
    assert run.configuration_matches(report(None, 4), killed, plan) is True
    assert run.configuration_matches(report(None, 0), killed, plan) is False
    assert run.configuration_matches(report(None, 3), killed, plan) is False
    assert run.configuration_matches(report(4, 4), killed, plan) is False
    # A gate built before the rule carries no limit in its decision: not the gate this code starts.
    assert run.configuration_matches(report(None), killed, plan) is False
    # 0 is a statement, the rule off, and both records must show it.
    off = _option_row({"tof_sensor_missing_frames": 0})
    assert run.configuration_matches(report(0, 0), off, plan) is True
    assert run.configuration_matches(report(None, 0), off, plan) is False
    assert run.configuration_matches(report(0, 4), off, plan) is False
    assert run.configuration_matches(report(None, 4), off, plan) is False
    # A row that states no wait accepts any: reports from before December 26 carry none.
    assert run.configuration_matches(report(None, 4, wait=None), _jaw_row(), plan) is True
    assert run.configuration_matches(report(None, 4, wait=120.0), _jaw_row(), plan) is True


def test_live_option_designs_change_one_thing_each_and_fit_the_approved_budget(monkeypatch):
    tools = Path(__file__).resolve().parents[1] / "tools"
    monkeypatch.syspath_prepend(str(tools))
    monkeypatch.syspath_prepend(str(tools.parent / "hpc/inner"))
    spec = importlib.util.spec_from_file_location("queue_ros2_live_loop_options", tools / "queue_ros2_live_loop.py")
    queue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(queue)
    smoke = queue.experiment_plan("live_options_smoke")
    rule, kill = queue.experiment_plan("tof_per_sensor"), queue.experiment_plan("gate_kill")
    # The user approved these two on 2026-12-26 at about 70 GPU-minutes each: a smoke run and one registered run
    # at 35 minutes. The time limits bound the worst case, and there is no room for a repeat.
    assert smoke["maximum_gpu_minutes"] + rule["maximum_gpu_minutes"] + kill["maximum_gpu_minutes"] == 140
    assert [len(plan["runs"]) for plan in (smoke, rule, kill)] == [2, 1, 1]
    spurs = [
        [(r["target_tree_index"], r["component_first_vertex"]) for r in plan["runs"]] for plan in (smoke, rule, kill)
    ]
    assert spurs == [[(1, 14884), (1, 14884)], [(1, 14944)], [(1, 14944)]]
    # Each row is the December 26 jaw-reading row with the wait stated and one thing added.
    base = queue.experiment_plan("jaw_reading")["runs"][0]
    for run, added in zip(
        smoke["runs"] + rule["runs"] + kill["runs"],
        (
            {"tof_sensor_missing_frames": 4},
            {"gate_kill_after_decisions": 40},
            {"tof_sensor_missing_frames": 4},
            {"gate_kill_after_decisions": 40},
        ),
        strict=True,
    ):
        assert run["strategy"] == base["strategy"] == queue.BASELINE_GROUND
        assert run["ros2_loop"] == {**base["ros2_loop"], "answer_wait_s": 30.0, **added}
    assert rule["protocol"] == "docs/EVAL_PROTOCOL_TOF_PER_SENSOR_LIVE_2026-12-26.md"
    assert kill["protocol"] == "docs/EVAL_PROTOCOL_GATE_KILL_LIVE_2026-12-26.md"
    assert "not part of the registered result" in smoke["protocol"]
    assert all(
        queue.design_settings(d)["constraint"] == "a40" for d in ("live_options_smoke", "tof_per_sensor", "gate_kill")
    )
    # The row's wait is the recorder's default, and the kill lands in the approach of both spurs (frames 0 to 67).
    bridge = importlib.util.spec_from_file_location(
        "ros2_loop_bridge_for_queue", tools.parent / "hpc/inner/ros2_loop_bridge.py"
    )
    module = importlib.util.module_from_spec(bridge)
    bridge.loader.exec_module(module)
    assert queue.ANSWER_WAIT_S == module.ANSWER_WAIT_S == 30.0
    assert 10 <= queue.GATE_KILL_AFTER_DECISIONS <= 60
    # The earlier designs are unchanged: none of their rows states a wait, a limit or a kill.
    for design in ("smoke", "delay_sweep", "long_episode", "jaw_reading_smoke", "jaw_reading"):
        for run in queue.experiment_plan(design)["runs"]:
            assert not {"answer_wait_s", "tof_sensor_missing_frames", "gate_kill_after_decisions"} & set(
                run["ros2_loop"]
            )


def test_the_recorder_states_the_per_sensor_limit_and_the_wait_it_ran_with():
    recorder = (Path(__file__).resolve().parents[1] / "hpc/inner/render_pruning_workflow.py").read_text()
    # The limit is read once with no default of its own, refused outside the ROS 2 loop, and sent whenever the run
    # states one. 0 is a statement, so the test is "is not None" and not truthiness.
    assert recorder.count('os.environ.get("PRUNING_TOF_SENSOR_MISSING_FRAMES")') == 1
    assert 'PRUNING_TOF_SENSOR_MISSING_FRAMES", "0"' not in recorder
    assert "PRUNING_TOF_SENSOR_MISSING_FRAMES needs PRUNING_ROS2_LOOP=1" in recorder
    sent = recorder.index('ros_config["tof_sensor_missing_frames"] = tof_sensor_missing_frames')
    assert recorder.rindex("if tof_sensor_missing_frames is not None:", 0, sent) > recorder.index("ros_config = {")
    assert "if tof_sensor_missing_frames:" not in recorder
    assert sent < recorder.index("ros_bridge.publish_config(ros_config)")
    # The wait comes from the bridge's constant unless the run's environment states one, and the report keeps it.
    assert 'float(os.environ.get("PRUNING_ROS2_WAIT_S", str(ANSWER_WAIT_S)))' in recorder
    assert '"answer_wait_s": answer_wait_s,' in recorder
    assert '"120"' not in recorder


LIVE_TRACKER_PAIR = ("planned_pose_jaw_hold_ground", "planned_pose_jaw_hold_ground_live_v1")


def test_the_live_tracker_comparison_differs_in_the_tracker_alone(tmp_path, scripts):
    launcher, run = scripts
    plain, repaired = ({k: v for k, v in launcher.STRATEGIES[n].items() if k != "name"} for n in LIVE_TRACKER_PAIR)
    assert repaired == {**plain, "tracker_repairs": "live_v1"}
    # The path check follows the same path for both.
    assert launcher.modelled_path(repaired) == launcher.modelled_path(plain) == "planned"
    targets = [
        {
            "target_tree_index": 0,
            "component_first_vertex": 21386,
            "planned_final_tool_quat_wxyz": [-0.4821, 0.0582, 0.6579, 0.5756],
        }
    ]
    environments = []
    for name in LIVE_TRACKER_PAIR:
        plan = launcher.add_recording_options(launcher.experiment_plan(targets, "source", "raw", name), 10, True)
        stale = {"PRUNING_TRACKER_REPAIRS": "other", "PRUNING_END_AFTER_FINAL_FRAMES": "3"}
        environments.append(run.run_environment(plan, plan["runs"][0], tmp_path, tmp_path / "out", stale))
    before, after = environments
    assert "PRUNING_TRACKER_REPAIRS" not in before
    assert after == {**before, "PRUNING_TRACKER_REPAIRS": "live_v1"}
    assert before["PRUNING_END_AFTER_FINAL_FRAMES"] == "10" and before["PRUNING_TIME_SECTIONS"] == "1"
    # A plan without the options says nothing about them, as every plan before December 28, 2026.
    quiet = launcher.add_recording_options(launcher.experiment_plan(targets, "source", "raw", LIVE_TRACKER_PAIR[0]))
    assert quiet == launcher.experiment_plan(targets, "source", "raw", LIVE_TRACKER_PAIR[0])
    env = run.run_environment(quiet, quiet["runs"][0], tmp_path, tmp_path / "out", stale)
    assert not {"PRUNING_END_AFTER_FINAL_FRAMES", "PRUNING_TIME_SECTIONS", "PRUNING_TRACKER_REPAIRS"} & set(env)
    for bad in (0, -1, 201, 2.5):
        with pytest.raises(ValueError):
            launcher.add_recording_options({"frames": 200}, bad)


def test_the_closing_point_arm_differs_in_the_end_of_the_approach_alone(tmp_path, scripts):
    launcher, run = scripts
    names = ("planned_pose_jaw_hold_ground", "planned_pose_jaw_hold_ground_middle")
    plain, middle = ({k: v for k, v in launcher.STRATEGIES[name].items() if k != "name"} for name in names)
    assert middle == {**plain, "closing_point": "middle"}
    # The path check followed another end, so it must not speak for this one.
    assert launcher.modelled_path(plain) == "planned" and launcher.modelled_path(middle) is None
    quat = [-0.4821, 0.0582, 0.6579, 0.5756]
    targets = [{"target_tree_index": 0, "component_first_vertex": 21386, "planned_final_tool_quat_wxyz": quat}]
    environments = []
    for name in names:
        plan = launcher.experiment_plan(targets, "source", "raw", name)
        stale = {"PRUNING_CLOSING_POINT": "other"}
        environments.append(run.run_environment(plan, plan["runs"][0], tmp_path, tmp_path / "out", stale))
    assert "PRUNING_CLOSING_POINT" not in environments[0]
    assert environments[1] == {**environments[0], "PRUNING_CLOSING_POINT": "middle"}


def test_a_run_must_show_the_closing_point_its_row_names(scripts):
    matches = scripts[1].closing_point_matches
    ran = {"final_live_vision": {"closing_point": {"name": "middle"}}}
    here, there = {"closing_point": {"name": "surface"}}, {"closing_point": {"name": "middle"}}
    assert matches({}, None) and matches(here, None)  # {}: a recording from before December 28, 2026
    assert matches({**there, **ran}, "middle")
    assert not matches({**there, **ran}, None) and not matches({**here, **ran}, None)
    for report in ({}, here, there, ran, {**here, **ran}):
        assert not matches(report, "middle")


def test_a_run_gets_and_must_show_the_image_fault_and_the_same_picture_rule_of_its_row(tmp_path, scripts):
    launcher, run = scripts
    quat = [-0.4821, 0.0582, 0.6579, 0.5756]
    targets = [{"target_tree_index": 0, "component_first_vertex": 21386, "planned_final_tool_quat_wxyz": quat}]
    plan = launcher.experiment_plan(targets, "source", "raw", "planned_pose_jaw_hold_ground")
    row = plan["runs"][0]
    stale = {"PRUNING_LATE_IMAGES": "delay:3:now", "PRUNING_SAME_PICTURE_IS_OLD": "1"}
    plain = run.run_environment(plan, row, tmp_path, tmp_path / "out", stale)
    assert not set(stale) & set(plain)
    asked = {"late_images": "stall:36:now", "same_picture_is_old": True}
    faulty = {**row, "strategy": {**row["strategy"], **asked}}
    assert run.run_environment(plan, faulty, tmp_path, tmp_path / "out", stale) == {
        **plain,
        "PRUNING_LATE_IMAGES": "stall:36:now",
        "PRUNING_SAME_PICTURE_IS_OLD": "1",
    }

    def report(fault=None, rule=False, ran=None):
        final = {"same_picture_is_old": {"enabled": True}} if (rule if ran is None else ran) else {}
        return {
            "late_images": {"fault": fault},
            "same_picture_is_old": {"enabled": rule},
            "final_live_vision": final,
        }

    stall = {"kind": "stall", "cycles": 36, "stamp": "now"}
    matches = run.late_images_match
    assert matches({}, {}) and matches(report(), {})  # {}: a recording from before December 28, 2026
    assert matches(report(stall, True), asked)
    assert matches(report(stall), {"late_images": "stall:36:now"})
    for shown in ({}, report(), report(stall), report(None, True), report({**stall, "stamp": "true"}, True)):
        assert not matches(shown, asked)
    assert not matches(report(stall, True, ran=False), asked)
    assert not matches(report(stall), {}) and not matches(report(None, True), {})


def test_a_run_must_show_the_repairs_its_row_names_and_the_length_its_plan_allows(scripts):
    from isaaclab_pruning.perception.jaw_self_mask import registered_closure_hold, registered_jaw_self_mask
    from isaaclab_pruning.perception.repair_sets import registered_repairs
    from isaaclab_pruning.sim.capture_end import capture_end

    launcher, run = scripts
    quat = [-0.4821, 0.0582, 0.6579, 0.5756]
    targets = [{"target_tree_index": 0, "component_first_vertex": 21386, "planned_final_tool_quat_wxyz": quat}]
    plans = [launcher.experiment_plan(targets, "source", "raw", name) for name in LIVE_TRACKER_PAIR]

    def report(block=None, ran=None, frames=200, end=None):
        jaw = {"enabled": True, "constants": registered_jaw_self_mask()}
        out = _jaw_hold_report(
            "tree0_SPUR_component_21386", quat, jaw, {"enabled": True, "thresholds": registered_closure_hold()}
        )
        out["blender_scene"]["tof_ground_mesh_paths"] = ["/World/Orchard/ground/ground_mesh"]
        out["frame_count"] = frames
        if block is not None:
            out["tracker_repairs"] = block
        if ran is not None:
            out["final_live_vision"] = {"tracker_repairs": ran}
        if end is not None:
            out["capture_end"] = end
        return json.loads(json.dumps(out))

    constants = registered_repairs("live_v1")
    on, off = {"enabled": True, "constants": constants}, {"enabled": False, "constants": None}
    matches = run.configuration_matches
    plain, repaired = (plan["runs"][0] for plan in plans)
    assert matches(report(), plain, plans[0]) and matches(report(off), plain, plans[0])
    assert matches(report(on, constants), repaired, plans[1])
    other = {**constants, "jaw_match_min_elements": 90}
    for block, ran in ((None, None), (off, None), (on, None), (on, other), ({**on, "constants": other}, constants)):
        assert not matches(report(block, ran), repaired, plans[1])
    # A row that names no repairs must not have run with them, whichever of the two records shows it.
    assert not matches(report(on, constants), plain, plans[0]) and not matches(report(off, constants), plain, plans[0])

    end = capture_end(60, 10, 200, 71, "stopped_failure")
    allowed = launcher.add_recording_options(dict(plans[0]), 10)
    assert matches(report(frames=71, end=end), plain, allowed)
    assert not matches(report(frames=71, end=end), plain, plans[0])  # the plan did not ask for it
    assert not matches(report(frames=71), plain, allowed)  # cut short without the option
    assert not matches(report(), plain, allowed)  # the option did not run
    assert not matches(report(frames=70, end=end), plain, allowed)


def test_a_planned_cut_whose_jaws_stand_in_other_wood_is_refused(scripts):
    """On the recorded cuts: 10 of 104 went through other wood, on two spurs, and this refuses exactly those two."""
    launcher, _ = scripts
    planned = launcher.STRATEGIES["planned_pose_jaw_hold_ground"]
    units = json.loads(launcher.PLANNED_POSES.read_text())["units"]
    measured = json.loads(launcher.JAW_ROOM.read_text())["summary"]["spurs_in_runs"]

    def spur(name, sign=1):
        tree, vertex = (int(part) for part in name.removeprefix("tree").split("_"))
        quat = [sign * value for value in units[name]["search"]["kept"][0]["quat_wxyz"]]
        return {"target_tree_index": tree, "component_first_vertex": vertex, "planned_final_tool_quat_wxyz": quat}

    closed = {name: row["runs_with_overlap"] > 0 for name, row in measured.items() if name in units}
    closed = {name: hit for name, hit in closed.items() if units[name].get("search", {}).get("kept")}
    assert len(closed) == 10 and sum(closed.values()) == 2
    for name, hit in closed.items():
        for sign in (1, -1):
            tight = launcher.refuse_jaws_that_do_not_fit([spur(name, sign)], planned, True)
            assert (bool(tight["tight"]), tight["not_checked"]) == (hit, [])
    with pytest.raises(ValueError, match=r"tree0 8175 \(-3 mm\).*--allow-tight-jaws"):
        launcher.refuse_jaws_that_do_not_fit([spur("tree1_15004"), spur("tree0_8175")], planned, False)


def test_a_cut_pose_nobody_measured_is_listed_and_not_refused(scripts):
    launcher, _ = scripts
    planned = launcher.STRATEGIES["planned_pose_jaw_hold_ground"]
    other_pose = {"target_tree_index": 0, "component_first_vertex": 8175, "planned_final_tool_quat_wxyz": [1, 0, 0, 0]}
    for target, strategy in (
        (other_pose, planned),
        ({**other_pose, "planned_final_tool_quat_wxyz": None}, planned),
        ({**other_pose, "component_first_vertex": 1}, planned),
        (other_pose, launcher.STRATEGIES["baseline_ground"]),
        (other_pose, None),
    ):
        record = launcher.refuse_jaws_that_do_not_fit([target], strategy, False)
        assert record["not_checked"] == [[0, target["component_first_vertex"]]] and record["tight"] == []


def _a_way(tmp_path, ends=("cut", "cut"), robot="light_frames_v1"):
    start, quat = [0.1, -1.0, 2.0, -1.0, -0.5, 0.2], [0.5, 0.5, 0.5, 0.5]
    way = {"target": "tree1_7", "open": {"joints_rad": start, "plan": {"quat_wxyz": quat, "standoff_m": 0.1}}}
    tried = [{"target": "tree1_7", "start": f"rehearsal{k}", "ends": end} for k, end in enumerate(ends)]
    # How the way did with the errors it is judged with is no part of the trial.
    tried.append({"target": "tree1_7", "start": "draw0", "ends": "touched"})
    (tmp_path / "ways.json").write_text(json.dumps({"rows": [way]}))
    (tmp_path / "tried.json").write_text(json.dumps({"robot": robot, "rows": tried}))
    target = {
        "target_tree_index": 1,
        "component_first_vertex": 7,
        "planned_final_tool_quat_wxyz": quat,
        "planned_standoff_m": 0.1,
        "chosen_start": {"joints_rad": start, "map_error_m": [0.01, 0.0, -0.01]},
    }
    return target, {"ways_path": tmp_path / "ways.json", "tried_path": tmp_path / "tried.json"}


def test_a_run_from_a_chosen_start_needs_a_way_that_passed_its_trial(tmp_path, monkeypatch, scripts):
    sweep, _ = scripts
    strategy, robot = sweep.STRATEGIES["planned_pose_jaw_hold_ground"], "light_frames_v1"
    target, files = _a_way(tmp_path)
    monkeypatch.setattr(sweep, "CHOSEN_START_PROTOCOL", None)
    with pytest.raises(ValueError, match="no protocol"):
        sweep.ways_that_passed([target], strategy, robot, **files)
    monkeypatch.setattr(sweep, "CHOSEN_START_PROTOCOL", "docs/its_protocol.md")
    assert sweep.ways_that_passed([target], strategy, robot, **files)["targets"] == [
        {"target": "tree1_7", "trial": ["cut", "cut"]}
    ]
    elsewhere = {**target, "chosen_start": {**target["chosen_start"], "joints_rad": [0.0] * 6}}
    for wrong, words in (
        (elsewhere, "not the way"),
        ({**target, "planned_standoff_m": 0.06}, "not the way"),
        ({**target, "component_first_vertex": 8}, "not the way"),
        ({key: value for key, value in target.items() if key != "chosen_start"}, "not both"),
    ):
        with pytest.raises(ValueError, match=words):
            sweep.ways_that_passed([wrong], strategy, robot, **files)
    with pytest.raises(ValueError, match="planned approach"):
        sweep.ways_that_passed([target], sweep.STRATEGIES["baseline_ground"], robot, **files)
    with pytest.raises(ValueError, match="tried with the robot"):
        sweep.ways_that_passed([target], strategy, None, **files)
    for ends in (("cut", "stopped"), ()):
        target, files = _a_way(tmp_path, ends)
        with pytest.raises(ValueError, match="did not pass its trial"):
            sweep.ways_that_passed([target], strategy, robot, **files)


def test_a_plan_row_carries_the_chosen_start_and_the_capture_must_show_it(tmp_path, monkeypatch, scripts):
    sweep, runner = scripts
    target, _ = _a_way(tmp_path)
    robot = {"name": "light_frames_v1", "asset_id": "x"}
    monkeypatch.setattr(sweep, "CHOSEN_START_PROTOCOL", "docs/its_protocol.md")
    plan = sweep.experiment_plan([target], strategy="planned_pose_jaw_hold_ground", robot=robot)
    row = plan["runs"][0]
    assert plan["protocol"] == "docs/its_protocol.md"
    assert (
        row["strategy"]["standoff_m"] == 0.1 and sweep.STRATEGIES["planned_pose_jaw_hold_ground"]["standoff_m"] == 0.06
    )
    env = runner.run_environment(plan, row, tmp_path, tmp_path / "out", {})
    assert env["PRUNING_STANDOFF_M"] == "0.1"
    assert [float(v) for v in env["PRUNING_START_JOINTS_RAD"].split(",")] == target["chosen_start"]["joints_rad"]
    assert [float(v) for v in env["PRUNING_MAP_ERROR_M"].split(",")] == target["chosen_start"]["map_error_m"]

    wanted = row["chosen_start"]
    shown = {
        "chosen_start": {
            "joints_asked_rad": wanted["joints_rad"],
            "map_error_m": wanted["map_error_m"],
            "weight_carried": True,
        },
        "map_seed": {"pixel_xy": [1, 2]},
    }
    assert runner.chosen_start_matches(shown, wanted) and runner.chosen_start_matches({}, None)
    assert not runner.chosen_start_matches(shown, None) and not runner.chosen_start_matches({}, wanted)
    assert not runner.chosen_start_matches({"chosen_start": shown["chosen_start"]}, wanted)  # began at the true place
    other = {**shown["chosen_start"], "map_error_m": [0.0, 0.0, 0.0]}
    assert not runner.chosen_start_matches({**shown, "chosen_start": other}, wanted)
