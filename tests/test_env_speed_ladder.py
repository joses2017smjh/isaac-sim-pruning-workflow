"""The speed ladder of the training environment: one allocation, one process per rung, nothing trained."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def tools(monkeypatch):
    directory = ROOT / "tools"
    monkeypatch.syspath_prepend(str(directory))
    loaded = {}
    for name in (
        "queue_vision_robustness",
        "run_vision_experiment",
        "run_preview_sweep",
        "run_env_speed_ladder",
        "queue_env_speed",
    ):
        spec = importlib.util.spec_from_file_location(name, directory / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        loaded[name] = module
    return loaded


def _batch(tmp_path, tools, copies=(1, 4, 16)):
    batch = tmp_path / "batch"
    (batch / "code").mkdir(parents=True)
    (batch / "code/runner.py").write_text("original")
    digest = hashlib.sha256(b"original").hexdigest()
    plan = tools["queue_env_speed"].speed_plan(copies)
    plan.update(
        code_revision="test-revision",
        source_sha256={"runner.py": digest},
        external_assets_sha256={str(batch / "code/runner.py"): digest},
    )
    (batch / "plan.json").write_text(json.dumps(plan))
    return batch


class Clock:
    def __init__(self):
        self.now = 5000.0

    def __call__(self):
        return self.now


def _runner(clock, fail_copies=(), seconds=100.0, seen=None):
    def run(command, env, timeout_s, log_path):
        if seen is not None:
            seen.append((env["PRUNING_SPEED_SCENE"], int(env["PRUNING_SPEED_COPIES"]), timeout_s))
        clock.now += seconds
        copies, scene = int(env["PRUNING_SPEED_COPIES"]), env["PRUNING_SPEED_SCENE"]
        failed = scene == "tree" and copies in fail_copies
        report = {"ok": not failed, "phase": "construct" if failed else "done"}
        if failed:
            report["error"] = "RuntimeError('no')"
        else:
            report["timed"] = {"environment_steps_per_s": 50.0 * copies, "control_steps_per_s": 50.0}
            report["construct_s"] = 3.0
        Path(env["BENCH_OUT"]).write_text(json.dumps(report))
        return (1 if failed else 0), False

    return run


def test_the_ladder_starts_at_one_copy_and_climbs_to_the_protocols_number(tools):
    plan = tools["queue_env_speed"].speed_plan()
    assert [rung["copies"] for rung in plan["env_speed"]["rungs"]] == [1, 4, 16, 64, 256, 1024]
    assert {rung["scene"] for rung in plan["env_speed"]["rungs"]} == {"tree"}
    assert plan["env_speed"]["control"] == {"scene": "wall", "copies": 1}
    assert plan["maximum_gpu_minutes"] == 35 and plan["env_speed"]["array"] is False
    for bad in ([4, 16], [1, 16, 4], [1, 4, 4], []):
        with pytest.raises(ValueError, match="one copy"):
            tools["queue_env_speed"].speed_plan(bad)


def test_a_rung_inherits_nothing_that_could_steer_it(tmp_path, tools):
    ladder = tools["run_env_speed_ladder"]
    plan = tools["queue_env_speed"].speed_plan((1, 4))
    env = ladder.rung_environment(
        plan,
        {"scene": "tree", "copies": 4},
        tmp_path,
        tmp_path / "out",
        {"PRUNING_SPEED_COPIES": "9", "PRUNING_RENDER_DIR": "x", "BENCH_OUT": "y", "PATH": "/bin"},
    )
    assert env == {
        "PATH": "/bin",
        "PRUNING_ROOT": str(tmp_path / "code"),
        "PRUNING_SPEED_COPIES": "4",
        "PRUNING_SPEED_SCENE": "tree",
        "PRUNING_SPEED_WINDOW_S": "40.0",
        "BENCH_OUT": str(tmp_path / "out/report.json"),
    }


def test_a_complete_climb_runs_every_rung_once_and_no_control(tmp_path, monkeypatch, tools):
    ladder = tools["run_env_speed_ladder"]
    monkeypatch.setattr(ladder, "verify_assets", lambda inventory: None)
    batch, clock, seen = _batch(tmp_path, tools), Clock(), []
    document = ladder.climb(batch, clock.now + 2100.0, clock=clock, run=_runner(clock, seen=seen), environment={})
    assert [(scene, copies) for scene, copies, _ in seen] == [("tree", 1), ("tree", 4), ("tree", 16)]
    assert document["stopped"] == {"reason": "ladder_complete"}
    assert [rung["environment_steps_per_s"] for rung in document["rungs"]] == [50.0, 200.0, 800.0]
    assert all(rung["ok"] and rung["role"] == "ladder" for rung in document["rungs"])
    assert json.loads((batch / ladder.RESULTS_NAME).read_text()) == document
    with pytest.raises(FileExistsError):
        ladder.climb(batch, clock.now + 2100.0, clock=clock, run=_runner(clock), environment={})


def test_the_climb_stops_at_the_first_rung_that_fails_and_keeps_its_error(tmp_path, monkeypatch, tools):
    ladder = tools["run_env_speed_ladder"]
    monkeypatch.setattr(ladder, "verify_assets", lambda inventory: None)
    batch, clock, seen = _batch(tmp_path, tools), Clock(), []
    document = ladder.climb(
        batch, clock.now + 2100.0, clock=clock, run=_runner(clock, fail_copies=(4,), seen=seen), environment={}
    )
    assert [(scene, copies) for scene, copies, _ in seen] == [("tree", 1), ("tree", 4)]
    assert document["stopped"] == {"reason": "rung_failed", "at": "rung_01_tree_4"}
    failed = document["rungs"][1]
    assert failed["ok"] is False and failed["phase"] == "construct" and failed["error"] == "RuntimeError('no')"


def test_only_a_failed_first_rung_brings_in_the_control(tmp_path, monkeypatch, tools):
    ladder = tools["run_env_speed_ladder"]
    monkeypatch.setattr(ladder, "verify_assets", lambda inventory: None)
    batch, clock, seen = _batch(tmp_path, tools), Clock(), []
    document = ladder.climb(
        batch, clock.now + 2100.0, clock=clock, run=_runner(clock, fail_copies=(1,), seen=seen), environment={}
    )
    assert [(scene, copies) for scene, copies, _ in seen] == [("tree", 1), ("wall", 1)]
    assert [rung["role"] for rung in document["rungs"]] == ["ladder", "control"]
    assert document["rungs"][1]["ok"] is True and document["rungs"][1]["output"] == "rungs/rung_03_wall_1"
    assert document["stopped"] == {"reason": "rung_failed", "at": "rung_00_tree_1"}


def test_no_rung_starts_with_under_two_minutes_left_and_none_outlasts_the_allocation(tmp_path, monkeypatch, tools):
    ladder = tools["run_env_speed_ladder"]
    monkeypatch.setattr(ladder, "verify_assets", lambda inventory: None)
    batch, clock, seen = _batch(tmp_path, tools), Clock(), []
    # 75 s are kept back, so 500 s are left for the climb; each rung takes 200 s.
    document = ladder.climb(
        batch, clock.now + 575.0, clock=clock, run=_runner(clock, seconds=200.0, seen=seen), environment={}
    )
    assert [timeout for _, _, timeout in seen] == pytest.approx([500.0, 300.0])
    assert document["stopped"]["reason"] == "time" and document["stopped"]["before"] == "rung_02_tree_16"
    assert document["stopped"]["left_s"] == pytest.approx(100.0)


def test_a_rung_that_times_out_or_leaves_no_report_counts_as_failed(tmp_path, monkeypatch, tools):
    ladder = tools["run_env_speed_ladder"]
    monkeypatch.setattr(ladder, "verify_assets", lambda inventory: None)
    batch, clock = _batch(tmp_path, tools), Clock()

    def run(command, env, timeout_s, log_path):
        clock.now += 10.0
        if env["PRUNING_SPEED_SCENE"] == "tree":
            Path(env["BENCH_OUT"]).write_text(json.dumps({"ok": True, "phase": "done"}))
            return -9, True
        return 1, False

    document = ladder.climb(batch, clock.now + 2100.0, clock=clock, run=run, environment={})
    assert [(rung["role"], rung["ok"], rung["timed_out"]) for rung in document["rungs"]] == [
        ("ladder", False, True),
        ("control", False, False),
    ]


def test_the_ladder_is_submitted_as_one_job_and_never_as_an_array(tmp_path, monkeypatch, tools):
    queue, base = tools["queue_env_speed"], tools["queue_vision_robustness"]
    commands = []

    def fake_freeze(root, destination, revision):
        (destination / "artifacts/trees").mkdir(parents=True)
        (destination / queue.TREE_USD).write_text("tree")
        return {name: "0" * 64 for name in queue.REQUIRED}

    monkeypatch.setattr(base, "_git", lambda root, *args: b"" if args[0] == "diff" else b"abc123\n")
    monkeypatch.setattr(base, "freeze_source", fake_freeze)
    monkeypatch.setattr(queue, "inventory_assets", lambda code: {})
    monkeypatch.setattr(queue.subprocess, "check_output", lambda *a, **k: b"")

    def fake_run(command, **kwargs):
        commands.append(command)
        return type("Done", (), {"returncode": 0, "stdout": "777\n", "stderr": ""})()

    monkeypatch.setattr(queue.subprocess, "run", fake_run)
    monkeypatch.setenv("USER", "tester")
    result = queue.queue_ladder(tmp_path, "speed-1")
    (command,) = commands
    assert "--array" not in command and command[command.index("--time") + 1] == "00:35:00"
    assert command[-2].endswith("artifacts/env_speed/speed-1/code/hpc/slurm/env_speed.sbatch")
    assert result["job_id"] == "777"
    plan = json.loads((tmp_path / "artifacts/env_speed/speed-1/plan.json").read_text())
    (tree,) = plan["external_assets_sha256"]
    assert tree.endswith(queue.TREE_USD) and plan["external_assets_sha256"][tree] == hashlib.sha256(b"tree").hexdigest()
    with pytest.raises(ValueError, match="time limit"):
        queue.queue_ladder(tmp_path, "speed-2", placement={"minutes_per_task": 60})
    with pytest.raises(FileExistsError):
        queue.queue_ladder(tmp_path, "speed-1")
    assert len(commands) == 1


def test_the_job_script_and_the_timing_script_keep_their_promises():
    script = (ROOT / "hpc/slurm/env_speed.sbatch").read_text()
    assert "#SBATCH --time=00:35:00" in script and "#SBATCH --array" not in script
    assert 'if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]' in script
    forwarded = script.split('BHL_FORWARD_VARS="', 1)[1].split('"', 1)[0].split()
    assert {"PRUNING_ROOT", "PRUNING_BATCH_DIR", "ENV_SPEED_END_UNIX", "ENV_SPEED_GPU"} <= set(forwarded)
    source = (ROOT / "hpc/inner/measure_env_speed.py").read_text()
    # Nothing is learned or kept: no trainer is constructed and nothing is saved.
    for forbidden in ("torch.save", "OnPolicyRunner", ".learn(", "optimizer"):
        assert forbidden not in source
    # The clock is read only after queued GPU work has finished, at both ends of the window.
    start = source.index("clock_start = time.perf_counter()")
    end = source.index("wall_s = time.perf_counter() - clock_start")
    assert source.rindex("_synchronize()", 0, start) > source.index('report["phase"] = "timed"')
    assert source.rindex("_synchronize()", 0, end) > start
    # The report is written before the environment is closed, and a failure keeps its traceback.
    assert source.index('report["ok"] = True') < source.index("env.close()")
    assert 'report["traceback"] = traceback.format_exc()' in source
    # tools/train.py still refuses: the speed ladder does not make it a trainer.
    assert "PPO runner is not implemented" in (ROOT / "tools/train.py").read_text()


def _ladder_results(tmp_path, finished, failed=()):
    rungs = [{"role": "ladder", "scene": "tree", "copies": count, "ok": True} for count in finished]
    rungs += [{"role": "ladder", "scene": "tree", "copies": count, "ok": False} for count in failed]
    path = tmp_path / "env_speed_results.json"
    path.write_text(json.dumps({"job_id": "555", "code_revision": "abc", "rungs": rungs}))
    return path


def test_the_runner_is_timed_at_one_copy_the_largest_that_finished_and_the_one_below(tmp_path, tools):
    queue = tools["queue_env_speed"]

    def chosen(finished, failed=()):
        return queue.runner_copies(json.loads(_ladder_results(tmp_path, finished, failed).read_text()))

    assert chosen([1, 4, 16, 64, 256, 1024]) == [1, 1024, 256]
    assert chosen([1, 4, 16], failed=[64]) == [1, 16, 4]
    assert chosen([1, 4]) == [1, 4]
    assert chosen([1], failed=[4]) == [1]
    # Nothing to time the runner on: no plan, so no job.
    with pytest.raises(ValueError, match="allocation stays unused"):
        chosen([], failed=[1])
    # The control rung is the wall scene. It finishing does not stand in for the task's scene.
    control = {"rungs": [{"role": "control", "scene": "wall", "copies": 1, "ok": True}]}
    with pytest.raises(ValueError, match="allocation stays unused"):
        queue.runner_copies(control)


def test_the_runner_plan_holds_first_then_times_and_has_no_control(tmp_path, tools):
    queue = tools["queue_env_speed"]
    path = _ladder_results(tmp_path, [1, 4, 16, 64], failed=[256])
    plan = queue.runner_plan(path)
    rules = plan["env_speed"]
    assert rules["rungs"] == [
        {"scene": "tree", "copies": 1, "hold_steps": 120, "iterations": 3},
        {"scene": "tree", "copies": 64, "hold_steps": 60, "iterations": 10},
        {"scene": "tree", "copies": 16, "hold_steps": 60, "iterations": 10},
    ]
    assert rules["inner"] == "hpc/inner/measure_runner_speed.sh" and rules["control"] is None
    # A ceiling for one rung, not a budget for three: the driver gives no rung longer than the time left.
    assert rules["rung_timeout_s"] == 900.0 and queue.speed_plan()["env_speed"]["rung_timeout_s"] == 540.0
    assert "window_s" not in rules and plan["maximum_gpu_minutes"] == 35 and rules["array"] is False
    assert "PPO updates ran" in rules["label"] and "nothing is kept" in rules["label"]
    assert rules["ladder"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert rules["ladder"]["finished_copies"] == [1, 4, 16, 64] and rules["ladder"]["job_id"] == "555"
    assert rules["copies_rule"].startswith("One copy first.")
    assert set(queue.RUNNER_REQUIRED) > set(queue.REQUIRED)


def test_a_runner_rung_is_handed_its_hold_and_its_iterations(tmp_path, monkeypatch, tools):
    ladder, queue = tools["run_env_speed_ladder"], tools["queue_env_speed"]
    monkeypatch.setattr(ladder, "verify_assets", lambda inventory: None)
    batch = tmp_path / "batch"
    (batch / "code").mkdir(parents=True)
    (batch / "code/runner.py").write_text("original")
    digest = hashlib.sha256(b"original").hexdigest()
    plan = queue.runner_plan(_ladder_results(tmp_path, [1, 4]))
    plan.update(
        code_revision="test-revision",
        source_sha256={"runner.py": digest},
        external_assets_sha256={str(batch / "code/runner.py"): digest},
    )
    (batch / "plan.json").write_text(json.dumps(plan))
    clock, calls = Clock(), []

    def run(command, env, timeout_s, log_path):
        calls.append((command, dict(env)))
        clock.now += 100.0
        copies = int(env["PRUNING_SPEED_COPIES"])
        report = {
            "ok": True,
            "phase": "done",
            "construct_s": 3.0,
            "hold": {"within_bounds": True, "largest_moved_m": 0.0004, "largest_turned_deg": 0.1},
            "timed": {
                "environment_steps_per_s": 30.0 * copies,
                "control_steps_per_s": 30.0,
                "episodes_ended": 2,
                "control_steps": 96,
            },
        }
        Path(env["BENCH_OUT"]).write_text(json.dumps(report))
        return 0, False

    document = ladder.climb(
        batch, clock.now + 2100.0, clock=clock, run=run, environment={"PRUNING_SPEED_WINDOW_S": "9"}
    )
    assert [command[-1] for command, _ in calls] == [str(batch / "code/hpc/inner/measure_runner_speed.sh")] * 2
    first, second = (env for _, env in calls)
    assert (first["PRUNING_SPEED_COPIES"], first["PRUNING_SPEED_HOLD_STEPS"], first["PRUNING_SPEED_ITERATIONS"]) == (
        "1",
        "120",
        "3",
    )
    assert (second["PRUNING_SPEED_COPIES"], second["PRUNING_SPEED_HOLD_STEPS"], second["PRUNING_SPEED_ITERATIONS"]) == (
        "4",
        "60",
        "10",
    )
    assert "PRUNING_SPEED_WINDOW_S" not in first  # the runner's timing has no window, and inherits none
    assert document["label"].startswith("Timing of rsl_rl's collect-and-update loop")
    assert document["stopped"] == {"reason": "ladder_complete"}
    rung = document["rungs"][1]
    assert (rung["hold_within_bounds"], rung["hold_largest_moved_m"], rung["episodes_ended"]) == (True, 0.0004, 2)
    assert rung["timed_control_steps"] == 96 and rung["environment_steps_per_s"] == 120.0


def test_a_failed_first_runner_rung_stops_the_job_with_no_control_and_no_other_script_runs(
    tmp_path, monkeypatch, tools
):
    ladder, queue = tools["run_env_speed_ladder"], tools["queue_env_speed"]
    monkeypatch.setattr(ladder, "verify_assets", lambda inventory: None)

    def batch_with(name, change):
        batch = tmp_path / name
        (batch / "code").mkdir(parents=True)
        (batch / "code/runner.py").write_text("original")
        digest = hashlib.sha256(b"original").hexdigest()
        plan = queue.runner_plan(_ladder_results(tmp_path, [1, 4]))
        plan.update(
            code_revision="test-revision",
            source_sha256={"runner.py": digest},
            external_assets_sha256={str(batch / "code/runner.py"): digest},
        )
        change(plan)
        (batch / "plan.json").write_text(json.dumps(plan))
        return batch

    clock, seen = Clock(), []

    def failing(command, env, timeout_s, log_path):
        seen.append(int(env["PRUNING_SPEED_COPIES"]))
        clock.now += 50.0
        Path(env["BENCH_OUT"]).write_text(json.dumps({"ok": False, "phase": "hold", "error": "RuntimeError('no')"}))
        return 1, False

    document = ladder.climb(
        batch_with("a", lambda plan: None), clock.now + 2100.0, clock=clock, run=failing, environment={}
    )
    assert seen == [1] and [rung["role"] for rung in document["rungs"]] == ["ladder"]
    assert document["stopped"] == {"reason": "rung_failed", "at": "rung_00_tree_1"}
    assert document["rungs"][0]["phase"] == "hold"
    other = batch_with("b", lambda plan: plan["env_speed"].update(inner="tools/train.py"))
    with pytest.raises(ValueError, match="a rung runs one of"):
        ladder.climb(other, clock.now + 2100.0, clock=clock, run=failing, environment={})


def test_the_runner_timing_script_keeps_its_promises():
    source = (ROOT / "hpc/inner/measure_runner_speed.py").read_text()
    # The hold is measured and written down before any learning step.
    hold, timing = (
        source.index('report["hold"] = hold_check('),
        source.index('report["iterations"] = timed_iterations('),
    )
    assert hold < source.index("_flush()", hold) < timing
    # Nothing is kept: the script saves nothing and gives the runner no log directory.
    for forbidden in ("torch.save", ".save(", "log_dir", "load("):
        assert forbidden not in source
    assert "PPO updates ran; nothing is" in source
    # A figure that is not a number cannot lose the report.
    assert "_writable(report)" in source and 'report["traceback"] = traceback.format_exc()' in source
    assert source.index('report["ok"] = bool(finished)') < source.index("env.close()")
    module = (ROOT / "source/isaaclab_pruning/isaaclab_pruning/policies/rsl_rl_runner.py").read_text()
    # The clock of the iterations is read only after queued GPU work, at both ends.
    start = module.index("clock_start = time.perf_counter()")
    end = module.index("wall_s = time.perf_counter() - clock_start")
    assert module.rindex("synchronize()", 0, start) > module.index("def timed_iterations(")
    assert start < module.rindex("synchronize()", 0, end)
    wrapper = (ROOT / "hpc/inner/measure_runner_speed.sh").read_text()
    assert wrapper.rstrip().endswith('exec "$PY" "$PRUNING_ROOT/hpc/inner/measure_runner_speed.py"')
    assert "PPO runner is not implemented" in (ROOT / "tools/train.py").read_text()


def test_the_step_response_plan_climbs_from_one_copy_and_runs_its_own_script(tools):
    queue = tools["queue_env_speed"]
    plan = queue.step_response_plan()
    rules = plan["env_speed"]
    assert rules["rungs"] == [
        {"scene": "tree", "copies": 1, "leg_steps": 30, "stop_steps": 60, "iterations": 3},
        {"scene": "tree", "copies": 16, "leg_steps": 30, "stop_steps": 60, "iterations": 10},
        {"scene": "tree", "copies": 64, "leg_steps": 30, "stop_steps": 60, "iterations": 10},
        {"scene": "tree", "copies": 256, "leg_steps": 30, "stop_steps": 60, "iterations": 10},
    ]
    # No rung samples its own build: an earlier profiler most likely crashed the first of these jobs.
    assert not any("profile_build" in rung for rung in rules["rungs"])
    assert rules["inner"] == "hpc/inner/measure_step_response.sh" and rules["control"] is None
    assert rules["inner"] in tools["run_env_speed_ladder"].INNER
    assert rules["rung_timeout_s"] == 900.0 and plan["maximum_gpu_minutes"] == 35 and rules["array"] is False
    assert plan["protocol"] == "docs/MEASUREMENT_STEP_VERSIONS_2026-12-27.md" and (ROOT / plan["protocol"]).is_file()
    assert "Nothing is kept" in plan["scope"]
    for name in queue.STEP_REQUIRED:
        assert (ROOT / name).is_file(), name
    assert set(queue.RUNNER_REQUIRED) < set(queue.STEP_REQUIRED)


def test_a_step_response_rung_is_handed_its_legs_and_a_part_that_raised_does_not_stop_the_climb(
    tmp_path, monkeypatch, tools
):
    ladder, queue = tools["run_env_speed_ladder"], tools["queue_env_speed"]
    monkeypatch.setattr(ladder, "verify_assets", lambda inventory: None)
    batch = tmp_path / "batch"
    (batch / "code").mkdir(parents=True)
    (batch / "code/runner.py").write_text("original")
    digest = hashlib.sha256(b"original").hexdigest()
    plan = queue.step_response_plan()
    plan.update(
        code_revision="test-revision",
        source_sha256={"runner.py": digest},
        external_assets_sha256={str(batch / "code/runner.py"): digest},
    )
    (batch / "plan.json").write_text(json.dumps(plan))
    clock, calls = Clock(), []

    def run(command, env, timeout_s, log_path):
        calls.append((command, dict(env)))
        clock.now += 100.0
        copies = int(env["PRUNING_SPEED_COPIES"])
        report = {"ok": True, "phase": "done", "construct_s": 3.0, "soft_failures": [], "build_profile": {"samples": 3}}
        if copies == 16:
            # One part raised; the process still reached its end, so the climb goes on.
            report["soft_failures"] = ["step_response"]
            report["errors"] = {"step_response": {"error": "RuntimeError('no')"}}
        else:
            report["step_response"] = {
                "applied_in_every_copy": True,
                "orientation_held": True,
                "ratio_net_out_all_commanded": {"median": 0.8},
            }
            report["step_response_held"] = {
                "applied_in_every_copy": False,
                "orientation_held": True,
                "ratio_net_out_all_commanded": {"median": 0.9},
            }
            report["iterations_held"] = {"motion": {"along_ratio_median_iteration": 0.2}}
        if copies == 64:
            # The iterations raised: no timing and no motion in the report. The rung still finished.
            report["soft_failures"] = ["iterations"]
            report["errors"] = {"iterations": {"error": "RuntimeError('no')"}}
        else:
            report["iterations"] = {"motion": {"along_ratio_median_iteration": 0.4}}
            report["timed"] = {
                "environment_steps_per_s": 25.0 * copies,
                "control_steps_per_s": 25.0,
                "episodes_ended": 0,
            }
        Path(env["BENCH_OUT"]).write_text(json.dumps(report))
        return 0, False

    document = ladder.climb(
        batch, clock.now + 2100.0, clock=clock, run=run, environment={"PRUNING_SPEED_LEG_STEPS": "9"}
    )
    assert [command[-1] for command, _ in calls] == [str(batch / "code/hpc/inner/measure_step_response.sh")] * 4
    assert [env["PRUNING_SPEED_COPIES"] for _, env in calls] == ["1", "16", "64", "256"]
    assert {env["PRUNING_SPEED_LEG_STEPS"] for _, env in calls} == {"30"}  # the plan's, never an inherited one
    assert {env["PRUNING_SPEED_STOP_STEPS"] for _, env in calls} == {"60"}
    assert all("PRUNING_SPEED_PROFILE_BUILD" not in env for _, env in calls)
    assert [env["PRUNING_SPEED_ITERATIONS"] for _, env in calls] == ["3", "10", "10", "10"]
    assert all("PRUNING_SPEED_HOLD_STEPS" not in env for _, env in calls)
    assert document["stopped"] == {"reason": "ladder_complete"} and all(rung["ok"] for rung in document["rungs"])
    first, second = document["rungs"][:2]
    assert (first["step_applied_in_every_copy"], first["step_orientation_held"]) == (True, True)
    assert (first["step_ratio_net_out"], first["motion_along_ratio"], first["build_profile_samples"]) == (0.8, 0.4, 3)
    assert (first["held_applied_in_every_copy"], first["held_orientation_held"]) == (False, True)
    assert (first["held_ratio_net_out"], first["held_motion_along_ratio"]) == (0.9, 0.2)
    assert second["soft_failures"] == ["step_response"] and second["step_applied_in_every_copy"] is None
    assert second["held_applied_in_every_copy"] is None
    third = document["rungs"][2]
    assert third["ok"] and third["soft_failures"] == ["iterations"] and third["step_applied_in_every_copy"] is True
    assert (third["environment_steps_per_s"], third["motion_along_ratio"], third["episodes_ended"]) == (None,) * 3


def test_the_step_response_script_keeps_its_promises():
    source = (ROOT / "hpc/inner/measure_step_response.py").read_text()
    # The build is watched, not changed: the environment is built by the same call as in the timing job.
    watched = source.index(
        "with build_profile.watch(stacks_path, STACK_INTERVAL_S, enabled=profile_build) as watching:"
    )
    assert source.index("env = Env(cfg=cfg)", watched) - watched < 140
    # The profile is off unless a rung asks for it: an earlier one crashed the build it watched (job 22542736).
    assert 'profile_build = os.environ.get("PRUNING_SPEED_PROFILE_BUILD") == "1"' in source
    assert "env = Env(cfg=cfg)" in (ROOT / "hpc/inner/measure_runner_speed.py").read_text()
    # Known steps come before any learning step, and each part is written down as it ends.
    response = source.index("report[part] = step_response(vector, leg_steps, stop_steps=stop_steps)")
    learning = source.index("report[part] = timed_iterations(vector, iterations, _synchronize, motion=True)")
    assert watched < response < source.index("_flush()", response) < learning
    # The old version is measured first in both parts, and each part starts with a version that remembers nothing.
    assert 'versions = (("", StepActions), ("_held", HeldSteps))' in source
    assert source.count("vector.actions = version(control_dt_s=float(env.step_dt))") == 2
    # A part that raises is recorded and the next still runs.
    assert source.count("_soft(") == 4 and 'report["soft_failures"].append(part)' in source
    # Its error goes under "errors", so it never replaces what the part had measured.
    assert 'report["errors"][part] = ' in source and source.count(" _soft(part, error)\n") == 2
    assert source.index("_flush()", learning) < source.index('report["timed"] = {')
    assert '_soft("build_profile", error)' in source
    # The one reading that is new to the simulator comes after everything measured is on disk, and cannot raise.
    masses = source.index("env.robot.data.body_mass")
    assert source.index("_flush()", source.index('report["ok"] = True')) < masses < source.index("env.close()")
    assert "with contextlib.suppress(Exception):" in source[masses - 100 : masses]
    # Nothing is kept: the script saves nothing and gives the runner no log directory.
    for forbidden in ("torch.save", ".save(", "log_dir", "load("):
        assert forbidden not in source
    assert "Nothing is kept" in source and "_writable(report)" in source
    assert source.index('report["ok"] = True') < source.index("env.close()")
    wrapper = (ROOT / "hpc/inner/measure_step_response.sh").read_text()
    assert wrapper.rstrip().endswith('exec "$PY" "$PRUNING_ROOT/hpc/inner/measure_step_response.py"')
    assert "PPO runner is not implemented" in (ROOT / "tools/train.py").read_text()


def test_a_robot_is_named_in_the_plan_and_handed_to_every_rung(tools, tmp_path):
    ladder, queue = tools["run_env_speed_ladder"], tools["queue_env_speed"]
    plan, usual = queue.robot_check_plan("light_frames_v1"), queue.step_response_plan()
    assert [rung["copies"] for rung in plan["env_speed"]["rungs"]] == [1, 16]
    assert [rung["copies"] for rung in usual["env_speed"]["rungs"]] == list(queue.STEP_COPIES)
    assert plan["env_speed"]["rungs"] == usual["env_speed"]["rungs"][:2]
    assert plan["maximum_gpu_minutes"] == plan["env_speed"]["one_allocation_minutes"] == queue.ROBOT_MINUTES == 10
    assert "robot" not in usual and usual["maximum_gpu_minutes"] == queue.JOB_MINUTES
    root = Path(__file__).resolve().parents[1]
    assert all((root / name).is_file() for name in queue.ROBOT_REQUIRED)
    # A robot left over in the submitting shell is dropped; the plan's own is passed on.
    inherited = {"PRUNING_USD": "/left/over.usda", "HOME": "/home/x"}
    rung = plan["env_speed"]["rungs"][0]
    assert "PRUNING_USD" not in ladder.rung_environment(usual, rung, tmp_path, tmp_path, inherited)
    plan["env_speed"]["robot_environment"] = {"PRUNING_USD": "/batch/code/robot.usda"}
    assert ladder.rung_environment(plan, rung, tmp_path, tmp_path, inherited)["PRUNING_USD"] == "/batch/code/robot.usda"
