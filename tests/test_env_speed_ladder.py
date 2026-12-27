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
