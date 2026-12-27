"""The preview sweep: one allocation, one recorder process per spur, nothing graded."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REGISTER = ROOT / "docs/evidence/eval_targets_preview_sweep_2026-12-26.json"


@pytest.fixture
def tools(monkeypatch):
    directory = ROOT / "tools"
    monkeypatch.syspath_prepend(str(directory))
    loaded = {}
    for name in (
        "queue_vision_robustness",
        "run_vision_experiment",
        "run_preview_sweep",
        "queue_preview_sweep",
        "select_preview_targets",
        "summarize_preview_sweep",
    ):
        spec = importlib.util.spec_from_file_location(name, directory / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        loaded[name] = module
    return loaded


def _targets(count):
    return [
        {"target_tree_index": index % 2, "component_first_vertex": 100 + index, "max_radius_m": 0.006}
        for index in range(count)
    ]


def _batch(tmp_path, tools, count=6):
    batch = tmp_path / "batch"
    (batch / "code").mkdir(parents=True)
    (batch / "code/runner.py").write_text("original")
    plan = tools["queue_preview_sweep"].preview_plan(_targets(count))
    digest = hashlib.sha256(b"original").hexdigest()
    plan.update(
        code_revision="test-revision",
        source_sha256={"runner.py": digest},
        external_assets_sha256={str(batch / "code/runner.py"): digest},
    )
    (batch / "plan.json").write_text(json.dumps(plan))
    return batch, plan


def _write_preview(output, stage="preview_only", visible=True, pixel=(240.0, 160.0)):
    output = Path(output)
    (output / "preview_wrist.png").write_bytes(b"png")
    (output / "preview_depth.npy").write_bytes(b"npy")
    report = {
        "stage": stage,
        "task_outcome": "preview_only",
        "artifact_inventory": {"preview": ["preview_wrist.png", "preview_depth.npy"]},
        "vision_initialization": {"pixel_xy": list(pixel), "visibility": {"visible": visible}},
        "preview_only": {"clock": {"recorder_start_unix_s": 1.0, "scene_ready_unix_s": 2.0}},
    }
    (output / "report.json").write_text(json.dumps(report))


class Clock:
    """A clock the stub recorder advances, so the loop's time rule is tested without waiting."""

    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_every_row_of_the_plan_is_preview_only_and_the_job_is_one_allocation(tools):
    plan = tools["queue_preview_sweep"].preview_plan(_targets(4))
    assert all(row["preview_only"] is True for row in plan["runs"])
    assert plan["maximum_gpu_minutes"] == 35 and plan["preview_sweep"]["array"] is False
    assert {row["strategy"]["name"] for row in plan["runs"]} == {"baseline_ground"}


def test_only_a_preview_row_gets_the_switch_and_it_cannot_ride_the_live_loop(tmp_path, tools):
    run = tools["run_vision_experiment"]
    plan = tools["queue_preview_sweep"].preview_plan(_targets(1))
    env = run.run_environment(plan, plan["runs"][0], tmp_path, tmp_path / "out", {"PRUNING_PREVIEW_ONLY": "0"})
    assert env["PRUNING_PREVIEW_ONLY"] == "1" and env["PRUNING_TOF_GROUND"] == "1"
    ordinary = {k: v for k, v in plan["runs"][0].items() if k != "preview_only"}
    # An inherited switch never reaches a row that does not name it.
    assert "PRUNING_PREVIEW_ONLY" not in run.run_environment(
        plan, ordinary, tmp_path, tmp_path / "out", {"PRUNING_PREVIEW_ONLY": "1"}
    )
    with pytest.raises(ValueError, match="live loop"):
        run.run_environment(plan, {**plan["runs"][0], "ros2_loop": {"delay_steps": 0}}, tmp_path, tmp_path / "out", {})


def test_the_grading_runner_refuses_a_preview_row(tmp_path, tools):
    batch, _ = _batch(tmp_path, tools)
    result = None
    with pytest.raises(ValueError, match="never graded"):
        result = tools["run_vision_experiment"].execute(batch, 0)
    assert result is None and not any(path.name.startswith("run_") for path in batch.iterdir())


def test_a_failed_spur_is_recorded_and_the_next_one_starts(tmp_path, monkeypatch, tools):
    sweep = tools["run_preview_sweep"]
    monkeypatch.setattr(sweep, "verify_assets", lambda inventory: None)
    batch, _ = _batch(tmp_path, tools, count=4)
    clock, seen = Clock(), []

    def run(command, env, timeout_s, log_path):
        seen.append(env)
        clock.now += 60.0
        output = Path(env["PRUNING_RENDER_DIR"])
        if len(seen) == 2:
            (output / "report.json").write_text(json.dumps({"stage": "launch", "error": "RuntimeError('rejected')"}))
            return 1, False
        _write_preview(output, visible=len(seen) != 3)
        return 0, False

    document = sweep.sweep(batch, clock.now + 3600.0, clock=clock, run=run, environment={"SLURM_JOB_ID": "7"})
    assert [spur["preview_complete"] for spur in document["spurs"]] == [True, False, True, True]
    assert document["spurs"][1]["error"] == "RuntimeError('rejected')" and document["spurs"][1]["exit_code"] == 1
    assert document["spurs"][2]["oracle_visible"] is False
    assert document["stopped"] == {"reason": "list_exhausted"} and document["fallback"] is None
    assert document["job_id"] == "7" and all(env["PRUNING_PREVIEW_ONLY"] == "1" for env in seen)
    assert json.loads((batch / sweep.RESULTS_NAME).read_text()) == document
    # A batch is swept once.
    with pytest.raises(FileExistsError):
        sweep.sweep(batch, clock.now + 3600.0, clock=clock, run=run, environment={})


def test_no_spur_starts_when_less_than_twice_the_slowest_complete_one_is_left(tmp_path, monkeypatch, tools):
    sweep = tools["run_preview_sweep"]
    monkeypatch.setattr(sweep, "verify_assets", lambda inventory: None)
    batch, _ = _batch(tmp_path, tools, count=6)
    clock, timeouts = Clock(), []

    def run(command, env, timeout_s, log_path):
        timeouts.append(timeout_s)
        clock.now += 100.0
        _write_preview(env["PRUNING_RENDER_DIR"])
        return 0, False

    # 75 s are kept back; 400 s remain for the loop. Spurs take 100 s, so a start needs 200 s left:
    # the first starts with 400, the second with 300, the third with 200, and the fourth, with 100, does not.
    document = sweep.sweep(batch, clock.now + 475.0, clock=clock, run=run, environment={})
    assert len(document["spurs"]) == 3
    assert document["stopped"]["reason"] == "time" and document["stopped"]["before_index"] == 3
    assert document["stopped"]["needed_s"] == pytest.approx(200.0)
    assert document["stopped"]["left_s"] == pytest.approx(100.0)
    # A spur is never given longer than the time left.
    assert timeouts == pytest.approx([400.0, 300.0, 200.0])


def test_before_any_spur_has_finished_the_first_estimate_decides(tmp_path, monkeypatch, tools):
    sweep = tools["run_preview_sweep"]
    monkeypatch.setattr(sweep, "verify_assets", lambda inventory: None)
    batch, _ = _batch(tmp_path, tools, count=2)
    clock = Clock()
    document = sweep.sweep(
        batch, clock.now + 75.0 + 149.0, clock=clock, run=lambda *a: pytest.fail("started"), environment={}
    )
    assert document["spurs"] == [] and document["stopped"]["reason"] == "time"
    assert sweep.time_needed("preview_only", None) == 150.0
    assert sweep.time_needed("preview_only", 60.0) == 120.0
    assert sweep.time_needed("preview_only", 400.0) == 420.0  # never past the mode's own time limit


def test_two_first_spurs_without_a_preview_switch_the_rest_to_short_recordings(tmp_path, monkeypatch, tools):
    sweep = tools["run_preview_sweep"]
    monkeypatch.setattr(sweep, "verify_assets", lambda inventory: None)
    batch, _ = _batch(tmp_path, tools, count=4)
    clock, seen = Clock(), []

    def run(command, env, timeout_s, log_path):
        seen.append(dict(env))
        clock.now += 30.0
        if "PRUNING_PREVIEW_ONLY" not in env:
            # The unmodified recorder: an ordinary recording that got past its preview.
            _write_preview(env["PRUNING_RENDER_DIR"], stage="complete")
        return (0, False) if "PRUNING_PREVIEW_ONLY" not in env else (1, False)

    document = sweep.sweep(batch, clock.now + 7200.0, clock=clock, run=run, environment={})
    assert [spur["mode"] for spur in document["spurs"]] == ["preview_only"] * 2 + ["short_recording"] * 2
    assert [spur["preview_complete"] for spur in document["spurs"]] == [False, False, True, True]
    assert document["fallback"]["from_index"] == 2 and document["fallback"]["frames"] == 30
    assert seen[0]["PRUNING_PREVIEW_ONLY"] == "1" and seen[0]["PRUNING_RENDER_FRAMES"] == "200"
    assert "PRUNING_PREVIEW_ONLY" not in seen[2] and seen[2]["PRUNING_RENDER_FRAMES"] == "30"


def test_one_failure_among_the_first_two_does_not_trigger_the_fallback(tmp_path, monkeypatch, tools):
    sweep = tools["run_preview_sweep"]
    monkeypatch.setattr(sweep, "verify_assets", lambda inventory: None)
    batch, _ = _batch(tmp_path, tools, count=3)
    clock, calls = Clock(), []

    def run(command, env, timeout_s, log_path):
        calls.append(1)
        clock.now += 30.0
        if len(calls) != 1:
            _write_preview(env["PRUNING_RENDER_DIR"])
        return 0, False

    document = sweep.sweep(batch, clock.now + 7200.0, clock=clock, run=run, environment={})
    assert document["fallback"] is None and {spur["mode"] for spur in document["spurs"]} == {"preview_only"}


def test_a_spur_that_runs_out_of_time_takes_its_whole_process_group_with_it(tmp_path, tools):
    sweep = tools["run_preview_sweep"]
    marker = tmp_path / "child.pid"
    # A shell that starts a child and waits, as the recorder's shell script starts the simulator.
    script = f"sleep 300 & echo $! > {marker}; wait"
    started = time.monotonic()
    code, timed_out = sweep.launch(["bash", "-c", script], dict(os.environ), 1.0, tmp_path / "log")
    assert timed_out is True and code != 0 and time.monotonic() - started < 30.0
    child = int(marker.read_text())
    for _ in range(50):
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        pytest.fail("the recorder's child outlived its time limit")
    # A spur that finishes in time reports its own exit code.
    assert sweep.launch(["bash", "-c", "echo hello; exit 3"], dict(os.environ), 30.0, tmp_path / "log2") == (3, False)
    assert (tmp_path / "log2").read_text() == "hello\n"


def test_a_preview_is_complete_only_with_both_files_the_seed_and_the_right_stage(tmp_path, tools):
    sweep = tools["run_preview_sweep"]
    assert sweep.preview_state(tmp_path, "preview_only")["complete"] is False  # no report at all
    _write_preview(tmp_path)
    assert sweep.preview_state(tmp_path, "preview_only")["complete"] is True
    assert sweep.preview_state(tmp_path, "preview_only")["clock"]["scene_ready_unix_s"] == 2.0
    (tmp_path / "preview_depth.npy").write_bytes(b"")
    assert sweep.preview_state(tmp_path, "preview_only")["complete"] is False
    _write_preview(tmp_path, stage="warmup_rtx")
    assert sweep.preview_state(tmp_path, "preview_only")["complete"] is False
    # An ordinary recording counts once its inventory lists the preview, whatever stage it ended in.
    assert sweep.preview_state(tmp_path, "short_recording")["complete"] is True


def test_the_sweep_is_submitted_as_one_job_and_never_as_an_array(tmp_path, monkeypatch, tools):
    queue = tools["queue_preview_sweep"]
    base = tools["queue_vision_robustness"]
    commands = []

    def fake_freeze(root, destination, revision):
        destination.mkdir()
        return {name: "0" * 64 for name in queue.REQUIRED}

    monkeypatch.setattr(base, "_git", lambda root, *args: b"" if args[0] == "diff" else b"abc123\n")
    monkeypatch.setattr(base, "freeze_source", fake_freeze)
    monkeypatch.setattr(queue, "inventory_assets", lambda code: {})
    monkeypatch.setattr(queue.subprocess, "check_output", lambda *a, **k: b"")

    def fake_run(command, **kwargs):
        commands.append(command)
        return type("Done", (), {"returncode": 0, "stdout": "4242\n", "stderr": ""})()

    monkeypatch.setattr(queue.subprocess, "run", fake_run)
    monkeypatch.setenv("USER", "tester")
    result = queue.queue_sweep(tmp_path, "sweep-1", _targets(6), {"targets_file": "x"}, 10**12)
    (command,) = commands
    assert "--array" not in command and command[command.index("--time") + 1] == "00:35:00"
    assert command[-2].endswith("artifacts/preview_sweep/sweep-1/code/hpc/slurm/preview_sweep.sbatch")
    assert command[-1].endswith("artifacts/preview_sweep/sweep-1") and result["job_id"] == "4242"
    plan = json.loads((tmp_path / "artifacts/preview_sweep/sweep-1/plan.json").read_text())
    assert len(plan["runs"]) == 6 and plan["code_revision"] == "abc123"
    # The time limit is the budget, not an option; and a batch is never queued twice.
    with pytest.raises(ValueError, match="time limit"):
        queue.queue_sweep(tmp_path, "sweep-2", _targets(2), {}, 10**12, placement={"minutes_per_task": 60})
    with pytest.raises(FileExistsError):
        queue.queue_sweep(tmp_path, "sweep-1", _targets(2), {}, 10**12)
    assert len(commands) == 1


def test_the_job_script_refuses_to_run_as_an_array_and_reserves_thirty_five_minutes():
    script = (ROOT / "hpc/slurm/preview_sweep.sbatch").read_text()
    assert "#SBATCH --time=00:35:00" in script and "#SBATCH --array" not in script
    assert 'if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]' in script
    forwarded = script.split('BHL_FORWARD_VARS="', 1)[1].split('"', 1)[0].split()
    assert {"PRUNING_ROOT", "PRUNING_BATCH_DIR", "PREVIEW_SWEEP_END_UNIX", "PREVIEW_SWEEP_GPU"} <= set(forwarded)
    wrapper = (ROOT / "hpc/inner/render_pruning_workflow.sh").read_text()
    # With the switch unset the wrapper still ends in the independent validator.
    assert wrapper.rstrip().endswith('"$PY" tools/validate_isaac_render.py "$PRUNING_RENDER_DIR"')
    assert wrapper.index("PRUNING_PREVIEW_ONLY") > wrapper.index('"$PY" hpc/inner/render_pruning_workflow.py')


def test_the_recorder_stops_after_the_preview_only_when_asked():
    source = (ROOT / "hpc/inner/render_pruning_workflow.py").read_text()
    assert 'preview_only = os.environ.get("PRUNING_PREVIEW_ONLY", "0")' in source
    stop = source.index('if preview_only == "1":\n            # Stop here')
    # The stop sits after the preview inventory and before the first recorded frame.
    assert source.index('"preview_depth.npy",\n        ]') < stop < source.index('report["stage"] = "record"')
    assert stop < source.index("for index in range(frame_count):")
    block = source[stop : source.index('report["stage"] = "record"')]
    assert "return 0" in block and 'report["ok"]' not in block  # a preview never reports a passing capture


def test_the_drawn_spurs_are_never_recorded_ones_and_alternate_between_the_trees(tools):
    select = tools["select_preview_targets"]
    accepted = {
        tree: [
            {
                "component_first_vertex": vertex,
                "max_radius_m": 0.005,
                "length_m": 0.05,
                "axis": [0, 0, 1],
                "center_m": [0, 0, 0],
            }
            for vertex in range(10 * (tree + 1), 10 * (tree + 1) + 8)
        ]
        for tree in (0, 1)
    }
    left = select.never_recorded(accepted, beneath={(0, 10), (1, 27)}, registered={(0, 11), (1, 20), (0, 20)})
    assert [item["component_first_vertex"] for item in left[0]] == [12, 13, 14, 15, 16, 17]
    assert [item["component_first_vertex"] for item in left[1]] == [21, 22, 23, 24, 25, 26]
    drawn = select.interleaved(left, 4, 7)
    assert [target["target_tree_index"] for target in drawn] == [0, 1] * 4
    assert drawn == select.interleaved(left, 4, 7) and drawn != select.interleaved(left, 4, 8)
    assert len({(t["target_tree_index"], t["component_first_vertex"]) for t in drawn}) == 8
    with pytest.raises(ValueError, match="fewer"):
        select.interleaved(left, 7, 7)


def test_the_committed_register_holds_sixty_spurs_no_earlier_register_names(tools):
    document = json.loads(REGISTER.read_text())
    targets = document["targets"]
    keys = [(t["target_tree_index"], t["component_first_vertex"]) for t in targets]
    assert document["target_count"] == len(targets) == len(set(keys)) == 60
    assert [tree for tree, _ in keys] == [0, 1] * 30
    # The registers it was drawn against are unchanged, and none of them names one of these spurs. A register
    # added later is not looked at: these spurs may be recorded one day.
    listed = document["earlier_registers_sha256"]
    earlier = set()
    for name, digest in listed.items():
        path = ROOT / "docs/evidence" / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        earlier |= {
            (t["target_tree_index"], t["component_first_vertex"]) for t in json.loads(path.read_text())["targets"]
        }
    assert len(listed) == 28 and len(earlier) == 88 and not set(keys) & earlier
    screen = json.loads((ROOT / "docs/evidence/ground_screen_2026-11-25.json").read_text())
    beneath = {(row["tree"], row["first_vertex"]) for row in screen["rows"] if row["any_beneath"]}
    pool = {(row["tree"], row["first_vertex"]) for row in screen["rows"]}
    assert not set(keys) & beneath and set(keys) <= pool
    assert document["populations"]["tree0"]["never_recorded"] == 130
    assert document["populations"]["tree1"]["never_recorded"] == 175
    # The launcher accepts it: nothing beneath the ground at home or on the modelled straight path.
    queue = tools["queue_vision_robustness"]
    loaded, _ = queue.load_targets(REGISTER)
    assert queue.refuse_beneath_ground(loaded, False)["beneath_ground"] == []
    path = queue.refuse_path_beneath_ground(loaded, queue.STRATEGIES["baseline_ground"], False)
    assert path["beneath_along_path"] == [] and path["not_checked"] == []


def test_usable_is_the_index_builders_test_of_a_preview(tmp_path, tools):
    summary = tools["summarize_preview_sweep"]
    batch = tmp_path / "batch"
    spurs = []
    cases = [((240.0, 160.0), True), ((240.0, 160.0), False), ((3.0, 160.0), True), (None, None)]
    for index, (pixel, visible) in enumerate(cases):
        output = batch / "previews" / f"run_{index:02d}"
        output.mkdir(parents=True)
        if pixel is not None:
            _write_preview(output, visible=visible, pixel=pixel)
        spurs.append(
            {
                "index": index,
                "target_tree_index": index % 2,
                "component_first_vertex": 100 + index,
                "output": f"previews/run_{index:02d}",
                "mode": "preview_only",
                "launched_unix_s": 100.0 * index,
                "ended_unix_s": 100.0 * index + 60.0,
                "wall_s": 60.0,
                "exit_code": 0,
                "timed_out": False,
                "preview_complete": pixel is not None,
                "stage": "preview_only",
                "error": None,
                "seed_pixel_xy": None if pixel is None else list(pixel),
                "oracle_visible": visible,
                "recorder_clock": {
                    "recorder_start_unix_s": 100.0 * index + 5.0,
                    "scene_ready_unix_s": 100.0 * index + 40.0,
                    "preview_written_unix_s": 100.0 * index + 50.0,
                },
            }
        )
    results = {
        "code_revision": "abc",
        "job_id": "7",
        "node": "n",
        "gpu": "g",
        "mode": "preview_only",
        "fallback": None,
        "stopped": {"reason": "list_exhausted"},
        "started_unix_s": 0.0,
        "ended_unix_s": 400.0,
        "spurs": spurs,
    }
    (batch / "preview_sweep_results.json").write_text(json.dumps(results))
    document = summary.summarize(batch)
    assert [row["usable"] for row in document["spurs"]] == [True, False, False, False]
    assert (document["previews_complete"], document["previews_usable"]) == (3, 1)
    assert (document["not_visible"], document["outside_border"], document["failed_or_timed_out"]) == (1, 1, 1)
    assert document["seconds_per_spur_started"] == 100.0 and document["seconds_per_usable_preview"] == 400.0
    stages = document["stages_s_of_complete_spurs"]
    assert stages["launch_to_recorder_start_s"]["median"] == 5.0
    assert stages["recorder_start_to_scene_ready_s"]["median"] == 35.0
    assert stages["scene_ready_to_preview_written_s"]["median"] == 10.0
    assert stages["preview_written_to_exit_s"]["median"] == 10.0
    assert document["by_tree"] == {
        "tree0": {"started": 2, "complete": 2, "usable": 1},
        "tree1": {"started": 2, "complete": 1, "usable": 0},
    }
