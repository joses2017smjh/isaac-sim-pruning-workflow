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
        "home_overlap_check",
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
        "startup_contact_force_n": 0.0,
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
        clock.now += 60.0
        _write_preview(env["PRUNING_RENDER_DIR"])
        return 0, False

    # 75 s are kept back; 240 s remain for the loop. Spurs take 60 s, so a start needs 120 s left:
    # the first starts with 240, the second with 180, the third with 120, and the fourth, with 60, does not.
    document = sweep.sweep(batch, clock.now + 315.0, clock=clock, run=run, environment={})
    assert len(document["spurs"]) == 3
    assert document["stopped"]["reason"] == "time" and document["stopped"]["before_index"] == 3
    assert document["stopped"]["needed_s"] == pytest.approx(120.0)
    assert document["stopped"]["left_s"] == pytest.approx(60.0)
    # A spur is given the mode's own limit, and never longer than the time left.
    assert timeouts == pytest.approx([180.0, 180.0, 120.0])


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
    assert sweep.time_needed("preview_only", 400.0) == 180.0  # never past the mode's own time limit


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


def _refuse(output, force=110.6):
    """What the recorder leaves when it refuses a layout: the force it measured, and no preview."""
    report = {
        "stage": "settle_physical_joint_drives",
        "startup_contact_force_n": force,
        "error": f"RuntimeError('Orchard layout rejected: startup robot contact {force:.3f} N > 5 N')",
    }
    (Path(output) / "report.json").write_text(json.dumps(report))


def test_a_layout_refused_at_start_up_says_nothing_about_the_preview_only_switch(tmp_path, monkeypatch, tools):
    # The first sweep (job 22525766): its first two spurs were refused layouts, and the mode was dropped unrun.
    sweep = tools["run_preview_sweep"]
    monkeypatch.setattr(sweep, "verify_assets", lambda inventory: None)
    batch, _ = _batch(tmp_path, tools, count=5)
    clock, seen = Clock(), []

    def run(command, env, timeout_s, log_path):
        seen.append(dict(env))
        clock.now += 30.0
        if len(seen) <= 3:
            _refuse(env["PRUNING_RENDER_DIR"])
            return 0, False  # Kit ends with 0 after an error, and the preview-only wrapper skips the validator
        _write_preview(env["PRUNING_RENDER_DIR"])
        return 0, False

    document = sweep.sweep(batch, clock.now + 7200.0, clock=clock, run=run, environment={})
    assert document["fallback"] is None and {spur["mode"] for spur in document["spurs"]} == {"preview_only"}
    assert [spur["layout_refused"] for spur in document["spurs"]] == [True, True, True, False, False]
    assert [spur["passed_startup_check"] for spur in document["spurs"]] == [False, False, False, True, True]
    assert [spur["preview_complete"] for spur in document["spurs"]] == [False, False, False, True, True]
    assert document["spurs"][0]["startup_contact_force_n"] == pytest.approx(110.6)
    assert all("PRUNING_PREVIEW_ONLY" in env for env in seen)


def test_the_fallback_is_decided_by_the_first_two_spurs_that_were_not_refused(tmp_path, monkeypatch, tools):
    sweep = tools["run_preview_sweep"]
    monkeypatch.setattr(sweep, "verify_assets", lambda inventory: None)
    batch, _ = _batch(tmp_path, tools, count=6)
    clock, seen = Clock(), []

    def run(command, env, timeout_s, log_path):
        seen.append(dict(env))
        clock.now += 30.0
        output = env["PRUNING_RENDER_DIR"]
        if "PRUNING_PREVIEW_ONLY" not in env:
            _write_preview(output, stage="complete")
            return 0, False
        if len(seen) in (1, 3):
            _refuse(output)
            return 0, False
        # The switch at fault: the recorder got past start-up and left no preview.
        (Path(output) / "report.json").write_text(json.dumps({"startup_contact_force_n": 0.0, "stage": "warmup_rtx"}))
        return 0, False

    document = sweep.sweep(batch, clock.now + 7200.0, clock=clock, run=run, environment={})
    assert [spur["mode"] for spur in document["spurs"]] == ["preview_only"] * 4 + ["short_recording"] * 2
    assert document["fallback"]["from_index"] == 4 and document["fallback"]["counted_indexes"] == [1, 3]
    assert [spur["preview_complete"] for spur in document["spurs"]] == [False] * 4 + [True, True]


def test_a_preview_whose_process_ran_out_of_time_counts_against_the_switch(tmp_path, monkeypatch, tools):
    sweep = tools["run_preview_sweep"]
    monkeypatch.setattr(sweep, "verify_assets", lambda inventory: None)
    batch, _ = _batch(tmp_path, tools, count=4)
    clock, timeouts = Clock(), []

    def run(command, env, timeout_s, log_path):
        timeouts.append(timeout_s)
        preview_only = "PRUNING_PREVIEW_ONLY" in env
        clock.now += 180.0 if preview_only else 150.0
        # The preview is written, and then the simulator never exits: the files are there, the time is gone.
        _write_preview(env["PRUNING_RENDER_DIR"], stage="preview_only" if preview_only else "complete")
        return (-15, True) if preview_only else (0, False)

    document = sweep.sweep(batch, clock.now + 7200.0, clock=clock, run=run, environment={})
    assert [spur["mode"] for spur in document["spurs"]] == ["preview_only"] * 2 + ["short_recording"] * 2
    assert document["fallback"]["counted_indexes"] == [0, 1] and timeouts[0] == 180.0
    # One that finished in time among the first two would have kept the mode.
    assert sweep.counts_for_fallback({"timed_out": True, "layout_refused": True}) is True
    assert sweep.counts_for_fallback({"timed_out": False, "layout_refused": True}) is False
    assert sweep.counts_for_fallback({"timed_out": False, "layout_refused": False}) is True


def test_the_drivers_contact_limit_is_the_recorders(tools):
    source = (ROOT / "hpc/inner/render_pruning_workflow.py").read_text()
    assert "if initial_contact_n > 5.0:" in source and 'report["startup_contact_force_n"] = initial_contact_n' in source
    # The force is written before the recorder decides, so a refused layout's report carries it.
    assert source.index('report["startup_contact_force_n"]') < source.index("if initial_contact_n > 5.0:")
    assert tools["run_preview_sweep"].STARTUP_CONTACT_LIMIT_N == 5.0
    assert tools["home_overlap_check"].STARTUP_CONTACT_LIMIT_N == 5.0


def test_what_the_home_check_expected_is_in_the_plan_and_beside_each_outcome(tmp_path, monkeypatch, tools):
    sweep = tools["run_preview_sweep"]
    monkeypatch.setattr(sweep, "verify_assets", lambda inventory: None)
    targets = _targets(4)
    said = ["refused", "starts", "starts", "refused"]
    for target, predicted in zip(targets, said):
        target.update(list_part="carried_over", home_check={"predicted": predicted, "home_min_clear_m": 0.01})
    batch = tmp_path / "batch"
    (batch / "code").mkdir(parents=True)
    (batch / "code/runner.py").write_text("original")
    plan = tools["queue_preview_sweep"].preview_plan(targets)
    assert [row["home_check"]["predicted"] for row in plan["runs"]] == said
    assert {row["list_part"] for row in plan["runs"]} == {"carried_over"}
    digest = hashlib.sha256(b"original").hexdigest()
    plan.update(
        code_revision="r",
        source_sha256={"runner.py": digest},
        external_assets_sha256={str(batch / "code/runner.py"): digest},
    )
    (batch / "plan.json").write_text(json.dumps(plan))
    clock, calls = Clock(), []

    def run(command, env, timeout_s, log_path):
        calls.append(1)
        clock.now += 30.0
        output = env["PRUNING_RENDER_DIR"]
        if len(calls) in (1, 2):
            _refuse(output)  # the first as expected, the second against the expectation
        elif len(calls) == 3:
            _write_preview(output)
        return 0, False  # the fourth leaves no report: nothing can be said about its start-up check

    document = sweep.sweep(batch, clock.now + 7200.0, clock=clock, run=run, environment={})
    assert [spur["agrees_with_home_check"] for spur in document["spurs"]] == [True, False, True, None]
    assert document["spurs"][0]["list_part"] == "carried_over"
    assert document["spurs"][1]["home_check"]["predicted"] == "starts"
    # A plan without the home check, like the first sweep's, has nothing to agree with.
    assert sweep.home_check_agreement({}, {"startup_contact_force_n": 0.0, "layout_refused": False}) is None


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
    assert sweep.preview_state(tmp_path, "short_recording")["passed_startup_check"] is True
    refused = tmp_path / "refused"
    refused.mkdir()
    _refuse(refused, force=5.01)
    state = sweep.preview_state(refused, "preview_only")
    assert state["layout_refused"] is True and state["passed_startup_check"] is False and not state["complete"]
    _refuse(refused, force=5.0)  # the recorder refuses above 5 N, not at it
    assert sweep.preview_state(refused, "preview_only")["layout_refused"] is False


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
    assert command[-3].endswith("artifacts/preview_sweep/sweep-1/code/hpc/slurm/preview_sweep.sbatch")
    assert command[-2].endswith("artifacts/preview_sweep/sweep-1") and result["job_id"] == "4242"
    # The job script's own idea of its end comes from the same number as --time.
    assert command[-1] == "35"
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


def _item(vertex):
    return {
        "component_first_vertex": vertex,
        "max_radius_m": 0.005,
        "length_m": 0.05,
        "axis": [0, 0, 1],
        "center_m": [0, 0, 0],
    }


def _home(clear):
    check = {"overlap": "refused"}
    name = "overlap" if clear < 0 else "near_zero" if clear < 0.005 else "clear"
    return {
        "home_min_clear_m": clear,
        "home_min_link": "link",
        "home_min_obj": "wire",
        "predicted": check.get(name, "starts"),
        "clearance_class": name,
        "visible_at_home": None if clear < 0 else True,
    }


def test_a_second_list_carries_the_first_over_then_adds_near_zero_and_clear_spurs(tools):
    select = tools["select_preview_targets"]
    earlier = [
        {"target_tree_index": tree, "component_first_vertex": vertex, "max_radius_m": 0.005}
        for tree, vertex in ((0, 1), (1, 2), (0, 3), (1, 4))
    ]
    started = {(0, 1), (1, 4)}
    left = {0: [_item(v) for v in (10, 11, 12, 13, 14)], 1: [_item(v) for v in (20, 21, 22, 23, 24)]}
    home = {(0, 3): _home(-0.02), (1, 2): _home(0.03)}
    home.update({(0, 10): _home(-0.01), (0, 11): _home(0.001), (0, 12): _home(0.02), (0, 13): _home(0.03)})
    home.update({(1, 20): _home(0.004), (1, 21): _home(0.005), (1, 22): _home(0.2), (1, 23): _home(-0.3)})
    # (0, 14) and (1, 24) are not in the search file: nothing is predicted for them, so they are in no part.
    targets = select.continued(earlier, started, left, home, fresh_per_tree=2, seed=5)
    parts = [(t["list_part"], t["target_tree_index"], t["component_first_vertex"]) for t in targets]
    # Every unstarted spur of the first list, in its order, whatever the check says about it.
    assert parts[:2] == [("carried_over", 1, 2), ("carried_over", 0, 3)]
    assert parts[2:4] == [("near_zero", 0, 11), ("near_zero", 1, 20)]
    fresh = parts[4:]
    assert [tree for _, tree, _ in fresh] == [0, 1, 0, 1] and {part for part, _, _ in fresh} == {"fresh"}
    assert {(tree, vertex) for _, tree, vertex in fresh} == {(0, 12), (0, 13), (1, 21), (1, 22)}
    assert targets[1]["home_check"]["predicted"] == "refused" and targets[0]["home_check"]["predicted"] == "starts"
    # No overlapping spur is added, and the draw is fixed by its seed.
    assert not any(t["home_check"]["clearance_class"] == "overlap" for t in targets[2:])
    assert targets == select.continued(earlier, started, left, home, fresh_per_tree=2, seed=5)
    with pytest.raises(ValueError, match="fewer"):
        select.continued(earlier, started, left, home, fresh_per_tree=3, seed=5)
    with pytest.raises(ValueError, match="not in the planner"):
        select.continued(earlier + [{"target_tree_index": 0, "component_first_vertex": 99}], started, left, home, 2, 5)


def test_the_summary_counts_refusals_modes_and_agreement_with_the_home_check(tmp_path, tools):
    summary = tools["summarize_preview_sweep"]
    batch = tmp_path / "batch"
    spurs = []
    #        predicted   class        model sees seed   refused  visible  mode               part
    cases = [
        ("refused", "overlap", None, True, None, "preview_only", "carried_over"),
        ("starts", "near_zero", True, True, None, "preview_only", "near_zero"),
        ("starts", "clear", True, False, True, "preview_only", "carried_over"),
        ("starts", "clear", False, False, False, "preview_only", "fresh"),
        ("starts", "clear", True, False, False, "short_recording", "fresh"),
    ]
    for index, (said, name, model_sees, refused, visible, mode, part) in enumerate(cases):
        output = batch / "previews" / f"run_{index:02d}"
        output.mkdir(parents=True)
        if not refused:
            _write_preview(output, visible=visible, stage="preview_only" if mode == "preview_only" else "complete")
        spurs.append(
            {
                "index": index,
                "target_tree_index": index % 2,
                "component_first_vertex": 100 + index,
                "output": f"previews/run_{index:02d}",
                "mode": mode,
                "launched_unix_s": 100.0 * index,
                "ended_unix_s": 100.0 * index + (25.0 if refused else 40.0),
                "wall_s": 25.0 if refused else 40.0,
                "exit_code": 0 if mode == "preview_only" else 1,
                "timed_out": False,
                "preview_complete": not refused,
                "stage": "settle_physical_joint_drives" if refused else "preview_only",
                "error": None,
                "seed_pixel_xy": None if refused else [240.0, 160.0],
                "oracle_visible": visible,
                "recorder_clock": None if refused else {"preview_written_unix_s": 100.0 * index + 33.0},
                "startup_contact_force_n": 80.0 if refused else 0.0,
                "passed_startup_check": not refused,
                "layout_refused": refused,
                "list_part": part,
                "home_check": {"predicted": said, "clearance_class": name, "visible_at_home": model_sees},
                "agrees_with_home_check": (said == "refused") == refused,
            }
        )
    results = {
        "code_revision": "abc", "job_id": "7", "node": "n", "gpu": "g", "mode": "short_recording",
        "fallback": None, "stopped": {"reason": "list_exhausted"}, "started_unix_s": 0.0, "ended_unix_s": 500.0,
        "spurs": spurs,
    }  # fmt: skip
    (batch / "preview_sweep_results.json").write_text(json.dumps(results))
    document = summary.summarize(batch)
    assert (document["layouts_refused"], document["failed_for_another_reason"]) == (2, 0)
    assert document["wall_s_of_refused_spurs"] == {"n": 2, "min": 25.0, "median": 25.0, "max": 25.0}
    assert document["by_list_part"] == {
        "carried_over": {"started": 2, "refused": 1, "complete": 1, "usable": 1},
        "near_zero": {"started": 1, "refused": 1, "complete": 0, "usable": 0},
        "fresh": {"started": 2, "refused": 0, "complete": 2, "usable": 0},
    }
    check = document["home_check"]
    assert check["spurs_with_a_prediction_that_reached_the_check"] == 5 and check["start_up_agree"] == 4
    assert check["start_up"] == {
        "predicted_refused_observed_refused": 1,
        "predicted_refused_observed_started": 0,
        "predicted_starts_observed_refused": 1,
        "predicted_starts_observed_started": 3,
    }
    assert check["by_clearance_class"] == {
        "clear": {"refused": 0, "started": 3},
        "near_zero": {"refused": 1, "started": 0},
        "overlap": {"refused": 1, "started": 0},
    }
    assert check["seed_visible"] == {
        "model_visible_recorder_visible": 1,
        "model_visible_recorder_not_visible": 1,
        "model_not_visible_recorder_visible": 0,
        "model_not_visible_recorder_not_visible": 1,
    }
    modes = document["by_mode"]
    assert (modes["preview_only"]["started"], modes["preview_only"]["complete"]) == (4, 2)
    assert modes["preview_only"]["stages_s_of_complete_spurs"]["preview_written_to_exit_s"]["median"] == 7.0
    assert modes["preview_only"]["exit_codes_of_complete_spurs"] == {"0": 2}
    assert modes["short_recording"]["exit_codes_of_complete_spurs"] == {"1": 1}


def test_the_first_sweeps_record_still_summarises_without_the_new_fields(tmp_path, tools):
    summary = tools["summarize_preview_sweep"]
    batch = tmp_path / "batch"
    output = batch / "previews/run_00"
    output.mkdir(parents=True)
    _write_preview(output)
    spur = {
        "index": 0, "target_tree_index": 0, "component_first_vertex": 100, "output": "previews/run_00",
        "mode": "preview_only", "launched_unix_s": 0.0, "ended_unix_s": 60.0, "wall_s": 60.0, "exit_code": 0,
        "timed_out": False, "preview_complete": True, "stage": "preview_only", "error": None,
        "seed_pixel_xy": [240.0, 160.0], "oracle_visible": True, "recorder_clock": None,
    }  # fmt: skip
    results = {
        "code_revision": "abc", "job_id": "7", "node": "n", "gpu": "g", "mode": "preview_only", "fallback": None,
        "stopped": {"reason": "list_exhausted"}, "started_unix_s": 0.0, "ended_unix_s": 60.0, "spurs": [spur],
    }  # fmt: skip
    (batch / "preview_sweep_results.json").write_text(json.dumps(results))
    document = summary.summarize(batch)
    assert document["previews_usable"] == 1 and document["home_check"] is None and document["by_list_part"] is None
    assert document["layouts_refused"] == 0


def test_the_second_register_carries_the_first_over_and_every_spurs_home_check(tools):
    second = ROOT / "docs/evidence/eval_targets_preview_sweep_2026-12-27.json"
    document = json.loads(second.read_text())
    targets = document["targets"]
    keys = [(t["target_tree_index"], t["component_first_vertex"]) for t in targets]
    assert document["target_count"] == len(targets) == len(set(keys)) == 86
    parts = [t["list_part"] for t in targets]
    assert parts == ["carried_over"] * 37 + ["near_zero"] * 9 + ["fresh"] * 40
    # The first part is the first list less the 23 spurs its sweep started, in the first list's order.
    first = json.loads(REGISTER.read_text())
    summary = json.loads((ROOT / "docs/evidence/preview_sweep_summary_2026-12-26.json").read_text())
    started = {(row["tree"], row["first_vertex"]) for row in summary["spurs"]}
    unstarted = [
        (t["target_tree_index"], t["component_first_vertex"])
        for t in first["targets"]
        if (t["target_tree_index"], t["component_first_vertex"]) not in started
    ]
    assert len(started) == 23 and keys[:37] == unstarted
    assert document["continues"]["register"]["sha256"] == hashlib.sha256(REGISTER.read_bytes()).hexdigest()
    # Every expectation is the committed October figure, unchanged.
    home = tools["home_overlap_check"]
    said = home.predictions(home.load_search())
    assert all(t["home_check"] == said[key] for t, key in zip(targets, keys))
    assert document["home_check"]["geometry_unchanged"] is True and document["home_check"]["near_zero_m"] == 0.005
    classes = [t["home_check"]["clearance_class"] for t in targets]
    assert (classes[:37].count("overlap"), classes[:37].count("near_zero"), classes[:37].count("clear")) == (13, 1, 23)
    assert set(classes[37:46]) == {"near_zero"} and set(classes[46:]) == {"clear"}
    assert [tree for tree, _ in keys[46:]] == [0, 1] * 20
    # Nothing added to the first list overlaps, and nothing in the list was in a register before the first list.
    assert not set(keys[37:]) & {(t["target_tree_index"], t["component_first_vertex"]) for t in first["targets"]}
    assert document["parts"]["carried_over"]["not_visible_at_home"] == 5
    assert sum(part.get("not_visible_at_home", 0) for part in document["parts"].values()) == 13
    # The launcher accepts it, and runs it under the second sweep's note with the expectations in the plan.
    queue = tools["queue_vision_robustness"]
    loaded, _ = queue.load_targets(second)
    assert queue.refuse_beneath_ground(loaded, False)["beneath_ground"] == []
    path = queue.refuse_path_beneath_ground(loaded, queue.STRATEGIES["baseline_ground"], False)
    assert path["beneath_along_path"] == [] and path["not_checked"] == []
    plan = tools["queue_preview_sweep"].preview_plan(loaded, tools["queue_preview_sweep"].SECOND_NOTE)
    assert plan["protocol"] == "docs/MEASUREMENT_PREVIEW_SWEEP_2_2026-12-27.md"
    assert (ROOT / plan["protocol"]).is_file()
    assert [row["home_check"]["predicted"] for row in plan["runs"][:3]] == ["starts", "starts", "refused"]


def test_a_third_list_is_every_unstarted_spur_that_is_clear_and_whose_seed_the_model_sees(tools):
    select = tools["select_preview_targets"]
    left = {0: [_item(v) for v in (1, 2, 3, 4)], 1: [_item(v) for v in (10, 11, 12, 13, 14, 15)]}
    seen = {"visible_at_home": True}
    home = {(0, 1): {**_home(0.02), **seen}, (0, 2): {**_home(0.004), **seen}, (0, 3): {**_home(-0.1), **seen}}
    home[(0, 4)] = {**_home(0.3), "visible_at_home": False}
    home.update({(1, v): {**_home(0.005), **seen} for v in (10, 11, 12, 13)})
    home[(1, 14)] = {**_home(0.2), "visible_at_home": None}  # and (1, 15) is not in the search file
    targets = select.clear_and_visible(left, home, seed=5)
    keys = [(t["target_tree_index"], t["component_first_vertex"]) for t in targets]
    assert set(keys) == {(0, 1), (1, 10), (1, 11), (1, 12), (1, 13)} and len(keys) == 5
    # The trees alternate until one is used up, and the draw is fixed by its seed.
    assert [tree for tree, _ in keys] == [0, 1, 1, 1, 1]
    assert {t["list_part"] for t in targets} == {"clear_and_visible"}
    assert all(t["home_check"]["predicted"] == "starts" for t in targets)
    assert targets == select.clear_and_visible(left, home, seed=5)


def test_the_third_register_holds_the_spurs_left_and_runs_for_thirty_minutes(tools):
    evidence, queue = ROOT / "docs/evidence", tools["queue_preview_sweep"]
    third = evidence / "eval_targets_preview_sweep_3_2026-12-27.json"
    document = json.loads(third.read_text())
    targets = document["targets"]
    keys = {(t["target_tree_index"], t["component_first_vertex"]) for t in targets}
    assert document["target_count"] == len(targets) == len(keys) == 57
    # No sweep has started one of them, and no register but the two preview registers names one.
    for name in ("preview_sweep_summary_2026-12-26.json", "preview_sweep_summary_2026-12-27.json"):
        rows = json.loads((evidence / name).read_text())["spurs"]
        assert not keys & {(row["tree"], row["first_vertex"]) for row in rows}
    cited = {Path(entry["path"]).name for entry in document["continues"]["registers"]}
    assert cited == {"eval_targets_preview_sweep_2026-12-26.json", "eval_targets_preview_sweep_2026-12-27.json"}
    for name, digest in document["earlier_registers_sha256"].items():
        assert hashlib.sha256((evidence / name).read_bytes()).hexdigest() == digest
        if name not in cited:
            listed = json.loads((evidence / name).read_text())["targets"]
            assert not keys & {(t["target_tree_index"], t["component_first_vertex"]) for t in listed}
    home = tools["home_overlap_check"]
    said = home.predictions(home.load_search())
    for target in targets:
        assert target["home_check"] == said[(target["target_tree_index"], target["component_first_vertex"])]
        assert target["home_check"]["clearance_class"] == "clear" and target["home_check"]["visible_at_home"] is True
    assert document["left_by_class"]["overlap"] == 148 and document["left_by_class"]["clear"] == 68
    # Its own note and its own minutes, in the plan and in every place the time limit is read from.
    note, minutes = queue.rules_for(document)
    assert (note, minutes) == ("docs/MEASUREMENT_PREVIEW_SWEEP_3_2026-12-27.md", 30) and (ROOT / note).is_file()
    assert queue.rules_for(json.loads(REGISTER.read_text())) == (queue.NOTE, 35)
    second = json.loads((evidence / "eval_targets_preview_sweep_2026-12-27.json").read_text())
    assert queue.rules_for(second) == (queue.SECOND_NOTE, 35)
    loaded, _ = tools["queue_vision_robustness"].load_targets(third)
    plan = queue.preview_plan(loaded, note, minutes)
    assert plan["maximum_gpu_minutes"] == plan["preview_sweep"]["one_allocation_minutes"] == 30
    assert all(row["preview_only"] and row["home_check"]["predicted"] == "starts" for row in plan["runs"])
    assert "${2:-35} * 60" in (ROOT / "hpc/slurm/preview_sweep.sbatch").read_text()
    # The launcher accepts it: nothing beneath the ground at home or on the modelled straight path.
    runs = tools["queue_vision_robustness"]
    assert runs.refuse_beneath_ground(loaded, False)["beneath_ground"] == []
    path = runs.refuse_path_beneath_ground(loaded, runs.STRATEGIES["baseline_ground"], False)
    assert path["beneath_along_path"] == [] and path["not_checked"] == []
