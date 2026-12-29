#!/usr/bin/env python3
"""Record previews for a frozen plan's spurs inside one allocation: one recorder process per spur. Never graded.

A preview is the start pose only: the three preview images, the preview depth and the recorder's own verdict on
whether the known seed is visible. No frame is recorded and the arm is never commanded
(``PRUNING_PREVIEW_ONLY`` in hpc/inner/render_pruning_workflow.py). The plan's rows carry ``preview_only``, and
tools/run_vision_experiment.py refuses to grade such a row.

The loop is the whole budget control, because the job is one allocation and is not repeated:

  * a spur gets its own process, its own output directory and its own time limit; a spur that fails or runs out
    of time is recorded and the next one starts;
  * no spur starts when the time left is under twice the slowest complete spur so far;
  * if neither of the first two spurs that count leaves a complete preview, the preview-only switch is taken
    to be at fault, and the rest run through the unmodified recorder at its 30-frame minimum, labelled
    ``short_recording``. That path writes the same preview before its first frame. Every spur counts except
    one whose layout the recorder refused at start-up (the settled robot touches the orchard): that refusal
    comes before the two modes differ, so it says nothing about the switch. A spur that runs out of time
    always counts. The first sweep (job 22525766) counted refusals: its first two spurs were both refused,
    and the preview-only mode was dropped without having run.

Standard library only. Rewrites ``preview_sweep_results.json`` in the batch directory after every spur.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from run_vision_experiment import run_environment, run_label, verify_snapshot
from vision_experiment_assets import verify_assets

#: Per mode: the longest one spur may take, and the time a spur is assumed to need before one has finished.
MODES = {
    # 180 s since December 27, 2026 (420 s before): the first sweep wrote its previews 29 to 32 s after launch.
    "preview_only": {"timeout_s": 180.0, "first_estimate_s": 150.0},
    "short_recording": {"timeout_s": 660.0, "first_estimate_s": 330.0},
}
#: The unmodified recorder's shortest episode (it refuses fewer frames).
SHORT_RECORDING_FRAMES = 30
#: Kept back at the end of the allocation for the last write and the job script's own exit.
EXIT_MARGIN_S = 75.0
#: The first spurs past the start-up check that must leave a complete preview between them, or the fallback
#: takes over.
FALLBACK_AFTER_SPURS = 2
#: The recorder's start-up check (hpc/inner/render_pruning_workflow.py): a layout whose settled robot touches
#: the orchard harder than this is refused, in either mode, before anything else happens.
STARTUP_CONTACT_LIMIT_N = 5.0
PREVIEW_FILES = ("preview_wrist.png", "preview_depth.npy")
RESULTS_NAME = "preview_sweep_results.json"


def preview_state(output, mode):
    """What one run left behind: whether its preview is complete, and the recorder's own clock.

    Complete means the two files the branch finder reads exist, the recorder wrote where it seeded the tracker,
    and the run got as far as the mode says: the ``preview_only`` stage, or the preview entry of an ordinary
    recording's inventory. It says nothing about whether the seed is visible; that is in ``oracle_visible``.
    """
    state = {
        "complete": False,
        "stage": None,
        "task_outcome": None,
        "error": None,
        "seed_pixel_xy": None,
        "oracle_visible": None,
        "clock": None,
        "startup_contact_force_n": None,
        "passed_startup_check": False,
        "layout_refused": False,
    }
    try:
        report = json.loads((Path(output) / "report.json").read_text())
    except (OSError, ValueError):
        return state
    seed = report.get("vision_initialization") or {}
    files = all((Path(output) / name).is_file() and (Path(output) / name).stat().st_size > 0 for name in PREVIEW_FILES)
    if mode == "preview_only":
        reached = report.get("stage") == "preview_only"
    else:
        reached = "preview" in (report.get("artifact_inventory") or {})
    force = report.get("startup_contact_force_n")
    force = float(force) if isinstance(force, (int, float)) and not isinstance(force, bool) else None
    complete = bool(files and reached and seed.get("pixel_xy") is not None)
    state.update(
        startup_contact_force_n=force,
        # The recorder writes the force before it decides, so the report says which side of the check it was.
        # A preview is only ever written after the check.
        passed_startup_check=bool(complete or (force is not None and force <= STARTUP_CONTACT_LIMIT_N)),
        layout_refused=bool(not complete and force is not None and force > STARTUP_CONTACT_LIMIT_N),
        stage=report.get("stage"),
        task_outcome=report.get("task_outcome"),
        error=report.get("error"),
        seed_pixel_xy=seed.get("pixel_xy"),
        oracle_visible=(seed.get("visibility") or {}).get("visible"),
        clock=(report.get("preview_only") or {}).get("clock"),
        complete=complete,
    )
    return state


#: How far a start may be from where the plan says the tool and its camera are. The job stops at the first smoke spur
#: that is further off: nothing after it could be read as planned.
PLACE_M, CAMERA_M, CAMERA_TURN = 0.002, 0.001, 0.005


def not_as_planned(row, output):
    """Why a complete preview from a chosen start is not where the plan says, or ``None``."""
    report = json.loads((Path(output) / "report.json").read_text())
    told, camera = row["expected"], report["camera"]
    rest = max(abs(a - b) for a, b in zip(report["initial_tool_pose_wxyz"][0][:3], told["tool_position_m"]))
    mount = max(abs(a - b) for a, b in zip(camera["wrist_position_in_tool_m"], told["camera_in_tool_m"]))
    pairs = zip(sum(camera["wrist_rotation_in_tool_ros"], []), sum(told["camera_turn_in_tool"], []))
    turn = max(abs(a - b) for a, b in pairs)
    if rest > PLACE_M:
        return f"the tool rests {1000 * rest:.1f} mm from where it was sent"
    if mount > CAMERA_M or turn > CAMERA_TURN:
        return f"the camera is {1000 * mount:.1f} mm and {turn:.3f} (largest matrix element) from where it should be"
    return None


def launch(command, env, timeout_s, log_path):
    """Run one recorder in its own process group. Returns ``(exit code, timed out)``.

    The recorder is a shell script that starts the simulator, so on a time-out the whole group is stopped: the
    simulator must not outlive its spur and hold the GPU while the next one starts.
    """
    with open(log_path, "wb") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return process.wait(timeout=timeout_s), False
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=10)
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            return process.returncode, True


def time_needed(mode, slowest_complete_s):
    """Seconds that must be left before a spur starts: twice the slowest complete one, never past the time-out."""
    if slowest_complete_s is None:
        return MODES[mode]["first_estimate_s"]
    return min(2.0 * slowest_complete_s, MODES[mode]["timeout_s"])


def counts_for_fallback(spur):
    """Whether a spur says anything about the preview-only switch: all but a layout refused at start-up.

    A spur that ran out of time counts whatever its report says.
    """
    return bool(spur["timed_out"] or not spur["layout_refused"])


def home_check_agreement(row, state):
    """Whether the start-up check went the way the plan's home check said, or ``None`` where it cannot be told."""
    predicted = (row.get("home_check") or {}).get("predicted")
    if predicted not in ("refused", "starts") or state["startup_contact_force_n"] is None:
        return None
    return (predicted == "refused") == state["layout_refused"]


def sweep(batch, end_unix_s, *, clock=time.time, run=launch, environment=None):
    """Record previews in plan order until the list or the time runs out. Returns the results document."""
    batch = Path(batch).resolve()
    environment = dict(os.environ if environment is None else environment)
    plan = json.loads((batch / "plan.json").read_text())
    if not plan.get("preview_sweep") or not all(row.get("preview_only") for row in plan["runs"]):
        raise ValueError("not a preview-sweep plan: every row must carry preview_only")
    results_path = batch / RESULTS_NAME
    if results_path.exists():
        raise FileExistsError(f"this batch has been swept already and is not run twice: {results_path}")
    document = {
        "schema_version": 1,
        "label": "Preview sweep: a measurement. Never graded, and nothing is trained on it here.",
        "code_revision": plan["code_revision"],
        "job_id": environment.get("SLURM_JOB_ID"),
        "node": environment.get("SLURMD_NODENAME"),
        "gpu": environment.get("PREVIEW_SWEEP_GPU"),
        "started_unix_s": clock(),
        "allocation_ends_unix_s": float(end_unix_s),
        "exit_margin_s": EXIT_MARGIN_S,
        "modes": MODES,
        "mode": "preview_only",
        "fallback": None,
        "stopped": None,
        "spurs": [],
    }

    def write():
        partial = results_path.with_suffix(".json.partial")
        partial.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
        os.replace(partial, results_path)

    write()
    verify_snapshot(batch, plan)
    verify_assets(plan["external_assets_sha256"])
    (batch / "previews").mkdir()
    mode, slowest = "preview_only", {}
    command = ["bash", str(batch / "code/hpc/inner/render_pruning_workflow.sh")]
    for index, row in enumerate(plan["runs"]):
        left = float(end_unix_s) - EXIT_MARGIN_S - clock()
        needed = time_needed(mode, slowest.get(mode))
        if left < needed:
            document["stopped"] = {"reason": "time", "before_index": index, "left_s": left, "needed_s": needed}
            break
        output = batch / "previews" / run_label(index, row)
        output.mkdir()
        env = run_environment(plan, row, batch, output, environment)
        if mode == "short_recording":
            env.pop("PRUNING_PREVIEW_ONLY", None)
            env["PRUNING_RENDER_FRAMES"] = str(SHORT_RECORDING_FRAMES)
        started = clock()
        code, timed_out = run(command, env, min(MODES[mode]["timeout_s"], left), output / "recorder.log")
        ended = clock()
        state = preview_state(output, mode)
        document["spurs"].append(
            {
                "index": index,
                "target_tree_index": row["target_tree_index"],
                "component_first_vertex": row["component_first_vertex"],
                "output": str(output.relative_to(batch)),
                "mode": mode,
                "launched_unix_s": started,
                "ended_unix_s": ended,
                "wall_s": ended - started,
                "exit_code": code,
                "timed_out": timed_out,
                "preview_complete": state["complete"],
                "stage": state["stage"],
                "task_outcome": state["task_outcome"],
                "error": state["error"],
                "seed_pixel_xy": state["seed_pixel_xy"],
                "oracle_visible": state["oracle_visible"],
                "recorder_clock": state["clock"],
                "startup_contact_force_n": state["startup_contact_force_n"],
                "passed_startup_check": state["passed_startup_check"],
                "layout_refused": state["layout_refused"],
                # Written into the plan before the job: where the spur is in the list, and what the known-map
                # planner's home-pose clearance said the start-up check would do. A count, never a grade.
                "list_part": row.get("list_part"),
                "home_check": row.get("home_check"),
                "agrees_with_home_check": home_check_agreement(row, state),
            }
        )
        if state["complete"] and not timed_out:
            slowest[mode] = max(slowest.get(mode, 0.0), ended - started)
        print(
            f"PREVIEW {index} tree{row['target_tree_index']} v{row['component_first_vertex']} {mode} "
            f"wall={ended - started:.1f}s exit={code} timed_out={timed_out} complete={state['complete']} "
            f"visible={state['oracle_visible']} refused={state['layout_refused']}",
            flush=True,
        )
        if row.get("smoke"):
            # Unscored spurs at the head of a list of chosen starts. One that fails stops the job: the unmodified
            # recorder cannot start there, so there is no fallback, and the rest would fail the same way.
            problem = not_as_planned(row, output) if state["complete"] else (state["error"] or "no preview")
            document["spurs"][-1]["smoke_problem"] = problem
            if problem:
                document["stopped"] = {"reason": "smoke", "at_index": index, "problem": problem}
                write()
                break
        if row.get("chosen_start") is not None:
            write()
            continue
        counted = [spur for spur in document["spurs"] if counts_for_fallback(spur)]
        if (
            mode == "preview_only"
            and document["fallback"] is None
            and len(counted) == FALLBACK_AFTER_SPURS
            and counts_for_fallback(document["spurs"][-1])
            and not any(spur["preview_complete"] and not spur["timed_out"] for spur in counted)
        ):
            mode = "short_recording"
            document["fallback"] = {
                "from_index": index + 1,
                "reason": (
                    f"none of the first {FALLBACK_AFTER_SPURS} spurs whose layout was not refused at start-up "
                    "left a complete preview in time"
                ),
                "counted_indexes": [spur["index"] for spur in counted],
                "frames": SHORT_RECORDING_FRAMES,
            }
        document["mode"] = mode
        write()
    else:
        document["stopped"] = {"reason": "list_exhausted"}
    document["ended_unix_s"] = clock()
    write()
    return document


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    end = os.environ.get("PREVIEW_SWEEP_END_UNIX")
    if not end:
        parser.error("PREVIEW_SWEEP_END_UNIX is required: when the allocation ends (hpc/slurm/preview_sweep.sbatch)")
    document = sweep(args.batch_dir, float(end))
    complete = sum(spur["preview_complete"] for spur in document["spurs"])
    print(f"PREVIEW SWEEP: {len(document['spurs'])} spurs started, {complete} complete, stopped {document['stopped']}")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
