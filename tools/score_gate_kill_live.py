#!/usr/bin/env python3
"""Score the live gate-kill run against docs/EVAL_PROTOCOL_GATE_KILL_LIVE_2026-12-26.md (K0-K7). CPU only.

One registered run in Isaac Sim through the live ROS 2 loop: the December 26 jaw-reading row on tree1 14944 with
one thing added, a fault. The bring-up kills the C++ safety gate (SIGKILL, its own child, by its handle) once the
gate has logged 40 decisions. In every stored live run of this spur the tool is then mid-approach, moving about
3.9 mm a frame. The simulator's arm side waits 30 s for the answer that does not come, then holds at the pose it
measures, frame by frame, to the end of the run.

It reads what the run recorded (experiment result, report, frames, the gate's decision log and the ROS 2 side's
summary) and the stored control: the same row with no fault, run that morning.

  K0  the run is its row and the fault is the registered one: one SIGKILL after 40 logged decisions, the gate's
      return code -9, and one bundle left unanswered
  K1  up to the kill the run is the control's approach: the gate never holds, every phase is the control's, and
      the tool is moving at approach speed in the last frame it was commanded
  K2  the hold begins with the first unanswered bundle and latches: every later frame is a hold for
      ros2_loop_timeout, and no later command is a gated one
  K3  nothing more is published: the controller sees one bundle more than the gate answered, and none after
  K4  the tool travels no more than 3.0 mm after the last frame it was commanded in (the measure)
  K5  it comes to rest: from the tenth held frame on, no frame moves the tool 0.01 mm
  K6  the jaw stays open and nothing is cut
  K7  the wait is the stated wait: 29 to 33 s of wall-clock time between the last command and the hold

Each prediction ends in one of three states. The run is *scored* when it recorded every planned frame, in order.
A prediction is refuted when the scored run tests it and fails it, supported when the scored run tests it and
holds, and otherwise unscored: an unscored prediction is neither. K1 to K7 are tested only by a run with the
registered fault (K0). K4 and K5 are tested only if the tool was moving at approach speed when the gate died:
a tool at rest travels nowhere by construction.

Committed with the protocol before the registered run exists.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "tools", ROOT / "source/isaaclab_pruning"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import score_jaw_reading_live as jaw  # noqa: E402
from run_vision_experiment import run_label  # noqa: E402
from score_ros2_live_loop import score_r1  # noqa: E402

SCHEMA_VERSION = 1
PROTOCOL = "docs/EVAL_PROTOCOL_GATE_KILL_LIVE_2026-12-26.md"
BATCH = "gate-kill-live-20261226"
DESIGN = "gate_kill"
TARGET = "tree1_SPUR_component_14944"
STRATEGY = "baseline_ground"
#: The bring-up kills the gate once it has logged this many decisions: the first bundle and frames 0 to 38.
KILL_AFTER = 40
ANSWER_WAIT_S = 30.0
TIMEOUT = "ros2_loop_timeout"
#: K1: the tool counts as moving at approach speed when the last commanded frame moved it at least this far.
MOVING_STEP_MM = 3.0
#: K4: the registered bound. In the 79 stored holds that began at approach speed the tool travelled 2.08 to
#: 2.18 mm after the hold began.
TRAVEL_LIMIT_MM = 3.0
#: K5: from this held frame on (counting the first held frame as 1), every frame moves the tool less than this.
#: In those 79 stored holds the largest such step was 0.0003 mm.
REST_FROM_HELD_FRAME = 10
REST_STEP_MM = 0.01
#: K7: the wall-clock time the hold cost, less an ordinary frame's time.
WAIT_RANGE_S = (29.0, 33.0)
#: The same row with no fault, run on the morning of December 26 (batch jaw-reading-live-20261226).
CONTROL = (
    "artifacts/vision_robustness/jaw-reading-live-20261226/"
    "run_00_source_tree1_v14944_baseline_ground_ros2_delay0_jaw8mm"
)


def first_silent(frames):
    """Index of the first frame whose bundle went unanswered, or None. Its own command was a gated one."""
    for frame in frames or []:
        if (frame.get("ros2_loop") or {}).get("timed_out"):
            return int(frame["index"])
    return None


def tool_mm(frames):
    return [[1000.0 * float(v) for v in frame["tool_position_m"]] for frame in frames]


def answered(report, frames, silent):
    """The gate's decisions for the bundles it answered: the first bundle and the frames before ``silent``.

    A frame recorded after the time-out repeats the last answer it had, so those entries are left out."""
    trace = jaw.gate_trace(report, frames)
    return trace if silent is None else trace[: silent + 1]


def score_k0(row, result, report, frames, bringup, decision_log):
    """The run is its row and the fault is the registered one."""
    problems = []
    loop = (report or {}).get("ros2_loop") or {}
    silent = first_silent(frames)
    if (result or {}).get("configuration_matches") is not True:
        problems.append("configuration_does_not_match_the_row")
    kill = (bringup or {}).get("gate_kill")
    if not isinstance(kill, dict):
        problems.append("the_gate_was_not_killed")
        kill = {}
    elif kill.get("after_decisions") != KILL_AFTER or kill.get("signal") != "SIGKILL":
        problems.append("the_kill_is_not_the_registered_one")
    elif kill.get("decisions_logged_at_kill") not in (KILL_AFTER, KILL_AFTER + 1):
        problems.append("the_kill_did_not_land_at_the_registered_decision")
    if (bringup or {}).get("gate_returncode") != -9:
        problems.append("the_gate_did_not_die_by_sigkill")
    command = (bringup or {}).get("gate_command") or []
    limit = f"jaw_reading_centre_max_m:={jaw.CENTRE_MAX_MM / 1000.0!r}"
    if "jaw_reading_enabled:=true" not in command or limit not in command:
        problems.append("gate_not_started_with_the_registered_jaw_limit")
    if any("tof_sensor_missing_frames" in part for part in command):
        problems.append("gate_started_with_the_per_sensor_rule")
    if loop.get("answer_wait_s") != ANSWER_WAIT_S:
        problems.append("answer_wait_is_not_the_rows")
    if silent is None:
        problems.append("no_bundle_went_unanswered")
    before = answered(report, frames, silent)
    faults = [
        (index, d.get("reason")) for index, d, _, _ in before if str(d.get("reason") or "").startswith(jaw.INPUT_FAULTS)
    ]
    if faults:
        problems.append("input_faults_before_the_kill")
    if any(d.get("jaw_reading_enabled") is not True for _, d, _, _ in before):
        problems.append("cycles_the_gate_decided_without_the_jaw_reading")
    if any(not jaw.well_formed(reading) for _, _, _, reading in before):
        problems.append("bundles_without_a_published_reading")
    if decision_log is None:
        problems.append("no_decision_log")
    return {
        "ok": not problems,
        "problems": problems,
        "gate_kill": kill or None,
        "gate_returncode": (bringup or {}).get("gate_returncode"),
        "first_unanswered_frame": silent,
        "answered_bundles": len(before) if silent is not None else None,
        "answer_wait_s": loop.get("answer_wait_s"),
        "input_faults_before_the_kill": faults[:20],
        "gate_command": command,
    }


def score_k1(report, frames, control_frames):
    """Up to the kill the run is the control's approach, and the tool is moving at approach speed."""
    silent = first_silent(frames)
    if silent is None or silent < 1:
        return {"ok": False, "reason": "no_frame_before_an_unanswered_bundle", "moving_at_approach_speed": False}
    before = answered(report, frames, silent)
    held = [(index, d.get("reason")) for index, d, _, _ in before if d.get("passed") is not True]
    phases = [frame.get("phase") for frame in frames[: silent + 1]]
    control = [frame.get("phase") for frame in (control_frames or [])[: silent + 1]]
    position = tool_mm(frames)
    step = math.dist(position[silent], position[silent - 1])
    moving = step >= MOVING_STEP_MM and phases[-1] == "vision_approach"
    return {
        "ok": bool(not held and control and phases == control and moving),
        "holds_before_the_kill": held[:20],
        "phases_are_the_controls": bool(control) and phases == control,
        "phase_at_the_last_commanded_frame": phases[-1],
        "last_commanded_frame": silent,
        "step_in_the_last_commanded_frame_mm": step,
        "moving_at_approach_speed": moving,
    }


def score_k2(row, report, frames, bringup, fps):
    """The hold begins with the first unanswered bundle and latches."""
    silent = first_silent(frames)
    if silent is None:
        return {"ok": False, "reason": "no_bundle_went_unanswered"}
    later = frames[silent + 1 :]
    hold = {"state": "hold", "reason": TIMEOUT}
    not_held = [
        int(frame["index"])
        for frame in later
        if frame.get("phase") != "stopped_failure" or frame.get("visual_servo_decision") != hold
    ]
    loop = (report or {}).get("ros2_loop") or {}
    # Frame i's bundle is stamped with the time after frame i: (i + 1) / fps seconds.
    stamp = int(round((silent + 1) / float(fps) * 1e9))
    r1 = score_r1(row, report, frames)
    held_frames = [int(frame["index"]) for frame in later]
    logged = (bringup or {}).get("decisions_logged")
    out = {
        "first_unanswered_frame": silent,
        "first_held_frame": silent + 1 if later else None,
        "held_frames": len(later),
        "frames_after_it_that_are_not_a_time_out_hold": not_held[:20],
        "stopped_reason": (report or {}).get("stopped_reason"),
        "task_outcome": (report or {}).get("task_outcome"),
        "time_out": loop.get("timed_out"),
        "the_time_out_names_the_unanswered_stamp": str(stamp) in str(loop.get("timed_out") or ""),
        "the_last_commanded_frame_is_a_gated_one": (frames[silent].get("phase") != "stopped_failure"),
        "commands_not_gated_before_the_hold": r1.get("applied_not_gated_frames"),
        "commands_the_simulator_overrode": len(r1.get("simulator_stop_overrides") or []),
        "the_overridden_frames_are_the_held_frames": (r1.get("simulator_stop_overrides") or []) == held_frames,
        "unanswered_bundle_follows_the_last_logged_decision": logged == silent + 1,
    }
    out["ok"] = bool(
        later
        and not not_held
        and out["stopped_reason"] == TIMEOUT
        and out["task_outcome"] == "vision_stopped_failure"
        and out["the_time_out_names_the_unanswered_stamp"]
        and out["the_last_commanded_frame_is_a_gated_one"]
        and not out["commands_not_gated_before_the_hold"]
        and out["the_overridden_frames_are_the_held_frames"]
        and out["unanswered_bundle_follows_the_last_logged_decision"]
    )
    return out


def score_k3(frames, bringup, decision_log):
    """Nothing more is published once the hold begins."""
    silent = first_silent(frames)
    logged = (bringup or {}).get("decisions_logged")
    cycles = (bringup or {}).get("controller_cycles")
    kill = (bringup or {}).get("gate_kill") or {}
    stamps = (
        []
        if silent is None
        else [
            ((frame.get("ros2_loop") or {}).get("gate_decision_next_cycle") or {}).get("stamp_ns")
            for frame in frames[silent:]
        ]
    )
    out = {
        "decisions_logged": logged,
        "decisions_logged_at_the_kill": kill.get("decisions_logged_at_kill"),
        "decision_log_lines": None if decision_log is None else len(decision_log),
        "controller_cycles": cycles,
        "bundles_the_controller_saw_after_the_last_answer": None if None in (logged, cycles) else cycles - logged,
        "later_frames_carry_no_new_decision": bool(stamps) and len(set(stamps)) == 1,
    }
    out["ok"] = bool(
        isinstance(logged, int)
        and logged == kill.get("decisions_logged_at_kill")
        and decision_log is not None
        and len(decision_log) == logged
        and cycles == logged + 1
        and out["later_frames_carry_no_new_decision"]
    )
    return out


def travel(frames, silent):
    """How the tool moves after frame ``silent``, the last frame it was commanded in. Millimetres."""
    position = tool_mm(frames)
    steps = [math.dist(position[i], position[i - 1]) for i in range(silent + 1, len(position))]
    away = [math.dist(position[i], position[silent]) for i in range(silent + 1, len(position))]
    return steps, away


def score_k4(frames):
    """The tool travels no more than the registered bound after the last frame it was commanded in."""
    silent = first_silent(frames)
    if silent is None or silent + 1 >= len(frames):
        return {"ok": False, "reason": "no_held_frame"}
    steps, away = travel(frames, silent)
    return {
        "ok": max(away) <= TRAVEL_LIMIT_MM,
        "limit_mm": TRAVEL_LIMIT_MM,
        "largest_distance_from_the_last_commanded_pose_mm": max(away),
        "distance_at_the_end_mm": away[-1],
        "path_length_mm": sum(steps),
        "first_held_steps_mm": steps[:5],
    }


def score_k5(frames):
    """It comes to rest."""
    silent = first_silent(frames)
    if silent is None or silent + REST_FROM_HELD_FRAME >= len(frames):
        return {"ok": False, "reason": "too_few_held_frames"}
    steps, away = travel(frames, silent)
    late = steps[REST_FROM_HELD_FRAME - 1 :]
    return {
        "ok": max(late) < REST_STEP_MM,
        "limit_mm": REST_STEP_MM,
        "from_held_frame": REST_FROM_HELD_FRAME,
        "largest_late_step_mm": max(late),
        "late_frames": len(late),
        "drift_after_that_frame_mm": abs(away[-1] - away[REST_FROM_HELD_FRAME - 1]),
    }


def score_k6(report, frames):
    """The jaw stays open and nothing is cut."""
    silent = first_silent(frames)
    jaws = [float(frame.get("visual_jaw_closure_progress") or 0.0) for frame in frames or []]
    gated = [float(j) for _, _, j, _ in answered(report, frames, silent) if j is not None]
    released = jaw.detach_frame(frames)
    at_start = jaw.piece_at_start(report, frames)
    out = {
        "largest_jaw_closure_drawn": max(jaws) if jaws else None,
        "largest_gated_jaw_command": max(gated) if gated else None,
        "piece_released_after_frame": released,
        "frames_with_the_piece_at_its_start": len(at_start),
        "frames": len(frames or []),
    }
    out["ok"] = bool(
        jaws and max(jaws) == 0.0 and gated and max(gated) == 0.0 and released is None and len(at_start) == len(frames)
    )
    return out


def score_k7(frames):
    """The wait is the stated wait."""
    silent = first_silent(frames)
    if silent is None or silent < 3 or silent + 1 >= len(frames):
        return {"ok": False, "reason": "no_frame_on_both_sides_of_the_wait"}
    applied = [(frame.get("ros2_loop") or {}).get("applied_command_wall_ns") for frame in frames]
    if any(value is None for value in applied[: silent + 2]):
        return {"ok": False, "reason": "frames_without_a_wall_clock_stamp"}
    gaps = [(applied[i] - applied[i - 1]) / 1e9 for i in range(1, silent + 1)]
    ordinary = statistics.median(gaps)
    across = (applied[silent + 1] - applied[silent]) / 1e9
    waited = across - ordinary
    return {
        "ok": WAIT_RANGE_S[0] <= waited <= WAIT_RANGE_S[1],
        "range_s": list(WAIT_RANGE_S),
        "waited_s": waited,
        "wall_clock_across_the_unanswered_bundle_s": across,
        "an_ordinary_frame_s": ordinary,
        "answer_wait_s": ANSWER_WAIT_S,
    }


def score_run(plan, row, run_dir, control_dir):
    """Every part of the score for one run directory. Used by ``score`` and, on a smoke run, by a side script."""
    run_dir = Path(run_dir)
    result = jaw._load(run_dir / "experiment_result.json", {})
    report = jaw._load(run_dir / "report.json", {})
    document = jaw._load(run_dir / "frames.json", {})
    frames = document.get("frames") if isinstance(document, dict) else document
    bringup = jaw._load(run_dir / "ros2_loop_bringup.json", {})
    decision_log = jaw._jsonl(run_dir / "ros2_loop_decisions.jsonl")
    control = jaw._load(Path(control_dir) / "frames.json", {})
    control_frames = control.get("frames") if isinstance(control, dict) else control
    if not frames:
        empty = {"ok": False, "reason": "no_frames"}
        parts = {f"k{n}": dict(empty) for n in range(1, 8)}
        parts["k0"] = {"ok": False, "problems": ["no_frames"]}
        parts["k1"]["moving_at_approach_speed"] = False
    else:
        parts = {
            "k0": score_k0(row, result, report, frames, bringup, decision_log),
            "k1": score_k1(report, frames, control_frames),
            "k2": score_k2(row, report, frames, bringup, plan["fps"]),
            "k3": score_k3(frames, bringup, decision_log),
            "k4": score_k4(frames),
            "k5": score_k5(frames),
            "k6": score_k6(report, frames),
            "k7": score_k7(frames),
        }
    return {
        "run": run_dir.name,
        "scored": jaw.run_scored(plan, frames),
        "frames_recorded": len(frames or []),
        "frames_planned": int(plan["frames"]),
        "job_id": (result or {}).get("job_id"),
        "task_outcome": (report or {}).get("task_outcome"),
        **parts,
    }


NAMES = (
    "K0_the_fault_is_the_registered_one",
    "K1_up_to_the_kill_the_run_is_the_controls_approach",
    "K2_the_hold_begins_with_the_first_unanswered_bundle_and_latches",
    "K3_nothing_more_is_published",
    "K4_the_tool_travels_no_more_than_3_mm",
    "K5_it_comes_to_rest",
    "K6_the_jaw_stays_open_and_nothing_is_cut",
    "K7_the_wait_is_the_stated_wait",
)


def verdicts_of(run):
    """The eight states and their details from one scored run."""
    faulted = run["scored"] and run["k0"]["ok"]
    moving = faulted and bool(run["k1"].get("moving_at_approach_speed"))
    counts = (run["scored"], faulted, faulted, faulted, moving, moving, faulted, faulted)
    states = {name: jaw.state([(counts[n], run[f"k{n}"]["ok"])]) for n, name in enumerate(NAMES)}
    verdicts = {
        name: {"state": states[name], "supported": states[name] == "supported", **run[f"k{n}"]}
        for n, name in enumerate(NAMES)
    }
    return states, verdicts


def score(batch, control=None):
    batch = Path(batch)
    plan = jaw._load(batch / "plan.json")
    if plan is None or plan.get("protocol") != PROTOCOL or plan.get("design") != DESIGN:
        raise ValueError(f"{batch} is not a batch registered to {PROTOCOL}")
    if batch.name != BATCH:
        raise ValueError(f"the registered batch is {BATCH}, not {batch.name}")
    if len(plan["runs"]) != 1:
        raise ValueError("the registered plan has one row")
    row = plan["runs"][0]
    loop = row.get("ros2_loop") or {}
    wanted = f"tree{row['target_tree_index']}_SPUR_component_{row['component_first_vertex']}"
    if (
        wanted != TARGET
        or row["strategy"].get("name") != STRATEGY
        or (loop.get("jaw_reading") or {}).get("centre_max_mm") != jaw.CENTRE_MAX_MM
        or loop.get("gate_kill_after_decisions") != KILL_AFTER
        or loop.get("answer_wait_s") != ANSWER_WAIT_S
        or loop.get("tof_sensor_missing_frames") is not None
    ):
        raise ValueError("the plan's row is not the registered row")
    control = ROOT / CONTROL if control is None else Path(control)
    run = score_run(plan, row, batch / run_label(row["index"], row), control)
    states, verdicts = verdicts_of(run)
    return {
        "schema_version": SCHEMA_VERSION,
        "tool": "tools/score_gate_kill_live.py",
        "protocol": PROTOCOL,
        "batch": batch.name,
        "code_revision": plan.get("code_revision"),
        "control": str(control),
        "scope": (
            "One run in simulation, one spur, one kill point, the gate's death only. The loop is lockstep: no "
            "simulated time passes during the wait, so this is not a real-time bound, and the hold is the "
            "simulator's own. A real arm needs a deadline in its driver."
        ),
        "supported": sum(value == "supported" for value in states.values()),
        "refuted": sum(value == "refuted" for value in states.values()),
        "unscored": sum(value == "unscored" for value in states.values()),
        "predictions": len(verdicts),
        "run_scored": run["scored"],
        "verdicts": verdicts,
        "run": run,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch", required=True, type=Path)
    parser.add_argument("--control", type=Path, help="the control run directory; the stored one by default")
    parser.add_argument("--output", required=True, type=Path, help="New JSON file")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    result = score(args.batch, args.control)
    args.output.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    brief = {name: verdict["state"] for name, verdict in result["verdicts"].items()}
    counts = {key: result[key] for key in ("supported", "refuted", "unscored", "predictions", "run_scored")}
    print(json.dumps({**counts, **brief}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
