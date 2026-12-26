#!/usr/bin/env python3
"""Score the live per-sensor ToF run against docs/EVAL_PROTOCOL_TOF_PER_SENSOR_LIVE_2026-12-26.md (S0-S5). CPU only.

One registered run in Isaac Sim through the live ROS 2 loop: the December 26 jaw-reading row on tree1 14944
(ground relief on, the jaw reading on at 8 mm, no modelled delay) with one thing added, the C++ safety gate's
optional per-sensor ToF rule at 4 cycles. The rule holds the arm once either ToF sensor has had no usable zone
for 4 cycles in a row; the pooled rule cannot see one sensor going blind while the other still sees something.

It reads what the run recorded (experiment result, report, frames, the gate's decision log and the ROS 2 side's
summary) and the stored control: the same row without the rule, run that morning.

  S0  the run is its row, and the rule ran in every cycle: the limit was sent, the gate was started with it, and
      every one of the gate's decisions carries the limit and both counters. Everything the jaw-reading row
      needed on December 26 holds as well
  S1  the rule does not stop the known cut: the gate never holds, and no decision names one sensor
  S2  the cut goes through: all 17 checks pass, the jaw closes on accepted readings, the piece is released
  S3  the run keeps the control's timing: the same phases in the same order, each starting within 3 frames of
      where it started without the rule
  S4  neither sensor is counted blind in any cycle: both counters stay at 0
  S5  no bundle goes unanswered under the 30 s answer wait

Each prediction ends in one of three states. The run is *scored* when it recorded every planned frame, in order.
A prediction is refuted when the scored run tests it and fails it, supported when the scored run tests it and
holds, and otherwise unscored: an unscored prediction is neither. S1 to S5 are tested only by a run that is its
row (S0).

What the result does to the gate's default is registered in the protocol and repeated in the output
(``default_follows``): the rule becomes the default only when S0, S1 and S2 are all supported.

Committed with the protocol before the registered run exists.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "tools", ROOT / "source/isaaclab_pruning"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import score_jaw_reading_live as jaw  # noqa: E402
from run_vision_experiment import run_label  # noqa: E402

SCHEMA_VERSION = 1
PROTOCOL = "docs/EVAL_PROTOCOL_TOF_PER_SENSOR_LIVE_2026-12-26.md"
BATCH = "tof-per-sensor-live-20261226"
DESIGN = "tof_per_sensor"
TARGET = "tree1_SPUR_component_14944"
STRATEGY = "baseline_ground"
#: The rule's limit in the registered row: consecutive cycles without a usable zone on one sensor.
LIMIT = 4
ANSWER_WAIT_S = 30.0
ONE_SENSOR = ("tof_left_missing", "tof_right_missing")
#: How far a phase may start from where it started in the control. Chosen after the smoke run: with the rule on
#: and no hold, a rerun of one spur started its phases 1, 1, 1 and 2 frames earlier than that spur's run of the
#: same morning. 3 is that with one frame of room.
PHASE_TOLERANCE_FRAMES = 3
#: The same row without the rule, run on the morning of December 26 (batch jaw-reading-live-20261226).
CONTROL = (
    "artifacts/vision_robustness/jaw-reading-live-20261226/"
    "run_00_source_tree1_v14944_baseline_ground_ros2_delay0_jaw8mm"
)


def decisions_of(report, frames):
    """The gate's decision for every sensor bundle, in order: ``(frame index or -1, decision)``."""
    return [(index, decision) for index, decision, _, _ in jaw.gate_trace(report, frames)]


def counters(decision):
    """The decision's two per-sensor counters as ``(left, right)``, or None when it does not carry them."""
    value = decision.get("tof_sensor_missing_frames")
    if isinstance(value, list) and len(value) == 2 and all(isinstance(v, int) and v >= 0 for v in value):
        return int(value[0]), int(value[1])
    return None


def phase_starts(frames):
    """``[frame index, phase]`` at every frame where the recorded phase changes."""
    starts, last = [], None
    for frame in frames or []:
        if frame.get("phase") != last:
            last = frame.get("phase")
            starts.append([int(frame["index"]), last])
    return starts


def score_s0(row, result, report, frames, bringup, decision_log):
    """The run is its row and the rule ran in every cycle."""
    base = jaw.score_l0(row, result, report, frames, bringup, decision_log)
    problems = list(base["problems"])
    loop = (report or {}).get("ros2_loop") or {}
    trace = decisions_of(report, frames)
    if (loop.get("config") or {}).get("tof_sensor_missing_frames") != LIMIT:
        problems.append("limit_not_sent_to_the_ros2_side")
    command = (bringup or {}).get("gate_command") or []
    if f"tof_sensor_missing_frames:={LIMIT}" not in command:
        problems.append("gate_not_started_with_the_limit")
    if (bringup or {}).get("gate_kill") is not None:
        problems.append("the_gate_was_killed")
    without_limit = [index for index, d in trace if d.get("tof_sensor_missing_limit") != LIMIT]
    without_counters = [index for index, d in trace if counters(d) is None]
    if without_limit:
        problems.append("decisions_without_the_limit")
    if without_counters:
        problems.append("decisions_without_both_counters")
    if loop.get("answer_wait_s") != ANSWER_WAIT_S:
        problems.append("answer_wait_is_not_the_rows")
    return {
        "ok": not problems,
        "problems": problems,
        "cycles": len(trace),
        "limit_sent": (loop.get("config") or {}).get("tof_sensor_missing_frames"),
        "decisions_with_the_limit": len(trace) - len(without_limit),
        "decisions_with_both_counters": len(trace) - len(without_counters),
        "decisions_without_the_limit": without_limit[:20],
        "decisions_without_both_counters": without_counters[:20],
        "answer_wait_s": loop.get("answer_wait_s"),
        "gate_command": command,
        "as_the_jaw_reading_row": base,
    }


def score_s1(report, frames):
    """The rule does not stop the known cut."""
    trace = decisions_of(report, frames)
    held = [(index, d.get("reason")) for index, d in trace if d.get("passed") is not True]
    named = [
        [index, key, d.get(key)]
        for index, d in trace
        for key in ("reason", "latched_reason", "tof_reason")
        if d.get(key) in ONE_SENSOR
    ]
    return {
        "ok": not held and not named,
        "held_cycles": len(held),
        "first_hold": None if not held else {"index": held[0][0], "reason": held[0][1]},
        "decisions_naming_one_sensor": named[:20],
    }


def score_s2(result, grade, report, frames):
    """The cut goes through: the December 26 rule for the kept spur (L1 of the jaw-reading protocol)."""
    return jaw.score_l1(result, grade, report, frames)


def score_s3(frames, control_frames):
    """The run keeps the control's timing: the control's phases, in its order, each within the tolerance."""
    here, there = phase_starts(frames), phase_starts(control_frames)
    same_phases = [phase for _, phase in here] == [phase for _, phase in there]
    shifts = [a[0] - b[0] for a, b in zip(here, there)] if same_phases else None
    return {
        "ok": bool(control_frames) and same_phases and max(abs(shift) for shift in shifts) <= PHASE_TOLERANCE_FRAMES,
        "phase_starts": here,
        "control_phase_starts": there,
        "same_phases_in_the_same_order": same_phases,
        "shift_frames": shifts,
        "tolerance_frames": PHASE_TOLERANCE_FRAMES,
    }


def score_s4(report, frames):
    """Neither sensor is counted blind in any cycle."""
    counts = [counters(d) for _, d in decisions_of(report, frames)]
    stated = [c for c in counts if c is not None]
    largest = {
        "left": max((c[0] for c in stated), default=None),
        "right": max((c[1] for c in stated), default=None),
    }
    blind = [index for (index, _), c in zip(decisions_of(report, frames), counts) if c is not None and max(c) > 0]
    return {
        "ok": bool(stated) and len(stated) == len(counts) and largest == {"left": 0, "right": 0},
        "largest_count": largest,
        "limit": LIMIT,
        "cycles_with_a_sensor_counted_blind": len(blind),
        "first_such_cycles": blind[:20],
    }


def score_s5(report, frames):
    """No bundle goes unanswered under the answer wait."""
    loop = (report or {}).get("ros2_loop") or {}
    silent = [int(f["index"]) for f in frames or [] if (f.get("ros2_loop") or {}).get("timed_out")]
    trips = [(loop.get("initial_cycle") or {}).get("round_trip_s")]
    trips += [(f.get("ros2_loop") or {}).get("round_trip_s") for f in frames or []]
    known = [float(t) for t in trips if t is not None]
    return {
        "ok": not loop.get("timed_out") and not silent and len(known) == len(trips) and max(known) < ANSWER_WAIT_S,
        "timed_out": loop.get("timed_out"),
        "frames_after_a_time_out": silent[:20],
        "answers_timed": len(known),
        "bundles": len(trips),
        "slowest_answer_s": max(known) if known else None,
        "answer_wait_s": ANSWER_WAIT_S,
    }


def default_follows(states):
    """What the registered rule says the result does to the gate's default."""
    needed = ("S0_the_run_is_its_row_and_the_rule_ran", "S1_the_rule_does_not_stop_the_cut", "S2_the_cut_goes_through")
    if all(states[name] == "supported" for name in needed):
        return "the_rule_becomes_the_default_at_4_cycles"
    return "the_default_stays_off"


def score_run(plan, row, run_dir, control_dir):
    """Every part of the score for one run directory. Used by ``score`` and, on a smoke run, by a side script."""
    run_dir = Path(run_dir)
    result = jaw._load(run_dir / "experiment_result.json", {})
    report = jaw._load(run_dir / "report.json", {})
    document = jaw._load(run_dir / "frames.json", {})
    frames = document.get("frames") if isinstance(document, dict) else document
    grade = jaw._load(run_dir / "sequence_grade.json", {})
    bringup = jaw._load(run_dir / "ros2_loop_bringup.json", {})
    control = jaw._load(Path(control_dir) / "frames.json", {})
    control_frames = control.get("frames") if isinstance(control, dict) else control
    scored = jaw.run_scored(plan, frames)
    if not frames:
        empty = {"ok": False, "reason": "no_frames"}
        parts = {"s0": {"ok": False, "problems": ["no_frames"]}, **{f"s{n}": dict(empty) for n in range(1, 6)}}
    else:
        parts = {
            "s0": score_s0(row, result, report, frames, bringup, jaw._jsonl(run_dir / "ros2_loop_decisions.jsonl")),
            "s1": score_s1(report, frames),
            "s2": score_s2(result, grade, report, frames),
            "s3": score_s3(frames, control_frames),
            "s4": score_s4(report, frames),
            "s5": score_s5(report, frames),
        }
    return {
        "run": run_dir.name,
        "scored": scored,
        "frames_recorded": len(frames or []),
        "frames_planned": int(plan["frames"]),
        "job_id": (result or {}).get("job_id"),
        "pass": (result or {}).get("ok") is True,
        "failed_checks": (grade or {}).get("failed_checks"),
        "task_outcome": (report or {}).get("task_outcome"),
        **parts,
    }


def verdicts_of(run):
    """The six states and their details from one scored run."""
    tested = run["scored"] and run["s0"]["ok"]
    states = {
        "S0_the_run_is_its_row_and_the_rule_ran": jaw.state([(run["scored"], run["s0"]["ok"])]),
        "S1_the_rule_does_not_stop_the_cut": jaw.state([(tested, run["s1"]["ok"])]),
        "S2_the_cut_goes_through": jaw.state([(tested, run["s2"]["ok"])]),
        "S3_the_run_keeps_the_controls_timing": jaw.state([(tested, run["s3"]["ok"])]),
        "S4_neither_sensor_is_counted_blind": jaw.state([(tested, run["s4"]["ok"])]),
        "S5_no_bundle_goes_unanswered": jaw.state([(tested, run["s5"]["ok"])]),
    }
    details = dict(zip(states, (run[f"s{n}"] for n in range(6)), strict=True))
    verdicts = {
        name: {"state": value, "supported": value == "supported", **details[name]} for name, value in states.items()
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
        or loop.get("tof_sensor_missing_frames") != LIMIT
        or loop.get("answer_wait_s") != ANSWER_WAIT_S
        or loop.get("gate_kill_after_decisions") is not None
    ):
        raise ValueError("the plan's row is not the registered row")
    control = ROOT / CONTROL if control is None else Path(control)
    run = score_run(plan, row, batch / run_label(row["index"], row), control)
    states, verdicts = verdicts_of(run)
    return {
        "schema_version": SCHEMA_VERSION,
        "tool": "tools/score_tof_per_sensor_live.py",
        "protocol": PROTOCOL,
        "batch": batch.name,
        "code_revision": plan.get("code_revision"),
        "control": str(control),
        "scope": (
            "One run in simulation, on one spur seen before, with working ideal sensors. It can show the rule does "
            "not stop a known cut in closed loop. It cannot show the rule catching a dead sensor: the simulated "
            "sensors do not fail."
        ),
        "supported": sum(value == "supported" for value in states.values()),
        "refuted": sum(value == "refuted" for value in states.values()),
        "unscored": sum(value == "unscored" for value in states.values()),
        "predictions": len(verdicts),
        "run_scored": run["scored"],
        "default_follows": default_follows(states),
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
    print(json.dumps({**counts, **brief, "default_follows": result["default_follows"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
