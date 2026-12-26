#!/usr/bin/env python3
"""Score the live jaw-reading runs against docs/EVAL_PROTOCOL_JAW_READING_LIVE_2026-12-26.md (L0-L4). CPU only.

Two registered runs in Isaac Sim, each through the live ROS 2 loop with the simulated jaw-range sensor
(``isaaclab_pruning.sensors.jaw_range_sensor``) publishing a reading with every sensor bundle and the C++ safety
gate reading it at an 8 mm centre limit:

  kept     tree1 14944, whose recorded closures the jaw rule keeps
  refused  tree0 8235, whose recorded closures the rule refuses: a neighbouring spur is between the jaws

It reads what the runs recorded (experiment result, report, frames, the gate's decision log and the ROS 2 side's
summary) and one file made after the runs: the offline cast of the same grid at the recorded poses
(``tools/cast_jaw_beams.py``, Open3D), which is the reading the rule was designed and scored on.

  L0  each run is what its row says: the sensor published with every bundle, the relay delivered every reading,
      the gate read one in every cycle, and the arm moved only on gated commands
  L1  the kept spur is cut: all 17 checks pass, the gate never holds, the jaw closes
  L2  the refused spur is not cut: the gate's first hold is jaw_reading_refused_during_closure, the jaw never
      moves, the piece is never released, and the arm holds from then on
  L3  on every recorded cycle the C++ node's live decision equals the Python reference replayed on the same
      inputs, published readings included
  L4  until the piece is released, the published readings equal the offline cast at the recorded poses

Each prediction ends in one of three states. A run is *scored* when it recorded every planned frame, in order.
A prediction is refuted by a scored run that tests it and fails it, supported when every run it needs is scored,
tests it and holds, and otherwise unscored: an unscored prediction is neither.

Committed with the protocol before any registered run exists.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "tools", ROOT / "source/isaaclab_pruning"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import export_gate_parity as egp  # noqa: E402
import gate_replay  # noqa: E402
from run_vision_experiment import run_label  # noqa: E402
from score_ros2_live_loop import score_r1  # noqa: E402

from isaaclab_pruning.task import jaw_reading as rule  # noqa: E402
from isaaclab_pruning.task.safety_gate import JAW_READING_REFUSED_DURING_CLOSURE  # noqa: E402

SCHEMA_VERSION = 1
PROTOCOL = "docs/EVAL_PROTOCOL_JAW_READING_LIVE_2026-12-26.md"
BATCH = "jaw-reading-live-20261226"
#: Registered rows in plan order: (role, target id).
ROWS = (("kept", "tree1_SPUR_component_14944"), ("refused", "tree0_SPUR_component_8235"))
STRATEGY = "baseline_ground"
CENTRE_MAX_MM = 8.0
BEAMS = 9
#: L4: a side may differ from the offline cast by one step of the 0.1 mm grid, never more.
RANGE_TOLERANCE_MM = 0.1
INPUT_FAULTS = ("input_missing", "invalid_")


def _load(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _jsonl(path):
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return None
    return [json.loads(line) for line in lines if line.strip()]


def well_formed(reading):
    """A published reading: a gap and nine near and nine far ranges."""
    return (
        isinstance(reading, dict)
        and isinstance(reading.get("gap_m"), float)
        and all(isinstance(reading.get(key), list) and len(reading[key]) == BEAMS for key in ("near_m", "far_m"))
    )


def gate_trace(report, frames):
    """The gate's decision for every sensor bundle of a run, in order: the preview's, then one per frame.

    Each entry is ``(frame index or -1, decision, gated jaw, published reading)``. Frame ``i``'s bundle is the one
    captured after frame ``i``; the recorder stores the gate's answer to it as ``gate_decision_next_cycle``."""
    loop = (report or {}).get("ros2_loop") or {}
    first = loop.get("initial_cycle") or {}
    trace = [(-1, first.get("gate_decision") or {}, first.get("gated_jaw"), first.get("jaw_ranges"))]
    for frame in frames or []:
        cycle = frame.get("ros2_loop") or {}
        trace.append(
            (
                int(frame["index"]),
                cycle.get("gate_decision_next_cycle") or {},
                cycle.get("gated_jaw_next_cycle"),
                cycle.get("jaw_ranges"),
            )
        )
    return trace


def score_l0(row, result, report, frames, bringup, decision_log):
    """The run is the registered row, and every part of the jaw-reading path worked in every cycle."""
    problems = []
    trace = gate_trace(report, frames)
    cycles = len(trace)
    if not frames:
        return {"ok": False, "problems": ["no_frames"]}
    if (result or {}).get("configuration_matches") is not True:
        problems.append("configuration_does_not_match_the_row")
    r1 = score_r1(row, report, frames)
    if not r1["ok"]:
        problems.append("ros2_did_not_drive_the_arm")
    unread = [index for index, _, _, reading in trace if not well_formed(reading)]
    if unread:
        problems.append("bundles_without_a_published_reading")
    not_read = [index for index, decision, _, _ in trace if decision.get("jaw_reading_enabled") is not True]
    if not_read:
        problems.append("cycles_the_gate_decided_without_the_jaw_reading")
    faults = [
        (index, decision.get("reason"))
        for index, decision, _, _ in trace
        if str(decision.get("reason") or "").startswith(INPUT_FAULTS)
    ]
    if faults:
        problems.append("input_faults")
    relay = (bringup or {}).get("jaw_range_relay") or {}
    relay_ok = (
        relay.get("received") == cycles
        and relay.get("relayed") == cycles
        and relay.get("rejected") == 0
        and relay.get("never_delivered") == 0
    )
    if not relay_ok:
        problems.append("relay_did_not_deliver_every_reading")
    command = (bringup or {}).get("gate_command") or []
    limit = f"jaw_reading_centre_max_m:={CENTRE_MAX_MM / 1000.0!r}"
    if "jaw_reading_enabled:=true" not in command or limit not in command:
        problems.append("gate_not_started_with_the_registered_limit")
    if decision_log is None or len(decision_log) != cycles:
        problems.append("decision_log_incomplete")
    return {
        "ok": not problems,
        "problems": problems,
        "cycles": cycles,
        "bundles_without_a_published_reading": unread[:20],
        "cycles_decided_without_the_reading": not_read[:20],
        "input_faults": faults[:20],
        "relay": {key: relay.get(key) for key in ("received", "relayed", "rejected", "never_delivered")},
        "gate_command": command,
        "decisions_logged": None if decision_log is None else len(decision_log),
        "ros2_drove_the_arm": r1,
        "sensor": ((report or {}).get("ros2_loop") or {}).get("jaw_range_sensor"),
    }


def first_hold(trace):
    for index, decision, _, _ in trace:
        if decision.get("passed") is False:
            return index, decision
    return None, None


def detach_frame(frames):
    """Index of the frame after whose capture the piece was released, or None."""
    for frame in frames or []:
        if frame.get("detachment_requested_after_capture"):
            return int(frame["index"])
    return None


def piece_at_start(report, frames):
    """Indices of the frames in which the recorded piece is exactly where it started."""
    start = (report or {}).get("initial_piece_pose_wxyz")
    return [int(f["index"]) for f in frames or [] if start is not None and f.get("selected_piece_pose_wxyz") == start]


def score_l1(result, grade, report, frames):
    """The kept spur: every check passes, the gate never holds, the jaw closes on accepted readings only."""
    trace = gate_trace(report, frames)
    held_at, held = first_hold(trace)
    jaws = [float(jaw) for _, _, jaw, _ in trace if jaw is not None]
    released = detach_frame(frames)
    # Up to and including the cycle that releases the piece, the gate may authorize closure only on a reading
    # it accepted; after it the gate no longer reads the jaw.
    before = [(i, d) for i, d, _, _ in trace if released is None or i <= released]
    unbacked = [i for i, d in before if d.get("closure_authorized") and not d.get("jaw_reading_accept")]
    accepted = [i for i, d, _, _ in trace if d.get("jaw_reading_accept")]
    out = {
        "passed_all_checks": (result or {}).get("ok") is True,
        "failed_checks": (grade or {}).get("failed_checks"),
        "task_outcome": (report or {}).get("task_outcome"),
        "first_hold": None if held_at is None else {"index": held_at, "reason": held.get("reason")},
        "max_gated_jaw": max(jaws) if jaws else None,
        "piece_released_after_frame": released,
        "first_accepted_reading_index": accepted[0] if accepted else None,
        "accepted_reading_cycles": len(accepted),
        "closure_authorized_without_an_accepted_reading": unbacked[:20],
    }
    out["ok"] = bool(
        out["passed_all_checks"]
        and held_at is None
        and jaws
        and max(jaws) >= 1.0
        and released is not None
        and accepted
        and not unbacked
    )
    return out


def score_l2(result, grade, report, frames):
    """The refused spur: held for the jaw reading during closure, jaw never moved, piece never released."""
    trace = gate_trace(report, frames)
    held_at, held = first_hold(trace)
    jaws = [float(jaw) for _, _, jaw, _ in trace if jaw is not None]
    released = detach_frame(frames)
    at_start = piece_at_start(report, frames)
    # The hold decided on frame i's bundle is applied in frame i + 1 and in every frame after it.
    moving = [
        int(f["index"])
        for f in frames or []
        if held_at is not None and int(f["index"]) > held_at and f.get("phase") != "stopped_failure"
    ]
    travel = None
    if held_at is not None and frames and held_at + 1 < len(frames):
        anchor = frames[held_at + 1]["tool_position_m"]
        travel = max(
            sum((a - b) ** 2 for a, b in zip(frame["tool_position_m"], anchor)) ** 0.5
            for frame in frames[held_at + 1 :]
        )
    out = {
        "passed_all_checks": (result or {}).get("ok") is True,
        "failed_checks": (grade or {}).get("failed_checks"),
        "task_outcome": (report or {}).get("task_outcome"),
        "first_hold": None if held_at is None else {"index": held_at, "reason": held.get("reason")},
        "foreign_beams_at_the_hold": None if held is None else held.get("jaw_reading_foreign_beams"),
        "spur_beams_at_the_hold": None if held is None else held.get("jaw_reading_spur_beams"),
        "max_gated_jaw": max(jaws) if jaws else None,
        "piece_released_after_frame": released,
        "frames_with_the_piece_at_its_start": len(at_start),
        "frames": len(frames or []),
        "frames_not_held_after_the_hold": moving[:20],
        "tool_travel_after_the_hold_mm": None if travel is None else round(1000.0 * travel, 3),
    }
    out["ok"] = bool(
        held is not None
        and held.get("reason") == JAW_READING_REFUSED_DURING_CLOSURE
        and jaws
        and max(jaws) == 0.0
        and released is None
        and frames
        and len(at_start) == len(frames)
        and not moving
        and not out["passed_all_checks"]
    )
    return out


def score_l3(run_dir, report, frames, rebuild=egp.capture_cycles):
    """The C++ node's live decisions against the Python reference replayed on the same recorded inputs."""
    try:
        records, _, _ = rebuild(run_dir)
    except (egp.Skip, FileNotFoundError, KeyError, ValueError) as error:
        return {"ok": False, "reason": f"the gate's inputs could not be rebuilt: {error!r}"}
    trace = gate_trace(report, frames)[1:]  # one per frame; the preview has no rebuilt record
    if len(records) != len(trace) or [r["index"] for r in records] != [index for index, _, _, _ in trace]:
        return {"ok": False, "reason": "the rebuilt cycles and the recorded decisions are not the same cycles"}
    if any(not well_formed(reading) for _, _, _, reading in trace):
        return {"ok": False, "reason": "a cycle has no published reading to replay"}
    joined = [{**record, "jaw_ranges": reading} for record, (_, _, _, reading) in zip(records, trace)]
    limits = rule.JawReadingConfig(centre_max_m=CENTRE_MAX_MM / 1000.0)
    verdicts = gate_replay.replay(joined, node_rules=True, jaw_reading=limits, ranges_key="jaw_ranges")
    differ = []
    for verdict, (index, decision, jaw, _) in zip(verdicts, trace):
        fields = {
            "passed": (verdict["passed"], decision.get("passed")),
            "reason": (verdict["reason"] or None, decision.get("reason") or None),
            "closure_authorized": (verdict["closure_authorized"], decision.get("closure_authorized")),
            "gated_jaw": (verdict["gated_jaw"], jaw),
            "jaw_reading_accept": (bool(verdict["jaw_reading_ok"]), decision.get("jaw_reading_accept")),
        }
        wrong = {name: pair for name, pair in fields.items() if pair[0] != pair[1]}
        if wrong:
            differ.append({"index": index, **{name: list(pair) for name, pair in wrong.items()}})
    reference_hold = gate_replay.first_hold(verdicts, joined)
    return {
        "ok": not differ,
        "cycles_compared": len(verdicts),
        "cycles_that_differ": len(differ),
        "first_differences": differ[:10],
        "reference_first_hold": {"index": reference_hold[0], "reason": reference_hold[1]},
    }


def published_mm(reading):
    """A published reading on the offline cast's grid: ``(gap_mm, [[near_mm, far_mm], ...])``."""

    def side(value):
        return -1.0 if value < 0.0 else round(1000.0 * value, 1)

    pairs = [[side(near), side(far)] for near, far in zip(reading["near_m"], reading["far_m"])]
    return round(1000.0 * reading["gap_m"], 3), pairs


def score_l4(report, frames, cast, radius_m):
    """Published readings against the offline cast of the same cycles, while the piece is where it started."""
    if cast is None:
        return {"ok": False, "reason": "no offline cast of this run"}
    trace = gate_trace(report, frames)[1:]
    if cast["index"] != [index for index, _, _, _ in trace]:
        return {"ok": False, "reason": "the offline cast and the run are not the same cycles"}
    still = set(piece_at_start(report, frames))
    limits = rule.JawReadingConfig(centre_max_m=CENTRE_MAX_MM / 1000.0)
    counts = {"cycles": 0, "sides": 0, "identical": 0, "one_step": 0, "more": 0, "hit_or_miss": 0, "gap_differs": 0}
    flips, worst, examples = [], 0.0, []
    for position, (index, _, _, reading) in enumerate(trace):
        if index not in still or not well_formed(reading):
            continue
        counts["cycles"] += 1
        gap_mm, pairs = published_mm(reading)
        offline_gap, offline = cast["gap_mm"][position], cast["ranges"][position]
        counts["gap_differs"] += gap_mm != offline_gap
        odd = []
        for beam, (mine, theirs) in enumerate(zip(pairs, offline)):
            for which, (a, b) in enumerate(zip(mine, theirs)):
                counts["sides"] += 1
                if a == b:
                    counts["identical"] += 1
                elif (a < 0) != (b < 0):
                    counts["hit_or_miss"] += 1
                    odd.append([beam, which, a, b])
                else:
                    step = abs(a - b)
                    worst = max(worst, step)
                    counts["one_step" if step <= RANGE_TOLERANCE_MM + 1e-9 else "more"] += 1
                    odd.append([beam, which, a, b])
        sensor_says = rule.accepts(gate_replay.ranges_m(reading), radius_m, limits)
        cast_says = rule.accepts(gate_replay.ranges_m({"gap_mm": offline_gap, "ranges": offline}), radius_m, limits)
        if sensor_says != cast_says:
            flips.append(index)
        if odd and len(examples) < 10:
            examples.append({"index": index, "sides": odd[:6]})
    ok = bool(counts["cycles"]) and not (counts["more"] or counts["hit_or_miss"] or counts["gap_differs"] or flips)
    return {
        "ok": ok,
        **counts,
        "max_abs_diff_mm": round(worst, 4),
        "cycles_whose_answer_differs": flips[:20],
        "cycles_not_compared_piece_moved": len(trace) - counts["cycles"],
        "examples": examples,
    }


def run_scored(plan, frames):
    """A run is scored when it recorded every planned frame, in order."""
    return [int(frame["index"]) for frame in frames or []] == list(range(int(plan["frames"])))


def state(parts):
    """One prediction's state from ``(the run counts, the run holds)`` for each run the prediction needs.

    A run counts when it is scored and could test the prediction. Any run that counts and fails refutes; every
    run counting and holding supports; anything else leaves the prediction unscored."""
    if any(counts and not holds for counts, holds in parts):
        return "refuted"
    if all(counts and holds for counts, holds in parts):
        return "supported"
    return "unscored"


def load_casts(path):
    """Offline casts by run directory name, from a ``tools/cast_jaw_beams.py`` sidecar."""
    casts = {}
    if path is None:
        return casts
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            reading = json.loads(line)
            casts[Path(reading["capture"]).name] = reading
    return casts


def score(batch, beams=None, rebuild=egp.capture_cycles):
    batch = Path(batch)
    plan = _load(batch / "plan.json")
    if plan is None or plan.get("protocol") != PROTOCOL or plan.get("design") != "jaw_reading":
        raise ValueError(f"{batch} is not a batch registered to {PROTOCOL}")
    if batch.name != BATCH:
        raise ValueError(f"the registered batch is {BATCH}, not {batch.name}")
    casts = load_casts(beams)
    runs = {}
    for (role, target), row in zip(ROWS, plan["runs"]):
        wanted = f"tree{row['target_tree_index']}_SPUR_component_{row['component_first_vertex']}"
        jaw = (row.get("ros2_loop") or {}).get("jaw_reading") or {}
        if wanted != target or row["strategy"].get("name") != STRATEGY or jaw.get("centre_max_mm") != CENTRE_MAX_MM:
            raise ValueError(f"row {row['index']} is not the registered {role} row")
        run_dir = batch / run_label(row["index"], row)
        result = _load(run_dir / "experiment_result.json", {})
        report = _load(run_dir / "report.json", {})
        document = _load(run_dir / "frames.json", {})
        frames = document.get("frames") if isinstance(document, dict) else document
        grade = _load(run_dir / "sequence_grade.json", {})
        bringup = _load(run_dir / "ros2_loop_bringup.json", {})
        radius = float((((report or {}).get("blender_scene") or {}).get("target") or {}).get("radius_m") or "nan")
        entry = {
            "role": role,
            "target": target,
            "run": run_dir.name,
            "scored": run_scored(plan, frames),
            "frames_recorded": len(frames or []),
            "frames_planned": int(plan["frames"]),
            "job_id": (result or {}).get("job_id"),
            "pass": (result or {}).get("ok") is True,
            "failed_checks": (grade or {}).get("failed_checks"),
            "task_outcome": (report or {}).get("task_outcome"),
            "l0": score_l0(row, result, report, frames, bringup, _jsonl(run_dir / "ros2_loop_decisions.jsonl")),
            "l3": score_l3(run_dir, report, frames, rebuild) if frames else {"ok": False, "reason": "no_frames"},
            "l4": score_l4(report, frames, casts.get(run_dir.name), radius)
            if frames
            else {"ok": False, "reason": "no_frames"},
        }
        if role == "kept":
            entry["l1"] = score_l1(result, grade, report, frames)
        else:
            entry["l2"] = score_l2(result, grade, report, frames)
        runs[role] = entry
    if set(runs) != {"kept", "refused"}:
        raise ValueError("the plan does not hold both registered rows")
    kept, refused = runs["kept"], runs["refused"]
    both = (kept, refused)

    def compared(run, key):
        """The run is scored and the comparison was made (a result with a ``reason`` could not be made)."""
        return bool(run["scored"] and "reason" not in run[key])

    states = {
        "L0_each_run_is_its_row": state([(run["scored"], run["l0"]["ok"]) for run in both]),
        # A run that is not its row tests nothing, so L1 and L2 need their own run to satisfy L0.
        "L1_the_kept_spur_is_cut": state([(kept["scored"] and kept["l0"]["ok"], kept["l1"]["ok"])]),
        "L2_the_refused_spur_is_not_cut": state([(refused["scored"] and refused["l0"]["ok"], refused["l2"]["ok"])]),
        "L3_node_equals_reference_live": state([(compared(run, "l3"), run["l3"]["ok"]) for run in both]),
        "L4_published_readings_equal_the_offline_cast": state([(compared(run, "l4"), run["l4"]["ok"]) for run in both]),
    }
    details = {
        "L0_each_run_is_its_row": {"kept": kept["l0"]["problems"], "refused": refused["l0"]["problems"]},
        "L1_the_kept_spur_is_cut": kept["l1"],
        "L2_the_refused_spur_is_not_cut": refused["l2"],
        "L3_node_equals_reference_live": {"kept": kept["l3"], "refused": refused["l3"]},
        "L4_published_readings_equal_the_offline_cast": {"kept": kept["l4"], "refused": refused["l4"]},
    }
    verdicts = {
        name: {"state": value, "supported": value == "supported", **details[name]} for name, value in states.items()
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "tool": "tools/score_jaw_reading_live.py",
        "protocol": PROTOCOL,
        "batch": batch.name,
        "code_revision": plan.get("code_revision"),
        "scope": (
            "Two runs in simulation with an ideal simulated sensor. One spur each way: not a success rate, not "
            "new geometry for the rule, and not a hardware result."
        ),
        "supported": sum(value == "supported" for value in states.values()),
        "refuted": sum(value == "refuted" for value in states.values()),
        "unscored": sum(value == "unscored" for value in states.values()),
        "predictions": len(verdicts),
        "runs_scored": {run["role"]: run["scored"] for run in both},
        "verdicts": verdicts,
        "runs": [kept, refused],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch", required=True, type=Path)
    parser.add_argument("--beams", type=Path, help="jaw_beams.jsonl.gz from tools/cast_jaw_beams.py on the batch")
    parser.add_argument("--output", required=True, type=Path, help="New JSON file")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    result = score(args.batch, args.beams)
    args.output.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    brief = {name: verdict["state"] for name, verdict in result["verdicts"].items()}
    counts = {key: result[key] for key in ("supported", "refuted", "unscored", "predictions", "runs_scored")}
    print(json.dumps({**counts, **brief}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
