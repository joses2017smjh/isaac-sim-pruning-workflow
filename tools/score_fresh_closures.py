#!/usr/bin/env python3
"""Score the December 16 runs against docs/EVAL_PROTOCOL_FRESH_CLOSURES_2026-12-16.md. CPU only.

Eleven registered runs, all with the ground relief in the ToF sensors' mesh list, which became the recorder's
default that day:

  ten fresh closures   one new run on each spur that already has a recorded closure, under an arm it has reached
                       closure with. Same spurs, new runs: not new geometry and not a success rate.
  one ground stop      control 530, where the robot is beneath the orchard's ground. Not a physical scene: it
                       tests whether the existing ToF clearance check stops the arm at frame 0.

It reads what the runs recorded (experiment result, report, frames and sequence grade), checks the geometry offline
with the tools the ground audit used (tools/audit_ground.py, tools/replay_tof_ground.py), and reads the two centre
limits of the jaw reading from tools/score_centre_limit.py run on the same fresh captures. Committed with the
protocol before any registered run exists.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "tools", ROOT / "source/isaaclab_pruning"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import score_centre_limit as centre_limit  # noqa: E402
from run_vision_experiment import run_label  # noqa: E402
from score_control_rerun import GROUND_PREFIX, first_tof_stop, hold_structure, tof_agreement  # noqa: E402

SCHEMA_VERSION = 1
PROTOCOL = "docs/EVAL_PROTOCOL_FRESH_CLOSURES_2026-12-16.md"
HOLD_ARM, STRAIGHT_ARM = "planned_pose_jaw_hold_ground", "baseline_ground"
STOP_BATCH = "ground-stop-530-20261216"
#: Batch -> (arm, registered targets in plan order).
BATCHES = {
    "fresh-hold-tree0-20261216": (
        HOLD_ARM,
        tuple(f"tree0_SPUR_component_{vertex}" for vertex in (8175, 12261, 12321, 21386, 28610)),
    ),
    "fresh-hold-tree1-20261216": (
        HOLD_ARM,
        tuple(f"tree1_SPUR_component_{vertex}" for vertex in (14944, 15004, 36786)),
    ),
    "fresh-straight-20261216": (STRAIGHT_ARM, ("tree0_SPUR_component_8235", "tree1_SPUR_component_14884")),
    STOP_BATCH: (HOLD_ARM, ("tree0_SPUR_component_530",)),
}
FRESH_RUNS = sum(len(targets) for name, (_, targets) in BATCHES.items() if name != STOP_BATCH)
#: The fresh spurs whose last recording under the same arm passed all 17 checks.
PASSED_BEFORE = (
    "tree0_SPUR_component_8175",
    "tree0_SPUR_component_21386",
    "tree0_SPUR_component_28610",
    "tree1_SPUR_component_14944",
    "tree1_SPUR_component_15004",
    "tree1_SPUR_component_36786",
)
#: The one spur whose recorded cuts have other wood between the jaws.
OTHER_WOOD_TARGET = "tree0_SPUR_component_8235"
STOP_REASON = "tof_minimum_clearance"
WIDE, ONE_BEAM = "centred_8mm", "one_beam"
FRAMES = 200
CHECKS = 17


def _load(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else default


def tool_travel_mm(frames):
    """The farthest the tool point gets from where it was in frame 0, in mm; None without tool positions."""
    points = [frame.get("tool_position_m") for frame in frames]
    if not points or any(point is None for point in points):
        return None
    return round(1000.0 * max(math.dist(point, points[0]) for point in points), 2)


def score_run(batch, row, geometry):
    """One registered run. ``geometry(run_dir, report, frames, last)`` does the offline casts and the replay."""
    run_dir = batch / run_label(row["index"], row)
    result = _load(run_dir / "experiment_result.json", {})
    report = _load(run_dir / "report.json", {})
    document = _load(run_dir / "frames.json", {})
    frames = (document.get("frames") if isinstance(document, dict) else document) or []
    grade = _load(run_dir / "sequence_grade.json", {})
    scene = report.get("blender_scene") or {}
    target = (scene.get("target") or {}).get("id")
    registered = f"tree{row['target_tree_index']}_SPUR_component_{row['component_first_vertex']}"
    stop_run = batch.name == STOP_BATCH
    unscored = []
    if not frames or not report:
        unscored.append("no_recording")
    if result.get("configuration_matches") is not True:
        unscored.append("configuration_does_not_match_the_plan")
    if target != registered or registered not in BATCHES[batch.name][1]:
        unscored.append("not_the_registered_target")
    if len(frames) != FRAMES or [f.get("index") for f in frames] != list(range(FRAMES)):
        unscored.append(f"capture_is_not_{FRAMES}_frames_in_order")
    paths = scene.get("tof_ground_mesh_paths") or []
    ground_listed = bool(paths) and all(str(path).startswith(GROUND_PREFIX) for path in paths)
    if not ground_listed:
        unscored.append("the_ground_is_not_among_the_tof_meshes")
    hold = hold_structure(frames)
    checks = grade.get("checks") or {}
    out = {
        "batch": batch.name,
        "run": run_dir.name,
        "target": target,
        "strategy": (row.get("strategy") or {}).get("name"),
        "node": report.get("node"),
        "job_id": report.get("job_id"),
        "ground_listed": ground_listed,
        "hold": hold,
        "reaches_closing": hold["closure_start"] is not None,
        "first_tof_stop_frame": first_tof_stop(frames),
        "sensor_stop_frame": report.get("sensor_stop_frame"),
        "first_frame": {key: frames[0].get(key) for key in ("phase", "sensor_stop_reason")} if frames else None,
        "tool_travel_mm": tool_travel_mm(frames),
        "task_outcome": report.get("task_outcome"),
        "failed_checks": grade.get("failed_checks"),
        "pass": result.get("ok") is True and len(checks) == CHECKS and all(checks.values()),
    }
    if "no_recording" not in unscored:
        last = hold["detach_frame"] if hold["detach_frame"] is not None else len(frames) - 1
        geo = geometry(run_dir, report, frames, last)
        out["ground"] = geo["ground"]
        out["tof_trees_only"] = tof_agreement(geo["tof_trees_only"])
        out["tof_with_ground"] = tof_agreement(geo["tof_with_ground"])
        out["replay"] = geo["replay"]
        if geo["replay"] is None:
            unscored.append("no_gate_replay")
        beneath = geo["ground"]["class"] != "above"
        if stop_run and not beneath:
            unscored.append("the_robot_is_not_beneath_the_ground")
        if not stop_run and (beneath or not geo["ground"]["kinematics_ok"]):
            unscored.append("part_of_the_robot_is_beneath_the_ground")
    out["scored"], out["unscored_reasons"] = not unscored, unscored
    return out


def judge(runs, holds, expected):
    """Supported only if every registered run is scored and holds; refuted by any scored run that does not."""
    scored = [run for run in runs if run["scored"]]
    departures = [f"{run['batch']}/{run['run']}" for run in scored if not holds(run)]
    if departures:
        verdict = "refuted"
    elif len(scored) == len(runs) == expected:
        verdict = "supported"
    else:
        verdict = "not supported: unscored runs"
    return {"verdict": verdict, "departures": departures, "scored": len(scored), "runs": len(runs)}


def capture_key(capture):
    """``<batch>/<run>`` from a capture label such as ``artifacts/vision_robustness/<batch>/<run>``."""
    return "/".join(Path(capture).parts[-2:])


def centre_verdicts(fresh, centre):
    """W1 to W4 on the fresh captures, from tools/score_centre_limit.py run on them after the runs ended."""
    scored = {f"{run['batch']}/{run['run']}": run for run in fresh if run["scored"]}
    closing = {key for key, run in scored.items() if run["reaches_closing"]}
    rows = [row for row in centre["rows"] if capture_key(row["capture"]) in scored]
    read = {capture_key(row["capture"]) for row in rows if row["reaches_closing"]}
    missing = sorted(closing - read)
    summary = centre_limit.summarise(rows)
    wide, one = summary[WIDE], summary[ONE_BEAM]

    def judged(holds, checked):
        if missing or len(scored) != FRESH_RUNS:
            return "not supported: unscored runs or missing readings"
        return "untested" if not checked else ("supported" if holds else "refuted")

    others, other_wood, everything = wide["other_targets"], wide["target_8235"], wide["all"]
    false_in = everything["displaced"].get("without_target_accepted", 0)
    false_in_one = one["all"]["displaced"].get("without_target_accepted", 0)
    return {
        "W1_8mm_keeps_recorded_cuts": {
            "prediction": "at 8 mm every fresh closure on a spur other than 8235 replays unchanged",
            "verdict": judged(others["recorded_kept"] == others["closure_captures"], others["closure_captures"]),
            "kept": others["recorded_kept"],
            "of": others["closure_captures"],
            "changed": others["recorded_refused"],
        },
        "W2_8mm_refuses_the_short_jaw": {
            "prediction": "at 8 mm, with the tool 20 mm short, every fresh closure is refused",
            "verdict": judged(
                everything["short_refused"] == everything["closure_captures"], everything["closure_captures"]
            ),
            "refused": everything["short_refused"],
            "of": everything["closure_captures"],
            "accepted": everything["short_accepted"],
        },
        "W3_8mm_refuses_other_wood": {
            "prediction": "at 8 mm the fresh closure on 8235, which has other wood in the gap, is refused",
            "verdict": judged(other_wood["recorded_kept"] == 0, other_wood["closure_captures"]),
            "refused": other_wood["closure_captures"] - other_wood["recorded_kept"],
            "of": other_wood["closure_captures"],
        },
        "W4_8mm_fewer_false_acceptances": {
            "prediction": "at 8 mm fewer displaced poses without the target are accepted than under the one-beam rule",
            "verdict": judged(false_in < false_in_one, false_in_one),
            "accepted": false_in,
            "one_beam_accepted": false_in_one,
            "poses_without_the_target": false_in + everything["displaced"].get("without_target_refused", 0),
        },
    }, {"missing_readings": missing, "summary": summary, "rows": rows}


def verdicts(runs, centre):
    fresh = [run for run in runs if run["batch"] != STOP_BATCH]
    stop = [run for run in runs if run["batch"] == STOP_BATCH]
    before = [run for run in fresh if run["target"] in PASSED_BEFORE]
    widths, reading = centre_verdicts(fresh, centre)

    def first_frame_stop(run):
        first = run["first_frame"] or {}
        return (
            run["sensor_stop_frame"] == 0
            and run["first_tof_stop_frame"] == 0
            and first.get("sensor_stop_reason") == STOP_REASON
            and not run["reaches_closing"]
            and not run["pass"]
        )

    def same_first_hold(run):
        return run["replay"]["first_hold_with_ground"] == run["replay"]["first_hold_trees_only_cast"]

    def sensors_read_the_ground(run):
        replay = run["replay"]
        return (
            run["tof_with_ground"]["reproduced"] and replay["first_hold_with_ground"] == replay["first_hold_recorded"]
        )

    out = {
        "G0_scored_runs": {
            "verdict": "supported" if len(runs) == FRESH_RUNS + 1 and all(run["scored"] for run in runs) else "refuted",
            "scored": sum(run["scored"] for run in runs),
            "runs": len(runs),
            "unscored": {f"{run['batch']}/{run['run']}": run["unscored_reasons"] for run in runs if not run["scored"]},
        },
        "G1_the_ground_stops_530_at_frame_0": {
            "prediction": "the run on 530 stops at frame 0 with tof_minimum_clearance, never closes and does not pass",
            **judge(stop, first_frame_stop, 1),
        },
        "G2_above_the_ground_no_first_hold_moves": {
            "prediction": "in every fresh run the reference gate's first hold is the same with and without the "
            "ground in the offline ToF cast",
            **judge(fresh, same_first_hold, FRESH_RUNS),
        },
        "G3_the_sensors_read_the_ground": {
            "prediction": "in every fresh run the offline cast with the ground reproduces the recorded ToF grids "
            "and the recorded first hold",
            **judge(fresh, sensors_read_the_ground, FRESH_RUNS),
        },
        "C1_every_fresh_run_reaches_closing": {
            "prediction": "each of the ten fresh runs reaches the closing phase",
            **judge(fresh, lambda run: run["reaches_closing"], FRESH_RUNS),
        },
        "C2_earlier_passes_pass_again": {
            "prediction": "the six spurs whose last run under the same arm passed all 17 checks pass again",
            **judge(before, lambda run: run["pass"], len(PASSED_BEFORE)),
        },
        **widths,
    }
    return out, reading


def offline_geometry():
    """The offline casts and the gate replay, built once: needs the exported orchard, so it runs where pxr is."""
    import audit_ground
    import export_gate_parity as egp
    import known_map_planner as kmp
    import replay_tof_ground
    import study_mouth_evidence as study

    export = kmp.stream_export(kmp.EXPORT_DEFAULT, kmp.ISAAC_PYTHON_DEFAULT, {})
    names = [str(name) for name in export["names"]]
    ground = study.stream_ground()
    robot, _ = kmp.load_robot(kmp.URDF_DEFAULT)
    keep = (
        "first_hold_recorded",
        "first_hold_trees_only_cast",
        "first_hold_with_ground",
        "frames_with_the_ground_in_view",
        "nearest_ground_return_mm",
        "zones_changed_by_the_ground",
    )

    def geometry(run_dir, report, frames, last):
        trees = study.build_scene(export, names, report)
        full = study.build_scene(export, names, report, ground=ground)
        row = audit_ground.audit_capture(run_dir, frames, trees, full, robot)
        try:
            records, _, _ = egp.capture_cycles(run_dir)
            replay = replay_tof_ground.replay_capture(records, frames, trees, full)
            replay = {key: replay[key] for key in keep}
        except egp.Skip:
            # Not a capture the gate's inputs can be rebuilt from: the run is then not scored.
            replay = None
        return {
            "ground": {
                "class": audit_ground.classify(row),
                "anything_beneath_frames": row["anything_beneath_frames"],
                "kinematics_ok": row["kinematics"]["ok"],
                "max_tool_point_error_mm": row["kinematics"]["max_tool_point_error_mm"],
            },
            "tof_trees_only": study.validate_tof(frames, last, trees),
            "tof_with_ground": study.validate_tof(frames, last, full),
            "replay": replay,
        }

    return geometry


def score(batches, geometry, centre):
    if centre.get("tool") != "tools/score_centre_limit.py" or centre.get("data") != "new":
        raise ValueError("the centre-limit file must be tools/score_centre_limit.py output for new recordings")
    runs = []
    for batch in sorted(Path(b) for b in batches):
        plan = _load(batch / "plan.json")
        if plan is None or plan.get("protocol") != PROTOCOL or batch.name not in BATCHES:
            raise ValueError(f"{batch} is not a batch registered to {PROTOCOL}")
        arm, targets = BATCHES[batch.name]
        if (plan.get("strategy") or {}).get("name") != arm or len(plan["runs"]) != len(targets):
            raise ValueError(f"{batch}: not the registered arm, or not the registered number of runs")
        runs.extend(score_run(batch, row, geometry) for row in plan["runs"])
    if sorted({run["batch"] for run in runs}) != sorted(BATCHES):
        raise ValueError("the four registered batches must be scored together")
    result, reading = verdicts(runs, centre)
    return {
        "schema_version": SCHEMA_VERSION,
        "tool": "tools/score_fresh_closures.py",
        "protocol": PROTOCOL,
        "registered": {
            "batches": {name: {"arm": arm, "targets": list(targets)} for name, (arm, targets) in BATCHES.items()},
            "ground_stop_batch": STOP_BATCH,
            "passed_before": list(PASSED_BEFORE),
            "other_wood_target": OTHER_WOOD_TARGET,
            "stop_reason": STOP_REASON,
            "centre_limits_mm": dict(centre_limit.LIMITS),
        },
        "verdicts": result,
        "runs": runs,
        "jaw_reading": {**reading, "inputs_sha256": centre.get("inputs_sha256"), "source": centre.get("provenance")},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batches", required=True, nargs="+", type=Path)
    parser.add_argument("--centre-limit", required=True, type=Path, help="tools/score_centre_limit.py --data new")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    result = score(args.batches, offline_geometry(), json.loads(args.centre_limit.read_text()))
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    dirty = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=True,
    )
    result["provenance"] = {"code_revision": head.stdout.strip(), "tracked_tree_clean": dirty.stdout.strip() == ""}
    args.output.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(json.dumps({name: item["verdict"] for name, item in result["verdicts"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
