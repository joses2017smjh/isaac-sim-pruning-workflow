#!/usr/bin/env python3
"""Which finished closed-loop runs to repeat on the corrected arm, and what the planner expects of them.

docs/EVAL_PROTOCOL_ARM_REPEATS_2026-12-28.md holds the rule. The corrected arm (``light_frames_v1``) rests about
30 mm higher than the arm of every recorded run, because it does not carry 8 kg that a real one would not. The
recorder plans from wherever the tool rests, so every path starts somewhere else and a straight approach also ends
at a slightly different tool angle. Two things follow for a repeat, and this tool does both on a CPU:

  select          apply the rule to the recorded runs: which spurs, under which arm, and how often each was run
  forecast-part   follow each recorded layout's own path from a rest pose, with the known-map planner's geometry
                  (tools/known_map_planner.py, imported and unchanged): home clearance, whether the camera sees the
                  spur, contact, ToF clearance, line of sight, and height above the ground
  own-start       the control for a run that did not start from the arm's usual rest pose, from where it did start
  forecast        put the parts together: the old rest pose against what is on file (the control), then the new one
                  against the old

  jaw-counts      how many patch elements the open jaw left the tracker on each recorded planned approach, beside what
                  the planner expects from both rest poses
  replan-part     the planner's own search for a planned approach, from the corrected arm's rest pose, over a share of
                  the pool; with --old it searches from the old rest pose, to check this tool against the stored search
  replan          put those parts together with the planner's own rule

The registered final orientation of a planned approach is kept in a repeat, which then differs from its original in
the arm alone. The search is for later runs. Nothing here runs a simulator or grades a run.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from queue_vision_robustness import STRATEGIES, beneath_ground_targets, modelled_path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = 1
PROTOCOL = "docs/EVAL_PROTOCOL_ARM_REPEATS_2026-12-28.md"
ROBOT = "light_frames_v1"
STEP_TEST = "docs/evidence/corrected_arm_step_test_2026-12-27.json"
SEARCH = "docs/evidence/search_known_map_planner_2026-10-04.json"
ACCEPTANCE = "docs/evidence/acceptance_known_map_planner_2026-10-04.json"
SCREEN = "docs/evidence/ground_screen_2026-11-25.json"
RUNS = ROOT / "artifacts/vision_robustness"
#: The present ToF setting: the two strategies that see the ground, and the name of each approach.
APPROACHES = {"baseline_ground": "straight", "planned_pose_jaw_hold_ground": "planned_with_hold"}
FULL_MARKS = 17
#: The recorder's own limit: a start with more contact than this is refused before the arm moves.
START_CONTACT_LIMIT_N = 5.0
#: The planner's words for what goes wrong, in the recorder's. Losing sight of the spur is one thing here.
STOP_OF = {
    "contact": "hazard_contact",
    "target_contact": "hazard_contact",
    "tof": "tof_minimum_clearance",
    "refused_at_start": "startup_contact",
    "not_visible_at_start": "initial_target_not_visible",
    "los": "view_lost",
    "fov": "view_lost",
    "ik": "out_of_reach",
    "clear": None,
}
#: The stops that geometry alone decides. A path the planner calls clear can still end with the tracker's own stop.
GEOMETRY_STOPS = ("hazard_contact", "tof_minimum_clearance", "startup_contact")
#: How closely the control must reproduce what is on file, in metres.
CONTROL_TOLERANCE_M = 1e-5
#: The tracker refuses a view in which the jaw leaves fewer of the 169 patch elements than this.
JAW_COUNT_NEEDED = 140
#: Two starts are the same pose when no joint differs by more than this.
SAME_START_RAD = 1e-4
#: Fields of a strategy that name it or its length and do not change what a run does.
LABELS = ("name", "frames", "tof_ground")


# ------------------------------------------------------------------------------------------- the recorded runs
def recorded_runs(runs_root=RUNS):
    """Every finished in-process run in daylight ``source``: its spur, what it ran and how it ended.

    A run that failed before the arm stood in the orchard says nothing about the arm and is left out: the recorder of
    September 23 refused spurs it had no listing for. A start in contact with wood is a result, and is kept."""
    rows = []
    for path in sorted(Path(runs_root).glob("*/run_*/experiment_result.json")):
        result = json.loads(path.read_text())
        condition = result["condition"]
        grade_path = path.parent / "sequence_grade.json"
        if condition.get("ros2_loop") or condition.get("robot") or not grade_path.is_file():
            continue
        if condition["daylight"] != "source" or condition["photometric_normalization"] != "raw":
            continue
        report = json.loads((path.parent / "report.json").read_text())
        outcome, reason = result.get("task_outcome"), report.get("stopped_reason")
        if outcome == "runtime_failure":
            if (report.get("startup_contact_force_n") or 0.0) <= START_CONTACT_LIMIT_N:
                continue
            outcome, reason = "refused_at_start", "startup_contact"
        checks = json.loads(grade_path.read_text())["checks"]
        rows.append(
            {
                "run": f"{path.parent.parent.name}/{path.parent.name}",
                "tree": int(condition.get("target_tree_index", 0)),
                "first_vertex": int(condition.get("component_first_vertex", 8235)),
                "strategy": condition.get("strategy") or {"name": "baseline", "mode": "straight", **STRAIGHT},
                "outcome": outcome,
                "stopped_reason": reason,
                "checks_passed": sum(value is True for value in checks.values()),
                "checks_total": len(checks),
                "checks_failed": sorted(name for name, value in checks.items() if value is not True),
            }
        )
    return rows


#: What a plan without a strategy ran: the recorder's own defaults, which are the baseline's.
STRAIGHT = {key: STRATEGIES["baseline"][key] for key in ("standoff_m", "max_step_m")}


def setting(strategy):
    """What a strategy does, without its name, its length and the ToF ground switch."""
    return {key: value for key, value in strategy.items() if key not in LABELS}


def spur(row):
    return row["tree"], row["first_vertex"]


def name_of(key):
    return f"tree{key[0]}_{key[1]}"


def the_same(rows):
    """Whether every run ended the same way."""
    return len({end_of(row) for row in rows}) == 1


def end_of(row):
    """What counts as a run's result: the outcome, the reason it stopped, and the grader's checks it failed."""
    return row["outcome"], row["stopped_reason"], tuple(row["checks_failed"])


def select_known(rows, beneath):
    """Part 1 of the rule: one spur for each approach and each kind of result."""
    groups, chosen = defaultdict(list), []
    for strategy_name, approach in APPROACHES.items():
        for row in (row for row in rows if row["strategy"].get("name") == strategy_name):
            same_setting = [
                other
                for other in rows
                if spur(other) == spur(row) and setting(other["strategy"]) == setting(row["strategy"])
            ]
            kind = "full_marks" if row["checks_passed"] == FULL_MARKS else "not_full_marks"
            groups[approach, kind].append(
                {
                    "spur": name_of(spur(row)),
                    "tree": row["tree"],
                    "first_vertex": row["first_vertex"],
                    "strategy": strategy_name,
                    "run": row["run"],
                    "outcome": row["outcome"],
                    "checks_passed": row["checks_passed"],
                    "checks_failed": row["checks_failed"],
                    "runs_of_this_setting": [other["run"] for other in same_setting],
                    "all_the_same": the_same(same_setting),
                    "beneath_ground": spur(row) in beneath,
                }
            )
    for (approach, kind), entries in sorted(groups.items()):
        usable = [entry for entry in entries if entry["all_the_same"] and not entry["beneath_ground"]]
        if usable:
            best = min(usable, key=lambda e: (-len(e["runs_of_this_setting"]), e["tree"], e["first_vertex"]))
            chosen.append({"approach": approach, "kind": kind, **best})
    return chosen, {f"{a}/{k}": v for (a, k), v in sorted(groups.items())}


def layouts(rows):
    """The distinct recorded paths the planner can follow: a spur, straight or planned, with its orientation."""
    found = {}
    for row in rows:
        kind = modelled_path(
            {k: v for k, v in row["strategy"].items() if k not in ("planned_tool_quat_wxyz",)} | {"frames": 200}
        )
        quat = row["strategy"].get("planned_tool_quat_wxyz")
        if kind is None or (kind == "planned" and quat is None):
            continue
        standoff = float(row["strategy"]["standoff_m"])
        key = (*spur(row), kind, standoff, tuple(round(float(v), 9) for v in quat) if quat else None)
        entry = found.setdefault(
            key,
            {
                "layout": f"{name_of(spur(row))}/{kind}" + (f"/{1000 * standoff:.0f}mm" if kind == "planned" else ""),
                "tree": row["tree"],
                "first_vertex": row["first_vertex"],
                "kind": kind,
                "standoff_m": standoff,
                "quat_wxyz": [float(v) for v in quat] if quat else None,
                "runs": [],
            },
        )
        entry["runs"].append(row)
    out = sorted(found.values(), key=lambda e: (e["tree"], e["first_vertex"], e["kind"], e["standoff_m"]))
    names = [entry["layout"] for entry in out]
    for entry in out:
        if names.count(entry["layout"]) > 1:
            entry["layout"] += "/" + ",".join(f"{v:.3f}" for v in entry["quat_wxyz"])
    return out


# ------------------------------------------------------------------------------------------- rest poses
def recorder_start_joints():
    tree = ast.parse((ROOT / "hpc/inner/render_pruning_workflow.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "INITIAL_JOINT_POSITION_RAD":
            return [float(v) for v in ast.literal_eval(node.value)]
    raise ValueError("the recorder's start pose was not found")


def rest_joints(arm, evidence=None):
    """Where the arm came to rest from the recorder's start pose, measured on December 27, 2026."""
    document = evidence or json.loads((ROOT / STEP_TEST).read_text())
    run = document["runs"][f"{arm}__working"]
    if any(abs(a - b) > 1e-9 for a, b in zip(run["joints_rad"], recorder_start_joints(), strict=True)):
        raise ValueError("the step test did not start from the recorder's start pose")
    return [float(v) for v in run["rest"]["joints_rad"]]


# ------------------------------------------------------------------------------------------- the forecast
def first_event(first):
    """The earliest thing the planner sees go wrong on a path, as ``[frame, kind]``, or None."""
    frames = {}
    for kind, value in first.items():
        frames[kind] = value if isinstance(value, int) else value[0]
    return [min(frames.values()), min(frames, key=frames.get)] if frames else None


def follow(kmp, paths, ctx, ground_index, layout, entry, q_home, ik_updates):
    """One layout's path from one rest pose."""
    import numpy as np

    scene, _ = ctx.scene_from_component(entry["tree"], entry["first_vertex"], entry["center"], entry["axis"])
    scene.q_home = np.asarray(q_home, float)
    p0, r0 = scene.robot.kin.tool_pose(scene.q_home)
    mount, cam_rot = kmp.camera_for_home(p0, r0, scene.target, scene.axis)
    seed = scene.camera(scene.robot.kin.fk(scene.q_home)[kmp.EEF_LINK], mount, cam_rot)
    out = {
        **kmp.home_check(scene),
        "seed_visible": bool(seed["cam_in_fov"] and not seed["los_blocked"]),
        "tool_at_rest_m": [float(v) for v in p0],
    }
    if layout["kind"] == "straight":
        approach, retreat, final = kmp.straight_path(scene)
        summary, _rows = kmp.run_path(scene, approach, retreat, final, stride=1, ik_updates=ik_updates)
        poses = [(p, final) for p in approach + retreat]
        path = {
            "first": summary["first"],
            "approach_frames": summary["approach_frames"],
            "frames_needed": summary["frames_needed"],
            "clearance_m": min(summary["worst_clear_approach"][0], summary["worst_clear_retreat"][0]),
            "nearest": list(summary["worst_clear_approach"][1:3]),
            "tof_m": min(summary["worst_tof_approach"][0], summary["worst_tof_retreat"][0]),
            "los_blocked_frames": summary["los_blocked_frames"],
            "fov_out_frames": summary["fov_out_frames"],
        }
    else:
        final = kmp.quat_wxyz_to_R(layout["quat_wxyz"])
        approach, retreat, angle, _n1, _n2 = kmp.planned_legs(scene, final, 0.0, layout["standoff_m"])
        planned = kmp.run_planned(scene, approach, retreat, stride=1, ik_updates=ik_updates)
        poses = list(approach) + list(retreat)
        try:
            series = kmp.predicted_patch_series(
                scene, kmp.solve_poses(scene, approach, ik_updates), final, entry["radius_m"]
            )
        except ValueError:  # a jaw corner behind the camera: the planner's search fails such a path too
            series = {"approach_kept": [], "closure_kept": None}
        view_clear = bool(
            planned["completed_clear"] and planned["los_blocked_frames"] == 0 and planned["fov_out_frames"] == 0
        )
        path = {
            "first": planned["first"],
            "approach_frames": len(approach),
            "frames_needed": planned["frames_needed"],
            "clearance_m": min(planned["worst_clear"]["approach"][0], planned["worst_clear"]["retreat"][0]),
            "nearest": list((planned["worst_clear"]["approach"][1] or [None, None])[:2]),
            "tof_m": planned["worst_tof"],
            "los_blocked_frames": planned["los_blocked_frames"],
            "fov_out_frames": planned["fov_out_frames"],
            "rotation_from_rest_deg": angle,
            "search_conditions": kmp.selection_conditions(view_clear, series["approach_kept"], series["closure_kept"]),
        }
    joints, errors = paths.path_joints(scene.robot.kin, scene.q_home, poses, ik_updates)
    names, frames = paths.path_geometry(scene.robot, joints)
    translation, rotation, _axis = paths.spur_placement(entry)
    ground = paths.check_path(ground_index, names, frames, len(approach), mount, translation, rotation)
    closing = np.cross(final[:, 2], scene.axis)
    out.update(
        path,
        first_event=first_event(path["first"]),
        ground=ground["class"],
        least_height_above_ground_mm=ground["least_height_above_ground_mm"],
        final_tool_axis_w=[float(v) for v in final[:, 2]],
        jaw_axis_defined=bool(np.linalg.norm(closing) > 1e-6),
        max_ik_error_m=float(max(errors)),
    )
    # A run that starts in contact is refused before it moves, so nothing later on its path counts.
    out["expected"] = (
        "refused_at_start"
        if out["home_min_clear_m"] < 0
        else "not_visible_at_start"
        if not out["seed_visible"]
        else out["first_event"][1]
        if out["first_event"]
        else "clear"
    )
    return out


def recorded_start(run, runs_root=RUNS):
    """The joints a recorded run started from."""
    report = json.loads((Path(runs_root) / run / "report.json").read_text())
    return [float(v) for v in report["initial_control_state"]["joint_pos"][0]]


def started_elsewhere(acceptance, old_rest, runs_root=RUNS):
    """The planner's stored replays that did not start from the arm's usual rest pose, with where they started.

    The stored replays follow each run from that run's own start. An arm that already leaned on wood when it was
    let go rests somewhere else."""
    found = {}
    for replay in acceptance["units"]["replays"].values():
        start = recorded_start(replay["run"], runs_root)
        if max(abs(a - b) for a, b in zip(start, old_rest, strict=True)) > SAME_START_RAD:
            found[replay["run"]] = start
    return found


def on_file(layout, search, acceptance):
    """What the committed planner files already say about this layout from the old rest pose, or None."""
    vertex, unit = str(layout["first_vertex"]), search["units"].get(name_of(spur(layout)))
    if layout["kind"] == "straight":
        replay = acceptance["units"]["replays"].get(vertex)
        if replay is None or replay["run"] not in layout["runs"]:
            return None
        summary = replay["replay"]
        return {
            "source": "acceptance replay",
            "run": replay["run"],
            "clearance_m": min(summary["worst_clear_approach"][0], summary["worst_clear_retreat"][0]),
            "tof_m": min(summary["worst_tof_approach"][0], summary["worst_tof_retreat"][0]),
            "first_event": first_event(summary["first"]),
        }
    for record in (unit or {}).get("paths", []):
        pose = unit["search"]["kept"][record["pose_index"]]
        same_turn = max(abs(a - b) for a, b in zip(pose["quat_wxyz"], layout["quat_wxyz"], strict=True)) < 1e-6
        same_path = record["short_m"] == 0.0 and record["standoff_m"] == layout["standoff_m"]
        # The search follows every frame only where a coarser pass was clear; this tool always does.
        if same_turn and same_path and record["stride1"]:
            summary = record["stride1"]
            return {
                "source": "planner search",
                "clearance_m": min(summary["worst_clear"]["approach"][0], summary["worst_clear"]["retreat"][0]),
                "tof_m": summary["worst_tof"],
                "first_event": first_event(summary["first"]),
            }
    return None


def control_row(layout, found, stored):
    """The old rest pose's forecast against what is on file."""
    differences = {key: abs(found[key] - stored[key]) for key in ("clearance_m", "tof_m")}
    return {
        "layout": layout["layout"],
        "source": stored["source"],
        "differences_m": differences,
        "same_first_event": found["first_event"] == stored["first_event"],
        "ok": max(differences.values()) <= CONTROL_TOLERANCE_M and found["first_event"] == stored["first_event"],
    }


def recorded_end(rows):
    """How a layout's recorded runs ended, in the forecast's own words where it has them."""
    return sorted(
        {f"{row['stopped_reason'] or row['outcome']} {row['checks_passed']}/{row['checks_total']}" for row in rows}
    )


def agrees_with_record(expected, stopped_reasons):
    """Whether the planner's answer fits how every run of a layout stopped."""
    stop = STOP_OF[expected]
    if stop in GEOMETRY_STOPS:
        return all(reason == stop for reason in stopped_reasons)
    if stop == "initial_target_not_visible":
        return all(reason == stop for reason in stopped_reasons)
    return not any(reason in GEOMETRY_STOPS for reason in stopped_reasons)


def expects_a_change(unit):
    return STOP_OF[unit["old"]["expected"]] != STOP_OF[unit["new"]["expected"]]


def select_forecast_change(units):
    """Part 2 of the rule: of the layouts the planner expects to end differently, the one with the most runs.

    Only where the planner's answer from the old rest pose fits the record: elsewhere its change means nothing.
    And only where no part of the robot is beneath the ground, because that is not a physical scene."""
    changed = [
        unit
        for unit in units
        if expects_a_change(unit)
        and unit["all_the_same"]
        and unit["old_agrees"]
        and unit["old"]["ground"] == unit["new"]["ground"] == "clear"
    ]
    if not changed:
        return None
    return min(changed, key=lambda u: (-len(u["runs"]), u["tree"], u["first_vertex"], u["kind"]))["layout"]


def assemble(parts, search, acceptance, own_start=None, elsewhere=None):
    """``elsewhere`` names the stored replays with a start of their own (``started_elsewhere``), and ``own_start``
    holds this tool's answers from those starts. A stored answer is compared from the pose it was computed from."""
    units = [unit for part in parts for unit in part["units"]]
    if len({unit["layout"] for unit in units}) != len(units) or len(units) != parts[0]["layouts"]:
        raise ValueError(f"the parts hold {len(units)} of {parts[0]['layouts']} layouts")
    if len({json.dumps(part["rest_joints_rad"]) for part in parts}) != 1:
        raise ValueError("the parts used different rest poses")
    units.sort(key=lambda u: (u["tree"], u["first_vertex"], u["kind"], u["standoff_m"]))
    control = []
    for unit in units:
        stored = on_file(unit, search, acceptance)
        if stored is None:
            continue
        if stored.get("run") in (elsewhere or {}):
            answers = [u for u in (own_start or {"units": []})["units"] if u["run"] == stored["run"]]
            if len(answers) != 1 or answers[0]["start_joints_rad"] != elsewhere[stored["run"]]:
                raise ValueError(f"{stored['run']} started from a pose of its own; run own-start for it")
            control.append({**control_row(unit, answers[0]["found"], stored), "from": "the run's own start"})
        else:
            control.append(control_row(unit, unit["old"], stored))
    ok = bool(control) and all(row["ok"] for row in control)
    document = {
        "schema_version": SCHEMA_VERSION,
        "kind": "arm_repeats_forecast",
        "protocol": PROTOCOL,
        "robot": ROBOT,
        "note": "Offline geometry of recorded paths from two rest poses. No dynamics, no camera image, never a grade.",
        "rest_joints_rad": parts[0]["rest_joints_rad"],
        "control": {"ok": ok, "tolerance_m": CONTROL_TOLERANCE_M, "rows": control},
        "code_revision": parts[0]["code_revision"],
        "inputs_sha256": parts[0]["inputs_sha256"],
        "layouts": len(units),
    }
    if not ok:
        return {**document, "outcome": "control_failed"}
    for unit in units:
        unit["old_agrees"] = agrees_with_record(unit["old"]["expected"], unit["stopped_reasons"])
    moved = [u["layout"] for u in units if expects_a_change(u)]
    return {
        **document,
        "outcome": "forecast",
        "old_pose_agrees_with_record": sum(unit["old_agrees"] for unit in units),
        "expected_to_change": moved,
        "chosen_by_part_2": select_forecast_change(units),
        "units": units,
    }


# ------------------------------------------------------------------------------------------- command line
def write_new(path, document):
    path = Path(path).expanduser().resolve()
    with path.open("x") as stream:
        stream.write(json.dumps(document, indent=1, allow_nan=False) + "\n")
    print(f"wrote {path}")


def finite(value):
    """JSON has no infinity: the planner's empty minima become None."""
    if isinstance(value, dict):
        return {key: finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(item) for item in value]
    if hasattr(value, "item"):
        value = value.item()
    return None if isinstance(value, float) and value in (float("inf"), float("-inf")) else value


def planner_world(args):
    """The planner, its shared state, the ground, and the pool of spurs by name."""
    import check_path_ground as paths
    import known_map_planner as kmp
    import orchard_ground

    kmp.require_passing_acceptance(ROOT / ACCEPTANCE)
    ctx = kmp.Context(args, lambda message: print(message, file=sys.stderr, flush=True))
    ground_index = kmp.Open3dMeshIndex([orchard_ground.stream_ground(args.export_dir, args.isaac_python)])
    excluded, kmp.EXCLUDED_FROM_SEARCH = kmp.EXCLUDED_FROM_SEARCH, ()
    try:
        pool, _report = kmp.measure_pool(ctx)
    finally:
        kmp.EXCLUDED_FROM_SEARCH = excluded
    return kmp, paths, ctx, ground_index, {(entry["tree"], entry["first_vertex"]): entry for entry in pool}


def own_start(args):
    acceptance = json.loads((ROOT / ACCEPTANCE).read_text())
    elsewhere = started_elsewhere(acceptance, rest_joints("default"), args.runs_root)
    todo = [u for u in layouts(recorded_runs(args.runs_root)) if u["kind"] == "straight"]
    kmp, paths, ctx, ground_index, pool = planner_world(args)
    units = []
    for run, start in elsewhere.items():
        layout = next(u for u in todo if run in [row["run"] for row in u["runs"]])
        entry = pool[layout["tree"], layout["first_vertex"]]
        found = follow(kmp, paths, ctx, ground_index, layout, entry, start, args.ik_frame_updates)
        units.append(finite({"layout": layout["layout"], "run": run, "start_joints_rad": start, "found": found}))
        print(f"{layout['layout']} from its own start", file=sys.stderr, flush=True)
    write_new(args.output, {"schema_version": SCHEMA_VERSION, "kind": "arm_repeats_own_start", "units": units})


def forecast_part(args):
    rows = recorded_runs(args.runs_root)
    todo = layouts(rows)
    k, n = (int(v) for v in args.shard.split("/"))
    if not 1 <= k <= n:
        raise SystemExit("--shard must be K/N with 1 <= K <= N")
    kmp, paths, ctx, ground_index, pool = planner_world(args)
    homes = {"old": [float(v) for v in ctx.q_home_ref]}
    apart = max(abs(a - b) for a, b in zip(homes["old"], rest_joints("default"), strict=True))
    if apart > 1e-5:
        raise SystemExit(f"the old arm's rest pose differs by {apart} rad between the recorder and the step test")
    if not args.old_only:
        homes["new"] = rest_joints(ROBOT)
    units = []
    for layout in todo[k - 1 :: n]:
        started = time.time()
        entry = pool[layout["tree"], layout["first_vertex"]]
        runs = layout.pop("runs")
        unit = {
            **layout,
            "runs": [row["run"] for row in runs],
            "recorded": recorded_end(runs),
            "stopped_reasons": [row["stopped_reason"] for row in runs],
            "all_the_same": the_same(runs),
        }
        for name, q_home in homes.items():
            unit[name] = follow(kmp, paths, ctx, ground_index, layout, entry, q_home, args.ik_frame_updates)
        units.append(finite(unit))
        print(
            f"{layout['layout']}: {[unit[h]['expected'] for h in homes]} {time.time() - started:.0f} s",
            file=sys.stderr,
            flush=True,
        )
    write_new(
        args.output,
        {
            "schema_version": SCHEMA_VERSION,
            "kind": "arm_repeats_forecast_part",
            "shard": args.shard,
            "layouts": len(todo),
            "rest_joints_rad": homes,
            "code_revision": kmp.git("rev-parse", "HEAD"),
            "inputs_sha256": ctx.inputs,
            "units": units,
        },
    )


def approach_counts(frames):
    """The patch elements the jaw left the tracker, for each frame before the jaw moves, and whether it moved."""
    counts, closed = [], False
    for frame in frames:
        if frame.get("visual_jaw_closure_progress") or 0:
            closed = True
            break
        kept = ((frame.get("live_vision") or {}).get("measurement") or {}).get("jaw_mask_patch_unmasked")
        if kept is not None:
            counts.append(kept)
    return counts, closed


def jaw_counts(forecast, runs_root=RUNS):
    """The planner's jaw count against the tracker's own, on every recorded planned approach that kept one."""
    rows = []
    for unit in forecast["units"]:
        if unit["kind"] != "planned":
            continue
        for run in unit["runs"]:
            counts, closed = approach_counts(json.loads((Path(runs_root) / run / "frames.json").read_text())["frames"])
            if not counts:
                continue
            grade = json.loads((Path(runs_root) / run / "sequence_grade.json").read_text())["checks"]
            rows.append(
                {
                    "layout": unit["layout"],
                    "run": run,
                    "recorded_least": min(counts),
                    "jaw_started_to_close": closed,
                    "checks_passed": sum(map(bool, grade.values())),
                    "planner_old_pose": unit["old"]["search_conditions"]["approach_min_kept"],
                    "planner_new_pose": unit["new"]["search_conditions"]["approach_min_kept"],
                }
            )
    whole = [row["recorded_least"] - row["planner_old_pose"] for row in rows if row["jaw_started_to_close"]]
    short = [row for row in rows if row["recorded_least"] < JAW_COUNT_NEEDED]
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "arm_repeats_jaw_counts",
        "needed": JAW_COUNT_NEEDED,
        "runs_with_a_count": len(rows),
        "whole_approaches": len(whole),
        "recorded_minus_planner_on_whole_approaches": {
            "least": min(whole, default=None),
            "most": max(whole, default=None),
        },
        "runs_short_of_the_count": len(short),
        "of_those_the_jaw_started_to_close": sum(row["jaw_started_to_close"] for row in short),
        "rows": rows,
    }


def replan_part(args):
    k, n = (int(v) for v in args.shard.split("/"))
    if not 1 <= k <= n:
        raise SystemExit("--shard must be K/N with 1 <= K <= N")
    import known_map_planner as kmp
    import numpy as np

    kmp.require_passing_acceptance(ROOT / ACCEPTANCE)
    ctx = kmp.Context(args, lambda message: print(message, file=sys.stderr, flush=True))
    rest = [float(v) for v in ctx.q_home_ref] if args.old else rest_joints(ROBOT)
    ctx.q_home_ref = np.asarray(rest, float)
    pool, report = kmp.measure_pool(ctx)
    entries = pool[k - 1 :: n]
    if args.spurs:
        entries = [e for e in pool if name_of((e["tree"], e["first_vertex"])) in args.spurs.split(",")]
    settings, units = {"ik_frame_updates": args.ik_frame_updates}, {}
    for entry in entries:
        started, name = time.time(), name_of((entry["tree"], entry["first_vertex"]))
        units[name] = kmp.search_target(ctx, entry, settings)
        units[name]["seconds"] = round(time.time() - started, 1)
        print(f"{name}: {units[name].get('excluded') or units[name].get('qualifies')}", file=sys.stderr, flush=True)
    # The planner's own document, so that its own rule can put the parts together.
    document = {
        "schema_version": kmp.SCHEMA_VERSION,
        "kind": "search_part",
        "shard": args.shard,
        "pool": {**report, "targets_after_exclusion": len(pool)},
        "provenance": kmp.provenance(ctx.inputs, settings),
        "units": units,
        "rest_joints_rad": rest,
        "arm": "default" if args.old else ROBOT,
    }
    kmp.write_json(args.output, document)
    print(f"wrote {args.output}")


def replan(parts, acceptance, before):
    """The planner's search from the new rest pose, and how its answers differ from the stored search."""
    import known_map_planner as kmp

    if {part["arm"] for part in parts} != {ROBOT} or len({str(part["rest_joints_rad"]) for part in parts}) != 1:
        raise ValueError("the parts are not all searches from the corrected arm's rest pose")
    found = kmp.assemble_search(acceptance, parts)
    old = {c["target"] for c in before["candidates"]}
    new = {c["target"] for c in found["candidates"]}
    return {
        **found,
        "kind": "arm_repeats_replan",
        "robot": ROBOT,
        "rest_joints_rad": parts[0]["rest_joints_rad"],
        "against_the_stored_search": {
            "stored": SEARCH,
            "stored_outcome_counts": before["outcome_counts"],
            "qualify_from_both": sorted(old & new),
            "qualify_only_from_the_old_pose": sorted(old - new),
            "qualify_only_from_the_new_pose": sorted(new - old),
        },
        # Every path of every spur is 9 MB of numbers. The rule's inputs stay in the parts; this keeps the answers.
        "units": {
            name: {key: unit.get(key) for key in ("excluded", "qualifies", "home_min_clear_m")}
            for name, unit in found["units"].items()
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("select", help="apply part 1 of the rule to the recorded runs")
    p.add_argument("--runs-root", type=Path, default=RUNS)
    p.add_argument("--output", type=Path, required=True)
    helps = {
        "own-start": "the control for runs that started from a pose of their own",
        "replan-part": "search a share of the pool from the corrected arm's rest pose",
        "forecast-part": "follow a share of the recorded layouts from both rest poses",
    }
    for name, text in helps.items():
        p = sub.add_parser(name, help=text)
        p.add_argument("--runs-root", type=Path, default=RUNS)
        p.add_argument("--export-dir", type=Path, default=ROOT / "artifacts/blender_scene/orchard_two_trees_v1")
        p.add_argument("--urdf", type=Path)
        p.add_argument("--isaac-python")
        p.add_argument("--ik-frame-updates", type=int, default=80)
        if name != "forecast-part":
            p.add_argument("--output", type=Path, required=True)
        if name == "replan-part":
            p.add_argument("--shard", default="1/1")
            p.add_argument(
                "--old", action="store_true", help="from the old rest pose, to compare with the stored search"
            )
            p.add_argument("--spurs", help="only these spurs, as tree0_123,tree1_456")
    p.add_argument("--shard", default="1/1")
    p.add_argument("--old-only", action="store_true", help="the control alone; the new rest pose is not read")
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("jaw-counts", help="the planner's jaw count against the recorded one")
    p.add_argument("--forecast", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("replan", help="put the searches from the new rest pose together")
    p.add_argument("--parts", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("forecast", help="check the control and compare the two rest poses")
    p.add_argument("--parts", type=Path, nargs="+", required=True)
    p.add_argument("--own-start", type=Path, help="the own-start file, when a stored replay needs one")
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "select":
        rows = recorded_runs(args.runs_root)
        beneath = {
            tuple(key)
            for key in beneath_ground_targets(
                [{"target_tree_index": row["tree"], "component_first_vertex": row["first_vertex"]} for row in rows]
            )
        }
        chosen, groups = select_known(rows, beneath)
        for entry in chosen:
            print(entry["approach"], entry["kind"], entry["spur"], len(entry["runs_of_this_setting"]), "runs")
        write_new(
            args.output,
            {
                "schema_version": SCHEMA_VERSION,
                "kind": "arm_repeats_selection",
                "protocol": PROTOCOL,
                "runs_read": len(rows),
                "chosen": chosen,
                "groups": groups,
            },
        )
    elif args.command == "jaw-counts":
        document = jaw_counts(json.loads(args.forecast.read_text()))
        print({key: value for key, value in document.items() if key != "rows"})
        write_new(args.output, document)
    elif args.command == "replan":
        document = replan(
            [json.loads(path.read_text()) for path in args.parts],
            json.loads((ROOT / ACCEPTANCE).read_text()),
            json.loads((ROOT / SEARCH).read_text()),
        )
        print(document["outcome_counts"], {k: len(v) for k, v in document["against_the_stored_search"].items()})
        write_new(args.output, document)
    elif args.command in ("forecast-part", "own-start", "replan-part"):
        import known_map_planner as kmp

        args.urdf = args.urdf or kmp.URDF_DEFAULT
        args.isaac_python = args.isaac_python or kmp.ISAAC_PYTHON_DEFAULT
        {"own-start": own_start, "replan-part": replan_part, "forecast-part": forecast_part}[args.command](args)
    else:
        acceptance = json.loads((ROOT / ACCEPTANCE).read_text())
        document = assemble(
            [json.loads(path.read_text()) for path in args.parts],
            json.loads((ROOT / SEARCH).read_text()),
            acceptance,
            json.loads(args.own_start.read_text()) if args.own_start else None,
            started_elsewhere(acceptance, rest_joints("default")),
        )
        control = document["control"]
        print(f"control: {sum(r['ok'] for r in control['rows'])} of {len(control['rows'])} as on file")
        print(document["outcome"], document.get("expected_to_change"), document.get("chosen_by_part_2"))
        write_new(args.output, document)
    return 0


if __name__ == "__main__":
    sys.exit(main())
