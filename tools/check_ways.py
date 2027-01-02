#!/usr/bin/env python3
"""Planned ways from a chosen start in the simulator's physics, on a CPU: which to send, and what became of them.

``tools/plan_from_start.py`` followed its ways in geometry, with an arm that is always exactly where it was sent.
``hpc/inner/check_start_pose.py`` sends the simulated arm along them, with the recorder's own controller, cut check,
range sensors and limits. No picture is rendered, so nothing here says anything about the tracker.

``list``   one row for each spur with a way and each map error asked for: start, tool direction, standoff, map error,
           and the point that the first picture gives. A picture the plan would refuse is written down and not sent.
           ``--draws`` are the errors a way is judged with. ``--rehearsals`` are the plan's own: a way sent with
           those is tried on the map, before anything is known about the true tree.
``judge``  what happened, from the joints the simulator measured in every picture and not from what it calls a cut.
           The recorder lets go of the piece whenever the cut check agrees, wherever the jaws are, and it does not
           notice an arm that reaches into itself.
``sum``    the parts of ``judge`` together, and the shares the protocol asks for.
``pace``   how long the arm needs for each way in the list, by a calculation without physics.
``pick``   spurs for whole runs with camera and tracker, as a register for tools/queue_vision_robustness.py.
``recorded`` such runs, judged like the ways without a camera: from the measured joints and the true shoot.
           ``--smoke`` is the list a first, unscored run has to pass before the others are sent.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "source/isaaclab_pruning")]
import choose_start_view as view  # noqa: E402
import plan_from_start as pfs  # noqa: E402
import score_map_seed as sms  # noqa: E402

#: The recorder's limit on the force on one body.
CONTACT_N = 5.0
#: Closer than this to wood or to itself, every picture is looked at.
CLOSE_M = 0.010
#: The controller's steps between two pictures, and the share of such a step that the drives cover before the next one.
#: The share is the one fitted number in ``pace``: on the development ways of December 30, by the picture of the cut.
STEPS_A_PICTURE, DRIVE_SHARE = 6, 0.36
#: Every end a draw can have. ``refused`` is a picture the plan would not go by, ``start refused`` the simulator's word.
WORDS = ("cut", "touched", "wrong", "stopped", "refused", "start refused", "no result")
#: At the cut the mouth has to be this near the surface of the right shoot. It is the cut check's own limit.
MOUTH_M = 0.008
#: In a recorded run the tracker's first point has to lie this near wood of the true tree. A map error taken the wrong
#: way round would put it about 40 mm off.
SEED_ON_WOOD_M = 0.005
#: A smoke run: the arm rests this near the joints it was asked for, and comes this much nearer to the spur.
AT_REST_RAD, NEARER_M = 0.02, 0.05


def scene(export, ground):
    from preview_chosen_starts import workshop

    kmp, robot, stored, home = workshop(export)
    pfs.with_sure_signs(kmp, robot)
    with np.load(ground) as data:
        relief = (np.asarray(data["v"], float), np.asarray(data["t"], np.int64))
    kmp.stream_export = lambda *_: stored  # what read_wood would read again, and only on some nodes can
    wood = sms.read_wood()
    return lambda key: pfs.Way(kmp, robot, stored, relief, wood, *(int(v) for v in key[4:].split("_")), home)


def seen_from(way, q, shift):
    """The point the first picture gives, in the frame where the tree has not moved, and how far off the map it runs."""
    from isaaclab_pruning.perception.map_seed import seed_from_map

    where, facing = way.camera(q)
    found = seed_from_map(way.depth(q, shift), way.kmp.K_CAM, (way.target - where) @ facing)
    if "refused" in found:
        return None, None
    return way.camera(q, shift)[0] + facing @ found["point"], sms.mbn.angle(facing @ found["axis"], way.axis)


def ways_to_send(rows, place, draws, rehearsals=0):
    out = []
    for row in rows:
        plan = row["open"]["plan"]
        if not plan:
            continue
        way, q = place(row["target"]), np.asarray(row["open"]["joints_rad"], float)
        # The plan took this way because all its rehearsals end in a cut.
        errors = [(f"rehearsal{k}", one, "cut") for k, one in enumerate(pfs.rehearsals(row["target"])[:rehearsals])]
        judged_with = view.errors(row["target"])
        errors += [(f"draw{k}", judged_with[k], pfs.outcome(row["open"]["draws"][k])) for k in draws]
        for name, error, geometry in errors:
            shift = np.round(error, 5)
            goal, off = seen_from(way, q, shift)
            one = {"target": row["target"], "start": name, "map_error_m": shift.tolist(), "geometry": geometry}
            if goal is None or off > pfs.MAP_DEG:
                out.append({**one, "refused": "no seed" if goal is None else f"{off:.1f} degrees off the map"})
                continue
            one.update(joints_rad=row["open"]["joints_rad"], quat_wxyz=plan["quat_wxyz"], standoff_m=plan["standoff_m"])
            out.append({**one, "seed_w_m": np.round(goal + shift, 6).tolist()})
    return out


def from_recording(report, frames):
    """A recorded run (report.json, frames.json) in the words of hpc/inner/check_start_pose.py, for ``judged``.

    The recorder decides to let go after it has measured a picture, so the pose of that picture is the one of the cut.
    A recording keeps the force at its pictures only. The most between two of them is not known."""
    let_go = next((k for k, one in enumerate(frames) if one["detachment_requested_after_capture"]), len(frames))

    def nearest(one):
        reads = [np.asarray(one[f"tof_{side}_m"], float) for side in ("left", "right")]
        good = [np.asarray(one[f"tof_{side}_valid"], bool) for side in ("left", "right")]
        near = np.concatenate([read[valid & (read > 0)] for read, valid in zip(reads, good)])
        return round(1000 * float(near.min()), 1) if near.size else None

    asked = report.get("chosen_start") or {}
    return {
        "ok": bool(frames),
        "refused": False,
        "robot": report["provenance"].get("asset_id"),
        "map_error_m": asked.get("map_error_m", [0.0, 0.0, 0.0]),
        "way": {
            "ended": frames[-1]["phase"],
            "stopped_reason": report["stopped_reason"],
            "target_axis_w": report["blender_scene"]["target"]["axis_w"],
            "jaws_drawn_along": report.get("planned_closing_axis_tool"),
            "frames": [
                {
                    "joints_rad": one["joint_position_rad"],
                    "tool_pose_wxyz": one["tool_pose_wxyz"],
                    "behind_mm": round(1000 * one["tracking_error_m"], 2),
                    "contact_n": one["contact_force_n"],
                    "most_contact_n": one["contact_force_n"],
                    "range_mm": nearest(one),
                    "detached": k >= let_go,
                }
                for k, one in enumerate(frames)
            ],
        },
    }


def look_closely(pictures, room_at, also=()):
    """The room at every third picture, as often as the plan looked, and at every picture around one that is close.

    The tool moves about 4 mm a picture at most, so between two pictures that were looked at it can come 6 mm closer.
    """
    looked = {k: room_at(k) for k in sorted({*range(0, pictures, pfs.STRIDE), pictures - 1, *also})}
    close = [k for k, one in looked.items() if min(one[:2]) < CLOSE_M]
    around = {j for k in close for j in range(max(0, k - pfs.STRIDE + 1), min(pictures, k + pfs.STRIDE))}
    looked.update({k: room_at(k) for k in sorted(around - set(looked))})
    return [looked[k] for k in sorted(looked)]


def judged(sent, report, way):
    """One way the arm was sent along. ``ends`` is ``cut`` only if the arm came back and the wood agrees."""
    row = {key: sent[key] for key in ("target", "start", "geometry")}
    row["shoot"] = way.shoot
    if not report or not report["ok"]:
        return {**row, "ends": "no result"}
    if report["refused"]:
        return {**row, "ends": "start refused"}
    row.update({key: report[key] for key in ("robot", "robot_kg") if key in report})
    if report["way"].get("jaws_drawn_along"):
        # A plan of tools/plan_from_start.py takes the jaws as they are. The recorder turns them for any planned pose.
        way.closing = np.asarray(report["way"]["jaws_drawn_along"], float)
        way.roll = float(np.arctan2(way.closing[1], way.closing[0]))
    run, shift = report["way"], np.asarray(sent["map_error_m"], float)
    goal, frames = np.asarray(sent["seed_w_m"], float) - shift, run["frames"]
    let_go = next((k for k, frame in enumerate(frames) if frame["detached"]), None)
    row.update(
        simulator=run["ended"],
        stopped_reason=run["stopped_reason"],
        pictures=len(frames),
        cut_at=let_go,
        behind_mm=max(frame["behind_mm"] for frame in frames),
        contact_n=max(frame["contact_n"] for frame in frames),
        most_contact_n=max(frame["most_contact_n"] for frame in frames),
        range_mm=min((frame["range_mm"] for frame in frames if frame["range_mm"] is not None), default=None),
        # The recorder and the plan each take the shoot's direction from the same piece in their own way.
        axes_apart_deg=round(sms.mbn.angle(np.asarray(run["target_axis_w"]), way.axis), 2),
    )

    def room_at(k):
        now = way.at(np.asarray(frames[k]["joints_rad"], float), goal)
        wood = now["arm_m"] if let_go is not None and k >= let_go else min(now["arm_m"], now["spur_m"])
        return wood, now["self_m"], now["under_ground"]

    with way.moved(shift):
        # The contact is that of every physics step. The room is taken from the pictures.
        room = look_closely(len(frames), room_at, {let_go} - {None})
        row["arm_mm"] = round(1000 * min(one[0] for one in room), 1)
        row["self_mm"] = round(1000 * min(one[1] for one in room), 1)
        row["under_ground"] = any(one[2] for one in room)
    if let_go is not None:
        pose = np.asarray(frames[let_go]["tool_pose_wxyz"], float)
        place, facing = pose[:3] - shift, way.kmp.quat_wxyz_to_R(pose[3:])
        mouth = place + facing @ way.kmp.MOUTH_IN_TOOL
        parts = sms.segments(way.pieces, way.shoot, lambda some: some @ way.turn.T + way.move)
        start, end, _, radius = sms.nearest_segment(parts, mouth)
        along = end - start
        on = start + np.clip((mouth - start) @ along / (along @ along), 0, 1) * along
        row["mouth_to_shoot_mm"] = round(1000 * max(0.0, float(np.linalg.norm(mouth - on)) - radius), 1)
        row["square_deg"] = round(way.off_square(mouth, facing), 1)
        row["jaws_mm"] = round(1000 * min(way.jaw_room(place, facing, goal), 0.15), 1)
    return {**row, "ends": ending(row)}


def ending(row):
    """In one word, the worst first."""
    if row["arm_mm"] <= 1000 * pfs.TOUCH_M or row["contact_n"] > CONTACT_N or row.get("jaws_mm", 1.0) <= 0:
        return "touched"
    if row["self_mm"] <= 1000 * pfs.TOUCH_M or row["under_ground"]:
        return "touched"
    if row["cut_at"] is None or row["simulator"] != "complete":
        return "stopped"
    right = row["mouth_to_shoot_mm"] <= 1000 * MOUTH_M and row["square_deg"] <= pfs.SQUARE_DEG
    return "cut" if right else "wrong"


def summary(rows, listed):
    """Shares of draws, every shoot counting once. A way passes its trial if it is a cut in all its rehearsals.

    There is no camera here. Where the simulated arm came back with a cut and the planning study had the spur hidden,
    or the arm stopped for another reason, the study's word stands."""
    ways, shoots = {}, {row["target"]: row["shoot"] for row in rows}
    for one in listed:
        ways.setdefault(one["target"], {})[one["start"]] = "refused"
    for row in rows:
        ways[row["target"]][row["start"]] = row["geometry"] if row["ends"] == "cut" else row["ends"]

    unknown = {end for ends in ways.values() for end in ends.values()} - set(WORDS)
    if unknown:
        raise ValueError(f"these ends are not counted anywhere: {sorted(unknown)}")

    def of(kind):
        return {
            key: [end for start, end in sorted(ends.items()) if start.startswith(kind)] for key, ends in ways.items()
        }

    trials, draws = of("rehearsal"), of("draw")
    passed = {key for key, ends in trials.items() if ends and set(ends) == {"cut"}}

    def share(some, words):
        by_shoot = {}
        for key in some:
            by_shoot.setdefault(shoots[key], []).append(np.mean([end in words for end in draws[key]]))
        return sms.interval([float(np.mean(values)) for values in by_shoot.values()]) if by_shoot else None

    def counted(some):
        every = [end for key in some for end in draws[key]]
        return {word: every.count(word) for word in sorted(set(every))}

    failed = sorted(set(ways) - passed)
    return {
        "ways": len(ways),
        "shoots": len(set(shoots.values())),
        "passed_the_trial": len(passed),
        "failed_the_trial": {key: trials[key] for key in failed},
        "draws_of_those_that_passed": counted(passed),
        "draws_of_those_that_failed": counted(failed),
        "of_those_that_passed": {word: share(passed, (word,)) for word in WORDS},
        # The whole rule: a way that fails its trial is not gone, so none of its draws is a cut.
        "cut_with_the_trial_in_front": sms.interval(
            [
                float(
                    np.mean(
                        [
                            np.mean([end == "cut" for end in draws[k]]) if k in passed else 0.0
                            for k in ways
                            if shoots[k] == one
                        ]
                    )
                )
                for one in sorted(set(shoots.values()))
            ]
        ),
        "geometry_against_physics": {
            f"{geometry}, {ends}": sum((row["geometry"], row["ends"]) == (geometry, ends) for row in rows)
            for geometry, ends in sorted({(row["geometry"], row["ends"]) for row in rows})
        },
        "stopped_because": {
            str(reason): sum(row["ends"] == "stopped" and row["stopped_reason"] == reason for row in rows)
            for reason in sorted({row["stopped_reason"] for row in rows if row["ends"] == "stopped"}, key=str)
        },
    }


def pace(way, sent, share=DRIVE_SHARE, pictures=400):
    """How long the arm needs for a way, without physics: the recorder's controller with the arm's own damped steps.

    The plan lets the arm arrive at every picture. The real controller has six small steps for it, each held back near a
    pose in which the arm can hardly move one way, and the drives cover only a share of each."""
    from isaaclab_pruning.sim.point_tracker import follow_a_point
    from isaaclab_pruning.sim.vision_demo_controller import (
        ApproachStrategy,
        VisionPruningDemo,
        closing_axis_tool_at,
        quat_to_matrix,
    )

    kin, quat = way.robot.kin, tuple(sent["quat_wxyz"])

    def pose(q):
        position, rotation = kin.tool_pose(q)
        return np.r_[position, way.kmp.R_to_quat_wxyz(rotation)]

    q, cut_at = np.asarray(sent["joints_rad"], float), None
    demo = VisionPruningDemo(
        sent["target"],
        way.axis,
        way.radius,
        pose(q),
        closing_axis_tool=closing_axis_tool_at(quat, way.axis),
        approach=ApproachStrategy("planned_pose_standoff", sent["standoff_m"], planned_tool_quat_wxyz=quat),
    )
    follow_a_point(demo, sent["seed_w_m"])
    demo.observe(None, None, None, None, 0.0, pose(q))
    for k in range(pictures):
        command, phase, _ = demo.command(pose(q), k / 10)
        for _ in range(STEPS_A_PICTURE):
            q = q + share * (kin.ik_step(q, command[:3], quat_to_matrix(command[3:]))[0] - q)
        demo.observe(None, None, None, None, (k + 1) / 10, pose(q))
        if cut_at is None and demo.cut_step.detached:
            cut_at = k
        if phase in ("complete", "stopped_failure"):
            break
    return {"target": sent["target"], "start": sent["start"], "cut_at": cut_at, "pictures": k + 1, "ended": phase}


def first_point(frames):
    """The first point the tracker gave in a recorded run, in the world. None if it never had one."""
    for one in frames:
        point = ((one.get("live_vision") or {}).get("measurement") or {}).get("target_position_world_m")
        if point is not None:
            return [float(value) for value in point]
    return None


def on_wood(way, point):
    """The wood nearest to a point in the frame where the tree has not moved: its name, and how far it is."""
    from scipy.spatial import cKDTree

    points, names = way.wood[0] @ way.turn.T + way.move, way.wood[1]
    gap, nearest = cKDTree(points).query(np.asarray(point, float))
    return str(names[nearest]), float(gap)


def recorded(row, report, frames, way):
    """A registered run with camera and tracker, in the words of ``judged``. ``row`` is the register's.

    ``refused``: the first picture gave no point to begin on. ``not run``: there is no recording."""
    name = f"tree{row['target_tree_index']}_{row['component_first_vertex']}"
    out = {"target": name, "start": "recorded", "shoot": way.shoot, "without_a_camera": row["without_a_camera"]}
    if report is None or not frames:
        return {**out, "ends": "not run"}
    shift, seed, point = np.asarray(row["chosen_start"]["map_error_m"], float), report.get("map_seed") or {}, None
    out["recorder"] = {"task_outcome": report.get("task_outcome"), "stopped_reason": report.get("stopped_reason")}
    out["seed"] = {key: seed[key] for key in ("refused", "gap_to_map_m", "off_the_map_deg") if key in seed}
    if "refused" not in seed:
        point = first_point(frames)
    if point is not None:
        wood, gap = on_wood(way, np.asarray(point) - shift)
        out["seed"].update(on=wood, to_wood_mm=round(1000 * gap, 1), right_shoot=wood == way.shoot)
    sent = {
        "target": name,
        "start": "recorded",
        "geometry": row["without_a_camera"],
        "map_error_m": shift.tolist(),
        "seed_w_m": point if point is not None else report["target_position_m"],
    }
    found = judged(sent, from_recording(report, frames), way)
    if "refused" in seed:
        found["ends"] = "refused"
    return {**out, **{key: value for key, value in found.items() if key not in ("geometry", "start")}}


def smoke_list(row, report, frames, result, found):
    """What a first run has to show before any scored run is sent. Every entry must be true."""
    start, asked = report.get("chosen_start") or {}, row["chosen_start"]
    rest = np.asarray(start.get("joints_at_rest_rad", [np.inf] * 6), float)
    far = [one["target_distance_m"] for one in frames]
    return {
        "the run has the row's start, map error, robot and strategy": bool(result.get("configuration_matches")),
        "the arm rests where it was asked to start": bool(
            np.abs(rest - np.asarray(asked["joints_rad"], float)).max() < AT_REST_RAD
        ),
        "the first point is from the map and not from the true place": "refused" not in (report.get("map_seed") or {})
        and str(report.get("vision_initialization", {}).get("source", "")).startswith("The map's point"),
        "that point lies on wood of the true tree": found.get("seed", {}).get("to_wood_mm", np.inf)
        <= 1000 * SEED_ON_WOOD_M,
        "the arm came nearer to the spur": bool(far) and min(far) < far[0] - NEARER_M,
    }


def live_summary(rows):
    """Counts. Eight runs give no rate. ``ran`` leaves out what the budget did not reach."""
    ran = [row for row in rows if row["ends"] != "not run"]
    return {
        "registered": len(rows),
        "ran": len(ran),
        "ends": {word: sum(row["ends"] == word for row in ran) for word in WORDS},
        "not_run": [row["target"] for row in rows if row["ends"] == "not run"],
        "began_on_the_right_shoot": sum(bool(row.get("seed", {}).get("right_shoot")) for row in ran),
        "out_of_pictures": [row["target"] for row in ran if row.get("simulator") == "retreat"],
        "stopped_because": {
            str(reason): sum(row["ends"] == "stopped" and row.get("stopped_reason") == reason for row in ran)
            for reason in sorted({row.get("stopped_reason") for row in ran if row["ends"] == "stopped"}, key=str)
        },
        "without_and_with_a_camera": {
            f"{before}, {after}": sum((row["without_a_camera"], row["ends"]) == (before, after) for row in ran)
            for before, after in sorted({(row["without_a_camera"], row["ends"]) for row in ran})
        },
    }


def read_recording(batch, row):
    """``(report, frames, experiment_result)`` of the row's run in a batch folder; Nones if it is not there."""
    name = f"tree{row['target_tree_index']}_v{row['component_first_vertex']}_"
    found = sorted(path for path in Path(batch).glob("run_*") if name in path.name)
    if len(found) != 1 or not (found[0] / "report.json").is_file() or not (found[0] / "frames.json").is_file():
        return None, None, None
    frames = json.loads((found[0] / "frames.json").read_text())
    result = found[0] / "experiment_result.json"
    return (
        json.loads((found[0] / "report.json").read_text()),
        frames["frames"] if isinstance(frames, dict) else frames,
        json.loads(result.read_text()) if result.is_file() else {},
    )


def pick(plans, tried, listed, count, start="draw0", skip=0):
    """Spurs for whole runs: the way passed its trial on the map, and there is none from the home pose. One of each
    shoot, by lot. How the way did with the errors it is judged with is written down and plays no part."""
    word = {(row["target"], row["start"]): row["ends"] for row in tried}
    asked = {(one["target"], one["start"]): one for one in listed}
    lot = {row["target"]: float(sms.generator(row["target"], "chosen start live", 0).random()) for row in plans}
    of_shoot = {}
    for row in sorted(plans, key=lambda row: lot[row["target"]]):
        key, plan = row["target"], row["open"].get("plan")
        trial = [end for (target, name), end in word.items() if target == key and name.startswith("rehearsal")]
        if plan and set(trial) == {"cut"} and not (row.get("home") or {}).get("plan"):
            of_shoot.setdefault(row["shoot"], (row, plan))
    chosen = []
    for row, plan in list(of_shoot.values())[skip : skip + count]:
        tree, vertex = (int(value) for value in row["target"][4:].split("_"))
        one = asked[row["target"], start]
        chosen.append({
            "target_tree_index": tree,
            "component_first_vertex": vertex,
            "shoot": row["shoot"],
            "planned_final_tool_quat_wxyz": plan["quat_wxyz"],
            "planned_standoff_m": plan["standoff_m"],
            "chosen_start": {"joints_rad": row["open"]["joints_rad"], "map_error_m": one["map_error_m"]},
            "without_a_camera": word.get((row["target"], start), "refused"),
        })  # fmt: skip
    return chosen, len(of_shoot)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("list", "judge", "sum", "pick", "pace", "recorded"))
    parser.add_argument("ways", type=Path, help="list: an evidence file of plan_from_start; judge and sum: the list")
    parser.add_argument("--parts", type=Path, nargs="+", help="sum: what judge wrote; pick: the list and the sum")
    parser.add_argument("--count", type=int, default=8, help="pick: so many spurs")
    parser.add_argument("--skip", type=int, default=0, help="pick: leave out so many, the first by lot")
    parser.add_argument(
        "--smoke", action="store_true", help="recorded: the list of a first run; fails if one is not met"
    )
    parser.add_argument("--reports", type=Path, help="judge: the simulator's reports; recorded: the batch's folder")
    parser.add_argument("--draws", type=int, nargs="*", default=[0])
    parser.add_argument("--rehearsals", type=int, default=0, help="list: so many of the plan's own map errors as well")
    parser.add_argument("--robot", help="list: another robot of config/robot/ur5e_pruner.yaml")
    parser.add_argument("--export", type=Path, help="list, judge: known_map_planner.stream_export, stored")
    parser.add_argument("--ground", type=Path, help="list, judge: orchard_ground.stream_ground, stored")
    parser.add_argument("--only", default="", help="pace: starts whose name begins like this")
    parser.add_argument("--shard", default="1/1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    part, parts = (int(value) for value in args.shard.split("/"))
    rows, more = json.loads(args.ways.read_text()), {}
    if args.command == "pick":
        listed, tried = (json.loads(path.read_text()) for path in args.parts)
        chosen, of = pick(rows["rows"], tried["rows"], listed["starts"], args.count, skip=args.skip)
        rule = " ".join(pick.__doc__.split())
        document = {"selection_rule": rule, "shoots_to_draw_from": of, "robot": listed["robot"], "targets": chosen}
        document["left_out_first_by_lot"] = args.skip
        args.output.write_text(json.dumps({**document, "target_count": len(chosen)}, indent=1) + "\n")
        return 0
    if args.command == "recorded":
        place, name, rows, lists = scene(args.export, args.ground), "rows", [], {}
        for row in json.loads(args.ways.read_text())["targets"]:
            report, frames, result = read_recording(args.reports, row)
            key = f"tree{row['target_tree_index']}_{row['component_first_vertex']}"
            rows.append(recorded(row, report, frames, place(key)))
            if args.smoke:
                lists[key] = smoke_list(row, report, frames, result, rows[-1]) if report else {"there is a run": False}
            print(json.dumps(rows[-1]), flush=True)
        more = {"batch": args.reports.name, "summary": live_summary(rows), **({"smoke": lists} if args.smoke else {})}
        print(json.dumps(more, indent=1))
        body = ",\n".join("  " + json.dumps(row) for row in rows)
        head = json.dumps({"schema_version": 1, "kind": "ways_recorded", **more}, indent=1)[:-2]
        args.output.write_text(f'{head},\n "{name}": [\n{body}\n ]\n}}\n')
        return 0 if all(all(one.values()) for one in lists.values()) else 1
    if args.command == "sum":
        listed = rows["starts"]
        rows = [row for path in args.parts for row in json.loads(path.read_text())["rows"]]
        rows.sort(key=lambda row: (row["target"], row["start"]))
        sent = sorted((one["target"], one["start"]) for one in listed if "refused" not in one)
        if [(row["target"], row["start"]) for row in rows] != sent:
            raise SystemExit("a way that was sent is missing, or is there twice")
        meant = json.loads(args.ways.read_text()).get("robot_environment", {}).get("PRUNING_ASSET_ID")
        if any("simulator" in row and row.get("robot") != meant for row in rows):
            raise SystemExit(f"a way was not run with {meant}")
        name, more = "rows", {"robot": json.loads(args.ways.read_text()).get("robot"), "summary": summary(rows, listed)}
        print(json.dumps(more, indent=1))
    elif args.command == "list":
        from isaaclab_pruning.robot import robot_environment

        # Paths within the repository: the job puts the clone it runs from in front of them.
        more = {"robot": args.robot, "robot_environment": robot_environment(args.robot, ".")}
        place = scene(args.export, args.ground)
        name, rows = "starts", ways_to_send(rows["rows"][part - 1 :: parts], place, args.draws, args.rehearsals)
    elif args.command == "pace":
        place, name = scene(args.export, args.ground), "rows"
        sent = [one for one in rows["starts"] if "refused" not in one and one["start"].startswith(args.only)]
        way, rows = {}, []
        for one in sent[part - 1 :: parts]:
            way = {one["target"]: way.get(one["target"]) or place(one["target"])}
            rows.append(pace(way[one["target"]], one))
            print(json.dumps(rows[-1]), flush=True)
    else:
        place, sent = scene(args.export, args.ground), [one for one in rows["starts"] if "refused" not in one]
        name, rows = "rows", []
        for one in sent[part - 1 :: parts]:
            report = args.reports / f"{one['target']}_{one['start']}.json"
            rows.append(judged(one, json.loads(report.read_text()) if report.exists() else None, place(one["target"])))
            print(json.dumps(rows[-1]), flush=True)
    body = ",\n".join("  " + json.dumps(row) for row in rows)
    head = json.dumps({"schema_version": 1, "kind": f"ways_{args.command}", **more}, indent=1)[:-2]
    args.output.write_text(f'{head},\n "{name}": [\n{body}\n ]\n}}\n')
    return 0


if __name__ == "__main__":
    sys.exit(main())
