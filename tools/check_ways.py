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
#: Every end a draw can have. ``refused`` is a picture the plan would not go by, ``start refused`` the simulator's word.
WORDS = ("cut", "touched", "wrong", "stopped", "refused", "start refused", "no result")
#: At the cut the mouth has to be this near the surface of the right shoot. It is the cut check's own limit.
MOUTH_M = 0.008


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("list", "judge", "sum"))
    parser.add_argument("ways", type=Path, help="list: an evidence file of plan_from_start; judge and sum: the list")
    parser.add_argument("--parts", type=Path, nargs="+", help="sum: what judge wrote")
    parser.add_argument("--reports", type=Path, help="judge: the folder with the simulator's reports")
    parser.add_argument("--draws", type=int, nargs="*", default=[0])
    parser.add_argument("--rehearsals", type=int, default=0, help="list: so many of the plan's own map errors as well")
    parser.add_argument("--robot", help="list: another robot of config/robot/ur5e_pruner.yaml")
    parser.add_argument("--export", type=Path, help="list, judge: known_map_planner.stream_export, stored")
    parser.add_argument("--ground", type=Path, help="list, judge: orchard_ground.stream_ground, stored")
    parser.add_argument("--shard", default="1/1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    part, parts = (int(value) for value in args.shard.split("/"))
    rows, more = json.loads(args.ways.read_text()), {}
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
