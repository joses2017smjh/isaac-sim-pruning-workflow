#!/usr/bin/env python3
r"""The plan from a chosen start, second version: three things the first could have known before the arm moved.

The first version (tools/plan_from_start.py, docs/EVAL_PROTOCOL_APPROACH_2026-12-29.md) keeps its registered numbers
and is not changed. In the simulator's physics 25 of its 125 ways failed their trial
(docs/EVAL_PROTOCOL_WAYS_IN_PHYSICS_2026-12-30.md), and the safety gate stays as it is
(docs/EVAL_PROTOCOL_WAYS_REPAIRED_2027-01-02.md). So the plan gives way instead. A direction of the tool is passed over
if

  a range sensor looks under the piece   the piece falls when it is cut, and the gate stops the arm at a reading under
                                         60 mm, also after the cut
  the jaws are not square to a           a shoot bends from one cylinder to the next, and the point the camera finds
  neighbouring piece                     may lie on the next one
  the arm would be home late             the recorder's controller is slow near poses in which the arm can hardly move
                                         one way; ``check_ways.pace`` foretells the pictures it needs

The first two are set aside if no other direction gives a way: such a way may still pass its trial, and a spur is not
given up for a guess. A way that is home late is not taken at all.

The first point of a run is the one the repaired recorder takes (``sim/start_pose.first_seed``), not the pixel nearest
to the map's point. Everything else is the first version's. CPU only.

  plan_from_start_v2.py run --export export.npz --ground ground.npz --shard 3/228 --output part_3.json
  plan_from_start_v2.py pick --export export.npz --output register.json       (one spur of every shoot, by lot)
  plan_from_start_v2.py run --targets register.json --export ... --ground ... --shard 3/143 --output part_3.json
  plan_from_start_v2.py judge part_*.json --output approach_v2.json
  plan_from_start_v2.py list approach_v2.json --export ... --ground ... --rehearsals 2 --draws 0 1 2 3 \
    --output list.json
  plan_from_start_v2.py ways judge list.json --reports ... (tools/check_ways.py with this version's way)
  plan_from_start_v2.py compare --plans first.json second.json --sums first_sum.json second_sum.json --output both.json

``--yaw 120`` in front of a command turns the orchard to another side than the recorder's 150 degrees: the same trees
seen from elsewhere, for a test of the plan where it was not made. ``--first-rules`` after it leaves the three refusals
out, so that the two versions can be compared there from the same first point.
"""

from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import plan_from_start as pfs
from plan_from_start import sms, view

#: A range sensor stops the arm under 60 mm and cannot read under 30 mm. The piece falls straight down at first, so a
#: sensor's rays are kept this far to the side of everything beneath the piece, between those two distances.
UNDER_M = 0.015
NEAR_FIELD_M = (0.03, pfs.STOP_RANGE_M)
#: The recorder takes 200 pictures. A way is taken if the pace model has the arm home by this one, for every rehearsal.
HOME_BY = 180
#: The point the camera finds lies off the map's point by the map's error, also along the shoot. Three times the
#: spread of that error: the jaws are to be square to every cylinder of the shoot that near.
NEIGHBOUR_M = 3 * view.MAP_ERROR_M
#: The orchard's yaw in degrees if it is not the recorder's (``--yaw``).
YAW_DEG = None
#: Where a drawn picture shows nothing, it is given this depth: further than any wood, and still a reading.
NOTHING_M = 2.5
#: Why a direction is not taken, in the order in which a direction meets the tests.
STAGES = ("range at the cut", "tool at the cut", "jaws at the cut", "a range sensor under the piece")
STAGES += ("not square to a neighbouring piece", "no start", "reach at the cut", "at the cut", "on the way")
STAGES += ("on the way back", "in rehearsal", "home late")


def tracker_numbers():
    """The tracker's configuration in the recorded runs from a chosen start: a depth window of 3 by 3 pixels."""
    from isaaclab_pruning.perception.visual_servo import VisualServoConfig

    return asdict(VisualServoConfig(depth_radius_px=1))


class Way(pfs.Way):
    """The first version's way, with the three refusals and the repaired first point."""

    passed_over = ()

    def __init__(self, kmp, *args):
        placed = kmp.placement_from_component
        if YAW_DEG is not None:
            # The first version places the orchard with the planner's own yaw and has no word for another.
            kmp.placement_from_component = lambda centre: placed(centre, yaw_degrees=YAW_DEG)
        try:
            super().__init__(kmp, *args)
        finally:
            kmp.placement_from_component = placed
        self.parts = sms.segments(self.pieces, self.shoot, lambda some: some @ self.turn.T + self.move)
        self.tracker = tracker_numbers()

    def sensor_under_the_piece(self, rotation):
        """Whether a range sensor's near field lies beneath the target piece, with the mouth at the map's point."""
        kmp, piece = self.kmp, self.surface
        tool = self.target - rotation @ (kmp.MOUTH_IN_TOOL + kmp.TOOL_IN_BASE)
        reach = np.linspace(*NEAR_FIELD_M, 8)
        for off in kmp.TOF_IN_BASE.values():
            rays = kmp.TOF_DIRS @ rotation.T
            points = (tool + rotation @ off + reach[None, :, None] * rays[:, None]).reshape(-1, 3)
            beside = np.linalg.norm(points[:, None, :2] - piece[None, :, :2], axis=2)
            if (beside[piece[None, :, 2] > points[:, None, 2]] <= UNDER_M).any():
                return True
        return False

    def off_square_nearby(self, rotation):
        """The most degrees the jaws lie off square to a cylinder of the shoot near the map's point."""

        def gap(part):
            start, along = part[0], part[1] - part[0]
            there = np.clip((self.target - start) @ along / (along @ along), 0, 1)
            return np.linalg.norm(self.target - start - there * along)

        closing = rotation @ self.closing
        near = [part for part in self.parts if gap(part) <= NEIGHBOUR_M]
        near = near or [sms.nearest_segment(self.parts, self.target)]
        return max(float(np.degrees(np.arcsin(min(1.0, abs(part[2] @ closing))))) for part in near)

    def cuts(self):
        """The first version's directions at the cut without those that meet a refusal. Those wait in
        ``passed_over``."""
        fit, why = super().cuts()
        kept, self.passed_over = [], []
        for rotation in fit:
            if self.sensor_under_the_piece(rotation):
                reason = "a range sensor under the piece"
            elif self.off_square_nearby(rotation) > pfs.SQUARE_DEG:
                reason = "not square to a neighbouring piece"
            else:
                kept.append(rotation)
                continue
            why[reason] = why.get(reason, 0) + 1
            self.passed_over.append(rotation)
        return kept, why

    def start_and_plan(self, cuts):
        """The first version's search. If it finds no way, once more among the directions that were passed over."""
        q, turned, plan, why = super().start_and_plan(cuts)
        if plan is None and self.passed_over:
            q, turned, plan, more = super().start_and_plan(self.passed_over)
            why = {reason: why.get(reason, 0) + more.get(reason, 0) for reason in {*why, *more}}
            if plan:
                plan["a_refusal_set_aside"] = True
        return q, turned, plan, why

    def seen(self, q_start, shift):
        """What the repaired recorder begins on: point, axis and radius in the camera's frame, or None."""
        from isaaclab_pruning.sim.start_pose import first_seed

        where, facing = self.camera(q_start)
        depth = self.depth(q_start, shift)
        depth = np.where(depth > 0, depth, NOTHING_M).astype(np.float32)
        seed = first_seed(depth, self.kmp.K_CAM, (self.target - where) @ facing, self.axis @ facing, self.tracker)
        if "pixel_xy" not in seed:
            return None
        return {
            "point": np.asarray(seed["point_optical_m"], float),
            "axis": np.asarray(seed["axis_optical"], float),
            "radius_m": seed["radius_m"],
        }

    def pictures(self, q_start, plan):
        """The most pictures the pace model foretells until the arm is home, over the rehearsals. None: never home."""
        import check_ways as cw

        most = 0
        for shift in pfs.rehearsals(self.key):
            found = self.seen(q_start, shift)
            if found is None:
                continue
            where, facing = self.camera(q_start)
            sent = {"target": self.key, "start": "rehearsal", "joints_rad": [float(v) for v in q_start], **plan}
            sent["seed_w_m"] = (where + facing @ found["point"]).tolist()
            told = cw.pace(self, sent, pictures=HOME_BY)
            if told["ended"] != "complete":
                return None
            most = max(most, told["pictures"])
        return most

    def plan(self, q_start, cuts, paths=pfs.PATHS):
        """The first version's plan, passed over while the arm would be home late."""
        start = self.robot.kin.tool_pose(q_start)[1]
        cuts, why = sorted(cuts, key=lambda one: pfs.turn_deg(start, one)), {}
        while cuts:
            plan, no = super().plan(q_start, cuts, paths)
            why = {reason: why.get(reason, 0) + no.get(reason, 0) for reason in {*why, *no}}
            if plan is None:
                break
            pictures = self.pictures(np.asarray(q_start, float), {k: plan[k] for k in ("quat_wxyz", "standoff_m")})
            if pictures is not None:
                return {**plan, "pictures_foretold": pictures}, why
            why["home late"] = why.get("home late", 0) + 1
            # The first version tries the least turn first, so all before this one have failed already.
            taken = self.kmp.quat_wxyz_to_R(np.asarray(plan["quat_wxyz"]))
            cuts = cuts[1 + min(range(len(cuts)), key=lambda k: pfs.turn_deg(cuts[k], taken)) :]
        return None, why

    def go(self, q_start, plan, shift):
        """The first version's ``go``, from the repaired recorder's first point."""
        kmp = self.kmp
        _, facing = self.camera(q_start)
        found = self.seen(q_start, shift)
        if found is None:
            return {"end": "no seed"}
        where, _ = self.camera(q_start, shift)
        goal = where + facing @ found["point"]
        row = view.Judge(self.wood, self.shoot)(self, where, facing, found)
        row["off_the_map_deg"] = round(sms.mbn.angle(facing @ found["axis"], self.axis), 1)
        rotation = kmp.quat_wxyz_to_R(np.asarray(plan["quat_wxyz"]))
        with self.moved(shift):
            start = self.robot.kin.tool_pose(q_start)
            now = self.at(q_start, goal)
            if min(now["arm_m"], now["self_m"]) <= pfs.TOUCH_M:
                return {**row, "end": "touches at the start"}
            way = pfs.commands(*start, goal, rotation, plan["standoff_m"])
            q, seen, reason = self.follow(q_start, way, goal, pfs.in_truth)
            row["arm_mm"] = round(1000 * min(one["arm_m"] for one in seen), 1)
            row["self_mm"] = round(1000 * min(one["self_m"] for one in seen), 1)
            row["range_mm"] = round(1000 * min(one["range_m"] for one in seen), 1)
            if reason:
                return {**row, "end": reason, "at": round(len(seen) * pfs.STRIDE / len(way), 2)}
            position, facing = self.robot.kin.tool_pose(q)
            row["jaws_mm"] = round(1000 * min(self.jaw_room(position, facing, goal), 0.15), 1)
            row["square_deg"] = round(self.off_square(goal, facing), 1)
            if row["jaws_mm"] <= 0:
                return {**row, "end": "jaws in other wood"}
            home = pfs.commands(*way[-1], goal, rotation, plan["standoff_m"], home=start)
            reason = self.follow(q, home, goal, pfs.back_in_truth)[2]
        return {**row, "end": f"{reason} on the way back" if reason else "there and back"}


def furthest(why):
    """Of the reasons against all directions, the one that stopped the direction that got furthest."""
    stage = {one: next(k for k, end in enumerate(STAGES) if one.endswith(end)) for one in why}
    return max(why, key=lambda one: (stage[one], why[one]), default="no direction")


class FirstRules(Way):
    """This version's way without its three refusals: the first version's plan from the repaired first point."""

    cuts, plan, start_and_plan = pfs.Way.cuts, pfs.Way.plan, pfs.Way.start_and_plan


def ways_to_send(rows, place, draws, trials):
    """What the check in physics is given (hpc/inner/check_start_pose.py), as ``check_ways.ways_to_send`` makes it for
    the first version: the plan's first rehearsals as its trial, and the map errors it is judged with."""
    out = []
    for row in rows:
        plan = row["open"]["plan"]
        if not plan:
            continue
        way, q = place(row["target"]), np.asarray(row["open"]["joints_rad"], float)
        errors = [(f"rehearsal{k}", one, "cut") for k, one in enumerate(pfs.rehearsals(row["target"])[:trials])]
        judged_with = view.errors(row["target"])
        errors += [(f"draw{k}", judged_with[k], pfs.outcome(row["open"]["draws"][k])) for k in draws]
        for name, error, geometry in errors:
            shift = np.round(error, 5)
            one = {"target": row["target"], "start": name, "map_error_m": shift.tolist(), "geometry": geometry}
            found = way.seen(q, shift)
            where, facing = way.camera(q)
            off = None if found is None else sms.mbn.angle(facing @ found["axis"], way.axis)
            if found is None or off > pfs.MAP_DEG:
                out.append({**one, "refused": "no seed" if found is None else f"{off:.1f} degrees off the map"})
                continue
            one.update(joints_rad=row["open"]["joints_rad"], quat_wxyz=plan["quat_wxyz"], standoff_m=plan["standoff_m"])
            # In the simulator the arm stands where it stands and the tree is off by the map's error.
            out.append({**one, "seed_w_m": np.round(where + facing @ found["point"], 6).tolist()})
    return out


def listed(argv):
    """``list``: the ways of an evidence file of this version, for the check in physics."""
    import argparse
    import json

    import check_ways as cw

    from isaaclab_pruning.robot import robot_environment

    parser = argparse.ArgumentParser()
    parser.add_argument("ways", type=Path)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--ground", type=Path, required=True)
    parser.add_argument("--draws", type=int, nargs="*", default=[0])
    parser.add_argument("--rehearsals", type=int, default=0)
    parser.add_argument("--robot")
    parser.add_argument("--shard", default="1/1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    part, parts = (int(value) for value in args.shard.split("/"))
    place = cw.scene(args.export, args.ground)
    rows = json.loads(args.ways.read_text())["rows"][part - 1 :: parts]
    starts = ways_to_send(rows, place, args.draws, args.rehearsals)
    head = {"schema_version": 1, "kind": "ways_list", "plan": pfs.Way.__name__, "robot": args.robot}
    head["robot_environment"] = robot_environment(args.robot, ".")
    if YAW_DEG is not None:
        # The check in physics takes its environment from here (hpc/slurm/check_start_pose.sbatch).
        head["orchard_yaw_deg"], head["robot_environment"]["PRUNING_ORCHARD_YAW_DEG"] = YAW_DEG, repr(YAW_DEG)
    args.output.write_text(json.dumps({**head, "starts": starts}) + "\n")
    return 0


def orchard(export):
    """The planner, the robot, the stored orchard, the arm at home and all wood by name.

    The first version reads the wood anew through the simulator's Python, which only some nodes can run. Here it is
    read from the stored orchard, as tools/check_ways.py does."""
    from preview_chosen_starts import workshop

    kmp, robot, stored, home = workshop(export)
    kmp.stream_export = lambda *_: stored
    return kmp, robot, stored, home, sms.read_wood()


def one_of_every_shoot(pieces):
    """Of every shoot that has a spur in the two groups of the first version, one spur by lot."""
    from preview_chosen_starts import study

    shoots = {}
    for key in sorted({row["target"] for row in study()} | set(view.pool("development", pieces))):
        shoots.setdefault(pieces[key][0], []).append(key)
    lot = {shoot: int(sms.generator(shoot, "plan version 2", 0).integers(len(keys))) for shoot, keys in shoots.items()}
    return sorted(keys[lot[shoot]] for shoot, keys in shoots.items())


def ran(argv):
    """``run`` and ``pick``."""
    import argparse
    import json

    from preview_chosen_starts import numbers, study

    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "pick"))
    parser.add_argument("--group", choices=("development", "unseen"), default="unseen")
    parser.add_argument("--targets", type=Path, help="run: a list that pick wrote, instead of a group")
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--ground", type=Path)
    parser.add_argument("--shard", default="1/1")
    parser.add_argument("--draws", type=int, default=view.DRAWS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    listed = json.loads(args.targets.read_text()) if args.targets else None
    if listed and listed.get("orchard_yaw_deg") != YAW_DEG:
        raise SystemExit(f"this list is for an orchard turned by {listed.get('orchard_yaw_deg')} degrees")
    kmp, robot, export, home, wood = orchard(args.export)
    if args.command == "pick":
        targets = one_of_every_shoot(wood[2])
        rule = " ".join(one_of_every_shoot.__doc__.split())
        picked = {"selection_rule": rule, "orchard_yaw_deg": YAW_DEG, "targets": targets}
        args.output.write_text(json.dumps(picked, indent=1) + "\n")
        return 0
    pfs.with_sure_signs(kmp, robot)
    with np.load(args.ground) as data:
        ground = (np.asarray(data["v"], float), np.asarray(data["t"], np.int64))
    if listed:
        group, every = args.targets.stem, listed["targets"]
    elif args.group == "unseen":
        group, every = args.group, [row["target"] for row in study()]
    else:
        group, every = args.group, sorted(view.pool(args.group, wood[2]))
    part, parts = (int(value) for value in args.shard.split("/"))
    head = {"group": group, "of": every, "plan": pfs.Way.__name__, "orchard_yaw_deg": YAW_DEG}
    head["passed_over"], rows = "taken if no other direction gives a way", []
    for key in every[part - 1 :: parts]:
        rows.append(pfs.score(pfs.Way(kmp, robot, export, ground, wood, *numbers(key), home), args.draws))
        print(json.dumps(rows[-1]), flush=True)
        args.output.write_text(json.dumps({**head, "rows": rows}) + "\n")
    return 0


TRIALS, DRAWS = 2, 4


def after_physics(plans, rows):
    """One version after the check in physics: for every spur the share of its judged map errors that end in a cut.

    A spur without a way has none, and neither has a way that is not a cut in both its trials. A run counts as a cut if
    the arm came home with a cut and the planning study, which knows where the spur was hidden, says cut as well."""
    ends = {}
    for row in rows:
        word = row["geometry"] if row["ends"] == "cut" else row["ends"]
        ends.setdefault(row["target"], {})[row["start"]] = word
    out = {}
    for plan in plans:
        key, way = plan["target"], (plan.get("open") or {}).get("plan")
        trials = [end for start, end in sorted(ends.get(key, {}).items()) if start.startswith("rehearsal")]
        draws = [end for start, end in sorted(ends.get(key, {}).items()) if start.startswith("draw")]
        passed = bool(way) and len(trials) == TRIALS and set(trials) == {"cut"}
        out[key] = {
            "shoot": plan["shoot"],
            "way": bool(way),
            "a_refusal_set_aside": bool(way and way.get("a_refusal_set_aside")),
            "trials": trials,
            "passed": passed,
            "draws": draws,
            "cut": draws.count("cut") / DRAWS if passed else 0.0,
        }
    return out


def compared(argv):
    """``compare``: both versions on the same spurs. Every shoot counts once."""
    import argparse
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("--plans", type=Path, nargs=2, required=True, help="judge's files: first rules, then second")
    parser.add_argument("--sums", type=Path, nargs=2, required=True, help="check_ways sum: first rules, then second")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    names, spurs, out = ("first", "second"), {}, {}
    for name, plans, rows in zip(names, args.plans, args.sums, strict=True):
        spurs[name] = after_physics(json.loads(plans.read_text())["rows"], json.loads(rows.read_text())["rows"])
    if set(spurs["first"]) != set(spurs["second"]):
        raise SystemExit("the two versions were not planned for the same spurs")
    shoots = sorted({one["shoot"] for one in spurs["first"].values()})

    def by_shoot(name):
        return [
            float(np.mean([one["cut"] for one in spurs[name].values() if one["shoot"] == shoot])) for shoot in shoots
        ]

    for name in names:
        every = list(spurs[name].values())
        passed = [one for one in every if one["passed"]]
        failed = [tuple(one["trials"]) for one in every if one["way"] and not one["passed"]]
        draws = [end for one in passed for end in one["draws"]]
        out[name] = {
            "ways": sum(one["way"] for one in every),
            "a_refusal_set_aside": sum(one["a_refusal_set_aside"] for one in every),
            "passed_the_trial": len(passed),
            "failed_the_trial": {" and ".join(ends): failed.count(ends) for ends in sorted(set(failed))},
            "draws_of_those_that_passed": {end: draws.count(end) for end in sorted(set(draws))},
            "draws_missing_of_those_that_passed": DRAWS * len(passed) - len(draws),
            "cut": sms.interval(by_shoot(name)),
        }
    both = {
        "passed_in_both": sum(
            spurs["first"][key]["passed"] and spurs["second"][key]["passed"] for key in spurs["first"]
        ),
        "only_first": sorted(
            key for key in spurs["first"] if spurs["first"][key]["passed"] > spurs["second"][key]["passed"]
        ),
        "only_second": sorted(
            key for key in spurs["first"] if spurs["first"][key]["passed"] < spurs["second"][key]["passed"]
        ),
    }
    difference = sms.interval(
        [second - first for first, second in zip(by_shoot("first"), by_shoot("second"), strict=True)]
    )
    head = {"schema_version": 1, "kind": "plan_versions_compared", "spurs": len(spurs["first"]), "shoots": len(shoots)}
    document = {**head, **out, "second_minus_first": difference, **both, "rows": spurs}
    args.output.write_text(json.dumps(document, indent=1) + "\n")
    print(json.dumps({key: value for key, value in document.items() if key != "rows"}, indent=1))
    return 0


def main(argv=None):
    """``run``, ``pick``, ``list``, ``compare``, ``ways`` (tools/check_ways.py) and the first version's ``judge``, all
    with this version's way and its reasons."""
    global YAW_DEG
    argv = sys.argv[1:] if argv is None else list(argv)
    first, stages, yaw = pfs.Way, pfs.furthest, YAW_DEG
    if argv[:1] == ["--yaw"]:
        YAW_DEG, argv = float(argv[1]), argv[2:]
    pfs.Way, pfs.furthest = Way, furthest
    if argv[:1] == ["--first-rules"]:
        pfs.Way, argv = FirstRules, argv[1:]
    try:
        if argv[:1] == ["list"]:
            return listed(argv[1:])
        if argv[:1] == ["compare"]:
            return compared(argv[1:])
        if argv[:1] == ["ways"]:
            import check_ways as cw

            return cw.main(argv[1:])
        return pfs.main(argv) if argv[:1] == ["judge"] else ran(argv)
    finally:
        pfs.Way, pfs.furthest, YAW_DEG = first, stages, yaw


if __name__ == "__main__":
    sys.exit(main())
