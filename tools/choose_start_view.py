"""Where should the arm start, so that it is clear of the tree and sees the spur it was sent to?

docs/EVAL_PROTOCOL_START_VIEW_2026-12-28.md. Every recorded run started from one fixed pose in front of its target.
In the model that pose overlaps the tree for more than half of the spurs, and for some of the rest other wood hides it.
Here the start is chosen from a map of the tree: the arm turns around the target, and the smallest turn is taken that
keeps clear of all wood and sees the spur. The map is then moved by a random error, and the start is judged against
the true tree: is the arm still clear, and does one depth picture from there give a good seed?

No simulator and no pictures: the clearances and the ray casts are those of tools/known_map_planner.py, which is not
changed, and the depth pictures are ray casts too.

  python tools/choose_start_view.py run --group unseen --shard 1/8 --output part_1.json
  python tools/choose_start_view.py judge part_*.json --output docs/evidence/start_view_2026-12-28.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "source/isaaclab_pruning"), str(ROOT / "tools")]

import score_map_seed as sms  # noqa: E402

SEARCH = ROOT / "docs/evidence/search_known_map_planner_2026-10-04.json"
#: Turns around the target that are tried, in degrees: around the vertical, then up and down. And how much further away.
TURNS_DEG = range(-60, 61, 15)
TILTS_DEG = range(-45, 46, 15)
BACKS_M = (0.0, 0.08)
#: A start is taken if the map leaves this much room around the arm, and if this share of the spur's near side is seen.
ROOM_M, SEEN_SHARE = 0.035, 0.5
#: A start is clear in truth above this. Below it the recorder's start-up check has been wrong before.
CLEAR_M = 0.005
MAP_ERROR_M, DRAWS = 0.012, 8
#: How exactly the arm has to reach the pose that was asked for.
REACH_M, REACH_RAD = 0.001, 0.01


def turned(tool, target, turn_deg, tilt_deg, back_m=0.0):
    """The tool pose after a turn around the target, still looking at it, and ``back_m`` further away."""
    position, rotation = tool
    away = position - target
    side = np.cross(away, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side)
    turn = about([0.0, 0.0, 1.0], turn_deg) @ about(side, tilt_deg)
    return target + turn @ away * (1 + back_m / np.linalg.norm(away)), turn @ rotation


def about(axis, degrees):
    x, y, z = np.asarray(axis, float)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    angle = np.radians(degrees)
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def candidates():
    """Every start that is tried, the smallest turn first, so that the first one that will do is taken."""
    every = [(turn, tilt, back) for turn in TURNS_DEG for tilt in TILTS_DEG for back in BACKS_M]
    return sorted(every, key=lambda one: (np.hypot(*one[:2]), one))


class Place:
    """One target in front of the arm, with the tree around it. ``shift`` is how far the true tree is from the map's."""

    def __init__(self, kmp, robot, export, tree, vertex, q_home):
        k = next(i for i, name in enumerate(export["names"]) if kmp.mesh_label(str(name)) == f"tree{tree}_SPUR")
        labels = np.asarray(export[f"c{k}"])
        own = np.flatnonzero(labels == labels[vertex])
        points = np.asarray(export[f"v{k}"], float)[own]
        self.kmp, self.robot, self.q_home = kmp, robot, np.asarray(q_home, float)
        self.target = np.asarray(kmp.TARGET_W, float)
        self.move, self.turn = kmp.placement_from_component(points.mean(0))
        self.orchard = kmp.Orchard(export, self.move, self.turn, tree, own)
        placed = points @ self.turn.T + self.move
        axis = np.linalg.svd(placed - placed.mean(0), full_matrices=False)[2][0]
        self.home = robot.kin.tool_pose(self.q_home)
        self.mount, self.camera_turn = kmp.camera_for_home(*self.home, self.target, axis)
        self.surface = np.asarray(self.orchard.meshes[self.orchard.target_k][1], float)

    def camera(self, q, shift=0.0):
        """The camera's position and rotation, in the frame where the tree has not moved."""
        position, rotation = self.robot.kin.tool_pose(q)
        return position + rotation @ self.mount - shift, rotation @ self.camera_turn

    def seen_share(self, q):
        """Of the spur's surface that faces the camera, the share inside the picture with nothing in front."""
        where, facing = self.camera(q)
        toward = self.surface - where
        far = np.linalg.norm(toward, axis=1)
        rays, starts = toward / far[:, None], np.repeat(where[None], len(far), 0)
        near = self.orchard.index_t.cast(starts, rays)[0] > far - 0.002
        if not near.any():
            return 0.0
        optical = toward @ facing
        pixel = optical @ self.kmp.K_CAM.T
        with np.errstate(divide="ignore", invalid="ignore"):
            u, v = pixel[:, 0] / pixel[:, 2], pixel[:, 1] / pixel[:, 2]
        inside = (optical[:, 2] > 0) & (u >= 0) & (u < self.kmp.IMAGE_W) & (v >= 0) & (v < self.kmp.IMAGE_H)
        first = self.orchard.cast(starts, rays)[0] > far - 0.002
        return float((near & inside & first).sum() / near.sum())

    def room(self, q, shift=0.0):
        """The smallest distance between the arm and any other wood, and between the arm and its own pedestal."""
        kin = self.robot.kin
        base = kin.base
        try:
            kin.base = base.copy()
            kin.base[:3, 3] -= shift
            wood = min(link["min_m"] for link in self.kmp.clearance2(self.robot, self.orchard, q).values())
        finally:
            kin.base = base
        return float(min(wood, self.kmp.pedestal_ground(self.robot, q)[0]))

    def depth(self, q, shift=0.0):
        where, facing = self.camera(q, shift)
        k = self.kmp.K_CAM
        v, u = np.mgrid[0 : self.kmp.IMAGE_H, 0 : self.kmp.IMAGE_W]
        rays = np.stack([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones(u.shape)], -1).reshape(-1, 3)
        long = np.linalg.norm(rays, axis=1)
        far = self.orchard.cast(np.repeat(where[None], len(rays), 0), (rays / long[:, None]) @ facing.T)[0]
        return np.where(np.isfinite(far), far / long, 0.0).reshape(u.shape).astype(np.float32)

    def reach(self, turn, tilt, back=0.0):
        """The arm's joints for a turn around the target, or None if it does not get there."""
        if (turn, tilt, back) == (0, 0, 0.0):
            return self.q_home
        position, rotation = turned(self.home, self.target, turn, tilt, back)
        q, _ = self.robot.kin.ik(self.q_home, position, rotation)
        at, facing = self.robot.kin.tool_pose(q)
        off = np.arccos(np.clip((np.trace(facing.T @ rotation) - 1) / 2, -1, 1))
        return q if np.linalg.norm(at - position) < REACH_M and off < REACH_RAD else None

    def choose(self):
        """The least turn that has room and sees the spur, as ``(turn, tilt, back, joints)``, or None."""
        for one in candidates():
            q = self.reach(*one)
            if q is not None and self.seen_share(q) >= SEEN_SHARE and self.room(q) >= ROOM_M:
                return *one, q
        return None


def errors(name, draws=DRAWS):
    return [sms.generator(name, "start view", draw).normal(0, MAP_ERROR_M, 3) for draw in range(draws)]


def judge_start(place, q, name, scorer, wanted=None):
    """The start ``q`` against the true tree, once per map error: is the arm clear, and what does the seed lie on?"""
    from isaaclab_pruning.perception.map_seed import seed_from_map

    rows = []
    for shift in errors(name):
        where, facing = place.camera(q)
        told = (place.target - where) @ facing
        found = seed_from_map(place.depth(q, shift), place.kmp.K_CAM, told)
        row = {"room_mm": round(1000 * place.room(q, shift), 1)}
        if "refused" in found:
            row.update(on="refused", why=found["refused"])
        else:
            true_where, _ = place.camera(q, shift)
            row.update(scorer(place, true_where, facing, found))
        rows.append(row)
    return rows


def good(row):
    return row["room_mm"] >= 1000 * CLEAR_M and sms.is_good(row)


class Judge:
    """What a seed lies on, from the orchard's own geometry."""

    def __init__(self, wood, shoot):
        self.points, self.names, self.pieces = wood
        self.shoot = shoot

    def __call__(self, place, where, facing, found):
        def to_camera(some):
            return (np.asarray(some, float) @ place.turn.T + place.move - where) @ facing

        near = np.linalg.norm(self.points @ place.turn.T + place.move - place.target, axis=1) < 0.4
        scorer = sms.Scorer(
            to_camera(self.points[near]),
            self.names[near],
            sms.segments(self.pieces, self.shoot, to_camera),
            self.shoot,
            (place.target - where) @ facing,
        )
        return scorer(found["point"], found["axis"], found["radius_m"])


def score(key, unit, wood, kmp, robot, export, q_home):
    tree, vertex = (int(part) for part in key.removeprefix("tree").split("_"))
    place = Place(kmp, robot, export, tree, vertex, q_home)
    shoot = wood[2][key][0]
    judge = Judge(wood, shoot)
    row = {"target": key, "shoot": shoot, "home_room_mm": round(1000 * place.room(place.q_home), 1)}
    row["home_seen"] = round(place.seen_share(place.q_home), 3)
    row["october"] = {
        "clear_mm": round(1000 * unit["home_min_clear_m"], 1),
        "hidden": unit.get("seed_los_blocked_home"),
    }
    row["home"] = judge_start(place, place.q_home, key, judge)
    chosen = place.choose()
    if chosen:
        turn, tilt, back, q = chosen
        row["start"] = {
            "turn_deg": turn,
            "tilt_deg": tilt,
            "back_m": back,
            "joints_rad": [round(float(v), 4) for v in q],
        }
        row["chosen"] = judge_start(place, q, key, judge)
    return row


def pool(group, pieces):
    """The jaw-fit pieces of the October search, by whether their shoot has a recorded run."""
    units = json.loads(SEARCH.read_text())["units"]
    recorded = {row["shoot"] for row in json.loads(sms.AUDIT.read_text())["targets"].values()}
    return {k: u for k, u in sorted(units.items()) if (pieces[k][0] in recorded) == (group == "development")}


def summary(rows):
    """Shares of map-error draws. Every shoot counts once, however many of its pieces are in the pool."""

    def share(some, of, test=good):
        """A spur without such a start counts as a start that is not good."""
        shoots = {}
        for row in some:
            draws = row.get(of)
            shoots.setdefault(row["shoot"], []).append(np.mean([test(one) for one in draws]) if draws else 0.0)
        return {shoot: float(np.mean(values)) for shoot, values in shoots.items()}

    def mean(shares):
        return {**sms.interval(list(shares.values())), "shoots": len(shares)} if shares else None

    has = [row for row in rows if "chosen" in row]
    started = [row for row in rows if row["home_room_mm"] >= 1000 * CLEAR_M]
    hidden = [row for row in started if row["october"]["hidden"]]
    home, chosen = share(rows, "home"), share(rows, "chosen")
    out = {
        "spurs": len(rows),
        "shoots": len(home),
        "has_a_start": mean(share(rows, "chosen", lambda one: True)),
        "good_at_home": mean(home),
        "good_where_chosen": mean(chosen),
        "chosen_minus_home": sms.interval([chosen[shoot] - home[shoot] for shoot in home]),
        "of_those_with_a_start": {
            "clear": mean(share(has, "chosen", lambda one: one["room_mm"] >= 1000 * CLEAR_M)),
            "good_seed": mean(share(has, "chosen", sms.is_good)),
            "wrong_wood": mean(share(has, "chosen", sms.is_wrong)),
        },
        "clear_at_home_but_hidden": {
            "spurs": len(hidden),
            "good_at_home": mean(share(hidden, "home")),
            "good_where_chosen": mean(share(hidden, "chosen")),
        },
        "turned_deg": {
            str(edge): int(sum(np.hypot(row["start"]["turn_deg"], row["start"]["tilt_deg"]) <= edge for row in has))
            for edge in (0, 15, 30, 45, 75)
        },
    }
    of = out["of_those_with_a_start"]
    out["statements"] = {
        "S1 a start for at least 60%": bool(out["has_a_start"]["mean"] >= 0.60),
        "S2 clear in at least 97%": bool(of["clear"]["mean"] >= 0.97),
        "S3 a good seed in at least 85%": bool(of["good_seed"]["mean"] >= 0.85),
        "S4 wrong wood in at most 5%": bool(of["wrong_wood"]["mean"] <= 0.05),
        "S5 ahead of the one home pose": bool(out["chosen_minus_home"]["low"] > 0),
    }
    return out


def main(argv=None):
    import known_map_planner as kmp

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "judge"))
    parser.add_argument("parts", type=Path, nargs="*")
    parser.add_argument("--group", choices=("development", "unseen"), default="unseen")
    parser.add_argument("--every", type=int, default=1, help="only every n-th spur, for a pilot")
    parser.add_argument("--shard", default="1/1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "judge":
        parts = [json.loads(path.read_text()) for path in args.parts]
        rows = sorted((row for part in parts for row in part["rows"]), key=lambda row: row["target"])
        if len({row["target"] for row in rows}) != len(rows) or len({part["group"] for part in parts}) != 1:
            raise SystemExit("the parts do not fit together")
        head = {"schema_version": 1, "kind": "start_view", "group": parts[0]["group"], "summary": summary(rows)}
        body = ",\n".join("  " + json.dumps(row) for row in rows)
        args.output.write_text(json.dumps(head, indent=1)[:-2] + f',\n "rows": [\n{body}\n ]\n}}\n')
        print(json.dumps(head["summary"], indent=1))
        return 0
    wood = sms.read_wood()
    export = kmp.stream_export(kmp.EXPORT_DEFAULT, kmp.ISAAC_PYTHON_DEFAULT, {})
    robot, _ = kmp.load_robot(str(kmp.URDF_DEFAULT))
    recorded = json.loads((Path(kmp.RUNS_DEFAULT) / kmp.RECORDED["14944"] / "report.json").read_text())
    q_home = recorded["initial_control_state"]["joint_pos"][0]
    part, parts = (int(value) for value in args.shard.split("/"))
    rows = []
    for key, unit in list(pool(args.group, wood[2]).items())[:: args.every][part - 1 :: parts]:
        rows.append(score(key, unit, wood, kmp, robot, export, q_home))
        print(json.dumps({k: v for k, v in rows[-1].items() if k not in ("home", "chosen")}), flush=True)
        args.output.write_text(json.dumps({"group": args.group, "rows": rows}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
