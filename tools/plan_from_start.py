"""From a start chosen on a map, can the jaws get to the spur the first picture found?

docs/EVAL_PROTOCOL_APPROACH_2026-12-29.md. Where the arm waits and its way to the cut are planned on a map, before the
arm sees anything. Then the tree is moved by a random map error, one depth picture is taken from the start, and the
controller's own law drives the jaws to the point the picture found. The true tree says whether the way was free.

Two starts for each spur. ``home`` is the fixed pose every recorded run began in; from there the tool turns on its way.
``open`` begins at the cut: of the tool's directions that fit there, the one nearest to home from which the arm can wait
with the tool already turned, with the room and the view of tools/choose_start_view.py. A way is rehearsed on the map,
with map errors of its own, before it is taken.

Jaws and camera stay on the tool as they are fixed at home: it is the whole tool that has to lie across the shoot. The
arm follows every command exactly; there is no simulator, no sag and no lag here. The wood, the arm and the range
sensors are those of tools/known_map_planner.py, which is not changed.

  python tools/plan_from_start.py run --shard 1/228 --export export.npz --ground ground.npz --output part_1.json
  python tools/plan_from_start.py judge part_*.json --output docs/evidence/approach_2026-12-29.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "source/isaaclab_pruning"), str(ROOT / "tools")]

import choose_start_view as view  # noqa: E402
import measure_jaw_clearance as jaws  # noqa: E402
import orchard_ground  # noqa: E402
import score_map_seed as sms  # noqa: E402

#: What a plan has to keep on the map: room around the arm, room around the jaws at the cut, and the range sensors'
#: smallest reading. The gate stops at 60 mm.
ARM_ROOM_M, JAW_ROOM_M, RANGE_M = 0.010, 0.015, 0.070
#: Room between two parts of the arm that lie further apart than ``APART_AT_HOME_M`` at home. The simulator lets the arm
#: pass through itself, so nothing else would notice.
SELF_ROOM_M, APART_AT_HOME_M = 0.005, 0.02
#: What the controller is given: the mouth goes to a point this far back on the tool's axis, then straight in.
STANDOFFS_M = (0.06, 0.10)
MOUTH_STEP_M, TURN_STEP_DEG, THERE_M, TURNED_DEG = 0.004, 1.5, 0.005, 1.0
#: In truth: the arm touches at this distance, and the jaws must lie this square to the shoot (the cut check's limit).
TOUCH_M, SQUARE_DEG = 0.0005, 15.0
STOP_RANGE_M = 0.06
#: Directions of the tool that are tried, the nearest to the start first, and how many get as far as a whole path.
DIRECTIONS, PATHS = 600, 12
#: With the start left open: how many ways are followed, and how far their directions lie apart from any that failed.
STARTS, APART_DEG = 12, 15.0
#: The tool waits turned as at the cut, to within this.
WAITS_DEG = 0.5
#: Half the tracker's patch and a pixel: the goal has to stay this far inside the picture.
EDGE_PX = 7
STRIDE = 3
#: The jaws are laid across the direction on the map. Wood that runs further from it than the cut check allows would
#: not be cut square, or is not the wood the map meant: the arm does not go.
MAP_DEG = SQUARE_DEG
#: A way is rehearsed on the map before it is taken, with this many random map errors of its own.
REHEARSALS = 6


def turn_deg(one, two):
    return float(np.degrees(np.arccos(np.clip((np.trace(one.T @ two) - 1) / 2, -1, 1))))


def commands(position, rotation, goal, planned, standoff_m, home=None):
    """The poses the controller asks for, one per picture (``VisionPruningDemo._planned_command`` for a goal that
    stands still): turn at most 1.5 degrees and move the mouth at most 4 mm, to the standoff and then in. With
    ``home`` the way back instead (``_planned_retreat``)."""
    from known_map_planner import MOUTH_IN_TOOL, R_to_quat_wxyz

    from isaaclab_pruning.sim.vision_demo_controller import quat_to_matrix, rotate_toward

    now, wanted = R_to_quat_wxyz(rotation), R_to_quat_wxyz(planned)
    back = goal - standoff_m * planned[:, 2]
    mouth, out = position + rotation @ MOUTH_IN_TOOL, []

    def step(place, end):
        gap = end - place
        far = np.linalg.norm(gap)
        return end if far <= MOUTH_STEP_M else place + gap * MOUTH_STEP_M / far

    if home is None:
        there = False
        while not there or np.linalg.norm(goal - mouth) > 1e-6:
            # The controller decides to go in and still sends this picture's command toward the standoff.
            end = goal if there else back
            off = turn_deg(quat_to_matrix(now), planned)
            there = there or (np.linalg.norm(back - mouth) <= THERE_M and off <= TURNED_DEG)
            mouth, now = step(mouth, end), rotate_toward(now, wanted, TURN_STEP_DEG)
            facing = quat_to_matrix(now)
            out.append((mouth - facing @ MOUTH_IN_TOOL, facing))
        return out
    while np.linalg.norm(back - mouth) > THERE_M:
        mouth = step(mouth, back)
        out.append((mouth - planned @ MOUTH_IN_TOOL, planned))
    tool, wanted = out[-1][0], R_to_quat_wxyz(home[1])
    while np.linalg.norm(home[0] - tool) > 0.003 or turn_deg(quat_to_matrix(now), home[1]) > 0.5:
        tool, now = step(tool, home[0]), rotate_toward(now, wanted, TURN_STEP_DEG)
        out.append((tool, quat_to_matrix(now)))
    return out


class SureSign:
    """Distances to one convex part of the arm, with the sign from its planes.

    Open3D asks a single ray whether a point is inside. A ray that meets an edge can answer wrongly, and one far point
    of 25,000 then reads as deep in the arm. The planes of a convex part cannot."""

    def __init__(self, index, planes, depth):
        self.index, self.planes, self.inside = index, planes, depth

    def __getattr__(self, name):
        return getattr(self.index, name)

    def signed_distance(self, points):
        told = np.asarray(self.index.signed_distance(points), float)
        far = np.abs(told)
        doubt = np.flatnonzero((told < 0) | (far < 0.005))
        if len(doubt):
            inside = self.inside(np.asarray(points, float)[doubt], *self.planes) > 0
            far[doubt[inside]] *= -1
        return far


def with_sure_signs(kmp, robot):
    for link, hull in robot.hulls.items():
        robot.hull_index[link] = SureSign(robot.hull_index[link], kmp.convex_planes(*hull), kmp.halfspace_depth)
    return robot


def self_room(robot, fk, pairs, points=600, near=0.05):
    """The smallest gap in ``pairs`` of the arm's parts, or ``near`` if none is closer than that."""
    least = near
    middle = {link: fk[link][:3, :3] @ centre + fk[link][:3, 3] for link, (centre, _) in robot.sphere.items()}
    for one, other in pairs:
        if np.linalg.norm(middle[one] - middle[other]) - robot.sphere[one][1] - robot.sphere[other][1] > near:
            continue
        for a, b in ((one, other), (other, one)):
            on_a = robot.local_points(a, points) @ fk[a][:3, :3].T + fk[a][:3, 3]
            seen_from_b = (on_a - fk[b][:3, 3]) @ fk[b][:3, :3]
            least = min(least, float(robot.hull_index[b].signed_distance(seen_from_b.astype(np.float32)).min()))
    return least


def apart_at_home(robot, q_home):
    """The pairs of parts that can meet: those with some room between them at home. Neighbours always touch."""
    fk, every = robot.kin.fk(q_home), itertools.combinations(robot.links, 2)
    return [pair for pair in every if self_room(robot, fk, [pair]) > APART_AT_HOME_M]


class SeenPlace(view.Place):
    """A place whose pictures show the target spur itself.

    For contact the planner takes the spur's convex hull. The hull fills the inside of a bend, and a seed read from it
    can lie 9 mm beside the wood."""

    def __init__(self, kmp, robot, export, tree, vertex, q_home):
        super().__init__(kmp, robot, export, tree, vertex, q_home)
        k = next(i for i, name in enumerate(export["names"]) if kmp.mesh_label(str(name)) == f"tree{tree}_SPUR")
        labels, corners = np.asarray(export[f"c{k}"]), np.asarray(export[f"t{k}"], np.int64)
        own = corners[(labels[corners] == labels[vertex]).all(axis=1)]
        placed = np.asarray(export[f"v{k}"], float) @ self.turn.T + self.move
        self.bark = kmp.Open3dMeshIndex([(placed, own)])

    def depth(self, q, shift=0.0):
        """The camera's depth picture, of the wood as it is."""
        where, facing = self.camera(q, shift)
        k = self.kmp.K_CAM
        v, u = np.mgrid[0 : self.kmp.IMAGE_H, 0 : self.kmp.IMAGE_W]
        rays = np.stack([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones(u.shape)], -1).reshape(-1, 3)
        long = np.linalg.norm(rays, axis=1)
        starts, rays = np.repeat(where[None], len(rays), 0), (rays / long[:, None]) @ facing.T
        far = np.minimum(self.bark.cast(starts, rays)[0], self.orchard.index_nt.cast(starts, rays)[0])
        return np.where(np.isfinite(far), far / long, 0.0).reshape(u.shape).astype(np.float32)


class Way(SeenPlace):
    """A place whose arm can be followed on its way to the cut. ``shift`` moves the arm and not the tree."""

    def __init__(self, kmp, robot, export, ground, wood, tree, vertex, q_home):
        super().__init__(kmp, robot, export, tree, vertex, q_home)
        self.shoot = wood[2][f"tree{tree}_{vertex}"][0]
        self.wood, self.pieces = wood, wood[2]
        self.orch = self.orchard  # the planner's name for it: its functions take this place as their scene
        self.key = f"tree{tree}_{vertex}"
        self.pairs = apart_at_home(robot, self.q_home)
        self.ground = kmp.Open3dMeshIndex([ground])
        points = self.surface - self.surface.mean(0)
        self.axis = np.linalg.svd(points, full_matrices=False)[2][0]
        self.radius = min(float(np.linalg.norm(points - np.outer(points @ self.axis, self.axis), axis=1).max()), 0.012)
        closing = np.cross(self.home[1][:, 2], self.axis)
        #: The jaws' closing direction on the tool, fixed once for the pose at home, as the recorder does.
        self.closing = self.home[1].T @ (closing / np.linalg.norm(closing))
        self.roll = float(np.arctan2(self.closing[1], self.closing[0]))
        self.jaw_wood = {}

    def moved(self, shift):
        """The arm's kinematics with its base moved against the tree."""
        kin = self.robot.kin

        class Moved:
            def __enter__(inner):
                inner.base = kin.base
                kin.base = kin.base.copy()
                kin.base[:3, 3] -= shift

            def __exit__(inner, *_):
                kin.base = inner.base

        return Moved()

    def turns(self, start, axis):
        """Every tool rotation that lays the jaws across ``axis``, the nearest to ``start`` first."""
        own = np.column_stack((self.closing, np.cross([0, 0, 1.0], self.closing), [0, 0, 1.0]))
        ways = np.vstack((start[:, 2], self.kmp.fib_sphere(DIRECTIONS)))
        ways = ways[np.degrees(np.arccos(np.abs(ways @ axis).clip(0, 1))) >= self.kmp.AXIS_EXCLUSION_DEG]
        out = []
        for way in ways:
            across = np.cross(way, axis)
            across /= np.linalg.norm(across)
            for side in (across, -across):
                out.append(np.column_stack((side, np.cross(way, side), way)) @ own.T)
        return sorted(out, key=lambda one: turn_deg(start, one))

    def range(self, tool):
        """The smallest valid reading of the two range sensors."""
        read = self.kmp.Scene.tof(self, tool)
        return float(min(read[name][0] for name in self.kmp.TOF_IN_BASE))

    def at(self, q, goal):
        """One moment on the way: room around the arm, smallest range reading, and whether the goal is in sight."""
        kmp, robot = self.kmp, self.robot
        fk = robot.kin.fk(q)
        tool = fk[kmp.EEF_LINK]
        room = {link: kmp.link_clearance(robot, self.orchard, link, fk[link]) for link in robot.links}
        near = min(room, key=lambda link: room[link]["min_m"])
        floor, _ = kmp.pedestal_ground(robot, q)
        points = np.concatenate(
            [robot.local_points(link, 300) @ fk[link][:3, :3].T + fk[link][:3, 3] for link in robot.links]
        )
        under = orchard_ground.beneath(self.ground, (points - self.move) @ self.turn).any()
        position, facing = tool[:3, :3] @ kmp.TOOL_IN_BASE + tool[:3, 3], tool[:3, :3]
        camera = position + facing @ self.mount
        ahead = (facing @ self.camera_turn).T @ (goal - camera)
        pixel = (kmp.K_CAM @ ahead)[:2] / ahead[2] if ahead[2] > 0 else np.full(2, -1.0)
        inside = (pixel >= EDGE_PX).all() and pixel[0] < kmp.IMAGE_W - EDGE_PX and pixel[1] < kmp.IMAGE_H - EDGE_PX
        far = float(np.linalg.norm(goal - camera))
        hit, mesh, _ = self.orchard.cast(camera[None], ((goal - camera) / far)[None])
        return {
            "arm_m": min(room[near]["min_m"], floor),
            "arm_on": f"{near.split('__')[-1]} to {room[near]['nearest']}" if room[near]["min_m"] < floor else "floor",
            "spur_m": min(one["target_m"] for one in room.values()),
            "self_m": self_room(robot, fk, self.pairs),
            "under_ground": bool(under),
            "range_m": self.range(tool),
            "in_picture": bool(inside),
            "hidden": bool(hit[0] < far - kmp.LOS_MARGIN_M and int(mesh[0]) != self.orchard.target_k),
        }

    def jaw_room(self, position, rotation, goal):
        """The least room between the jaws and other wood while they close, without the spur's own shoot."""
        from isaaclab_pruning.perception.jaw_self_mask import jaw_boxes

        key = tuple(np.round(goal, 6))
        if key not in self.jaw_wood:
            self.jaw_wood[key] = jaws.Wood(self.orchard, goal, self.shoot, self.pieces)
        near, pose = self.jaw_wood[key], np.r_[position, self.kmp.R_to_quat_wxyz(rotation)]
        gaps, across = {}, False
        for closure in (0.0, 0.5, 1.0):
            boxes = jaw_boxes(pose, self.roll, closure, self.radius)
            gaps, across = jaws.merged(gaps, near.clearance(boxes)), across or near.across_the_gap(boxes)
        least = jaws.least(gaps, same=False)
        return -1.0 if across and least > 0 and jaws.least(gaps) > 0 else least

    def patch_kept(self, before, now, goal):
        """How much of the tracker's patch the open jaws leave uncovered, of 169."""
        masks = [
            self.kmp.jaw_patch_mask(p, r, self.roll, 0.0, self.radius, self.mount, self.camera_turn, target=goal)[0]
            for p, r in (before, now)
        ]
        return self.kmp.kept_elements(*masks)

    def follow(self, q, poses, goal, stop, stride=STRIDE, patch=False):
        """The arm along ``poses`` until ``stop`` says why not to go on: ``(joints, moments, reason)``."""
        moments, last = [], self.robot.kin.tool_pose(q)
        for k, (position, rotation) in enumerate(poses):
            q, off = self.robot.kin.ik(q, position, rotation, iters=self.kmp.IK_FRAME_UPDATES)
            if off > self.kmp.IK_PATH_FAIL_M:
                return q, moments, "out of reach"
            if k % stride and k != len(poses) - 1:
                continue
            now = self.at(q, goal)
            if patch:
                now["patch_kept"], last = self.patch_kept(last, (position, rotation), goal), (position, rotation)
            moments.append(now)
            reason = stop(now)
            if reason:
                return q, moments, reason
        return q, moments, None

    def cuts(self):
        """The tool's directions at the cut that keep their room on the map, wherever the arm starts, and why others
        do not. The nearest to the home pose come first."""
        kmp, why, fit = self.kmp, {}, []
        links = self.robot.kin.fk(self.q_home)
        beside = {link: np.linalg.inv(links[kmp.EEF_LINK]) @ links[link] for link in kmp.TOOL_LINKS}
        for rotation in self.turns(self.home[1], self.axis):
            tool = np.eye(4)
            position = self.target - rotation @ kmp.MOUTH_IN_TOOL
            tool[:3, :3], tool[:3, 3] = rotation, position - rotation @ kmp.TOOL_IN_BASE
            reason = None
            if self.range(tool) < RANGE_M:
                reason = "range at the cut"
            else:
                clear, _, _, spur, _, _ = kmp.tool_side_eval(self, tool, beside)
                if clear < ARM_ROOM_M or spur <= TOUCH_M:
                    reason = "tool at the cut"
                elif self.jaw_room(position, rotation, self.target) < JAW_ROOM_M:
                    reason = "jaws at the cut"
            if reason:
                why[reason] = why.get(reason, 0) + 1
            else:
                fit.append(rotation)
        return fit, why

    def plan(self, q_start, cuts, paths=PATHS):
        """The least turn from this start whose whole way in and back keeps its room on the map, or why none does."""
        kmp, kin, why = self.kmp, self.robot.kin, {}
        start, tried = kin.tool_pose(q_start), 0

        def no(reason):
            why[reason] = why.get(reason, 0) + 1

        for rotation in sorted(cuts, key=lambda one: turn_deg(start[1], one)):
            position = self.target - rotation @ kmp.MOUTH_IN_TOOL
            q, off = kin.ik(q_start, position, rotation, iters=kmp.IK_POSE_UPDATES)
            if off > kmp.IK_REACH_M or abs(q[2]) > np.pi:
                no("reach at the cut")
                continue
            reason = as_planned(self.at(q, self.target))
            if reason:
                no(f"{reason} at the cut")
                continue
            for standoff in STANDOFFS_M:
                way = commands(*start, self.target, rotation, standoff)
                end, seen, reason = self.follow(q_start, way, self.target, as_planned, patch=True)
                if reason:
                    no(f"{reason} on the way")
                    continue
                home = commands(*way[-1], self.target, rotation, standoff, home=start)
                reason = self.follow(end, home, self.target, back_as_planned)[2]
                if reason:
                    no(f"{reason} on the way back")
                    continue
                plan = {"quat_wxyz": [float(v) for v in kmp.R_to_quat_wxyz(rotation)], "standoff_m": standoff}
                ends = (outcome(self.go(q_start, plan, shift)) for shift in rehearsals(self.key))
                failed = next((end for end in ends if end != "cut"), None)
                if failed:
                    no(f"{failed} in rehearsal")
                    continue
                return {
                    "quat_wxyz": [round(float(v), 6) for v in kmp.R_to_quat_wxyz(rotation)],
                    "standoff_m": standoff,
                    "turn_deg": round(turn_deg(start[1], rotation), 1),
                    "pictures": len(way),
                    "arm_mm": round(1000 * min(one["arm_m"] for one in seen), 1),
                    "self_mm": round(1000 * min(one["self_m"] for one in seen), 1),
                    "range_mm": round(1000 * min(one["range_m"] for one in seen), 1),
                    "patch_kept": min(one["patch_kept"] for one in seen),
                }, why
            tried += 1
            if tried >= paths:
                break
        return None, why

    def start_for(self, rotation):
        """Where to wait with the tool already turned as at the cut: the spur lies before the camera as it does at home.

        The joints and how far further back than at home, or None. It needs the room and the view of
        ``choose_start_view``. The wrist reaches most poses in two ways, and both are tried."""
        kin = self.robot.kin
        away = rotation @ self.home[1].T @ (self.home[0] - self.target)
        for back in view.BACKS_M:
            position = self.target + away * (1 + back / np.linalg.norm(away))
            for flip in (0.0, np.pi):
                q = self.q_home + np.array([0, 0, 0, flip, -2 * self.q_home[4] if flip else 0.0, -flip])
                q, _ = kin.ik(q, position, rotation)
                at, facing = kin.tool_pose(q)
                off = np.linalg.norm(at - position) >= view.REACH_M or turn_deg(facing, rotation) >= WAITS_DEG
                if off or np.abs(q).max() > 2 * np.pi or abs(q[2]) > np.pi:
                    continue
                if self_room(self.robot, kin.fk(q), self.pairs) < SELF_ROOM_M:
                    continue
                if self.seen_share(q) >= view.SEEN_SHARE and self.room(q) >= view.ROOM_M:
                    return q, back
        return None

    def start_and_plan(self, cuts):
        """The least turn away from home with a start that has room and sees the spur, and a whole way in and back."""
        why, failed = {}, []
        for rotation in sorted(cuts, key=lambda one: turn_deg(self.home[1], one)):
            if any(turn_deg(rotation, other) < APART_DEG for other in failed):
                continue
            start = self.start_for(rotation)
            if start is None:
                why["no start"] = why.get("no start", 0) + 1
                continue
            q = np.round(start[0], 4)
            plan, no = self.plan(q, [rotation], 1)
            if plan:
                turned = {"turn_deg": round(turn_deg(self.home[1], rotation), 1), "back_m": start[1]}
                return [float(v) for v in q], turned, plan, why
            why = {reason: why.get(reason, 0) + no.get(reason, 0) for reason in {*why, *no}}
            failed.append(rotation)
            if len(failed) >= STARTS:
                break
        return None, None, None, why

    def go(self, q_start, plan, shift):
        """The plan against the true tree, for one map error: what the picture found and what the arm then met."""
        from isaaclab_pruning.perception.map_seed import seed_from_map

        kmp = self.kmp
        where, facing = self.camera(q_start)
        found = seed_from_map(self.depth(q_start, shift), kmp.K_CAM, (self.target - where) @ facing)
        if "refused" in found:
            return {"end": "no seed"}
        where, _ = self.camera(q_start, shift)
        goal = where + facing @ found["point"]
        row = view.Judge(self.wood, self.shoot)(self, where, facing, found)
        row["off_the_map_deg"] = round(sms.mbn.angle(facing @ found["axis"], self.axis), 1)
        rotation = kmp.quat_wxyz_to_R(np.asarray(plan["quat_wxyz"]))
        with self.moved(shift):
            start = self.robot.kin.tool_pose(q_start)
            now = self.at(q_start, goal)
            if min(now["arm_m"], now["self_m"]) <= TOUCH_M:
                return {**row, "end": "touches at the start"}
            way = commands(*start, goal, rotation, plan["standoff_m"])
            q, seen, reason = self.follow(q_start, way, goal, in_truth)
            row["arm_mm"] = round(1000 * min(one["arm_m"] for one in seen), 1)
            row["self_mm"] = round(1000 * min(one["self_m"] for one in seen), 1)
            row["range_mm"] = round(1000 * min(one["range_m"] for one in seen), 1)
            # The arm moves a centimetre or two between two of these moments, and its room cannot change by much more.
            row["room_step_mm"] = round(1000 * max(np.abs(np.diff([one["arm_m"] for one in seen])), default=0.0), 1)
            if reason:
                return {**row, "end": reason, "at": round(len(seen) * STRIDE / len(way), 2)}
            position, facing = self.robot.kin.tool_pose(q)
            row["jaws_mm"] = round(1000 * min(self.jaw_room(position, facing, goal), 0.15), 1)
            row["square_deg"] = round(self.off_square(goal, facing), 1)
            if row["jaws_mm"] <= 0:
                return {**row, "end": "jaws in other wood"}
            home = commands(*way[-1], goal, rotation, plan["standoff_m"], home=start)
            reason = self.follow(q, home, goal, back_in_truth)[2]
        return {**row, "end": f"{reason} on the way back" if reason else "there and back"}

    def off_square(self, goal, facing):
        """Degrees between the jaws' closing direction and square to the shoot, at the piece that is nearest."""
        parts = sms.segments(self.pieces, self.shoot, lambda some: some @ self.turn.T + self.move)
        along = sms.nearest_segment(parts, goal)[2]
        return float(np.degrees(np.arcsin(min(1.0, abs(along @ facing @ self.closing)))))


def rehearsals(key):
    """Map errors to try a way with before it is taken. Not those it is judged with (``choose_start_view.errors``)."""
    draws = range(REHEARSALS)
    return [sms.generator(key, "approach rehearsal", draw).normal(0, view.MAP_ERROR_M, 3) for draw in draws]


def as_planned(now, sight=True):
    if now["self_m"] < SELF_ROOM_M:
        return "room to itself"
    if now["arm_m"] < ARM_ROOM_M:
        return "room"
    if now["spur_m"] <= TOUCH_M:
        return "touches the spur"
    if now["under_ground"]:
        return "ground"
    if now["range_m"] < RANGE_M:
        return "range"
    if sight and not now["in_picture"]:
        return "out of the picture"
    return "hidden" if sight and now["hidden"] else None


def back_as_planned(now):
    return as_planned({**now, "spur_m": 1.0}, sight=False)


def in_truth(now, sight=True):
    if now["self_m"] <= TOUCH_M:
        return "touches itself"
    if now["arm_m"] <= TOUCH_M or now["spur_m"] <= TOUCH_M:
        return "touches"
    if now["under_ground"]:
        return "ground"
    if now["range_m"] < STOP_RANGE_M:
        return "range stop"
    if sight and not now["in_picture"]:
        return "out of the picture"
    return "hidden" if sight and now["hidden"] else None


def back_in_truth(now):
    return in_truth({**now, "spur_m": 1.0}, sight=False)


def score(way, draws):
    """``home`` begins where the arm has always waited, if it has room there. ``open`` chooses the start by its way."""
    clock = time.time()
    cuts, against = way.cuts()
    row = {"target": way.key, "shoot": way.shoot, "cuts": len(cuts), "no_cut": against}
    row["home_room_mm"] = round(1000 * way.room(way.q_home), 1)
    row["cuts_s"] = round(time.time() - clock, 1)
    for name in ("home", "open"):
        clock, q, more = time.time(), way.q_home, {}
        if name == "open":
            q, turned, plan, why = way.start_and_plan(cuts)
            if plan:
                more = {"joints_rad": q, "turned": turned}
        elif row["home_room_mm"] >= 1000 * view.CLEAR_M:
            plan, why = way.plan(q, cuts)
        else:
            continue
        row[name] = {**more, "plan": plan, "no": why, "plan_s": round(time.time() - clock, 1)}
        if plan:
            q = np.asarray(q, float)
            row[name]["draws"] = [way.go(q, plan, shift) for shift in view.errors(way.key)[:draws]]
        row[name]["all_s"] = round(time.time() - clock, 1)
    return row


def furthest(why):
    """Of the reasons against all directions, the one that stopped the direction that got furthest."""
    stages = ("range at the cut", "tool at the cut", "jaws at the cut", "no start", "reach at the cut", "at the cut")
    stages += ("on the way", "on the way back", "in rehearsal")
    stage = {one: next(k for k, end in enumerate(stages) if one.endswith(end)) for one in why}
    return max(why, key=lambda one: (stage[one], why[one]), default="no direction")


def outcome(draw):
    """What one map error came to, in one word."""
    if draw["end"] == "no seed" or draw["off_the_map_deg"] > MAP_DEG:
        return "refused"
    if "touches" in draw["end"] or draw["end"] == "jaws in other wood":
        return "touched"
    if draw["end"] != "there and back":
        return "stopped"
    return "cut" if draw["on"] == "right" and draw["square_deg"] <= SQUARE_DEG else "wrong"


def summary(rows):
    """Shares of map-error draws. Every shoot counts once, and a spur without a plan counts as one that is not cut."""

    def share(some, start, of=("cut",)):
        shoots = {}
        for row in some:
            draws = row.get(start, {}).get("draws") or ()
            shoots.setdefault(row["shoot"], []).append(np.mean([outcome(one) in of for one in draws]) if draws else 0.0)
        return {shoot: float(np.mean(values)) for shoot, values in shoots.items()}

    def mean(shares):
        return {**sms.interval(list(shares.values())), "shoots": len(shares)} if shares else None

    every = ("refused", "touched", "stopped", "cut", "wrong")
    out = {"spurs": len(rows), "shoots": len({row["shoot"] for row in rows})}
    for start in ("home", "open"):
        some = [row for row in rows if start in row]
        planned = [row for row in some if row[start]["plan"]]
        draws = [draw for row in planned for draw in row[start]["draws"]]
        reasons = [furthest(row[start]["no"] or row["no_cut"]) for row in some if not row[start]["plan"]]
        ends = [draw["end"] for draw in draws]
        out[start] = {
            "can_start": len(some),
            "planned": len(planned),
            "has_a_plan": mean(share(rows, start, every)),
            "cut": mean(share(rows, start)),
            "of_the_planned": {name: mean(share(planned, start, (name,))) for name in every},
            "draws": len(draws),
            "ends": {end: ends.count(end) for end in sorted(set(ends))},
            "no_plan_because": {one: reasons.count(one) for one in sorted(set(reasons))},
        }
    home, chosen = share(rows, "home"), share(rows, "open")
    out["open_minus_home"] = sms.interval([chosen[shoot] - home[shoot] for shoot in home])
    return out


def main(argv=None):
    from preview_chosen_starts import numbers, study, workshop

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "judge"))
    parser.add_argument("parts", type=Path, nargs="*")
    parser.add_argument("--group", choices=("development", "unseen"), default="unseen")
    parser.add_argument("--export", type=Path, help="run: known_map_planner.stream_export, stored")
    parser.add_argument("--ground", type=Path, help="run: orchard_ground.stream_ground, stored")
    parser.add_argument("--shard", default="1/1")
    parser.add_argument("--draws", type=int, default=view.DRAWS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "judge":
        rows = sorted(
            (r for path in args.parts for r in json.loads(path.read_text())["rows"]), key=lambda r: r["target"]
        )
        parts = [json.loads(path.read_text()) for path in args.parts]
        if len({(part["group"], tuple(part["of"])) for part in parts}) != 1:
            raise SystemExit("the parts are not of one group")
        if [row["target"] for row in rows] != sorted(parts[0]["of"]):
            raise SystemExit("a spur of the group is missing, or is there twice")
        head = {"schema_version": 1, "kind": "approach", "group": parts[0]["group"], "summary": summary(rows)}
        body = ",\n".join("  " + json.dumps(row) for row in rows)
        args.output.write_text(json.dumps(head, indent=1)[:-2] + f',\n "rows": [\n{body}\n ]\n}}\n')
        print(json.dumps(head["summary"], indent=1))
        return 0
    kmp, robot, export, home = workshop(args.export)
    with_sure_signs(kmp, robot)
    with np.load(args.ground) as data:
        ground = (np.asarray(data["v"], float), np.asarray(data["t"], np.int64))
    wood = sms.read_wood()
    part, parts = (int(value) for value in args.shard.split("/"))
    rows = []
    every = [row["target"] for row in study()] if args.group == "unseen" else sorted(view.pool(args.group, wood[2]))
    for key in every[part - 1 :: parts]:
        way = Way(kmp, robot, export, ground, wood, *numbers(key), home)
        rows.append(score(way, args.draws))
        print(json.dumps(rows[-1]), flush=True)
        args.output.write_text(json.dumps({"group": args.group, "of": every, "rows": rows}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
