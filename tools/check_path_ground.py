#!/usr/bin/env python3
"""Does a planned path take the robot beneath the orchard's ground? CPU only.

tools/screen_ground.py asks, for every spur of the pool, whether the robot at its home pose is beneath the
orchard's ground relief. It says of itself that it does not test a path. This tool does. It follows two kinds of
path that tools/known_map_planner.py models, frame by frame, and asks the same question at every frame:

  straight  the baseline approach: the jaw mouth moves in a straight line from home to the spur at the home
            orientation, then back. One path for every spur of the pool.
  planned   a re-oriented approach the planner's search kept: rotate to a planned final orientation on the way to a
            standoff, then move in along the tool axis, then back. One path for each candidate of the committed
            search.

Each path is rebuilt with the planner's own functions (straight_path, planned_legs) and solved with its own
warm-started inverse kinematics, as run_path and run_planned do. Those two functions stop at the first event and
return no joints, which is why the loop is repeated here. The planner's file is not changed.

At every frame, home included: every link hull (surface samples), the tool point, the jaw mouth and the home wrist
camera carried on the tool. A point is beneath the ground when a vertical ray from it meets the ground above it and
none below it (tools/orchard_ground.py). A path is

  clear               nothing is beneath the ground at any frame;
  beneath_from_home   something is beneath the ground at home, the case the home screen already finds;
  beneath_along_path  nothing is beneath the ground at home, and something is at a later frame.

What this is and is not. It checks the planner's model of a path, not the simulator's motion: the recorded runs are
closed loop and their joints differ. For a recorded run tools/audit_ground.py on the recorded joints stays the
authority, and nothing here explains a recorded stop. "Ground" here is the orchard's relief. The planner's own
``pedestal_ground`` is a different thing, the flat floor at the robot's pedestal.

Three checks that the tool is right, written into the output:
  the frame at home must name the same parts as the committed home screen, spur by spur;
  a rebuilt planned path must have the frame counts and the rotation the search stored for it;
  and tests/test_check_path_ground.py runs it on a hand-built ground that the path crosses on the way in, and on
  one it crosses only on the way back.

Writes one new JSON file outside the repository; numbers and component ids only.
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "tools", ROOT / "source/isaaclab_pruning"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import audit_ground  # noqa: E402
import known_map_planner as kmp  # noqa: E402
import orchard_ground  # noqa: E402
import screen_ground  # noqa: E402

SCHEMA_VERSION = 1
CLASSES = ("clear", "beneath_from_home", "beneath_along_path")
EXTRA_PARTS = ("tool_point", "mouth", "camera")
#: A rebuilt planned path must reproduce the stored rotation within this.
ROTATION_AGREE_DEG = 1e-6
#: How many clear paths come this close to the ground. Round numbers for a description, not limits: they were set
#: after a dry run had shown the least heights, and nothing is accepted or refused by them.
MARGINS_MM = (10, 50, 100)


def path_joints(kin, q_home, poses, ik_updates=kmp.IK_FRAME_UPDATES):
    """Joints at home and then at every pose of the path, solved as the planner's replay does (warm started)."""
    q = np.array(q_home, float)
    joints, errors = [q.copy()], [0.0]
    for position, rotation in poses:
        q, error = kin.ik(q, position, rotation, iters=ik_updates)
        joints.append(np.array(q, float))
        errors.append(float(error))
    return joints, errors


def path_geometry(robot, joints):
    """``(link names, frames)``; a frame is the link samples, their owners and the tool pose at those joints."""
    names, frames = list(robot.links), []
    for q in joints:
        _names, points, owner = audit_ground.link_points(robot, q)
        position, rotation = robot.kin.tool_pose(q)
        frames.append((points, owner, np.asarray(position, float), np.asarray(rotation, float)))
    return names, frames


def phase_of(frame, approach_frames):
    """Frame 0 is home; the next ``approach_frames`` are the approach; the rest are the retreat."""
    return "home" if frame == 0 else ("approach" if frame <= approach_frames else "retreat")


def check_path(ground_index, names, frames, approach_frames, mount, translation, rotation):
    """Where along one path any part of the robot is beneath the ground placed by ``translation`` and ``rotation``.

    ``mount`` is the wrist camera's position in the tool frame; it rides on the tool, as in the planner's replay."""
    labels = list(names) + list(EXTRA_PARTS)
    points, owner, frame_of = [], [], []
    for k, (link_points, link_owner, position, tool_rotation) in enumerate(frames):
        extra = np.array([position, position + tool_rotation @ kmp.MOUTH_IN_TOOL, position + tool_rotation @ mount])
        points.append(np.r_[link_points, extra])
        owner.append(np.r_[link_owner, len(names) + np.arange(len(EXTRA_PARTS))])
        frame_of.append(np.full(len(link_points) + len(EXTRA_PARTS), k))
    points, owner, frame_of = np.concatenate(points), np.concatenate(owner), np.concatenate(frame_of)
    # The placement is a yaw and a translation, so vertical stays vertical: test in the export's own frame.
    local = (points - np.asarray(translation, float)) @ np.asarray(rotation, float)
    above, below = orchard_ground.vertical_gaps(ground_index, local)
    under = np.isfinite(above) & ~np.isfinite(below)
    beneath_frames = sorted(set(frame_of[under].tolist()))
    at_home = [labels[k] for k in sorted(set(owner[under & (frame_of == 0)].tolist()))]
    first = beneath_frames[0] if beneath_frames else None
    row = {
        "frames": len(frames),
        "approach_frames": int(approach_frames),
        "beneath_at_home": at_home,
        "beneath_parts": [labels[k] for k in sorted(set(owner[under].tolist()))],
        "beneath_frames": len(beneath_frames),
        "beneath_by_phase": dict(Counter(phase_of(k, approach_frames) for k in beneath_frames)),
        "first_beneath_frame": first,
        "first_beneath_phase": None if first is None else phase_of(first, approach_frames),
        "first_beneath_parts": []
        if first is None
        else [labels[k] for k in sorted(set(owner[under & (frame_of == first)].tolist()))],
        "class": "clear" if first is None else ("beneath_from_home" if first == 0 else "beneath_along_path"),
        # Of the points that have ground below them: the least height above it, and where.
        "least_height_above_ground_mm": None,
        "least_height_part": None,
        "least_height_frame": None,
        "least_height_phase": None,
    }
    if np.isfinite(below).any():
        k = int(np.argmin(below))
        row.update(
            least_height_above_ground_mm=round(1000 * float(below[k]), 1),
            least_height_part=labels[int(owner[k])],
            least_height_frame=int(frame_of[k]),
            least_height_phase=phase_of(int(frame_of[k]), approach_frames),
        )
    return row


def spur_placement(entry, target=kmp.TARGET_W):
    """The orchard's placement with this spur at the target point, and the spur's axis in the world."""
    translation, rotation = kmp.placement_from_component(entry["center"], target=target)
    axis_w = rotation @ np.asarray(entry["axis"], float)
    return translation, rotation, axis_w / np.linalg.norm(axis_w)


def home_mount(robot, q_home, target, axis_w):
    """The home wrist camera's position in the tool frame, as the planner's replay carries it."""
    position, rotation = robot.kin.tool_pose(q_home)
    mount, _ = kmp.camera_for_home(position, rotation, target, axis_w)
    return mount


def straight_rows(ground_index, robot, q_home, pool, ik_updates=kmp.IK_FRAME_UPDATES, target=kmp.TARGET_W):
    """The straight path, which is the same robot motion for every spur, against every spur's ground."""
    scene = SimpleNamespace(robot=robot, q_home=np.asarray(q_home, float), target=np.asarray(target, float))
    approach, retreat, home_rotation = kmp.straight_path(scene)
    joints, errors = path_joints(robot.kin, q_home, [(p, home_rotation) for p in approach + retreat], ik_updates)
    names, frames = path_geometry(robot, joints)
    rows = []
    for entry in pool:
        translation, rotation, axis_w = spur_placement(entry, target)
        mount = home_mount(robot, q_home, target, axis_w)
        row = check_path(ground_index, names, frames, len(approach), mount, translation, rotation)
        rows.append({"tree": int(entry["tree"]), "first_vertex": int(entry["first_vertex"]), **row})
    return rows, {"frames": len(frames), "approach_frames": len(approach), "max_ik_error_m": max(errors)}


def stored_path(unit, candidate):
    """The search's own record of the path a candidate names, or None."""
    for record in unit.get("paths", []):
        if record["pose_index"] == candidate["pose_index"] and record["standoff_m"] == candidate["standoff_m"]:
            return record
    return None


def planned_row(ground_index, robot, q_home, entry, candidate, stored, ik_updates=kmp.IK_FRAME_UPDATES):
    """One candidate's planned path against its own spur's ground, with the rebuilt path checked against the search."""
    target = kmp.TARGET_W
    translation, rotation, axis_w = spur_placement(entry, target)
    scene = SimpleNamespace(robot=robot, q_home=np.asarray(q_home, float), target=np.asarray(target, float))
    final_rotation = kmp.quat_wxyz_to_R(candidate["quat_wxyz"])
    approach, retreat, angle_deg, leg1, leg2 = kmp.planned_legs(
        scene, final_rotation, candidate["short_m"], candidate["standoff_m"]
    )
    joints, errors = path_joints(robot.kin, q_home, approach + retreat, ik_updates)
    names, frames = path_geometry(robot, joints)
    mount = home_mount(robot, q_home, target, axis_w)
    row = check_path(ground_index, names, frames, len(approach), mount, translation, rotation)
    rebuilt = None
    if stored is not None:
        rebuilt = bool(
            stored["frames_leg1"] == leg1
            and stored["frames_leg2"] == leg2
            and abs(stored["total_rotation_deg"] - angle_deg) <= ROTATION_AGREE_DEG
        )
    return {
        "target": candidate["target"],
        "tree": int(entry["tree"]),
        "first_vertex": int(entry["first_vertex"]),
        "pose_index": candidate["pose_index"],
        "standoff_m": candidate["standoff_m"],
        "short_m": candidate["short_m"],
        "total_rotation_deg": round(float(angle_deg), 6),
        "frames_leg1": int(leg1),
        "frames_leg2": int(leg2),
        "rebuilt_as_stored": rebuilt,
        "max_ik_error_m": max(errors),
        **row,
    }


def summarise(rows):
    """Counts by class, the phases of the first frame beneath, and the path that comes closest while clear."""
    out = {"paths": len(rows)}
    out.update({name: sum(row["class"] == name for row in rows) for name in CLASSES})
    along = [row for row in rows if row["class"] == "beneath_along_path"]
    out["beneath_along_path_first_phase"] = dict(Counter(row["first_beneath_phase"] for row in along))
    out["beneath_along_path_targets"] = sorted(f"tree{row['tree']}_{row['first_vertex']}" for row in along)
    clear = [row for row in rows if row["class"] == "clear" and row["least_height_above_ground_mm"] is not None]
    out["clear_with_ground_below"] = len(clear)
    out["clear_least_height_under_mm"] = {
        str(margin): sum(row["least_height_above_ground_mm"] < margin for row in clear) for margin in MARGINS_MM
    }
    if clear:
        low = min(clear, key=lambda row: row["least_height_above_ground_mm"])
        out["clear_least_height_above_ground_mm"] = low["least_height_above_ground_mm"]
        out["clear_least_height_target"] = f"tree{low['tree']}_{low['first_vertex']}"
        out["clear_least_height_part"] = low["least_height_part"]
    return out


def against_home_screen(rows, screen):
    """The home frame of the straight path against the committed home screen, spur by spur."""
    committed = {(row["tree"], row["first_vertex"]): row["beneath"] for row in screen["rows"]}
    differ = [
        {
            "target": f"tree{row['tree']}_{row['first_vertex']}",
            "here": row["beneath_at_home"],
            "screen": committed.get((row["tree"], row["first_vertex"])),
        }
        for row in rows
        if committed.get((row["tree"], row["first_vertex"])) != row["beneath_at_home"]
    ]
    return {"spurs": len(rows), "screen_spurs": len(committed), "identical": len(rows) - len(differ), "differ": differ}


def against_recorded(rows, audit):
    """Per recorded target: is anything beneath the ground in the recording, and along the modelled straight path?"""
    as_screen = [{**row, "any_beneath": row["class"] != "clear", "beneath": row["beneath_parts"]} for row in rows]
    return screen_ground.against_audit(as_screen, audit)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="New JSON file outside the repository")
    parser.add_argument("--search", type=Path, required=True, help="The committed search JSON of the planner")
    parser.add_argument("--screen", type=Path, required=True, help="The committed home screen (ground_screen JSON)")
    parser.add_argument("--audit", type=Path, help="ground_audit JSON from tools/audit_ground.py, to compare with")
    parser.add_argument("--runs-root", type=Path, default=kmp.RUNS_DEFAULT)
    parser.add_argument("--export-dir", type=Path, default=kmp.EXPORT_DEFAULT)
    parser.add_argument("--urdf", type=Path, default=kmp.URDF_DEFAULT)
    parser.add_argument("--isaac-python", default=kmp.ISAAC_PYTHON_DEFAULT)
    parser.add_argument("--ik-frame-updates", type=int, default=kmp.IK_FRAME_UPDATES)
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    if output.exists() or ROOT.resolve() in output.parents:
        parser.error(f"refusing {output}: it exists or is inside the repository")
    t0 = time.time()

    def log(message):
        print(message, flush=True)

    search = json.loads(args.search.read_text())
    screen = json.loads(args.screen.read_text())
    planner_sha = kmp.sha256(ROOT / "tools/known_map_planner.py")
    ctx = kmp.Context(args, log)
    ground = orchard_ground.stream_ground(args.export_dir, args.isaac_python)
    ground_index = kmp.Open3dMeshIndex([ground])
    # The planner leaves two spurs out of its search; the straight path is checked for every spur of the pool.
    excluded, kmp.EXCLUDED_FROM_SEARCH = kmp.EXCLUDED_FROM_SEARCH, ()
    try:
        pool, pool_report = kmp.measure_pool(ctx)
    finally:
        kmp.EXCLUDED_FROM_SEARCH = excluded
    by_key = {(entry["tree"], entry["first_vertex"]): entry for entry in pool}

    straight, straight_path = straight_rows(ground_index, ctx.robot, ctx.q_home_ref, pool, args.ik_frame_updates)
    log(f"straight path: {len(straight)} spurs in {time.time() - t0:.0f} s")
    planned = []
    for candidate in search["candidates"]:
        tree, vertex = candidate["target"].split("_")
        entry = by_key[(int(tree[4:]), int(vertex))]
        stored = stored_path(search["units"][candidate["target"]], candidate)
        planned.append(
            planned_row(ground_index, ctx.robot, ctx.q_home_ref, entry, candidate, stored, args.ik_frame_updates)
        )
    log(f"planned paths: {len(planned)} candidates in {time.time() - t0:.0f} s")

    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    dirty = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=True,
    )
    document = {
        "schema_version": SCHEMA_VERSION,
        "tool": "tools/check_path_ground.py",
        "scope": (
            "For the planner's model of two kinds of path, at every frame: which parts of the robot are beneath the "
            "orchard's ground relief. The straight path for every spur of the jaw-fit pool, and the planned path of "
            "every candidate of the committed search. Offline geometry on modelled paths, not on recorded motion."
        ),
        "definitions": {
            "beneath": "a vertical ray from the point meets the ground above it and none below it",
            "parts": "each link hull (surface samples), the tool point, the jaw mouth, the home camera on the tool",
            "frames": "frame 0 is home; then the approach; then the retreat",
            "classes": {
                "clear": "nothing beneath the ground at any frame",
                "beneath_from_home": "something beneath the ground at home",
                "beneath_along_path": "nothing beneath the ground at home, something at a later frame",
            },
            "least_height_above_ground_mm": "of the points with ground below them, the least height above it",
            "clear_least_height_under_mm": "clear paths whose least height is under each margin; descriptive only",
            "ground": "the orchard's relief; not the planner's pedestal_ground, the flat floor at the pedestal",
            "target_point_w_m": [float(v) for v in kmp.TARGET_W],
            "link_samples": audit_ground.LINK_SAMPLES,
            "ik_frame_updates": args.ik_frame_updates,
            "ground_triangles": int(len(ground[1])),
        },
        "pool": pool_report,
        "straight": {
            "path": straight_path,
            "summary": summarise(straight),
            "against_home_screen": against_home_screen(straight, screen),
            "against_recorded_captures": against_recorded(straight, json.loads(args.audit.read_text()))
            if args.audit
            else None,
            "rows": straight,
        },
        "planned": {
            "candidates": len(search["candidates"]),
            "summary": summarise(planned),
            "rebuilt_as_stored": sum(row["rebuilt_as_stored"] is True for row in planned),
            "not_rebuilt_as_stored": [row["target"] for row in planned if row["rebuilt_as_stored"] is not True],
            "max_ik_error_m": max(row["max_ik_error_m"] for row in planned) if planned else None,
            "rows": planned,
        },
        "planner": {
            "sha256": planner_sha,
            "search_sha256": search["code_sha256"]["tools/known_map_planner.py"],
            "same_as_search": planner_sha == search["code_sha256"]["tools/known_map_planner.py"],
        },
        "inputs_sha256": {
            **ctx.inputs,
            kmp.relative(args.search.resolve()): kmp.sha256(args.search),
            kmp.relative(args.screen.resolve()): kmp.sha256(args.screen),
            **({kmp.relative(args.audit.resolve()): kmp.sha256(args.audit)} if args.audit else {}),
        },
        "provenance": {
            "code_revision": head.stdout.strip(),
            "tracked_tree_clean": dirty.stdout.strip() == "",
            "host": socket.gethostname(),
            "elapsed_s": round(time.time() - t0, 1),
        },
    }
    output.write_text(json.dumps(document, indent=1, default=float) + "\n")
    for key in ("straight", "planned"):
        print(key, json.dumps(document[key]["summary"]))
    home = document["straight"]["against_home_screen"]
    print("home screen:", home["identical"], "of", home["spurs"], "identical")
    print("recorded:", json.dumps(document["straight"]["against_recorded_captures"]))
    print("planned rebuilt as stored:", document["planned"]["rebuilt_as_stored"], "of", len(planned))
    print("planner:", json.dumps(document["planner"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
