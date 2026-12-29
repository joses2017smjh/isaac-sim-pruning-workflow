"""Which spurs of a tree can a policy be asked to cut, with the arm standing where the recorded runs had it?

The policy moves the tool and does not turn it (``policies/rsl_rl_runner.py``). So a spur is a target only if, with the
tool kept in its start direction,

- the jaws close across it, within 12 degrees (the cut rule allows 15),
- it does not point along the tool (their directions are at least 53 degrees apart),
- it is thin enough for the cut rule,
- the arm reaches it, and every tenth of the straight way to it, by its own kinematics, and
- on that way no part of the arm, taken as lines between its joints, comes within 6 cm of the trunk or a branch.

The last point is a coarse check, not a collision test: the simulator's contact sensors are the real one.
Every fourth shoot is held out, whole.

  python tools/choose_training_targets.py survey                      count the targets for many places of the tree
  python tools/choose_training_targets.py write --x 0.5 --y 0.4       write config/training/scene.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "source/isaaclab_pruning"), str(ROOT / "tools")]

import known_map_planner as planner  # noqa: E402

from isaaclab_pruning.task.cut_ready import LIMITS  # noqa: E402
from isaaclab_pruning.usd.ascii_tree import read_cylinder_tree_usda  # noqa: E402

TREE = "lpy_envy_00000"
SCENE = ROOT / "source/isaaclab_pruning/isaaclab_pruning/config/training/scene.yaml"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
#: As in hpc/inner/render_pruning_workflow.py, the recorded runs, but for the first joint. There it is 0 and the tool
#: points 40 degrees past the tree's plane. Here the arm is turned at its base until the tool faces the tree.
BASE_M, START_RAD = (0.0, 0.0, 0.70), (-0.70, -0.65, 1.20, -0.55, -0.70, 0.0)
ACROSS_DEG, ALONG_COSINE, CLEAR_M, WAYPOINTS = 12.0, 0.6, 0.06, 10
HOLD_OUT_EVERY = 4


def distance_to_cylinders(points, centroid, axis, length, radius):
    """From every point to the surface of its nearest cylinder."""
    away = points[:, None] - centroid
    along = np.clip(np.einsum("pci,ci->pc", away, axis), -length / 2, length / 2)
    return (np.linalg.norm(away - axis * along[..., None], axis=-1) - radius).min(axis=1)


def usable(tree, position_m):
    """The cylinders of ``tree`` that are targets when it stands at ``position_m``."""
    arm = planner.Kinematics(planner.parse_urdf(planner.URDF_DEFAULT.read_text()), base=BASE_M)
    tool, turn = arm.tool_pose(START_RAD)
    hard = [one for one in tree if one.organ_class != "spur"]
    wood = [np.array([getattr(one, name) for one in hard]) for name in ("centroid", "orientation", "length", "radius")]
    wood[0] = wood[0] + position_m
    near = np.linalg.norm(wood[0] - BASE_M, axis=1) < 1.6  # further than the arm and a piece of wood are long
    wood = [values[near] for values in wood]

    def clear(joints):
        frames = arm.fk(joints)
        chain = [frame[:3, 3] for frame in frames.values()]
        chain.append(arm.tool_pose(joints)[0])
        ends = np.array(chain)
        between = np.linspace(0, 1, 6)[:, None, None]
        points = (ends[:-1] + (ends[1:] - ends[:-1]) * between).reshape(-1, 3)
        return distance_to_cylinders(points, *wood).min() >= CLEAR_M

    if not clear(START_RAD):
        return []
    out = []
    for one in tree:
        goal = one.centroid + position_m
        if (
            one.organ_class != "spur"
            or one.radius > LIMITS.max_branch_radius_m
            or np.degrees(np.arcsin(min(1.0, abs(one.orientation @ turn[:, 0])))) > ACROSS_DEG
            or abs(one.orientation @ turn[:, 2]) > ALONG_COSINE
            or np.linalg.norm(goal - tool) > 1.5
        ):
            continue
        joints = np.array(START_RAD)
        for part in np.linspace(0, 1, WAYPOINTS + 1)[1:]:
            joints, off = arm.ik(joints, tool + (goal - tool) * part, turn, iters=60)
            if off > 2e-3 or not clear(joints):
                break
        else:
            out.append(one)
    return out


def by_shoot(pieces):
    shoots = {}
    for one in pieces:
        shoots.setdefault(one.part_name, []).append(one.record_id)
    return dict(sorted(shoots.items(), key=lambda item: int(item[0].rsplit("_", 1)[-1])))


def split(shoots):
    names = list(shoots)
    held = set(names[HOLD_OUT_EVERY - 1 :: HOLD_OUT_EVERY])
    return {n: shoots[n] for n in names if n not in held}, {n: shoots[n] for n in names if n in held}


def _count(job):
    tree, position = job
    shoots = by_shoot(usable(tree, position))
    return position, len(shoots), sum(map(len, shoots.values()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("survey", "write"))
    parser.add_argument("--x", type=float, default=0.0)
    parser.add_argument("--y", type=float, default=0.7)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args(argv)
    path = ROOT / "artifacts/trees" / f"{TREE}.usda"
    tree = read_cylinder_tree_usda(path)
    if args.command == "survey":
        places = [np.array([x, y, 0.0]) for x in np.arange(-2.0, 2.01, 0.25) for y in (0.6, 0.7, 0.8, 0.9)]
        with Pool(args.jobs) as pool:
            rows = pool.map(_count, [(tree, place) for place in places], chunksize=1)
        for place, shoots, pieces in sorted(rows, key=lambda row: -row[1]):
            print(f"x {place[0]:5.2f}  y {place[1]:4.2f}  shoots {shoots:3d}  pieces {pieces:3d}")
        return 0
    train, held_out = split(by_shoot(usable(tree, np.array([args.x, args.y, 0.0]))))
    if not train or not held_out:
        parser.error("too few targets here")
    document = {
        "tree": TREE,
        "tree_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "tree_position_m": [args.x, args.y, 0.0],
        "base_position_m": list(BASE_M),
        "start_joints_rad": dict(zip(JOINTS, START_RAD, strict=True)),
        "train": train,
        "held_out": held_out,
    }
    head = "# Written by tools/choose_training_targets.py, which says how. Names only, no geometry.\n"
    SCENE.write_text(head + yaml.safe_dump(document, sort_keys=False, default_flow_style=None, width=110))
    print(f"{len(train)} shoots to train on, {len(held_out)} held out")
    return 0


if __name__ == "__main__":
    sys.exit(main())
