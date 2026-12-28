#!/usr/bin/env python3
"""Weigh the simulated arm from the gravity torques that finished runs recorded. CPU only; nothing is simulated.

The environment holds the arm up with the simulator's own gravity torque and writes that torque down beside the
joint angles (``gravity_compensation_effort_nm``). The torque depends on every link's mass, so it says what the arm
weighs in the simulator. This tool computes the torque the robot description's masses need at the same angles, with
and without a mass on each of the eight frames that have none in the imported robot, and fits that mass.

The eight frames sit within a few centimetres of each other, so the fit fixes what they weigh together. That each
weighs the same is the simulator's default for a body with no mass, not something the torque shows.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import model_step_response as model  # noqa: E402

GRAVITY_M_S2 = 9.81
#: The torque and the angles are recorded in this block, a few times per run.
BLOCK, TORQUE, ANGLES = "last_control_step", "gravity_compensation_effort_nm", "joint_pos_measured"
#: Where a run leaves its report. One report per run, so a run is not counted twice.
PATTERNS = ("artifacts/vision_robustness/*/run_*/report.json", "artifacts/generalization/*/run_*/report.json")
#: Reports older than the artifact folders, kept in the repository.
KEPT = ("docs/evidence/render_21208215.json", "docs/demo/isaac_blender_live_approach.json")


def snapshots(node):
    """Every recorded ``(angles, torque)`` in a report, whatever it is nested in."""
    if isinstance(node, dict):
        if TORQUE in node and ANGLES in node:
            angles, torque = np.ravel(node[ANGLES]), np.ravel(node[TORQUE])
            if angles.size == 6 and torque.size == 6:
                yield angles.astype(float), torque.astype(float)
        for value in node.values():
            yield from snapshots(value)
    elif isinstance(node, list):
        for value in node:
            yield from snapshots(value)


def gravity_torque(kinematics, links, joints, eps=1e-5):
    """The torque that holds ``links`` still at ``joints``: how the potential energy changes with each joint."""

    def energy(q):
        total = 0.0
        for name, (mass, centre, _) in links.items():
            pose = kinematics.link_transform(q, name)
            total += mass * GRAVITY_M_S2 * float(pose[2, :3] @ centre + pose[2, 3])
        return total

    step = eps * np.eye(len(joints))
    return np.array([(energy(joints + row) - energy(joints - row)) / (2 * eps) for row in step])


def fit(kinematics, text, joints, torque):
    """The mass per frame that explains ``torque`` best, and what is left with none and with 1 kg."""
    none = gravity_torque(kinematics, model.link_inertials(text, 0.0), joints)
    one = gravity_torque(kinematics, model.link_inertials(text, 1.0), joints)
    share = one - none
    return {
        "kg_per_frame": float((torque - none) @ share / (share @ share)),
        "largest_left_with_none_nm": float(np.abs(torque - none).max()),
        "largest_left_with_1_kg_nm": float(np.abs(torque - one).max()),
        "shoulder_lift_nm": float(torque[1]),
        "shoulder_lift_without_nm": float(none[1]),
    }


def weigh(path):
    text = Path(model.planner.URDF_DEFAULT).read_text()
    kinematics = model.planner.Kinematics(model.planner.parse_urdf(text))
    return str(path), [fit(kinematics, text, *pair) for pair in snapshots(json.loads(Path(path).read_text()))]


def sag(frame_mass_kg, commanded):
    """Where the arm rests when only the joint drives hold it: ``K (commanded - rest) = gravity torque``."""
    text = Path(model.planner.URDF_DEFAULT).read_text()
    kinematics = model.planner.Kinematics(model.planner.parse_urdf(text))
    links, rest = model.link_inertials(text, frame_mass_kg), np.array(commanded, float)
    for _ in range(100):
        rest = commanded - gravity_torque(kinematics, links, rest) / model.STIFFNESS
    drop = kinematics.tool_pose(np.asarray(commanded, float))[0][2] - kinematics.tool_pose(rest)[0][2]
    return {"joints_rad": rest.tolist(), "tool_drop_mm": 1e3 * float(drop)}


def summarize(weighed):
    rows = [row for _, found in weighed for row in found]
    batches = sorted({Path(path).parts[-3] for path, found in weighed if found})

    def span(key):
        values = [row[key] for row in rows]
        return {"min": min(values), "median": float(np.median(values)), "max": max(values)}

    return {
        "reports_read": len(weighed),
        "reports_with_a_torque": sum(bool(found) for _, found in weighed),
        "batches": len(batches),
        "torques": len(rows),
        **{key: span(key) for key in rows[0]},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifacts-root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, help="Also write the result here; never overwritten")
    args = parser.parse_args(argv)
    if args.output is not None and args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    paths = [ROOT / name for name in KEPT]
    paths += sorted(path for pattern in PATTERNS for path in args.artifacts_root.glob(pattern))
    with ProcessPoolExecutor(args.workers) as pool:
        weighed = list(pool.map(weigh, paths, chunksize=8))
    clearance = json.loads((ROOT / "docs/evidence/start_pose_clearance_2026-12-27.json").read_text())
    commanded, settled = (np.array(clearance[key]) for key in ("commanded_joints_rad", "settled_joints_rad"))
    robot = model.planner.Kinematics(model.planner.parse_urdf(Path(model.planner.URDF_DEFAULT).read_text()))
    document = {
        "schema_version": 1,
        "label": "What the arm weighs in the simulator, from gravity torques recorded by finished runs.",
        "frames": list(model.MASSLESS_FRAMES),
        "fit": summarize(weighed),
        "start_pose": {
            "commanded_joints_rad": commanded.tolist(),
            "recorded_rest_joints_rad": settled.tolist(),
            "recorded_tool_drop_mm": 1e3 * float(robot.tool_pose(commanded)[0][2] - robot.tool_pose(settled)[0][2]),
            "rest_with_1_kg": sag(1.0, commanded),
            "rest_with_none": sag(0.0, commanded),
        },
    }
    text = json.dumps(document, indent=2, allow_nan=False)
    print(text)
    if args.output is not None:
        args.output.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
