#!/usr/bin/env python3
"""Would the branch be in the middle of the jaws if the approach went on, and would anything stop it? CPU only.

``closing_point="middle"`` (sim/vision_demo_controller.py) lets the planned approach go on from the first pose the cut
check accepts to half a branch radius beyond the tracked surface point. No image exists from there, so this asks what
geometry can answer, on the exported orchard, with the casters of tools/study_mouth_evidence.py and the clearance model
of tools/known_map_planner.py:

  recorded  the pose and the tracked point of every recorded cut, at the first cycle that was ready to close
  planned   the planned orientation and the surface point under the seed pixel, for spurs with a recorded plan

At every pose from there to the furthest the arm may overshoot:
  middle     does the segment through the mouth's centre cross the target at the new end, and 1 mm before and after it?
  tof        the nearest valid ToF range, ground relief included. The gate stops below 60 mm.
  clearance  the tool's collision hulls to other wood and to the target
  ground     are the tool point, the mouth or the camera beneath the ground?
  view       how much of the tracked patch is free of the robot's own open jaws?

It does not say whether the tracker follows the point there, and it moves the tool only, not the arm behind it.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "source/isaaclab_pruning")]

import known_map_planner as kmp  # noqa: E402
import study_mouth_evidence as study  # noqa: E402
from cast_jaw_beams import scene_key  # noqa: E402

from isaaclab_pruning.perception import jaw_self_mask as jsm  # noqa: E402
from isaaclab_pruning.perception.depth_appearance import backproject  # noqa: E402
from isaaclab_pruning.sensors import jaw_beam_grid as jbg  # noqa: E402
from isaaclab_pruning.sim.vision_demo_controller import CLOSING_POINT_REACHED_M, CLOSING_POINTS  # noqa: E402

RUNS = ROOT / "artifacts/vision_robustness"
RECORDED_CUTS = ROOT / "docs/evidence/recorded_cuts_2026-12-28.json"
#: The rule was chosen on recordings of these; nothing about them is counted.
DEVELOPMENT = ("8175", "12261", "12321", "21386", "28610", "36786", "14944")
#: Approached from beneath the orchard's ground (docs/GROUND_AUDIT_2026-11-25.md): not a physical scene.
NOT_PHYSICAL = ("530",)
#: Where a jaw starts today, short of the tracked point: 5.3 to 7.3 mm at "ready" less 1.7 to 2.0 mm of coasting.
TODAY_SHORT_M = 0.0055
#: The furthest the arm went beyond its end with the recorded response.
OVERSHOOT_M = 0.0016
STEP_M = 0.002
# ---- limits, fixed before the first spur outside DEVELOPMENT was looked at ----
SMALLEST_TOF_M = kmp.MIN_CLEAR_TOF_M
SMALLEST_CLEARANCE_M = 0.003
FEWEST_VISIBLE = jsm.MIN_UNMASKED_PATCH_ELEMENTS
PATCH_HALF_PX = 6


def spur_of(target_id):
    """(tree, first vertex) of a target id or a row that carries one."""
    return re.fullmatch(r"tree(\d)_SPUR_component_(\d+)", target_id).groups()


def path_points(mouth, end, axis, step=STEP_M, overshoot=OVERSHOOT_M):
    """Mouth positions from ``mouth`` straight to ``end``, then along the tool axis to the overshoot."""
    count = max(1, math.ceil(float(np.linalg.norm(end - mouth)) / step))
    return [mouth + (end - mouth) * k / count for k in range(count + 1)] + [end + overshoot * axis]


class Place:
    """One placed orchard with the tool that approaches it; ``rel`` and ``camera`` are fixed on the tool."""

    def __init__(self, robot, export, names, ground, report, frame):
        block = report["blender_scene"]
        tree = block.get("target_tree_index", 1 if block.get("tree_path", "").endswith("Tree1") else 0)
        shift, turn = kmp.placement_from_report(report)
        vertices = block["target"]["source_component"]["source_vertex_indices"]
        joints = np.asarray(report["initial_control_state"]["joint_pos"][0], float)
        self.planner = kmp.Scene(
            robot,
            kmp.Orchard(export, shift, turn, tree, vertices),
            report["target_position_m"],
            block["target"]["axis_w"],
            joints,
        )
        self.scene = study.build_scene(export, names, report, ground=ground)
        links = robot.kin.fk(joints)
        self.rel = {link: np.linalg.inv(links[kmp.EEF_LINK]) @ links[link] for link in kmp.TOOL_LINKS}
        pose = np.asarray(frame["tool_pose_wxyz"], float)
        turn = study.rot(pose[3:])
        self.camera_p = turn.T @ (np.asarray(frame["wrist_position_w_m"], float) - pose[:3])
        self.camera_R = turn.T @ np.asarray(frame["wrist_rotation_w_ros"], float)

    def read(self, mouth, quat, roll, radius, point):
        """Everything the module's docstring lists, with the mouth at ``mouth``."""
        turn = study.rot(quat)
        tool = mouth - turn @ kmp.MOUTH_IN_TOOL
        rig = study.Rig(np.r_[tool, quat], roll, tool + turn @ self.camera_p, turn @ self.camera_R)
        base = np.eye(4)
        base[:3, :3], base[:3, 3] = turn, rig.base
        wood, link, _, target, _, _ = kmp.tool_side_eval(self.planner, base, self.rel)
        nearest = math.inf
        for name in kmp.TOF_IN_BASE:
            reach, _, _ = self.scene.all.cast(np.repeat(rig.tof_origin(name)[None], 64, 0), kmp.TOF_DIRS @ turn.T)
            valid = np.isfinite(reach) & (reach >= kmp.TOF_RANGE_M[0]) & (reach <= kmp.TOF_RANGE_M[1])
            nearest = min(nearest, float(reach[valid].min()) if valid.any() else math.inf)
        origins = jbg.beam_origins(rig.p, rig.RJ, jsm.JAW_OPEN_GAP_M)
        hits, _, _ = self.scene.target.cast(origins, np.repeat(rig.RJ[:, 0][None], len(origins), 0))
        beams = jbg.blocked_beams(hits, jsm.JAW_OPEN_GAP_M)
        relief = study.ground_relief(rig, self.scene) or {}
        transform = np.eye(4)
        transform[:3, :3], transform[:3, 3] = rig.cam_R, rig.cam_p
        optical = rig.cam_R.T @ (point - rig.cam_p)
        u, v = (int(value) for value in (kmp.K_CAM @ optical)[:2] / optical[2])
        inside = PATCH_HALF_PX <= u < kmp.IMAGE_W - PATCH_HALF_PX and PATCH_HALF_PX <= v < kmp.IMAGE_H - PATCH_HALF_PX
        free = 0
        if inside:
            boxes = jsm.jaw_boxes(np.r_[tool, quat], roll, 0.0, radius)
            jaws = jsm.jaw_mask(boxes, kmp.K_CAM, transform, (kmp.IMAGE_H, kmp.IMAGE_W))
            window = jaws[v - PATCH_HALF_PX : v + PATCH_HALF_PX + 1, u - PATCH_HALF_PX : u + PATCH_HALF_PX + 1]
            free = 0 if jaws[v, u] else int((~window).sum())
        return {
            "beams": "".join("1" if hit else "0" for hit in beams),
            "middle": bool(beams[study.CENTRE_BEAM]),
            "tof_m": nearest,
            "wood_m": float(wood),
            "nearest_link": link,
            "target_m": float(target),
            "beneath": sorted(name for name, part in relief.items() if part["beneath_the_surface"]),
            "visible": free,
        }


def judge(today, end, around, path):
    """Which of the five questions this case answers with a no. What is already so today is not held against it."""
    failed = []
    if not (end["middle"] and all(one["middle"] for one in around)):
        failed.append("middle")
    if min(one["tof_m"] for one in path) < SMALLEST_TOF_M <= today["tof_m"]:
        failed.append("tof")
    if min(min(one["wood_m"], one["target_m"]) for one in path) < SMALLEST_CLEARANCE_M:
        failed.append("clearance")
    if any(set(one["beneath"]) - set(today["beneath"]) for one in path):
        failed.append("ground")
    if min(one["visible"] for one in path) < FEWEST_VISIBLE:
        failed.append("view")
    return failed


def case(place, report, quat, mouth, point, today_mouth):
    block = report["blender_scene"]
    roll, radius = float(block["visual_proxy_roll_rad"]), float(block["target"]["radius_m"])
    axis = study.rot(quat)[:, 2]
    end = point + CLOSING_POINTS["middle"] * radius * axis
    read = [place.read(at, quat, roll, radius, point) for at in path_points(mouth, end, axis)]
    around = [
        place.read(end + sign * CLOSING_POINT_REACHED_M * axis, quat, roll, radius, point) for sign in (-1.0, 1.0)
    ]
    today = place.read(today_mouth, quat, roll, radius, point)
    return {
        "radius_m": radius,
        "goes_on_m": float((end - today_mouth) @ axis),
        "today": today,
        "end": read[-2],
        "smallest": {key: min(one[key] for one in read) for key in ("tof_m", "wood_m", "target_m", "visible")},
        "failed": judge(today, read[-2], around, read),
    }


def recorded_case(place, report, frames):
    """From the pose and the tracked point at the first ready cycle; today's pose is the one the jaw started at."""

    def cut(frame):
        return (frame.get("live_vision") or {}).get("cut") or {}

    ready = next(frame for frame in frames if (cut(frame).get("certificate") or {}).get("ready_to_close"))
    start = next(frame for frame in frames if cut(frame).get("phase") == "closing")
    pose, later = (np.asarray(frame["tool_pose_wxyz"], float) for frame in (ready, start))
    mouth, today = (p[:3] + study.rot(p[3:]) @ kmp.MOUTH_IN_TOOL for p in (pose, later))
    point = np.asarray(ready["live_vision"]["measurement"]["target_position_world_m"], float)
    return case(place, report, pose[3:], mouth, point, today)


def planned_case(place, report, path):
    """From the plan: the planned orientation, and the surface point the seed pixel shows in the first image."""
    from replay_jaw_self_mask import preview_transform

    quat = np.asarray(report["approach_strategy"]["planned_tool_quat_wxyz"], float)
    depth = np.load(path / "preview_depth.npy", allow_pickle=False)
    depth = depth.reshape(depth.shape[:2])
    u, v = np.rint(report["vision_initialization"]["pixel_xy"]).astype(int)
    camera = np.asarray(report["camera"]["wrist_intrinsics"], float)
    point = backproject([[u, v]], [depth[v, u]], camera, preview_transform(report))[0]
    axis = study.rot(quat)[:, 2]
    return case(place, report, quat, point - 0.008 * axis, point, point - TODAY_SHORT_M * axis)


def recorded_runs(cuts=RECORDED_CUTS):
    rows = json.loads(Path(cuts).read_text())["rows"]
    return [(row["run"], row["spur"]) for row in rows if spur_of(row["spur"])[1] not in DEVELOPMENT + NOT_PHYSICAL]


def planned_runs(root=RUNS, but=()):
    """The first recorded run with a plan and a visible seed for every spur; ``but`` leaves spurs out."""
    out = {}
    for path in sorted(Path(root).glob("*/run_*planned_pose*/report.json")):
        report = json.loads(path.read_text())
        spur = ((report.get("blender_scene") or {}).get("target") or {}).get("id")
        if spur is None or spur in out or spur_of(spur)[1] in DEVELOPMENT + NOT_PHYSICAL + tuple(but):
            continue
        begun = report.get("vision_initialization") or {}
        hidden = begun.get("pixel_xy") is None or (begun.get("visibility") or {}).get("visible") is False
        plan = (report.get("approach_strategy") or {}).get("planned_tool_quat_wxyz")
        if plan is None or hidden or not (path.parent / "preview_depth.npy").is_file():
            continue
        if not (path.parent / "frames.json").is_file():
            continue
        out[spur] = f"{path.parent.parent.name}/{path.parent.name}"
    return [(run, spur) for spur, run in sorted(out.items())]


def verdict(rows, lost_plans=2):
    """docs/EVAL_PROTOCOL_CLOSING_POINT_2026-12-28.md: every recorded cut, and all planned spurs but two."""
    recorded = [row for row in rows if row["kind"] == "recorded"]
    planned = [row for row in rows if row["kind"] == "planned"]
    lost = sorted({row["spur"] for row in planned if row["failed"]})
    first = bool(recorded) and not any(row["failed"] for row in recorded)
    second = bool(planned) and len(lost) <= lost_plans
    return {
        "recorded_cuts": len(recorded),
        "recorded_spurs": len({row["spur"] for row in recorded}),
        "recorded_failed": [{"run": row["run"], "failed": row["failed"]} for row in recorded if row["failed"]],
        "P1_every_recorded_cut": first,
        "planned_spurs": len({row["spur"] for row in planned}),
        "planned_failed": {row["spur"]: row["failed"] for row in planned if row["failed"]},
        "P2_all_plans_but_two": second,
        "in_the_middle_today": sum(row["today"]["middle"] for row in rows),
        "passes": first and second,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="Name the runs of both parts and look at none")
    parser.add_argument("--join", type=Path, nargs="+", help="Parts of one check to join and judge instead")
    parser.add_argument("--shard", default="1/1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.join:
        rows = sorted((row for path in args.join for row in json.loads(path.read_text())["rows"]), key=str)
        document = {"schema_version": 1, "kind": "closing_point", "verdict": verdict(rows), "rows": rows}
        args.output.write_text(json.dumps(document, indent=1) + "\n")
        print(json.dumps(document["verdict"], indent=1))
        return 0
    recorded = recorded_runs()
    work = [("recorded", run, spur) for run, spur in recorded]
    work += [("planned", run, spur) for run, spur in planned_runs(but={spur_of(spur)[1] for _, spur in recorded})]
    if args.list:
        args.output.write_text(json.dumps(work, indent=1) + "\n")
        print(f"{len(recorded)} recorded cuts, {len(work) - len(recorded)} planned spurs")
        return 0
    part, parts = (int(value) for value in args.shard.split("/"))
    spurs = sorted({spur for _, _, spur in work})[part - 1 :: parts]
    robot, _ = kmp.load_robot(kmp.URDF_DEFAULT)
    export = kmp.stream_export(kmp.EXPORT_DEFAULT, kmp.ISAAC_PYTHON_DEFAULT, {})
    names, ground = [str(name) for name in export["names"]], study.stream_ground()
    rows, places = [], {}
    for kind, run, spur in sorted((one for one in work if one[2] in spurs), key=lambda one: one[2]):
        report, frames = kmp.load_run(RUNS / run)
        key = scene_key(report)
        if key not in places:
            places = {key: Place(robot, export, names, ground, report, frames[0])}
        place = places[key]
        found = recorded_case(place, report, frames) if kind == "recorded" else planned_case(place, report, RUNS / run)
        rows.append({"kind": kind, "run": run, "spur": spur, **found})
        print(kind, run, found["failed"], flush=True)
    args.output.write_text(json.dumps({"rows": rows}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
