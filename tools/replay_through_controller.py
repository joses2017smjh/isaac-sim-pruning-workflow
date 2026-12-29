#!/usr/bin/env python3
"""Recorded runs through the recorder's own controller, with the default tracker and with a named set of repairs.

The tracker benchmark follows a point with a bare tracker. This drives ``VisionPruningDemo``, the class a simulator run
uses, over the same recorded images, so it also covers the jaw mask, the closure and the closure hold. With repairs
both of those are on, also for a run recorded without them. It answers:

  default   does the option, left off, give the recorded measurement and cut on every frame?
  repaired  how far does the run get with the repairs, and where is the tracked point when it cuts or stops?

The arm is recorded, so nothing here moves differently. A replay follows a run only while the controller would have
sent the arm where it went: up to the recorded stop, or through a closure in which the jaw closes as it did in the
recording (``jaw_as_recorded``). It says nothing about the frames after that.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "source/isaaclab_pruning")]

from replay_jaw_self_mask import preview_transform, same_measurement  # noqa: E402
from tracking_benchmark import RUNS, load  # noqa: E402

from isaaclab_pruning.perception.depth_appearance import backproject  # noqa: E402
from isaaclab_pruning.sim.vision_demo_controller import ApproachStrategy, VisionPruningDemo  # noqa: E402

HAZARD_CONTACT_N = 5.0


def enabled(report, option):
    return bool((report.get(option) or {}).get("enabled"))


def controller(report, repairs):
    """The controller as the recorder built it for this run, or with the named repairs, the jaw mask and the hold."""
    target, approach = report["blender_scene"]["target"], report["approach_strategy"]
    planned = approach.get("planned_tool_quat_wxyz")
    return VisionPruningDemo(
        target["id"],
        np.asarray(target["axis_w"], float),
        float(target["radius_m"]),
        np.asarray(report["initial_tool_pose_wxyz"][0], float),
        closing_axis_tool=tuple(report["initial_live_vision"]["closing_axis_tool"]),
        photometric_normalization=report.get("photometric_normalization", "raw"),
        approach=ApproachStrategy(
            mode=approach["mode"],
            standoff_m=float(approach["standoff_m"]),
            max_step_m=float(approach["max_step_m"]),
            max_rotation_deg=float(approach.get("max_rotation_deg", 1.5)),
            planned_tool_quat_wxyz=None if planned is None else tuple(float(v) for v in planned),
        ),
        motion_model=(report.get("tracker_config") or {}).get("motion_model", "translation"),
        jaw_self_mask=repairs is not None or enabled(report, "jaw_self_mask"),
        closure_hold=repairs is not None or enabled(report, "closure_hold"),
        tracker_repairs=repairs,
    )


def follow(path, repairs):
    """One controller over one recording, to its cut, its stop, or the last frame the recording can speak for."""
    report = json.loads((path / "report.json").read_text())
    frames = json.loads((path / "frames.json").read_text())["frames"]
    seed = report["vision_initialization"]["pixel_xy"]
    camera = np.asarray(report["camera"]["wrist_intrinsics"], float)
    demo = controller(report, repairs)
    transform, tool = preview_transform(report), np.asarray(report["initial_tool_pose_wxyz"][0], float)
    rgb, depth = load(path / "preview_wrist.png"), np.load(path / "preview_depth.npy", allow_pickle=False)
    plain = depth.reshape(depth.shape[:2])
    u, v = np.rint(seed).astype(int)
    truth = backproject([[u, v]], [plain[v, u]], camera, transform)[0]
    started = demo.initialize(rgb, depth, seed, camera_matrix=camera, world_from_optical=transform, tool_pose_wxyz=tool)
    out = {"repairs": repairs, "started": started["state"], "differs_at": None, "jaw_differs_at": None}
    out.update(closing_started=False, largest_error_while_closing_m=None)
    evidence = demo.observe(rgb, depth, camera, transform, 0.0, tool)
    for frame in frames:
        index = frame["index"]
        # What the recorder drew this frame with: the jaw's progress before this frame's observation.
        if out["jaw_differs_at"] is None and demo.cut_step.closure_progress != frame["visual_jaw_closure_progress"]:
            out["jaw_differs_at"] = index
            break
        transform = np.eye(4)
        transform[:3, :3], transform[:3, 3] = frame["wrist_rotation_w_ros"], frame["wrist_position_w_m"]
        stem = f"{index:05d}"
        evidence = demo.observe(
            load(path / f"frames/wrist_{stem}.png"),
            np.load(path / f"frames/depth_{stem}.npy", allow_pickle=False),
            camera,
            transform,
            (index + 1) / 10,
            np.asarray(frame["tool_pose_wxyz"], float),
            hazard_contact=frame["contact_force_n"] > HAZARD_CONTACT_N,
        )
        recorded = frame["live_vision"]
        if out["differs_at"] is None and not (
            same_measurement(evidence["measurement"], recorded["measurement"])
            and evidence["cut"]["phase"] == recorded["cut"]["phase"]
        ):
            out["differs_at"] = index
        if evidence["measurement"].get("state") == "tracking":
            out["last_error_m"] = float(np.linalg.norm(evidence["measurement"]["target_position_world_m"] - truth))
            if frame["visual_jaw_closure_progress"] > 0:
                worst = max(out["largest_error_while_closing_m"] or 0.0, out["last_error_m"])
                out["largest_error_while_closing_m"] = worst
        out["closing_started"] = out["closing_started"] or evidence["cut"]["phase"] == "closing"
        if evidence["cut"]["phase"] in ("stopped", "retreat") or recorded["cut"]["phase"] in ("stopped", "retreat"):
            break
    measured, hold = evidence["measurement"], evidence.get("closure_hold") or {}
    out.update(
        last_frame=index,
        cut=evidence["cut"]["phase"],
        cut_reason=evidence["cut"]["stopped_reason"],
        tracker=measured.get("state"),
        tracker_reason=measured.get("flow_reason") or measured.get("depth_reason") or measured.get("reason"),
        closing=evidence["cut"]["closure_progress"],
        held=bool(hold.get("held")),
        mouth_to_true_point_m=float(np.linalg.norm(np.asarray(frame["tool_position_m"]) - truth)),
    )
    return out, frames[index]["live_vision"]["cut"]["phase"]


def score(run, repairs, root=RUNS):
    path = Path(root) / run
    begun = json.loads((path / "report.json").read_text()).get("vision_initialization") or {}
    if begun.get("pixel_xy") is None or (begun.get("visibility") or {}).get("visible") is False:
        return {"run": run, "skipped": "no seed, or the spur was hidden at the start"}
    default, recorded = follow(path, None)
    repaired, _ = follow(path, repairs)
    return {"run": run, "recorded_cut": recorded, "default": default, "repaired": repaired}


def verdict(rows, spurs=3, runs=8, wrong_m=0.010):
    """Part A of docs/EVAL_PROTOCOL_TRACKER_LIVE_2026-12-28.md over every row that was not skipped."""
    rows = [row for row in rows if "skipped" not in row]
    off = [r["run"] for r in rows if (r["default"]["differs_at"], r["default"]["jaw_differs_at"]) != (None, None)]
    closing = [row for row in rows if row["repaired"]["closing_started"]]
    followed = [row for row in closing if row["repaired"]["jaw_differs_at"] is None]
    unfinished = [row["run"] for row in followed if row["repaired"]["cut"] != "retreat"]
    wrong = [r["run"] for r in rows if (r["repaired"]["largest_error_while_closing_m"] or 0.0) > wrong_m]
    names = {re.search(r"tree\d_v\d+", row["run"])[0] for row in followed}
    enough = len(followed) >= runs and len(names) >= spurs
    return {
        "runs": len(rows),
        "A1_default_is_the_recording": not off,
        "A2_every_closure_is_finished": enough and not unfinished,
        "A3_no_wrong_point_while_closing": not wrong,
        "passes": not off and enough and not unfinished and not wrong,
        "closing_started": len(closing),
        "followed": len(followed),
        "followed_spurs": sorted(names),
        "not_the_recording": off,
        "unfinished": unfinished,
        "wrong": wrong,
        "not_followed": [row["run"] for row in closing if row not in followed],
    }


def closures_without_the_mask(root=RUNS):
    """Every recorded run that made its cut with the plain default tracker, in one process and without the jaw mask."""
    names = []
    for path in sorted(Path(root).glob("*/run_*/report.json")):
        report = json.loads(path.read_text())
        tracker = report.get("tracker_config") or {}
        plain = (tracker.get("motion_model", "translation"), report.get("photometric_normalization")) == (
            "translation",
            "raw",
        )
        other = any(enabled(report, name) for name in ("jaw_self_mask", "depth_appearance", "ros2_loop"))
        grade = path.parent / "sequence_grade.json"
        if not plain or other or not (path.parent / "preview_depth.npy").is_file() or not grade.is_file():
            continue
        checks = json.loads(grade.read_text())["checks"]
        if checks["one_matching_detach_event_and_request"] and re.search(r"tree\d_v\d+", path.parent.name):
            names.append(f"{path.parent.parent.name}/{path.parent.name}")
    return names


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, help="A JSON list of runs with the jaw mask and the hold")
    parser.add_argument("--list-closures", action="store_true", help="Write the runs that cut without the jaw mask")
    parser.add_argument("--join", type=Path, nargs="+", help="Parts of one replay to join and judge instead")
    parser.add_argument("--repairs", default="live_v1")
    parser.add_argument("--shard", default="1/1")
    parser.add_argument("--runs-root", type=Path, default=RUNS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.list_closures:
        names = closures_without_the_mask(args.runs_root)
        args.output.write_text(json.dumps(names, indent=1) + "\n")
        print(f"wrote {args.output}: {len(names)} runs")
        return 0
    if args.join:
        rows = sorted((r for path in args.join for r in json.loads(path.read_text())["rows"]), key=lambda r: r["run"])
        document = {"repairs": args.repairs, "verdict": verdict(rows), "rows": rows}
        args.output.write_text(json.dumps(document, indent=1) + "\n")
        print(json.dumps(document["verdict"], indent=1))
        return 0
    part, parts = (int(value) for value in args.shard.split("/"))
    rows = [score(run, args.repairs, args.runs_root) for run in json.loads(args.runs.read_text())[part - 1 :: parts]]
    args.output.write_text(json.dumps({"repairs": args.repairs, "rows": rows}, indent=1) + "\n")
    print(f"wrote {args.output}: {len(rows)} runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
