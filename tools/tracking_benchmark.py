#!/usr/bin/env python3
"""Point trackers on recorded wrist frames, scored against exact ground truth. Offline: no robot moves.

The orchard is still until a cut, and every frame has its true depth and camera pose. So the seed pixel's 3D point,
read once from the first image, can be projected into every later frame. That is where a perfect tracker would be.

A run counts from its first image to its horizon: the frame at which the recorded run stopped, or the last one before
the jaw began to close. After a stop the robot stands still, and a tracker that survives a still picture has shown
nothing. For each tracker the run gives

  refused       the first frame it did not accept, and why
  wrong         accepted frames whose target is more than 10 mm from the truth (the cut's own limit on a target that
                has moved), and the largest error
  hidden        accepted frames in which something stands in front of the true point

A tracker that never refuses is useless here: a good one refuses when the branch is hidden and is never wrong while it
says it is sure. The images were rendered for the robot that stopped, so nothing here shows how a run would have gone
on. The baseline is replayed first and has to give the recorded states and pixels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "source/isaaclab_pruning"))
from replay_jaw_self_mask import preview_transform, same_measurement  # noqa: E402

from isaaclab_pruning.perception.depth_appearance import backproject, project  # noqa: E402
from isaaclab_pruning.perception.jaw_self_mask import jaw_boxes, jaw_mask, proxy_roll_rad  # noqa: E402
from isaaclab_pruning.perception.tracker_repairs import RepairConfig, RepairedTracker  # noqa: E402
from isaaclab_pruning.perception.visual_servo import VisualServoConfig  # noqa: E402

RUNS = ROOT / "artifacts/vision_robustness"
WRONG_M = 0.010
#: Something is in front of the true point when the nearest depth at its pixel is this much nearer than the point.
HIDDEN_M = 0.010
PRIOR = {"motion_prior": True}
#: The rule that stops the tracker when the jaw leaves too few elements is a study of its own. Here it is off for
#: every tracker but the replayed baseline: a tracker that sits closer to the branch sees more of the jaw.
OPEN = {"min_unmasked_patch_elements": 1}
#: name -> (tracker options that differ from the recorded run's, repairs)
CANDIDATES = {
    "baseline": ({}, {}),
    "reference": (OPEN, {}),
    "window_21": ({**OPEN, "max_roundtrip_error_px": 1.5}, {"lk_window_px": 21}),
    "window_31": ({**OPEN, "max_roundtrip_error_px": 2.0}, {"lk_window_px": 31}),
    "prior": (OPEN, PRIOR),
    "prior_window_21": ({**OPEN, "max_roundtrip_error_px": 1.5}, {**PRIOR, "lk_window_px": 21}),
    "prior_dense": (OPEN, {**PRIOR, "dense_points": True}),
    "prior_dense_window_21": (
        {**OPEN, "max_roundtrip_error_px": 1.5},
        {**PRIOR, "dense_points": True, "lk_window_px": 21},
    ),
    **{
        f"depth_r{radius}_g{gap}": (
            OPEN,
            {"depth_rule": "nearest_cluster", "cluster_radius_px": radius, "cluster_gap_m": gap / 1000},
        )
        for radius in (2, 3)
        for gap in (5, 10, 20)
    },
}
#: Round 2: the camera's motion joined with the nearest surface in a window of 5 pixels, 10 mm apart.
JOINED = {
    f"{name}_depth": (CANDIDATES[name][0], {**CANDIDATES[name][1], **CANDIDATES["depth_r2_g10"][1]})
    for name in ("prior", "prior_window_21", "prior_dense", "prior_dense_window_21")
}
CANDIDATES.update(JOINED)
#: The tracker that round 2 confirmed, with one thing changed. Neither is part of a round.
#: A pixel's ray through its centre; and the default rule for the jaw, at least 140 visible patch elements.
CONFIRMED = JOINED["prior_dense_depth"]
CANDIDATES["prior_dense_depth_centre"] = (CONFIRMED[0], {**CONFIRMED[1], "pixel_centre": 0.5})
CANDIDATES["prior_dense_depth_count"] = ({**CONFIRMED[0], "min_unmasked_patch_elements": 140}, CONFIRMED[1])
#: Which part of the study a tracker belongs to. The reference is in both.
POINTS = ("window_21", "window_31", "prior", "prior_window_21", "prior_dense", "prior_dense_window_21")
DEPTHS = tuple(name for name in CANDIDATES if name.startswith("depth_"))


def measurement(frame):
    return (frame.get("live_vision") or {}).get("measurement") or {}


def horizon_of(frames):
    """The last frame that counts, and why the count ends there."""
    for index, frame in enumerate(frames):
        if frame.get("visual_jaw_closure_progress") or 0:
            return index - 1, "jaw_closing"
        if ((frame.get("live_vision") or {}).get("cut") or {}).get("phase") == "stopped":
            return index, "recorded_stop"
    return len(frames) - 1, "end"


def list_runs(root=RUNS):
    """Every recording with its wrist images, by name. A run is known by its folder."""
    names = []
    for report in sorted(Path(root).glob("*/run_*/report.json")):
        run = report.parent
        if (run / "preview_depth.npy").is_file() and (run / "frames/wrist_00000.png").is_file():
            names.append(f"{run.parent.name}/{run.name}")
    return names


def tracker_config(report, changes):
    recorded = report.get("tracker_config") or report["initial_live_vision"]["tracker_config"]
    known = {key: value for key, value in recorded.items() if key in VisualServoConfig.__dataclass_fields__}
    known["roi_half_size_px"] = tuple(known["roi_half_size_px"])
    return VisualServoConfig(**{**known, **changes})


def load(path):
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"))


def recording(run, root=RUNS):
    """The run's images up to its horizon, with the camera, the jaw's own pixels and the truth for each."""
    path = Path(root) / run
    report = json.loads((path / "report.json").read_text())
    frames = json.loads((path / "frames.json").read_text())["frames"]
    seed = (report.get("vision_initialization") or {}).get("pixel_xy")
    visible = ((report.get("vision_initialization") or {}).get("visibility") or {}).get("visible")
    if seed is None or visible is False:
        return None
    last, ends = horizon_of(frames)
    camera = np.asarray(report["camera"]["wrist_intrinsics"], float)
    first = preview_transform(report)
    masked = bool((report.get("jaw_self_mask") or {}).get("enabled"))
    roll = proxy_roll_rad(tuple(report["initial_live_vision"]["closing_axis_tool"])) if masked else None
    radius = report["blender_scene"]["target"]["radius_m"]

    def view(rgb, depth, transform, pose):
        depth = np.load(depth, allow_pickle=False)
        mask = None
        if masked:
            boxes = jaw_boxes(np.asarray(pose, float), roll, 0.0, radius)
            mask = jaw_mask(boxes, camera, transform, depth.shape[:2])
        return {"rgb": load(rgb), "depth": depth, "transform": transform, "mask": mask}

    views = [view(path / "preview_wrist.png", path / "preview_depth.npy", first, report["initial_tool_pose_wxyz"][0])]
    for frame in frames[: last + 1]:
        transform = np.eye(4)
        transform[:3, :3], transform[:3, 3] = frame["wrist_rotation_w_ros"], frame["wrist_position_w_m"]
        stem = path / "frames" / f"wrist_{frame['index']:05d}.png"
        views.append(view(stem, path / f"frames/depth_{frame['index']:05d}.npy", transform, frame["tool_pose_wxyz"]))
    plain = views[0]["depth"].reshape(views[0]["depth"].shape[:2])
    u, v = np.rint(seed).astype(int)
    truth = backproject([[u, v]], [plain[v, u]], camera, first)[0]
    for one in views:
        pixel, z = project(truth, camera, one["transform"])
        one["true_pixel"], one["true_z"] = pixel[0], float(z[0])
        one["hidden"] = hidden(one["depth"], pixel[0], float(z[0]))
    return {
        "run": run,
        "spur": report["blender_scene"]["target"]["id"],
        "report": report,
        "recorded": [measurement(frame) for frame in frames[: last + 1]],
        "seed": seed,
        "camera": camera,
        "views": views,
        "truth": truth,
        "horizon": last,
        "ends": ends,
        "other_tracker": bool((report.get("depth_appearance") or {}).get("enabled")),
    }


def hidden(depth, pixel, z):
    """Whether something stands in front of the true point. ``None`` outside the image."""
    depth = np.asarray(depth, float).reshape(np.shape(depth)[:2])
    u, v = np.rint(pixel).astype(int)
    if not (1 <= u < depth.shape[1] - 1 and 1 <= v < depth.shape[0] - 1):
        return None
    # The nearest of the nine pixels has to be in front: one of them can be a neighbour's edge.
    return bool(np.median(depth[v - 1 : v + 2, u - 1 : u + 2]) < z - HIDDEN_M)


def follow(tape, options, repairs):
    """One tracker over one recording."""
    tracker = RepairedTracker(tracker_config(tape["report"], options), RepairConfig(**repairs))
    first = tape["views"][0]
    started = tracker.initialize(first["rgb"], tape["seed"], first["depth"], exclusion_mask=first["mask"])
    out = {"started": started["state"], "refused": None, "accepted": 0, "wrong": 0, "hidden": 0, "largest_error_m": 0.0}
    seconds, states, last_error = 0.0, [], None
    for index, view in enumerate(tape["views"], start=-1):
        clock = time.perf_counter()
        seen = tracker.update(view["rgb"], view["depth"], tape["camera"], view["transform"], view["mask"])
        seconds += time.perf_counter() - clock
        states.append(seen)
        if seen["state"] != "tracking":
            if out["refused"] is None:
                out["refused"] = {
                    "frame": index,
                    "state": seen["state"],
                    "why": seen.get("flow_reason") or seen.get("depth_reason") or seen["reason"],
                    "hidden": view["hidden"],
                }
            continue
        error = float(np.linalg.norm(np.asarray(seen["target_position_world_m"]) - tape["truth"]))
        out["accepted"] += 1
        out["wrong"] += error > WRONG_M
        out["hidden"] += view["hidden"] is True
        out["largest_error_m"] = max(out["largest_error_m"], error)
        last_error = error
    out["last_error_m"] = last_error
    out["survived"] = out["refused"] is None
    out["ms_per_frame"] = 1e3 * seconds / len(tape["views"])
    return out, states


def replay_differs(tape, states):
    """The first frame at which the replayed baseline is not the recorded tracker, or ``None``."""
    for index, (mine, theirs) in enumerate(zip(states[1:], tape["recorded"], strict=True)):
        if not same_measurement(mine, theirs):
            return index
        if theirs.get("state") != "tracking":
            return None
    return None


def score(run, candidates, root=RUNS):
    tape = recording(run, root)
    if tape is None:
        return {"run": run, "skipped": "no seed, or the spur was hidden at the start"}
    row = {key: tape[key] for key in ("run", "spur", "horizon", "ends", "other_tracker")}
    known = tape["report"]["blender_scene"]["target"].get("position_w_m")
    row["truth_from_the_known_target_m"] = None if known is None else float(np.linalg.norm(tape["truth"] - known))
    row["masked"] = tape["views"][0]["mask"] is not None
    row["hidden_frames"] = sum(view["hidden"] is True for view in tape["views"])
    row["first_hidden_frame"] = next((i for i, v in enumerate(tape["views"], start=-1) if v["hidden"]), None)
    row["trackers"] = {}
    for name in candidates:
        row["trackers"][name], states = follow(tape, *CANDIDATES[name])
        if name == "baseline" and not tape["other_tracker"]:
            row["replay_differs_at"] = replay_differs(tape, states)
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-root", type=Path, default=RUNS)
    parser.add_argument("--runs", type=Path, help="A JSON list of run names; all recordings if omitted")
    parser.add_argument("--trackers", nargs="+", default=list(CANDIDATES), choices=list(CANDIDATES))
    parser.add_argument("--combined", type=Path, help="A JSON file {options, repairs} to follow as 'combined'")
    parser.add_argument("--shard", default="1/1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"{args.output} exists")
    k, n = (int(v) for v in args.shard.split("/"))
    names = json.loads(args.runs.read_text()) if args.runs else list_runs(args.runs_root)
    if args.combined:
        chosen = json.loads(args.combined.read_text())
        CANDIDATES["combined"] = (chosen["options"], chosen["repairs"])
        args.trackers = [*args.trackers, "combined"]
    source = ROOT / "source/isaaclab_pruning/isaaclab_pruning/perception"
    rows = []
    for name in names[k - 1 :: n]:
        rows.append(score(name, args.trackers, args.runs_root))
        print(name, file=sys.stderr, flush=True)
    document = {
        "schema_version": 1,
        "kind": "tracking_benchmark_part",
        "wrong_m": WRONG_M,
        "hidden_m": HIDDEN_M,
        "trackers": {name: {"options": CANDIDATES[name][0], "repairs": CANDIDATES[name][1]} for name in args.trackers},
        "source_sha256": {
            name: hashlib.sha256((source / name).read_bytes()).hexdigest()
            for name in ("visual_servo.py", "tracker_repairs.py")
        },
        "rows": rows,
    }
    args.output.write_text(json.dumps(document, indent=1, allow_nan=False) + "\n")
    print(f"wrote {args.output}: {len(rows)} runs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
