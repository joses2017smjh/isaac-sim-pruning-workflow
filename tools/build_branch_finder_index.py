#!/usr/bin/env python3
"""List the labelled wrist images a branch finder can be trained and tested on. CPU only; reads no image.

The recordings already hold what a learned seed needs: the wrist image and depth of every frame, the camera pose
of every frame, and the known target point. Projecting that point into each image gives a label for free. The
label is privileged: it comes from the known map. It is used to train and to score, never as a network input.

Which recordings: exactly those the ground audit of November 25 found with nothing beneath the ground
(docs/evidence/ground_audit_2026-11-25.json, class "above"). Recordings made later are not added, so the list
does not change when new runs land.

Per recording it lists
  the preview   the image the tracker was seeded on, with the seed pixel the recorder used and whether the
                recorder found that seed visible. These are the test images.
  frames        every ``--step``-th frame before the jaw starts to close or the run stops, with the target point
                projected through that frame's camera pose. These add training views as the camera approaches.

Writes one new JSON file outside the repository: paths, pixels and numbers only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "source/isaaclab_pruning") not in sys.path:
    sys.path.insert(0, str(ROOT / "source/isaaclab_pruning"))

from isaaclab_pruning.perception.branch_finder import IMAGE_WH, project_point  # noqa: E402

SCHEMA_VERSION = 1
PROTOCOL = "docs/EVAL_PROTOCOL_BRANCH_FINDER_2026-12-16.md"
AUDIT = ROOT / "docs/evidence/ground_audit_2026-11-25.json"
#: A label this close to the image border is left out: the network could not see the spur around it.
BORDER_PX = 8
#: Cut phases from which the scene no longer shows an untouched target.
AFTER_APPROACH = ("closing", "stopped", "detached", "retreat", "complete")


def tree_of(target_id):
    """``0`` or ``1`` from a target id such as ``tree1_SPUR_component_14944``."""
    return int(str(target_id).split("_", 1)[0].removeprefix("tree"))


def usable_frames(frames):
    """Frames before the jaw starts to close or the recorder stops: the target is still where the map says."""
    out = []
    for frame in frames:
        cut = ((frame.get("live_vision") or {}).get("cut") or {}).get("phase")
        if frame.get("phase") == "stopped_failure" or cut in AFTER_APPROACH:
            break
        out.append(frame)
    return out


def inside(pixel_xy, image_wh=IMAGE_WH, border=BORDER_PX):
    return bool(
        pixel_xy is not None
        and border <= pixel_xy[0] <= image_wh[0] - 1 - border
        and border <= pixel_xy[1] <= image_wh[1] - 1 - border
    )


def capture_samples(report, frames, step):
    """``(preview, frame samples)`` for one recording; either may be missing."""
    camera = report.get("camera") or {}
    matrix = camera.get("wrist_intrinsics")
    seed = report.get("vision_initialization") or {}
    preview = None
    if seed.get("pixel_xy") is not None:
        visibility = seed.get("visibility") or {}
        preview = {
            "pixel_xy": [float(v) for v in seed["pixel_xy"]],
            "z_m": visibility.get("expected_optical_z_m"),
            "oracle_visible": bool(visibility.get("visible")),
            "inside": inside(seed["pixel_xy"]),
        }
    samples = []
    for frame in usable_frames(frames)[:: max(int(step), 1)]:
        if matrix is None or frame.get("wrist_position_w_m") is None or frame.get("target_position_m") is None:
            continue
        pixel, z = project_point(
            matrix, frame["wrist_position_w_m"], frame["wrist_rotation_w_ros"], frame["target_position_m"]
        )
        if inside(pixel):
            samples.append({"index": int(frame["index"]), "pixel_xy": [float(v) for v in pixel], "z_m": float(z)})
    return preview, samples


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="New JSON file outside the repository")
    parser.add_argument("--audit", type=Path, default=AUDIT)
    parser.add_argument("--step", type=int, default=2, help="Keep every step-th approach frame")
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    if output.exists() or ROOT.resolve() in output.parents:
        parser.error(f"refusing {output}: it exists or is inside the repository")
    audit = json.loads(args.audit.read_text())
    captures, skipped = [], Counter()
    for row in audit["rows"]:
        if row["class"] != "above":
            skipped["something_beneath_the_ground"] += 1
            continue
        run_dir = ROOT / row["capture"]
        report_path, frames_path = run_dir / "report.json", run_dir / "frames.json"
        if not report_path.is_file() or not frames_path.is_file():
            skipped["no_report_or_frames"] += 1
            continue
        report = json.loads(report_path.read_text())
        document = json.loads(frames_path.read_text())
        frames = document["frames"] if isinstance(document, dict) else document
        target = ((report.get("blender_scene") or {}).get("target") or {}).get("id")
        if target != row["target"]:
            skipped["target_differs_from_the_audit"] += 1
            continue
        preview, samples = capture_samples(report, frames, args.step)
        has_preview = (run_dir / "preview_wrist.png").is_file() and (run_dir / "preview_depth.npy").is_file()
        if preview is None or not has_preview:
            skipped["no_preview"] += 1
            continue
        captures.append(
            {
                "capture": row["capture"],
                "target": target,
                "tree": tree_of(target),
                "camera_matrix": (report.get("camera") or {}).get("wrist_intrinsics"),
                "preview": preview,
                "frames": samples,
            }
        )
        print(f"{row['capture']}: preview visible {preview['oracle_visible']}, {len(samples)} frames", flush=True)
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    dirty = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=True,
    )
    per_tree = {
        str(tree): {
            "targets": len({c["target"] for c in captures if c["tree"] == tree}),
            "captures": sum(c["tree"] == tree for c in captures),
            "previews_with_a_visible_oracle_seed": sum(
                c["tree"] == tree and c["preview"]["oracle_visible"] and c["preview"]["inside"] for c in captures
            ),
            "frames": sum(len(c["frames"]) for c in captures if c["tree"] == tree),
        }
        for tree in (0, 1)
    }
    document = {
        "schema_version": SCHEMA_VERSION,
        "tool": "tools/build_branch_finder_index.py",
        "protocol": PROTOCOL,
        "scope": (
            "Wrist images of the recordings with nothing beneath the ground, each with the pixel of the known target "
            "point. Labels are privileged: for training and scoring only."
        ),
        "step": args.step,
        "border_px": BORDER_PX,
        "per_tree": per_tree,
        "skipped": dict(skipped),
        "captures": captures,
        "inputs_sha256": {"ground_audit": hashlib.sha256(args.audit.read_bytes()).hexdigest()},
        "provenance": {"code_revision": head.stdout.strip(), "tracked_tree_clean": dirty.stdout.strip() == ""},
    }
    output.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"per_tree": per_tree, "skipped": dict(skipped)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
