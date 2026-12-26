#!/usr/bin/env python3
"""Write the jaw-range sensor's readings for one recorded capture, for the CPU rehearsal of the live loop.

``tools/rehearse_ros2_loop.py`` runs inside the SIL container, which has no USD reader, so it cannot build the
sensor itself. This tool runs outside it: it streams the orchard export the way the offline tools do, builds
``isaaclab_pruning.sensors.jaw_range_sensor.JawRangeSensor`` from the capture's own report, and writes the
reading the recorder would have published with each sensor bundle of that capture:

  initial   the preview at t = 0: the tool at its start pose, the jaw drawn open
  frames    one per recorded frame: its measured tool pose, the jaw closure drawn in it and the recorded pose
            of the selected piece

Readings are in metres, as they are published. It writes one new JSON file and changes nothing else. A replay
of recorded poses through the sensor's code; not a simulator run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "tools", ROOT / "source/isaaclab_pruning"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import known_map_planner as kmp  # noqa: E402
import study_mouth_evidence as study  # noqa: E402

from isaaclab_pruning.sensors import jaw_range_sensor as jrs  # noqa: E402

SCHEMA_VERSION = 1


def sensor_for(report, export, names, ground):
    """The sensor the recorder builds for this capture's scene."""
    scene = report["blender_scene"]
    tree = scene.get("target_tree_index", 1 if scene.get("tree_path", "").endswith("Tree1") else 0)
    return jrs.JawRangeSensor.from_export(
        names,
        [export[f"v{i}"] for i in range(len(names))],
        [export[f"t{i}"] for i in range(len(names))],
        translation_w_m=scene["translation_w_m"],
        yaw_degrees=scene["yaw_degrees"],
        target_tree_index=tree,
        target_vertex_ids=scene["target"]["source_component"]["source_vertex_indices"],
        roll_rad=float(scene["visual_proxy_roll_rad"]),
        radius_m=float(scene["target"]["radius_m"]),
        ground=ground,
        target_start_pose_wxyz=report.get("initial_piece_pose_wxyz"),
    )


def capture_readings(sensor, report, frames):
    """``(initial, per_frame)``: the readings the recorder publishes at t = 0 and with each frame."""
    initial = sensor.read(report["initial_tool_pose_wxyz"][0], 0.0, report.get("initial_piece_pose_wxyz"))
    per_frame = []
    for frame in frames:
        progress = frame.get("visual_jaw_closure_progress")
        if progress is None:
            raise ValueError(f"frame {frame.get('index')} does not record the drawn jaw closure")
        piece = frame.get("selected_piece_pose_wxyz")
        per_frame.append(sensor.read(frame["tool_pose_wxyz"], float(progress), piece).as_dict())
    return initial.as_dict(), per_frame


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--capture", type=Path, required=True, help="A recorded capture directory")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    report = json.loads((args.capture / "report.json").read_text(encoding="utf-8"))
    document = json.loads((args.capture / "frames.json").read_text(encoding="utf-8"))
    frames = document["frames"] if isinstance(document, dict) else document
    inputs = {}
    export = kmp.stream_export(kmp.EXPORT_DEFAULT, kmp.ISAAC_PYTHON_DEFAULT, inputs)
    names = [str(name) for name in export["names"]]
    sensor = sensor_for(report, export, names, study.stream_ground())
    initial, per_frame = capture_readings(sensor, report, frames)
    for name in ("report.json", "frames.json"):
        inputs[str(args.capture / name)] = hashlib.sha256((args.capture / name).read_bytes()).hexdigest()
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    result = {
        "schema_version": SCHEMA_VERSION,
        "tool": "tools/export_jaw_readings.py",
        "scope": "The jaw-range sensor's code at one capture's recorded poses; not a simulator run.",
        "capture": str(args.capture),
        "target_id": report["blender_scene"]["target"]["id"],
        "radius_m": sensor.radius_m,
        "initial": initial,
        "frames": per_frame,
        "inputs_sha256": dict(sorted(inputs.items())),
        "git_head": head.stdout.strip(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result) + "\n", encoding="utf-8")
    blocked = sum(any(v >= 0 for v in reading["near_m"]) for reading in per_frame)
    print(json.dumps({"capture": str(args.capture), "frames": len(per_frame), "frames_with_a_return": blocked}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
