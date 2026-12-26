#!/usr/bin/env python3
"""Compare the simulated jaw-range sensor with the offline cast at every recorded pose. CPU only.

``isaaclab_pruning.sensors.jaw_range_sensor`` is what the recorder runs in a live loop: a numpy caster in double
precision. The readings the gate's jaw rule was designed and scored on came from ``tools/cast_jaw_beams.py``,
which casts with Open3D in single precision. This tool reads one or more of that tool's sidecars
(``jaw_beams.jsonl.gz``), rebuilds each capture's scene from its report, asks the sensor for the reading at every
pose the sidecar holds (each recorded cycle, the same cycle with the tool 20 mm short, and the displaced poses at
the first ready cycle), and reports how far the two are apart:

  sides            beam sides compared (two per beam)
  identical        sides with the same 0.1 mm value
  hit_or_miss      sides where one caster sees an obstruction and the other does not
  max_abs_diff_mm  largest difference where both see one
  verdict_flips    readings whose accept or refuse answer under the gate's rule differs, at 6 and at 8 mm

With ``--loader`` it also runs ``read_export_meshes`` under the simulator's Python and checks that it returns the
arrays the offline tools stream (same names, same bytes).

It writes one new JSON file and changes nothing else. A measurement of the sensor's code, not a simulator run.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "tools", ROOT / "source/isaaclab_pruning"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import cast_jaw_beams as cjb  # noqa: E402
import export_gate_parity as egp  # noqa: E402
import known_map_planner as kmp  # noqa: E402
import study_mouth_evidence as study  # noqa: E402
from gate_replay import ranges_m  # noqa: E402

from isaaclab_pruning.sensors import jaw_beam_grid as jbg  # noqa: E402
from isaaclab_pruning.sensors import jaw_range_sensor as jrs  # noqa: E402
from isaaclab_pruning.task import jaw_reading as rule  # noqa: E402

SCHEMA_VERSION = 1
LIMITS_M = (0.006, 0.008)
EXAMPLES = 40

_LOADER_HELPER = r"""
import hashlib, json, sys
import numpy as np
sys.path.insert(0, sys.argv[2])
from isaaclab_pruning.sensors.jaw_range_sensor import read_export_meshes
names, vertices, triangles, ground = read_export_meshes(sys.argv[1])
digest = lambda a, kind: hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=kind)).tobytes()).hexdigest()
print(sys.argv[3] + json.dumps({
    "names": names,
    "vertices": [digest(v, np.float64) for v in vertices],
    "triangles": [digest(t, np.int64) for t in triangles],
    "ground": [digest(ground[0], np.float64), digest(ground[1], np.int64)],
}))
"""


def digest(array, kind):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(array, dtype=kind)).tobytes()).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_loader(export, names, ground, isaac_python):
    """Whether ``read_export_meshes`` under the simulator's Python returns the streamed arrays."""
    marker = "@@JAW_SENSOR_LOADER@@"
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    done = subprocess.run(
        [isaac_python, "-c", _LOADER_HELPER, str(kmp.EXPORT_DEFAULT), str(ROOT / "source/isaaclab_pruning"), marker],
        capture_output=True,
        env=env,
        timeout=3600,
        text=True,
    )
    lines = [line for line in done.stdout.splitlines() if line.startswith(marker)]
    if done.returncode != 0 or not lines:
        return {"ran": False, "returncode": done.returncode, "stderr_tail": done.stderr[-600:]}
    got = json.loads(lines[-1][len(marker) :])
    same_names = got["names"] == names
    same_vertices = got["vertices"] == [digest(export[f"v{i}"], np.float64) for i in range(len(names))]
    same_triangles = got["triangles"] == [digest(export[f"t{i}"], np.int64) for i in range(len(names))]
    same_ground = got["ground"] == [digest(ground[0], np.float64), digest(ground[1], np.int64)]
    return {
        "ran": True,
        "python": isaac_python,
        "meshes": len(got["names"]),
        "same_names": same_names,
        "same_vertices": same_vertices,
        "same_triangles": same_triangles,
        "same_ground": same_ground,
        "ok": same_names and same_vertices and same_triangles and same_ground,
    }


def build_sensor(export, names, ground, report):
    b = report["blender_scene"]
    tree = b.get("target_tree_index", 1 if b.get("tree_path", "").endswith("Tree1") else 0)
    return jrs.JawRangeSensor.from_export(
        names,
        [export[f"v{i}"] for i in range(len(names))],
        [export[f"t{i}"] for i in range(len(names))],
        translation_w_m=b["translation_w_m"],
        yaw_degrees=b["yaw_degrees"],
        target_tree_index=tree,
        target_vertex_ids=b["target"]["source_component"]["source_vertex_indices"],
        roll_rad=float(b["visual_proxy_roll_rad"]),
        radius_m=float(b["target"]["radius_m"]),
        ground=ground,
    )


def sensor_key(report):
    """What one sensor is good for: the placed scene and target, and the jaw's own roll and the spur's radius.

    ``cast_jaw_beams.scene_key`` alone is not enough. The offline tool passes the roll and the radius with every
    cast, but the sensor is built with them, and captures of one spur differ in both (the camera mount decides
    the roll). Sharing a sensor across such captures reads the wrong beams."""
    scene = report["blender_scene"]
    return (*cjb.scene_key(report), float(scene["visual_proxy_roll_rad"]), float(scene["target"]["radius_m"]))


def shifted(pose, roll, offset_jaw):
    """The tool pose translated by an offset given in the jaw frame, as ``study.Rig.shifted`` does."""
    out = np.asarray(pose, dtype=float).copy()
    out[:3] += jbg.jaw_rotation(pose, roll) @ np.asarray(offset_jaw, dtype=float)
    return out


class Tally:
    def __init__(self):
        self.readings = self.sides = self.identical = self.hit_or_miss = 0
        self.within_tenth = self.larger = 0
        self.max_abs = 0.0
        self.gap_mismatch = 0
        self.flips = {limit: 0 for limit in LIMITS_M}
        self.accepts = {limit: [0, 0] for limit in LIMITS_M}  # offline, sensor
        self.examples = []

    def add(self, label, where, gap_mm, stored, mine_gap_mm, mine, radius_m):
        self.readings += 1
        if mine_gap_mm != gap_mm:
            self.gap_mismatch += 1
        differs = []
        for beam, (old, new) in enumerate(zip(stored, mine)):
            for side, (a, b) in enumerate(zip(old, new)):
                self.sides += 1
                if a == b:
                    self.identical += 1
                elif (a < 0) != (b < 0):
                    self.hit_or_miss += 1
                    differs.append([beam, side, a, b])
                else:
                    gap = abs(a - b)
                    self.max_abs = max(self.max_abs, gap)
                    if gap <= 0.1 + 1e-9:
                        self.within_tenth += 1
                    else:
                        self.larger += 1
                    differs.append([beam, side, a, b])
        flipped = []
        for limit in LIMITS_M:
            config = rule.JawReadingConfig(centre_max_m=limit)
            offline = rule.accepts(ranges_m({"gap_mm": gap_mm, "ranges": stored}), radius_m, config)
            sensor = rule.accepts(ranges_m({"gap_mm": mine_gap_mm, "ranges": mine}), radius_m, config)
            self.accepts[limit][0] += offline
            self.accepts[limit][1] += sensor
            if offline != sensor:
                self.flips[limit] += 1
                flipped.append({"limit_mm": 1000 * limit, "offline": offline, "sensor": sensor})
        if (differs or flipped) and (len(self.examples) < EXAMPLES or flipped):
            self.examples.append({"capture": label, "where": where, "sides": differs[:6], "flips": flipped})

    def document(self):
        return {
            "readings": self.readings,
            "sides": self.sides,
            "identical": self.identical,
            "differ_by_at_most_0_1_mm": self.within_tenth,
            "differ_by_more": self.larger,
            "hit_or_miss": self.hit_or_miss,
            "max_abs_diff_mm": round(self.max_abs, 4),
            "gap_mismatch": self.gap_mismatch,
            "accepted": {
                f"{1000 * limit:g}mm": {"offline": pair[0], "sensor": pair[1]} for limit, pair in self.accepts.items()
            },
            "verdict_flips": {f"{1000 * limit:g}mm": count for limit, count in self.flips.items()},
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--beams", nargs="+", type=Path, required=True, help="jaw_beams.jsonl.gz sidecars")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file")
    parser.add_argument("--loader", action="store_true", help="Also check read_export_meshes under Isaac's Python")
    parser.add_argument("--only", nargs="*", help="Limit to captures whose path contains one of these strings")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    t0 = time.time()
    inputs = {}
    export = kmp.stream_export(kmp.EXPORT_DEFAULT, kmp.ISAAC_PYTHON_DEFAULT, inputs)
    names = [str(name) for name in export["names"]]
    ground = study.stream_ground()
    loader = check_loader(export, names, ground, kmp.ISAAC_PYTHON_DEFAULT) if args.loader else None
    print(f"export streamed in {time.time() - t0:.0f} s; loader {loader}", flush=True)

    sensors, groups = {}, {"cycle": Tally(), "tool_20mm_short": Tally(), "displaced_at_first_ready": Tally()}
    captures, cast_seconds, casts = [], 0.0, 0
    triangles = None
    back = np.array([0.0, 0.0, -cjb.BACKOFF_M])
    for sidecar in args.beams:
        inputs[str(sidecar)] = sha256(sidecar)
        with gzip.open(sidecar, "rt", encoding="utf-8") as stream:
            for line in stream:
                stored = json.loads(line)
                label = stored["capture"]
                if args.only and not any(part in label for part in args.only):
                    continue
                directory = ROOT / label
                report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
                document = json.loads((directory / "frames.json").read_text(encoding="utf-8"))
                frames = document["frames"] if isinstance(document, dict) else document
                records, _, _ = egp.capture_cycles(directory)
                if [record["index"] for record in records] != stored["index"]:
                    raise RuntimeError(f"{label}: the sidecar and the capture do not hold the same cycles")
                key = sensor_key(report)
                if key not in sensors:
                    sensors[key] = build_sensor(export, names, ground, report)
                sensor = sensors[key]
                triangles = triangles or {"static": len(sensor.static), "target_of_first_scene": len(sensor.target)}
                roll, radius = sensor.roll_rad, sensor.radius_m
                first_ready_pose = None
                before = {name: tally.readings for name, tally in groups.items()}

                def compare(group, where, gap_stored, ranges_stored, reading, label=label, radius=radius):
                    groups[group].add(label, where, gap_stored, ranges_stored, *reading, radius)

                for i, (record, frame) in enumerate(zip(records, frames)):
                    pose = frame["tool_pose_wxyz"]
                    progress = frame.get("visual_jaw_closure_progress")
                    progress = float(record["proposal"]["closure_progress"] if progress is None else progress)
                    gap_stored = stored["gap_mm"][i]
                    started = time.perf_counter()
                    reading = sensor.read_mm(pose, progress)
                    cast_seconds += time.perf_counter() - started
                    casts += 1
                    compare("cycle", record["index"], gap_stored, stored["ranges"][i], reading)
                    short = sensor.read_mm(shifted(pose, roll, back), progress)
                    compare("tool_20mm_short", record["index"], gap_stored, stored["back_ranges"][i], short)
                    if first_ready_pose is None and record["index"] == stored["first_ready"]:
                        first_ready_pose = (pose, progress, gap_stored)
                if first_ready_pose is not None:
                    pose, progress, gap_stored = first_ready_pose
                    for row in stored["displaced_at_first_ready"]:
                        vector = np.zeros(3)
                        vector[study.AXES.index(row["axis"])] = row["offset_mm"] / 1000.0
                        moved = sensor.read_mm(shifted(pose, roll, vector), progress)
                        where = f"{row['axis']} {row['offset_mm']}"
                        compare("displaced_at_first_ready", where, gap_stored, row["ranges"], moved)
                captures.append({"capture": label, **{name: groups[name].readings - before[name] for name in groups}})
                print(f"{label}: {captures[-1]}", flush=True)

    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    dirty = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=True,
    )
    result = {
        "schema_version": SCHEMA_VERSION,
        "tool": "tools/check_jaw_range_sensor.py",
        "scope": (
            "The simulated jaw-range sensor's numpy caster against the offline Open3D cast at recorded poses. "
            "A check of code on recorded geometry; not a simulator run."
        ),
        "captures": len(captures),
        "sensors_built": len(sensors),
        "triangles": triangles,
        "groups": {name: tally.document() for name, tally in groups.items()},
        "examples": {name: tally.examples for name, tally in groups.items()},
        "loader": loader,
        "sensor_read_ms_mean": round(1000 * cast_seconds / max(casts, 1), 3),
        "per_capture": captures,
        "inputs_sha256": dict(sorted(inputs.items())),
        "provenance": {
            "git_head": head.stdout.strip(),
            "tracked_tree_clean": dirty.stdout.strip() == "",
            "host": socket.gethostname(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "elapsed_s": round(time.time() - t0, 1),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"groups": result["groups"], "loader": loader}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
