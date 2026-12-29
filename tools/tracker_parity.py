#!/usr/bin/env python3
"""The C++ tracker against the Python one: the same recorded frames into both, every answer compared.

Python is the reference. Both use the same OpenCV when this runs in the container of
``ros2/containers/pruning_sil_humble_cv.def``; another OpenCV may round differently.

A frame agrees when both give the same state, reason and check that refused, the same number of points, and numbers
within these tolerances: target 0.01 mm, pixel 0.001, match score and confidence 0.00001. After the first frame that
does not agree a run is not compared further, because the two trackers then hold different points.

  python3 tools/tracker_parity.py --library <install>/lib/libpoint_tracker_c.so --made-up
  python3 tools/tracker_parity.py --library <...> --made-up --sweep    # every changed setting has to be noticed
  python3 tools/tracker_parity.py --node <install>/lib/pruning_tracker_cpp/point_tracker_node --made-up
  python3 tools/tracker_parity.py --library <...> --runs <list.json> --trackers baseline prior_dense_depth \\
      --shard 1/4 --output <part.json>
  python3 tools/tracker_parity.py --node <...> --runs <list.json> > <lines.jsonl>
  python3 tools/tracker_parity.py --join <parts> --node-rows <lines.jsonl> --output docs/evidence/<name>.json
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import itertools
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "source/isaaclab_pruning"))

from isaaclab_pruning.perception.repair_sets import REPAIR_SETS  # noqa: E402
from isaaclab_pruning.perception.tracker_repairs import RepairConfig, RepairedTracker  # noqa: E402
from isaaclab_pruning.perception.visual_servo import VisualServoConfig  # noqa: E402

TARGET_M, PIXEL, SCORE = 1e-5, 1e-3, 1e-5
#: The control cycle: a new picture every 100 ms.
BUDGET_MS = 100.0


class Seen(ctypes.Structure):
    _fields_ = [
        ("state", ctypes.c_char * 48),
        ("reason", ctypes.c_char * 64),
        ("detail", ctypes.c_char * 64),
        ("target_world_m", ctypes.c_double * 3),
        ("pixel", ctypes.c_double * 2),
        ("confidence", ctypes.c_double),
        ("patch_correlation", ctypes.c_double),
        ("milliseconds", ctypes.c_double),
        ("feature_count", ctypes.c_int),
        ("has_target", ctypes.c_int),
        ("requires_reinitialize", ctypes.c_int),
    ]


def settings(config: VisualServoConfig, repairs: RepairConfig):
    """Both Python configurations under the C++ names. Refuses what the C++ tracker does not have."""
    if config.photometric_normalization != "raw" or config.motion_model != "translation":
        raise ValueError("CLAHE and the similarity motion model are not in the C++ tracker")
    out = {name: getattr(config, name) for name in config.__dataclass_fields__}
    out["roi_half_x_px"], out["roi_half_y_px"] = out.pop("roi_half_size_px")
    del out["photometric_normalization"], out["motion_model"]
    out.update({name: getattr(repairs, name) for name in repairs.__dataclass_fields__})
    out["nearest_cluster_depth"] = out.pop("depth_rule") == "nearest_cluster"
    out["jaw_count_and_match"] = out.pop("jaw_rule") == "count_and_match"
    return {name: float(value) for name, value in out.items()}


class CppTracker:
    """The C++ tracker with the Python tracker's two calls."""

    def __init__(self, library, config, repairs, change=()):
        self.lib = ctypes.CDLL(str(library))
        self.lib.pt_create.restype = ctypes.c_void_p
        self.lib.pt_destroy.argtypes = [ctypes.c_void_p]
        named = {**settings(config, repairs), **dict(change)}
        names = (ctypes.c_char_p * len(named))(*[name.encode() for name in named])
        values = (ctypes.c_double * len(named))(*named.values())
        error = ctypes.create_string_buffer(256)
        self.handle = self.lib.pt_create(names, values, len(named), error, 256)
        if not self.handle:
            raise ValueError(error.value.decode())

    def close(self):
        self.lib.pt_destroy(self.handle)

    @staticmethod
    def _arrays(rgb, depth, mask):
        rgb = np.ascontiguousarray(rgb[:, :, :3], np.uint8)
        depth = None if depth is None else np.ascontiguousarray(depth, np.float32).reshape(rgb.shape[:2])
        mask = None if mask is None else np.ascontiguousarray(mask, np.uint8)
        kept = [rgb, depth, mask]
        return kept, [None if one is None else one.ctypes.data_as(ctypes.c_void_p) for one in kept]

    def initialize(self, rgb, pixel, depth=None, mask=None):
        kept, pointers = self._arrays(rgb, depth, mask)
        seen, (u, v) = Seen(), (ctypes.c_float(float(value)) for value in pixel)
        refused = self.lib.pt_initialize(
            ctypes.c_void_p(self.handle), *pointers, *map(ctypes.c_int, rgb.shape[:2]), u, v, ctypes.byref(seen)
        )
        if refused:
            raise ValueError("the C++ tracker refused its first frame")
        return seen

    def update(self, rgb, depth, camera_matrix, world_from_optical, mask=None):
        kept, pointers = self._arrays(rgb, depth, mask)
        flat = [np.ascontiguousarray(one, float).ravel() for one in (camera_matrix, world_from_optical)]
        numbers = [one.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) for one in flat]
        seen, size = Seen(), map(ctypes.c_int, rgb.shape[:2])
        if self.lib.pt_update(ctypes.c_void_p(self.handle), *pointers, *size, *numbers, ctypes.byref(seen)):
            raise ValueError("the C++ tracker refused a frame")
        return seen


def differences(python, cpp):
    """What is not the same in two answers to one frame."""
    out = {}
    words = {
        "state": (python["state"], cpp.state.decode()),
        "reason": (python["reason"] or "", cpp.reason.decode()),
        "detail": (python.get("flow_reason") or python.get("depth_reason") or "", cpp.detail.decode()),
        "points": (python["feature_count"], cpp.feature_count),
    }
    out.update({name: list(pair) for name, pair in words.items() if pair[0] != pair[1]})
    target = python["target_position_world_m"]
    if (target is not None) != bool(cpp.has_target):
        out["target"] = [target, list(cpp.target_world_m) if cpp.has_target else None]
        return out
    numbers = [("pixel", python["pixel_xy"], list(cpp.pixel), PIXEL)]
    if target is not None:
        numbers.append(("target", target, list(cpp.target_world_m), TARGET_M))
        numbers.append(("confidence", [python["confidence"]], [cpp.confidence], SCORE))
        numbers.append(("match", [python["patch_correlation"]], [cpp.patch_correlation], SCORE))
    for name, ours, theirs, tolerance in numbers:
        if ours is not None and np.abs(np.subtract(ours, theirs)).max() > tolerance:
            out[name] = [list(map(float, ours)), list(map(float, theirs))]
    return out


def distances(python, cpp):
    if not cpp.has_target or python["target_position_world_m"] is None:
        return None
    target = np.linalg.norm(np.subtract(python["target_position_world_m"], list(cpp.target_world_m)))
    pixel = np.abs(np.subtract(python["pixel_xy"], list(cpp.pixel))).max()
    return [float(target), float(pixel), abs(python["patch_correlation"] - cpp.patch_correlation)]


def compare(views, seed, camera, library, config, repairs, change=()):
    """One recording through both trackers. ``change`` gives the C++ one other settings, to see that it is noticed."""
    ours, theirs = RepairedTracker(config, repairs), CppTracker(library, config, repairs, change)
    out = {"frames": 0, "differs_at": None, "difference": None, "states": {}, "largest": [0.0, 0.0, 0.0]}
    python_ms, cpp_ms = [], []
    try:
        first = views[0]
        started = ours.initialize(first["rgb"], seed, first["depth"], exclusion_mask=first["mask"])
        off = differences(started, theirs.initialize(first["rgb"], seed, first["depth"], first["mask"]))
        if off:
            return {**out, "differs_at": -1, "difference": off, "python_ms": [], "cpp_ms": []}
        for index, view in enumerate(views):
            frame = view["rgb"], view["depth"], camera, view["transform"], view["mask"]
            clock = time.perf_counter()
            python = ours.update(*frame)
            python_ms.append(1e3 * (time.perf_counter() - clock))
            cpp = theirs.update(*frame)
            cpp_ms.append(cpp.milliseconds)
            out["frames"] += 1
            out["states"][python["state"]] = out["states"].get(python["state"], 0) + 1
            off = differences(python, cpp)
            if off:
                out.update(differs_at=index - 1, difference=off)
                break
            far = distances(python, cpp)
            if far:
                out["largest"] = [max(pair) for pair in zip(out["largest"], far)]
    finally:
        theirs.close()
    return {**out, "python_ms": python_ms, "cpp_ms": cpp_ms}


def quaternion(rotation):
    """A rotation matrix as (w, x, y, z), from its largest component so that nothing is divided by a small number."""
    m = np.asarray(rotation, float)
    squares = np.array([1 + m[0, 0] + m[1, 1] + m[2, 2], *(1 + 2 * m[i, i] - np.trace(m) for i in range(3))]) / 4
    big = int(np.argmax(squares))
    a = m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]
    b = m[1, 2] + m[2, 1], m[0, 2] + m[2, 0], m[0, 1] + m[1, 0]
    four = [
        (4 * squares[0], *a),
        (a[0], 4 * squares[1], b[2], b[1]),
        (a[1], b[2], 4 * squares[2], b[0]),
        (a[2], b[1], b[0], 4 * squares[3]),
    ][big]
    return np.asarray(four) / (4 * np.sqrt(squares[big]))


def rotation(four):
    """The rotation matrix of (w, x, y, z), computed as the node does it."""
    w, x, y, z = np.asarray(four, float) / np.sqrt(np.square(four).sum())
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def through_the_node(views, seed, camera, executable, config, repairs, log):
    """The same frames as ROS messages through the running node, against the Python tracker. The node has no mask.

    Python gets the pose as the message carries it. A recorded matrix is off a pure rotation by some 1e-7, which a
    quaternion cannot carry, and on tree0 11607 that alone moves one frame's target by 0.16 mm."""
    import subprocess

    import rclpy
    from geometry_msgs.msg import PoseStamped
    from pruning_sil_msgs.msg import TargetEstimate
    from sensor_msgs.msg import CameraInfo, Image

    tracker = RepairedTracker(config, repairs)
    tracker.initialize(views[0]["rgb"], seed, views[0]["depth"])
    parameters = {f"tracker.{name}": value for name, value in settings(config, repairs).items()}
    parameters.update(seed_pixel=list(map(float, seed)), target_axis=[0.0, 1.0, 0.0], target_id="spur_1")
    parameters["target_radius_m"] = 0.005
    command = [str(executable), "--ros-args"]
    for name, value in parameters.items():
        command += ["-p", f"{name}:={value}"]
    rclpy.init()
    node, answers = rclpy.create_node("tracker_parity"), {}
    topics = {"image_raw": Image, "depth": Image, "camera_info": CameraInfo, "camera_pose": PoseStamped}
    send = {name: node.create_publisher(kind, f"/pruning/wrist/{name}", 10) for name, kind in topics.items()}

    def heard(message):
        answers[message.observation_stamp.sec * 10**9 + message.observation_stamp.nanosec] = message

    node.create_subscription(TargetEstimate, "/pruning/perception/target_cpp", heard, 10)
    out = {"frames": 0, "differs_at": None, "difference": None, "states": {}}

    def wait(done, seconds):
        end = time.monotonic() + seconds
        while not done() and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.05)
        return done()

    with open(log, "w") as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        try:
            ready = wait(lambda: all(one.get_subscription_count() for one in send.values()), 20)
            if not ready or not wait(lambda: node.count_publishers("/pruning/perception/target_cpp"), 20):
                raise SystemExit(f"the node did not come up; see {log}")
            for index, view in enumerate(views):
                turn = quaternion(view["transform"][:3, :3])
                carried = np.array(view["transform"], float)
                carried[:3, :3] = rotation(turn)
                python = tracker.update(view["rgb"], view["depth"], camera, carried)
                stamp = 1_000_000_000 + index * 100_000_000
                header = {"sec": stamp // 10**9, "nanosec": stamp % 10**9}
                messages = {
                    "image_raw": Image(),
                    "depth": Image(),
                    "camera_info": CameraInfo(),
                    "camera_pose": PoseStamped(),
                }
                pictures = ("image_raw", "rgb8", np.asarray(view["rgb"], np.uint8)[:, :, :3])
                depths = ("depth", "32FC1", np.asarray(view["depth"], "<f4").reshape(view["rgb"].shape[:2]))
                for name, encoding, array in (pictures, depths):
                    array, one = np.ascontiguousarray(array), messages[name]
                    one.height, one.width = array.shape[:2]
                    one.encoding, one.step, one.data = encoding, array.strides[0], array.tobytes()
                messages["camera_info"].k = [float(value) for value in np.ravel(camera)]
                pose = messages["camera_pose"].pose
                pose.position.x, pose.position.y, pose.position.z = map(float, view["transform"][:3, 3])
                q = pose.orientation
                q.w, q.x, q.y, q.z = map(float, turn)
                for name, one in messages.items():
                    one.header.stamp.sec, one.header.stamp.nanosec = header["sec"], header["nanosec"]
                    one.header.frame_id = "world" if name == "camera_pose" else "wrist"
                    send[name].publish(one)
                if not wait(lambda stamp=stamp: stamp in answers, 5):
                    out.update(differs_at=index - 1, difference="no answer")
                    break
                seen, target = answers[stamp], python["target_position_world_m"]
                out["frames"] += 1
                out["states"][python["state"]] = out["states"].get(python["state"], 0) + 1
                same = seen.tracker_state == python["state"] and seen.vision_valid == (target is not None)
                if same and target is not None:
                    at = seen.position.x, seen.position.y, seen.position.z
                    same = np.abs(np.subtract(target, at)).max() <= TARGET_M
                if not same:
                    out.update(differs_at=index - 1, difference=[python["state"], target, str(seen)])
                    break
        finally:
            process.terminate()
            process.wait(timeout=10)
            node.destroy_node()
            rclpy.shutdown()
    said = [line for line in Path(log).read_text().splitlines() if "measured" in line]
    return {**out, "node_says": said[-1].split("]: ")[-1] if said else None}


# One clearly different value for every setting, for --sweep. Each has to change some answer on the made-up scenes.
CHANGES = {
    "roi_half_x_px": 10,
    "roi_half_y_px": 18,
    "max_features": 20,
    "min_features": 75,
    "feature_quality_level": 0.1,
    "replenish_features": 0,
    "max_roundtrip_error_px": 0.01,
    "max_lk_error": 1.0,
    "max_flow_residual_px": 0.02,
    "min_patch_std": 200,
    "min_patch_correlation": 0.99,
    "min_confidence": 0.99,
    "depth_radius_px": 3,
    "min_depth_valid_fraction": 0.3,
    "min_depth_m": 0.29,
    "max_depth_m": 0.29,
    "max_depth_spread_m": 0.0005,
    "max_world_jump_m": 0.0001,
    "min_unmasked_patch_elements": 169,
    "motion_prior": 0,
    "lk_window_px": 17,
    "dense_points": 0,
    "dense_spacing_px": 5,
    "nearest_cluster_depth": 0,
    "cluster_radius_px": 4,
    "cluster_gap_m": 0.0002,
    "pixel_centre": 0.5,
    "jaw_count_and_match": 0,
    "jaw_match_min_elements": 160,
    "jaw_match_min_correlation": 0.999,
    "exclude_jaw_pixels": 1,
}


def made_up(hard=False):
    """A camera sliding past a speckled wall, with the robot's own pixels coming in from the left at the end.

    ``hard`` slopes the wall, puts a twig before it and holes into the depth, and slowly changes the speckle."""
    import cv2

    rng = np.random.default_rng(4)

    def speckle():
        coarse = cv2.resize(rng.uniform(0, 255, (60, 90)).astype(np.float32), (900, 600), interpolation=cv2.INTER_CUBIC)
        return cv2.GaussianBlur(coarse, (0, 0), 2)

    texture = speckle()
    other = speckle() if hard else texture
    camera, views = np.array([[400.0, 0, 120], [0, 400.0, 80], [0, 0, 1]]), []
    for index in range(12):
        shift = 0.0021 * index
        grid = np.float32([[1, 0, 200 + 400 * shift / 0.3], [0, 1, 200 + 0.7 * index]])
        mixed = texture + (other - texture) * (0.08 * index)
        grey = cv2.warpAffine(mixed, grid, (240, 160), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        pose, mask = np.eye(4), np.zeros((160, 240), bool)
        pose[:2, 3] = shift, 0.7 * index * 0.3 / 400
        depth = np.full((160, 240), 0.3, np.float32)
        grey = grey + rng.normal(0, 3, grey.shape)
        if hard:
            depth += (np.arange(240, dtype=np.float32) - 120) * 0.0004
            depth[:, 126 - 3 * index : 129 - 3 * index] = 0.27  # a twig in front, a few pixels beside the point
            depth[rng.random(depth.shape) < 0.3] = 0
        depth[:, 150 - 3 * index :] = 1.4  # far ground beside the branch, nearer to the point in every frame
        mask[:, : {8: 88, 9: 93, 10: 93, 11: 120}.get(index, 0)] = True  # none of the patch, two columns, five, all
        depth[mask] = 0.22  # the robot's jaw is nearer than the wall
        rgb = np.repeat(np.clip(grey, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
        views.append({"rgb": rgb, "depth": depth, "transform": pose, "mask": mask})
    return views, (122.0, 80.0), camera


def summary(rows):
    """The whole comparison in a few numbers. Times leave out each run's first frame."""
    out = {}
    for name in sorted({key for row in rows for key in row["trackers"]}):
        mine = [row["trackers"][name] for row in rows if name in row["trackers"]]
        times = {side: np.concatenate([one[side][1:] for one in mine if one[side]]) for side in ("python_ms", "cpp_ms")}
        states = {}
        for one in mine:
            for state, count in one["states"].items():
                states[state] = states.get(state, 0) + count
        out[name] = {
            "runs": len(mine),
            "frames": sum(one["frames"] for one in mine),
            "runs_that_differ": sum(one["differs_at"] is not None for one in mine),
            "states": states,
            "largest_target_m": max(one["largest"][0] for one in mine),
            "largest_pixel": max(one["largest"][1] for one in mine),
            "largest_match": max(one["largest"][2] for one in mine),
            **{
                side: {f"p{q}": float(np.percentile(values, q)) for q in (50, 95, 99)} | {"max": float(values.max())}
                for side, values in times.items()
            },
        }
    return out


def sources():
    package, python = ROOT / "ros2/pruning_tracker_cpp", ROOT / "source/isaaclab_pruning/isaaclab_pruning/perception"
    ours = [python / "visual_servo.py", python / "tracker_repairs.py", Path(__file__).resolve()]
    return ours + sorted([*package.glob("src/*.cpp"), *package.glob("include/*/*.hpp"), package / "CMakeLists.txt"])


def cpu():
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--node", type=Path, help="compare the running ROS node instead of the library")
    parser.add_argument("--log", type=Path, default=Path("/tmp/point_tracker_node.log"))
    parser.add_argument("--made-up", action="store_true", help="a small made-up scene; needs no recording")
    parser.add_argument("--sweep", action="store_true", help="change every C++ setting in turn; each has to be noticed")
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--trackers", nargs="+", default=["baseline", "prior_dense_depth"])
    parser.add_argument("--combined", type=Path, help="A JSON file {options, repairs} to compare as 'combined'")
    parser.add_argument("--shard", default="1/1")
    parser.add_argument("--join", type=Path, nargs="+")
    parser.add_argument("--node-rows", type=Path, nargs="+", default=[], help="with --join: what --node --runs printed")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.join:
        parts = [json.loads(path.read_text()) for path in args.join]
        rows = [row for part in parts for row in part["rows"]]
        if len({row["run"] for row in rows}) != len(rows):
            raise SystemExit("a run is in two parts")
        differ = [
            {"run": row["run"], "tracker": name, "frame": one["differs_at"], "difference": one["difference"]}
            for row in rows
            for name, one in row["trackers"].items()
            if one["differs_at"] is not None
        ]
        head = {key: parts[0][key] for key in ("schema_version", "kind", "tolerances", "opencv", "numpy")}
        head.update(cpu=sorted({part["cpu"] for part in parts}), skipped=sum((p["skipped"] for p in parts), []))
        document = {**head, "summary": summary(rows), "budget_ms": BUDGET_MS, "differ": differ}
        node = [json.loads(line) for path in args.node_rows for line in path.read_text().splitlines()]
        differ += [row for row in node if row["differs_at"] is not None]
        document["node"] = {
            "runs": len({row["run"] for row in node}),
            "comparisons": len(node),
            "frames": sum(row["frames"] for row in node),
            "that_differ": sum(row["differs_at"] is not None for row in node),
            "rows": sorted(node, key=lambda row: (row["run"], row["tracker"])),
        }
        document["source_sha256"] = {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources()
        }
        document["runs"] = sorted(row["run"] for row in rows)
        args.output.write_text(json.dumps(document, indent=1) + "\n")
        print(
            json.dumps(
                {key: value for key, value in document.items() if key not in ("runs", "skipped", "node")}, indent=1
            )
        )
        print({key: value for key, value in document["node"].items() if key != "rows"})
        return bool(differ)

    import cv2

    cv2.setNumThreads(1)
    if args.made_up:
        config = VisualServoConfig(feature_quality_level=0.005, depth_radius_px=1, replenish_features=True)
        repaired = RepairConfig(True, 15, True, depth_rule="nearest_cluster", pixel_centre=0.5)
        jaw = RepairConfig(True, 15, True, 4, "nearest_cluster", 2, 0.01, 0.5, "count_and_match", 30, 0.86)
        cases = {"default": RepairConfig(), "repaired": repaired}
        if not args.node:  # the node is given no mask
            cases.update({"with the jaw rule": jaw, "live_v1": REPAIR_SETS["live_v1"]})
        scenes = {"plain": made_up(), "hard": made_up(hard=True)}

        def differing(change=(), say=True):
            """How many of the comparisons differ."""
            count = 0
            for (scene, tape), (name, repairs) in itertools.product(scenes.items(), cases.items()):
                if args.node:
                    one = through_the_node(*tape, args.node, config, repairs, args.log)
                    print(one["node_says"])
                else:
                    one = compare(*tape, args.library, config, repairs, change)
                count += one["differs_at"] is not None
                if say:
                    said = f"DIFFERS at {one['differs_at']}: {one['difference']}"
                    said = "same" if one["differs_at"] is None else said
                    print(f"{scene}, {name}: {one['frames']} frames {one['states']}: {said}")
            return count

        if args.sweep:
            counts = {name: differing([(name, float(value))], say=False) for name, value in CHANGES.items()}
            missed = [name for name, count in counts.items() if not count]
            print(json.dumps(counts))
            print(f"{len(counts) - len(missed)} of {len(counts)} changed settings are noticed; not noticed: {missed}")
            return bool(missed)
        return bool(differing())

    import tracking_benchmark as benchmark

    if args.combined:
        chosen = json.loads(args.combined.read_text())
        benchmark.CANDIDATES["combined"] = (chosen["options"], chosen["repairs"])
        args.trackers = [*args.trackers, "combined"]

    def tracker_of(tape, name):
        """The recorded run's own settings with the named tracker's; CLAHE and the similarity model are left out."""
        options, repairs = benchmark.CANDIDATES[name]
        plain = {"motion_model": "translation", "photometric_normalization": "raw"}
        return benchmark.tracker_config(tape["report"], {**options, **plain}), RepairConfig(**repairs)

    if args.node:  # one line of JSON per comparison, on the standard output
        rows = []
        for run in json.loads(args.runs.read_text()):
            tape = benchmark.recording(run)
            pose = tape["views"], tape["seed"], tape["camera"], args.node
            for name in args.trackers:
                rows.append({"run": run, "tracker": name, **through_the_node(*pose, *tracker_of(tape, name), args.log)})
                print(json.dumps(rows[-1]), flush=True)
        return any(row["differs_at"] is not None for row in rows)
    k, n = (int(part) for part in args.shard.split("/"))
    rows, skipped = [], []
    for run in json.loads(args.runs.read_text())[k - 1 :: n]:
        tape = benchmark.recording(run)
        if tape is None:
            skipped.append(run)
            continue
        row = {"run": run, "trackers": {}}
        for name in args.trackers:
            pose = tape["views"], tape["seed"], tape["camera"]
            row["trackers"][name] = compare(*pose, args.library, *tracker_of(tape, name))
        rows.append(row)
        print(run, {name: one["differs_at"] for name, one in row["trackers"].items()}, file=sys.stderr, flush=True)
    document = {
        "schema_version": 1,
        "kind": "tracker_parity",
        "tolerances": {"target_m": TARGET_M, "pixel": PIXEL, "score": SCORE},
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "cpu": cpu(),
        "skipped": skipped,
        "rows": rows,
    }
    args.output.write_text(json.dumps(document) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
