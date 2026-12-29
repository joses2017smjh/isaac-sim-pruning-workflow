#!/usr/bin/env python3
"""Is the branch network the same network in C++ through ONNX Runtime as in PyTorch? And how long does it take?

  export     write the sibling project's checkpoint as an ONNX file (needs PyTorch and its frozen clone)
  reference  run the PyTorch network on a fixed list of recorded previews and keep pictures and outputs in one file
  tiny       write the small model the tests use: the real one's names and planes, and nothing learned
  check      run the C++ library on the same pictures and compare; with --made-up against Python's ONNX Runtime.
             --disturb gives the library red and blue the wrong way round, and that has to be noticed.
  node       send the same pictures to the running ROS 2 node and compare its labels

The two steps are apart because the C++ library runs in the ROS container, which has no PyTorch network in it.

The tolerance was set before the first comparison: every class logit within 1e-3, the same label on at least 99.99% of
the pixels, and the prepared input identical in every bit.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

LARGEST_LOGIT_DIFFERENCE = 1e-3
SMALLEST_SAME_SHARE = 0.9999
INPUT, OUTPUT, STRIDE, PLANES = "image_and_depth", "class_logits", 32, 5


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_input(rgb, depth):
    """The sibling project's ``prepare_input`` and padding in NumPy, for machines that do not have it."""
    rows, cols = rgb.shape[:2]
    out = np.zeros((PLANES, -(-rows // STRIDE) * STRIDE, -(-cols // STRIDE) * STRIDE), np.float32)
    for c, (mean, deviation) in enumerate(zip((0.485, 0.456, 0.406), (0.229, 0.224, 0.225), strict=True)):
        out[c, :rows, :cols] = (rgb[..., c].astype(np.float32) / 255.0 - mean) / deviation
    if depth is not None:
        z = np.asarray(depth, np.float32)
        valid = np.isfinite(z) & (z > 0.05)
        np.divide(1.0, z, out=out[3, :rows, :cols], where=valid)
        out[4, :rows, :cols] = valid
    return out


class Library:
    """The C++ network through its C interface."""

    def __init__(self, path, model, threads):
        self.c = ctypes.CDLL(str(path))
        self.c.branch_net_open.restype = ctypes.c_void_p
        self.c.branch_net_problem.restype = ctypes.c_char_p
        self.handle = ctypes.c_void_p(self.c.branch_net_open(str(model).encode(), threads))
        if not self.handle:
            raise SystemExit(self.c.branch_net_problem().decode())

    @staticmethod
    def _at(array):
        return None if array is None else array.ctypes.data_as(ctypes.c_void_p)

    def _call(self, function, *values):
        if function(*values) != 0:
            raise ValueError(self.c.branch_net_problem().decode())

    def prepare(self, rgb, depth):
        rows, cols = rgb.shape[:2]
        out = np.empty((PLANES, -(-rows // STRIDE) * STRIDE, -(-cols // STRIDE) * STRIDE), np.float32)
        self._call(self.c.branch_net_prepare, self._at(rgb), self._at(depth), rows, cols, self._at(out))
        return out

    def run(self, rgb, depth):
        """``(logits, labels, confidence, milliseconds)``; the time covers the input, the network and the labels."""
        rows, cols = rgb.shape[:2]
        logits = np.empty((PLANES, -(-rows // STRIDE) * STRIDE, -(-cols // STRIDE) * STRIDE), np.float32)
        labels, share = np.empty((rows, cols), np.uint8), np.empty((rows, cols), np.float32)
        start = time.perf_counter()
        self._call(
            self.c.branch_net_run, self.handle, self._at(rgb), self._at(depth), rows, cols, self._at(logits),
            self._at(labels), self._at(share),
        )  # fmt: skip
        return logits, labels, share, 1e3 * (time.perf_counter() - start)


def compare(library, name, rgb, depth, wanted_input, wanted_logits, disturb=False):
    """One picture: the prepared input, the logits, and the labels."""
    rows, cols = rgb.shape[:2]
    if disturb:
        rgb = np.ascontiguousarray(rgb[..., ::-1])
    logits, labels, _, milliseconds = library.run(rgb, depth)
    wanted = wanted_logits[:, :rows, :cols].argmax(0)
    return {
        "picture": name,
        "same_input": bool(np.array_equal(library.prepare(rgb, depth), wanted_input)),
        "largest_logit_difference": float(np.abs(logits - wanted_logits).max()),
        "same_label_share": float((labels == wanted).mean()),
        "wood_share": float((wanted > 0).mean()),
        "ms": milliseconds,
    }


def verdict(rows):
    """Whether every picture is inside the tolerance. No pictures, or none with wood in it, show nothing."""
    return {
        "pictures": len(rows),
        "same_input": all(row["same_input"] for row in rows),
        "largest_logit_difference": max((row["largest_logit_difference"] for row in rows), default=None),
        "smallest_same_label_share": min((row["same_label_share"] for row in rows), default=None),
        "pictures_with_wood": sum(row["wood_share"] > 0 for row in rows),
        "same": bool(rows)
        and any(row["wood_share"] > 0 for row in rows)
        and all(
            row["same_input"]
            and row["largest_logit_difference"] <= LARGEST_LOGIT_DIFFERENCE
            and row["same_label_share"] >= SMALLEST_SAME_SHARE
            for row in rows
        ),
    }


def latency(library, pictures, repeats):
    """Percentiles over every picture ``repeats`` times, after one round that is not counted."""
    took = []
    for number in range(repeats + 1):
        for rgb, depth in pictures:
            milliseconds = library.run(rgb, depth)[3]
            took += [milliseconds] if number else []
    return {
        "runs": len(took),
        **{f"p{q}_ms": round(float(np.percentile(took, q)), 1) for q in (50, 95, 99)},
        "most_ms": round(max(took), 1),
    }


def device():
    lines = Path("/proc/cpuinfo").read_text().splitlines()
    names = {line.split(":")[1].strip() for line in lines if line.startswith("model name")}
    return f"{', '.join(sorted(names)) or platform.processor()} (CPU)"


def made_up_pictures():
    """Two pictures with stripes at two distances and some depth missing: one a multiple of 32, one not."""
    rng = np.random.default_rng(5)
    for rows, cols in ((64, 96), (70, 101)):
        rgb = rng.integers(0, 256, (rows, cols, 3), np.uint8)
        depth = np.where((np.arange(cols) // 8) % 2, 0.4, 1.7) * np.ones((rows, 1))
        depth[rng.random((rows, cols)) < 0.1] = 0.0
        depth[3, 4], depth[5, 6] = np.nan, np.inf
        yield f"made up, {rows} by {cols}", rgb, depth.astype(np.float32)


def export(model, path):
    import torch

    class Labels(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, x):
            out = self.model(x)
            return out["seg"] if isinstance(out, dict) else out

    axes = {name: {2: "rows", 3: "cols"} for name in (INPUT, OUTPUT)}
    torch.onnx.export(
        Labels().eval(), (torch.zeros(1, PLANES, 64, 96),), str(path), input_names=[INPUT], output_names=[OUTPUT],
        opset_version=17, do_constant_folding=True, dynamic_axes=axes, dynamo=False,
    )  # fmt: skip
    print(f"wrote {path}: {Path(path).stat().st_size} bytes, sha256 {sha256(path)}")


def tiny_model():
    """Two convolutions with a halved picture between them, so padding and resizing are in it. Nothing is learned."""
    import torch

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(3)
            self.first = torch.nn.Conv2d(PLANES, 6, 3, stride=2, padding=1)
            self.last = torch.nn.Conv2d(6, PLANES, 3, padding=1)

        def forward(self, x):
            y = torch.relu(self.first(x))
            y = torch.nn.functional.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
            return self.last(y)

    return Tiny()


def load_network(source, checkpoint):
    sys.path.insert(0, str(source))
    from spur_depth.branches import infer

    return infer.load_model(checkpoint, "cpu")


def reference(args):
    """The first preview of every spur of both halves, and four full-size renders the network was tested on."""
    import cv2
    import measure_branch_network as measured
    import torch

    network = load_network(args.network_src, args.checkpoint)
    from spur_depth.branches import model as theirs

    kept, names = {}, []
    listed = [row for half in ("development", "held_out") for row in measured.previews(half, args.runs_root)]
    pictures = [(run, *measured.read_preview(run, args.runs_root)[:2]) for run, _ in measured.one_each(listed)]
    for meta in args.renders:
        about = json.loads(meta.read_text())
        rgb = cv2.cvtColor(cv2.imread(about["rgb"]), cv2.COLOR_BGR2RGB)
        depth = cv2.imread(str(meta).replace(".meta.json", ".depth.png"), cv2.IMREAD_UNCHANGED)
        pictures.append((about["key"], rgb, depth.astype(np.float32) / 1e3))
    for index, (name, rgb, depth) in enumerate(pictures):
        given, _ = theirs.pad_to_multiple(theirs.prepare_input(rgb, depth)[None])
        with torch.no_grad():
            logits = network(given)["seg"][0].numpy()
        names.append(name)
        kept.update({f"rgb_{index}": rgb, f"depth_{index}": depth, f"input_{index}": given[0].numpy()})
        kept[f"logits_{index}"] = logits
    np.savez(args.output, names=np.array(names), checkpoint=sha256(args.checkpoint), torch=torch.__version__, **kept)
    print(f"wrote {args.output}: {len(names)} pictures")


def through_node(args):
    """Every small picture of the reference as messages through the node, one at a time, and its labels back."""
    import subprocess

    import rclpy
    from sensor_msgs.msg import Image

    kept, answers, took, wrong = np.load(args.reference, allow_pickle=False), [], [], []
    command = [str(args.node), "--ros-args", "-p", f"model_path:={args.model}", "-p", f"threads:={args.threads}"]
    rclpy.init()
    process = subprocess.Popen(command)
    node = rclpy.create_node("branch_net_parity")
    send = {name: node.create_publisher(Image, f"/pruning/wrist/{name}", 1) for name in ("image_raw", "depth")}
    node.create_subscription(Image, "/pruning/perception/branch_labels", answers.append, 1)

    def until(done, seconds):
        end = time.monotonic() + seconds
        while not done() and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.01)
        return done()

    try:
        if not until(lambda: all(one.get_subscription_count() for one in send.values()), 30):
            raise SystemExit("the node did not come up")
        until(lambda: node.count_publishers("/pruning/perception/branch_labels"), 30)
        for index, name in enumerate(kept["names"]):
            rgb, depth = kept[f"rgb_{index}"], kept[f"depth_{index}"].astype("<f4")
            if rgb.shape != (320, 480, 3):
                continue
            answers.clear()
            start = time.perf_counter()
            for topic, encoding, array in (("image_raw", "rgb8", rgb), ("depth", "32FC1", depth)):
                one = Image(height=array.shape[0], width=array.shape[1], encoding=encoding, step=array.strides[0])
                one.header.stamp.sec, one.data = index + 1, array.tobytes()
                send[topic].publish(one)
            if not until(lambda: answers, 30):
                raise SystemExit(f"no labels for {name}")
            took.append(1e3 * (time.perf_counter() - start))
            got = np.frombuffer(bytes(answers[0].data), np.uint8).reshape(answers[0].height, answers[0].width)
            wanted = kept[f"logits_{index}"][:, :320, :480].argmax(0)
            if answers[0].header.stamp.sec != index + 1 or (got == wanted).mean() < SMALLEST_SAME_SHARE:
                wrong.append(str(name))
    finally:
        process.terminate()
        process.wait(timeout=20)
        node.destroy_node()
        rclpy.shutdown()
    out = {
        "schema_version": 1,
        "kind": "branch_net_node",
        "model_sha256": sha256(args.model),
        "pictures": len(took),
        "wrong": wrong,
        "round_trip": {
            "device": device(),
            "threads": args.threads,
            **{f"p{q}_ms": round(float(np.percentile(took, q)), 1) for q in (50, 95, 99)},
            "most_ms": round(max(took), 1),
        },
    }
    print(json.dumps(out, indent=1))
    if args.output:
        args.output.write_text(json.dumps(out, indent=1) + "\n")
    return 0 if took and not wrong else 1


def check(args):
    library, rows = Library(args.library, args.model, args.threads), []
    if args.made_up:
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        python = onnxruntime.InferenceSession(str(args.model), options, providers=["CPUExecutionProvider"])
        against = f"Python ONNX Runtime {onnxruntime.__version__}"
        pictures = list(made_up_pictures())
        for name, rgb, depth in pictures:
            given = prepare_input(rgb, depth)
            wanted = python.run([OUTPUT], {INPUT: given[None]})[0][0]
            rows.append(compare(library, name, rgb, depth, given, wanted, args.disturb))
        small = [(rgb, depth) for _, rgb, depth in pictures]
    else:
        kept, small = np.load(args.reference, allow_pickle=False), []
        against = f"PyTorch {kept['torch']}, checkpoint {kept['checkpoint']}"
        for index, name in enumerate(kept["names"]):
            rgb, depth, given, logits = (kept[f"{part}_{index}"] for part in ("rgb", "depth", "input", "logits"))
            rows.append(compare(library, str(name), rgb, depth, given, logits, args.disturb))
            small += [(rgb, depth)] if rgb.shape == (320, 480, 3) else []
    out = {
        "schema_version": 1,
        "kind": "branch_net_parity",
        "against": against,
        "model_sha256": sha256(args.model),
        "tolerance": {"logit": LARGEST_LOGIT_DIFFERENCE, "same_label_share": SMALLEST_SAME_SHARE},
        "verdict": verdict(rows),
    }
    if args.repeats:
        out["latency"] = {
            "device": device(), "threads": args.threads, "picture": list(small[0][0].shape[:2]),
            **latency(library, small, args.repeats),
        }  # fmt: skip
    print(json.dumps({name: out[name] for name in ("against", "verdict", "latency") if name in out}, indent=1))
    if args.output:
        args.output.write_text(json.dumps({**out, "rows": rows}, indent=1) + "\n")
    if args.disturb:
        noticed = not any(
            row["same_input"]
            or row["largest_logit_difference"] <= LARGEST_LOGIT_DIFFERENCE
            or row["same_label_share"] >= SMALLEST_SAME_SHARE
            for row in rows
        )
        print("noticed in every picture, by every measure" if noticed else "NOT noticed everywhere")
        return 0 if noticed else 1
    return 0 if out["verdict"]["same"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="what", required=True)
    for name in ("export", "reference"):
        one = sub.add_parser(name)
        one.add_argument("--network-src", type=Path, required=True)
        one.add_argument("--checkpoint", type=Path, required=True)
        one.add_argument("--output", type=Path, required=True)
    one.add_argument("--runs-root", type=Path, default=ROOT / "artifacts/vision_robustness")
    one.add_argument("--renders", type=Path, nargs="*", default=[], help="meta.json files of the sibling's label cache")
    sub.add_parser("tiny").add_argument("--output", type=Path, required=True)
    two = sub.add_parser("check")
    two.add_argument("--library", type=Path, required=True)
    two.add_argument("--model", type=Path, required=True)
    given = two.add_mutually_exclusive_group(required=True)
    given.add_argument("--reference", type=Path)
    given.add_argument("--made-up", action="store_true")
    two.add_argument("--disturb", action="store_true")
    two.add_argument("--threads", type=int, default=1)
    two.add_argument("--repeats", type=int, default=0, help="Also time every 480 by 320 picture this many times")
    two.add_argument("--output", type=Path)
    three = sub.add_parser("node")
    for name in ("--node", "--model", "--reference"):
        three.add_argument(name, type=Path, required=True)
    three.add_argument("--threads", type=int, default=4)
    three.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.what in ("check", "node"):
        return check(args) if args.what == "check" else through_node(args)
    if args.what == "reference":
        reference(args)
    else:
        export(tiny_model() if args.what == "tiny" else load_network(args.network_src, args.checkpoint), args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
