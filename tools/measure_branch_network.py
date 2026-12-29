#!/usr/bin/env python3
"""Run the branch network of the sibling depth project on recorded wrist previews and score what it finds. CPU only.

Protocol: docs/EVAL_PROTOCOL_BRANCH_NETWORK_2026-12-28.md. The network (BranchNet, spur-depth-service) labels every
pixel, and its own code turns the labels and the depth into parts with an axis and a radius. It was trained on renders
of other trees, taken from 1 to 4 m. Here it sees a spur from 0.4 m, and nothing is trained.

Two readings of every preview:
  nearest  the part whose axis comes closest to the true centre of the spur. It is chosen with the truth, so it only
           says whether the spur is in what the network found, and how well its axis and radius fit.
  picked   what could be used: of the parts labelled spur, the one nearest to where the target usually is in the image.
           Its middle is the seed, and it is a hit by the branch finder's own rule (8 mm between surface points).

  run     predict and measure the previews of one half (splits with --shard i/n)
  choose  join development parts and pick the way of feeding the image
  judge   join held-back parts and give the registered numbers
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "source/isaaclab_pruning")]

from isaaclab_pruning.perception import branch_finder as bf  # noqa: E402

RUNS = ROOT / "artifacts/vision_robustness"
SPLIT = ROOT / "docs/evidence/tracking_benchmark_split_2026-12-28.json"
#: The settings the depth project froze for every one of its own test scores.
ASSEMBLY = {
    "orphan_cost": 1.2,
    "junction_bonus": 0.0,
    "depth_percentile": 50.0,
    "cut_axis": "fit",
    "cut_fit_lo_m": 0.03,
    "cut_fit_hi_m": 0.15,
}
#: Focal length of the camera the network was trained with, in pixels.
TRAINING_FOCAL_PX = 1493.3333740234375
SCALES = (0.35, 0.5, 0.7, 1.0, 1.4, 2.0)
#: What the network is given as depth: the true one, the one the training camera would have for this picture, or none.
DEPTHS = ("true", "as_trained", "none")
UNCHANGED = (1.0, "true")
FOUND_M = bf.HIT_TOLERANCE_M
#: The jaw has to close within this angle of square to the spur (the cut gate's own limit).
SQUARE_DEG = 15.0
TRUNK, SPUR = 1, 4
CLOSED_LOOP_BAR = 0.8
WINDOW_SIGMAS = 2.0


def previews(half, root=RUNS):
    """Every recorded preview of one half of the tracker benchmark whose target the recorder found visible."""
    halves = {name: row["half"] for name, row in json.loads(SPLIT.read_text())["spurs"].items()}
    out = []
    for path in sorted(Path(root).glob("*/run_*/report.json")):
        run = path.parent
        if not (run / "preview_wrist.png").is_file() or not (run / "preview_depth.npy").is_file():
            continue
        report = json.loads(path.read_text())
        begun = report.get("vision_initialization") or {}
        target = (report.get("blender_scene") or {}).get("target") or {}
        if halves.get(target.get("id")) != half or not (begun.get("visibility") or {}).get("visible"):
            continue
        out.append((f"{run.parent.name}/{run.name}", target["id"]))
    return out


def one_each(rows):
    """The first preview of every spur, by name."""
    first = {}
    for run, spur in rows:
        first.setdefault(spur, run)
    return [(run, spur) for spur, run in sorted(first.items())]


def fed_depth(depth, kind, scale, focal_px):
    """The depth the network is given. ``as_trained`` is the distance at which the training camera sees this picture."""
    if kind == "none":
        return None
    return depth if kind == "true" else depth * (TRAINING_FOCAL_PX / (focal_px * scale))


def nearest_on_axis(points, point):
    """``(distance, index of the nearer vertex)`` from a point to a polyline."""
    points = np.asarray(points, float)
    if len(points) == 1:
        return float(np.linalg.norm(points[0] - point)), 0
    a, d = points[:-1], np.diff(points, axis=0)
    along = np.clip(((point - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-18), 0.0, 1.0)
    gap = np.linalg.norm(a + along[:, None] * d - point, axis=1)
    i = int(np.argmin(gap))
    return float(gap[i]), i + int(along[i] > 0.5)


def middle(points):
    """The point half way along a polyline."""
    points = np.asarray(points, float)
    along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return np.array([np.interp(along[-1] / 2, along, points[:, k]) for k in range(3)])


def measure(parts, truth, camera, depth, usual_xy):
    """Both readings of one preview. Everything is in the camera's optical frame."""
    out = {"parts": len(parts), "spur_parts": sum(part["class"] == SPUR for part in parts)}
    wood = [part for part in parts if part["class"] != TRUNK]
    if wood:
        gaps = [nearest_on_axis(part["points"], truth["centre"]) for part in wood]
        best = int(np.argmin([gap for gap, _ in gaps]))
        part, (gap, vertex) = wood[best], gaps[best]
        off = angle(part["axis"], truth["axis"])
        out["nearest"] = {
            "axis_to_centre_m": gap,
            "found": gap <= FOUND_M,
            "found_and_square": gap <= FOUND_M and off <= SQUARE_DEG,
            "found_and_called_spur": gap <= FOUND_M and part["class"] == SPUR,
            "angle_deg": off,
            "radius_error_m": float(part["radius"][vertex] - truth["radius"]),
        }
    spurs = [part for part in parts if part["class"] == SPUR]
    if spurs:
        middles = [middle(part["points"]) for part in spurs]
        pixels = [(camera @ point)[:2] / point[2] for point in middles]
        best = int(np.argmin([np.linalg.norm(pixel - usual_xy) for pixel in pixels]))
        out["picked"] = {
            "pixel_xy": [float(value) for value in pixels[best]],
            "seed_error_px": float(np.linalg.norm(pixels[best] - truth["seed_xy"])),
            "position_error_m": float(np.linalg.norm(middles[best] - truth["centre"])),
            "angle_deg": angle(spurs[best]["axis"], truth["axis"]),
            "radius_error_m": float(np.median(spurs[best]["radius"]) - truth["radius"]),
            "hit": hit(depth, camera, pixels[best], truth["seed_xy"]),
        }
    return out


def angle(one, other):
    """Angle between two lines, in degrees. A direction along a spur has no sign."""
    one, other = np.asarray(one, float), np.asarray(other, float)
    cosine = abs(one @ other) / (np.linalg.norm(one) * np.linalg.norm(other))
    return float(np.degrees(np.arccos(min(1.0, cosine))))


def hit(depth, camera, pixel_xy, seed_xy):
    """The branch finder's rule: the surface under this pixel is within 8 mm of the surface under the true seed."""
    points = []
    for pixel in (pixel_xy, seed_xy):
        z = bf.depth_at(depth, pixel)
        if z is None:
            return False
        points.append(bf.back_project(camera, pixel, z))
    return bool(np.linalg.norm(points[0] - points[1]) <= FOUND_M)


def turned(planes):
    """The same image or label planes, turned by 180 degrees. Height and width are the two axes before the channels."""
    return np.ascontiguousarray(planes[::-1, ::-1])


class Network:
    """The sibling project's network and its own assembly, imported from a frozen clone.

    The wrist camera hangs upside down, and the network was trained on upright images. ``turn`` gives it the picture
    the right way up and turns its answer back.
    """

    def __init__(self, source, checkpoint, turn=False):
        self.turn = turn
        sys.path.insert(0, str(source))
        import torch
        from spur_depth.branches import assemble, infer

        torch.set_num_threads(1)
        self.torch, self.infer, self.assemble = torch, infer, assemble
        self.model = infer.load_model(checkpoint, "cpu")
        self.config = assemble.AssembleConfig(**ASSEMBLY)

    def parts(self, rgb, depth, camera, scale, kind):
        """The parts found in one image. It is resized for the network only: labels go back to its own pixels."""
        import cv2

        height, width = depth.shape
        size = (int(round(width * scale)), int(round(height * scale)))
        given = fed_depth(depth, kind, scale, camera[0, 0])
        picture = rgb
        if scale != 1.0:
            picture = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
            given = None if given is None else cv2.resize(given, size, interpolation=cv2.INTER_NEAREST)
        if self.turn:
            picture, given = turned(picture), None if given is None else turned(given)
        share = self.infer.predict(self.model, picture, given, "cpu", amp=False)["prob"]
        if self.turn:
            share = np.moveaxis(turned(np.moveaxis(share, 0, -1)), -1, 0)
        if scale != 1.0:
            back = self.torch.nn.functional.interpolate(
                self.torch.from_numpy(share)[None], size=(height, width), mode="bilinear", align_corners=False
            )
            share = back[0].numpy()
        labels = share.argmax(0).astype(np.uint8)
        graph = self.assemble.assemble(labels, depth, camera, conf=share.max(0), cfg=self.config)
        parts = [
            {"class": int(part.cls), "points": part.points, "radius": part.radius, "axis": part.cut()[1]}
            for part in graph.parts.values()
            if len(part.points) >= 2 and part.length > 0
        ]
        return parts, labels


def read_preview(run, root=RUNS):
    import cv2
    from replay_jaw_self_mask import preview_transform

    path = Path(root) / run
    report = json.loads((path / "report.json").read_text())
    target = report["blender_scene"]["target"]
    rgb = cv2.cvtColor(cv2.imread(str(path / "preview_wrist.png"), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    depth = np.load(path / "preview_depth.npy", allow_pickle=False)
    depth = np.where(np.isfinite(depth), depth, 0.0).reshape(depth.shape[:2]).astype(np.float32)
    transform = np.asarray(preview_transform(report), float)
    truth = {
        "centre": transform[:3, :3].T @ (np.asarray(target["position_w_m"], float) - transform[:3, 3]),
        "axis": transform[:3, :3].T @ np.asarray(target["axis_w"], float),
        "radius": float(target["radius_m"]),
        "seed_xy": np.asarray(report["vision_initialization"]["pixel_xy"], float),
    }
    return rgb, depth, np.asarray(report["camera"]["wrist_intrinsics"], float), truth


def usual_pixel(root=RUNS):
    """Where the target usually is: mean and spread of the development half's seed pixels, every spur counted once."""
    seeds = defaultdict(list)
    for run, spur in previews("development", root):
        report = json.loads((Path(root) / run / "report.json").read_text())
        seeds[spur].append(report["vision_initialization"]["pixel_xy"])
    each = np.array([np.mean(pixels, axis=0) for pixels in seeds.values()])
    return each.mean(0), each.std(0)


def baselines(depth, camera, seed_xy, usual_xy, spread_xy):
    """Two seeds that need no network: the usual pixel, and the nearest surface in a box around it."""
    nearest = bf.nearest_depth_pixel(depth, usual_xy, WINDOW_SIGMAS * np.asarray(spread_xy))
    return {
        "usual_pixel": hit(depth, camera, usual_xy, seed_xy),
        "nearest_surface": nearest is not None and hit(depth, camera, nearest, seed_xy),
    }


def per_spur(rows, reading, field):
    """Spurs for which this holds in more than half of their previews, and the number of spurs."""
    votes = defaultdict(list)
    for row in rows:
        votes[row["spur"]].append(bool((row.get(reading) or {}).get(field)))
    return sorted(spur for spur, one in votes.items() if sum(one) * 2 > len(one)), len(votes)


def medians(rows, reading, fields, only=None):
    """Median over spurs of each spur's median, of the previews that have the reading (and for which ``only`` holds)."""
    out = {}
    for field in fields:
        values = defaultdict(list)
        for row in rows:
            one = row.get(reading)
            if one and (only is None or one[only]):
                values[row["spur"]].append(one[field])
        out[field] = float(np.median([np.median(one) for one in values.values()])) if values else None
        out["spurs"] = len(values)
    return out


def table(rows):
    """Every way of feeding the image, by how many spurs were found and hit."""
    ways = defaultdict(list)
    for row in rows:
        ways[(row["scale"], row["depth"])].append(row)
    out = []
    for (scale, kind), some in sorted(ways.items()):
        found, spurs = per_spur(some, "nearest", "found")
        hits, _ = per_spur(some, "picked", "hit")
        out.append({"scale": scale, "depth": kind, "spurs": spurs, "found": len(found), "hit": len(hits)})
    return out


def choose(rows):
    """The registered choice: most spurs found, then most hit, then the scale nearest to 1, then the order of DEPTHS."""
    return min(
        table(rows),
        key=lambda one: (-one["found"], -one["hit"], abs(np.log(one["scale"])), DEPTHS.index(one["depth"])),
    )


def judge(rows, chosen):
    """The registered numbers of the held-back half, unchanged and as chosen on the development half."""
    out = {}
    for name, (scale, kind) in {"unchanged": UNCHANGED, "chosen": (chosen["scale"], chosen["depth"])}.items():
        some = [row for row in rows if (row["scale"], row["depth"]) == (scale, kind)]
        found, spurs = per_spur(some, "nearest", "found")
        hits, _ = per_spur(some, "picked", "hit")
        out[name] = {
            "scale": scale,
            "depth": kind,
            "spurs": spurs,
            "previews": len(some),
            "found": found,
            "found_and_square": per_spur(some, "nearest", "found_and_square")[0],
            "found_and_called_spur": per_spur(some, "nearest", "found_and_called_spur")[0],
            "hit": hits,
            "baseline_hits": {way: per_spur(some, "baselines", way)[0] for way in ("usual_pixel", "nearest_surface")},
            "of_the_found": medians(some, "nearest", ("axis_to_centre_m", "angle_deg", "radius_error_m"), "found"),
            "of_the_picked": medians(
                some, "picked", ("seed_error_px", "position_error_m", "angle_deg", "radius_error_m")
            ),
        }
    before, after = out["unchanged"], out["chosen"]
    return {
        **out,
        "D1_unchanged_misses_the_closed_loop_bar": len(before["hit"]) < CLOSED_LOOP_BAR * before["spurs"],
        "D2_chosen_finds_more_than_unchanged": len(after["found"]) > len(before["found"]),
        "chosen_meets_the_closed_loop_bar": len(after["hit"]) >= CLOSED_LOOP_BAR * after["spurs"],
    }


def joined(paths):
    parts = [json.loads(Path(path).read_text()) for path in paths]
    if len({json.dumps(part["network"], sort_keys=True) for part in parts}) != 1:
        raise ValueError("the parts come from different networks")
    if len({part["half"] for part in parts}) != 1:
        raise ValueError("the parts come from different halves")
    rows = [row for part in parts for row in part["rows"]]
    keys = [(row["run"], row["scale"], row["depth"]) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("a preview was measured twice")
    return parts[0], rows


def run(args):
    ways = [UNCHANGED]
    if args.half == "development":
        ways = [(scale, kind) for scale in SCALES for kind in DEPTHS]
        listed = one_each(previews(args.half, args.runs_root))
    else:
        chosen = json.loads(args.chosen.read_text())["chosen"]
        ways = list(dict.fromkeys([UNCHANGED, (chosen["scale"], chosen["depth"])]))
        listed = previews(args.half, args.runs_root)
    shard, shards = (int(value) for value in args.shard.split("/"))
    network = Network(args.network_src, args.checkpoint, args.turn)
    usual, spread = usual_pixel(args.runs_root)
    rows = []
    for name, spur in listed[shard - 1 :: shards]:
        rgb, depth, camera, truth = read_preview(name, args.runs_root)
        for scale, kind in ways:
            parts, labels = network.parts(rgb, depth, camera, scale, kind)
            x, y = np.rint(truth["seed_xy"]).astype(int)
            row = {"run": name, "spur": spur, "scale": scale, "depth": kind, "label_at_seed": int(labels[y, x])}
            row["baselines"] = baselines(depth, camera, truth["seed_xy"], usual, spread)
            rows.append({**row, **measure(parts, truth, camera, depth, usual)})
    network_is = {
        "checkpoint": f"{args.checkpoint.parent.name}/{args.checkpoint.name}",
        "sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "assembly": ASSEMBLY,
        **({"image_turned_by_180_degrees": True} if args.turn else {}),
    }
    document = {"schema_version": 1, "kind": "branch_network_previews", "half": args.half, "network": network_is}
    args.output.write_text(
        json.dumps({**document, "usual_xy": usual.tolist(), "spread_xy": spread.tolist(), "rows": rows}, indent=1)
        + "\n"
    )
    print(f"wrote {args.output}: {len(rows)} rows")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="what", required=True)
    one = sub.add_parser("run")
    one.add_argument("--half", choices=("development", "held_out"), required=True)
    one.add_argument("--network-src", type=Path, required=True, help="Frozen clone of spur-depth-service")
    one.add_argument("--checkpoint", type=Path, required=True)
    one.add_argument("--chosen", type=Path, help="Output of choose; needed for the held-back half")
    one.add_argument("--runs-root", type=Path, default=RUNS)
    one.add_argument("--turn", action="store_true", help="Give it the picture the right way up (development half only)")
    one.add_argument("--shard", default="1/1")
    one.add_argument("--output", type=Path, required=True)
    for name in ("choose", "judge"):
        two = sub.add_parser(name)
        two.add_argument("parts", type=Path, nargs="+")
        two.add_argument("--output", type=Path, required=True)
        if name == "judge":
            two.add_argument("--chosen", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.what == "run":
        if args.half == "held_out" and args.chosen is None:
            parser.error("the held-back half needs the choice made on the development half")
        if args.half == "held_out" and args.turn:
            parser.error("turned images were looked at after the held-back half was read: development half only")
        run(args)
        return 0
    head, rows = joined(args.parts)
    if head["half"] != {"choose": "development", "judge": "held_out"}[args.what]:
        parser.error(f"{args.what} does not read the {head['half']} half")
    if args.what == "choose":
        found = {"chosen": choose(rows), "table": table(rows)}
    else:
        found = {"verdict": judge(rows, json.loads(args.chosen.read_text())["chosen"])}
    args.output.write_text(
        json.dumps({**{k: v for k, v in head.items() if k != "rows"}, **found, "rows": rows}, indent=1) + "\n"
    )
    print(json.dumps(found, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
