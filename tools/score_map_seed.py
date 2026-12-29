#!/usr/bin/env python3
"""Seed, axis and radius from a map point and one depth picture, scored on previews of shoots nobody has used. CPU only.

Protocol: docs/EVAL_PROTOCOL_MAP_SEED_2026-12-28.md. A map point is the target's true centre moved by a drawn error.
``perception/map_seed.py`` turns it into a pixel, a direction and a radius. Three ways are compared on the same points:

  geometry  the module as it is
  nearest   the nearest surface, without the rules on thickness and shape
  network   the branch network of the sibling project (upright picture, exact depth): the part whose axis is nearest

  list   which previews a group holds, without looking at any answer
  run    every preview of one group (splits with --shard i/n); needs the recordings, the orchard and the network
  judge  join the parts and give the registered numbers
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "source/isaaclab_pruning")]

import measure_branch_network as mbn  # noqa: E402
from audit_spur_pieces import components, cylinders, piece, shoots, short  # noqa: E402

from isaaclab_pruning.perception import camera_errors  # noqa: E402
from isaaclab_pruning.perception.map_seed import MapSeedConfig, seed_from_map  # noqa: E402

RUNS = ROOT / "artifacts/vision_robustness"
SWEEPS = ROOT / "artifacts/preview_sweep"
AUDIT = ROOT / "docs/evidence/spur_pieces_2026-12-28.json"
#: Per axis. 12 mm is a mean distance of 19 mm, the error of a published orchard reconstruction.
MAP_ERRORS_M = (0.005, 0.012, 0.020, 0.030)
JUDGED_ERROR_M = 0.012
DRAWS = 20
DEPTHS = {"exact": None, "errors": camera_errors.DepthErrors(0.16, True, 0.02)}
WAYS = {"geometry": MapSeedConfig(), "nearest": MapSeedConfig(max_radius_m=np.inf, max_roundness=np.inf, tries=1)}
#: A seed lies on the wood whose surface is this close.
ON_WOOD_M = 0.005
#: An axis runs inside the wood, so the network's points may be this far from the surface.
INSIDE_WOOD_M = 0.012
SAMPLE_M = 0.003
GOOD_SHARE, WRONG_SHARE = 0.80, 0.05
#: The jaw takes a radius of 12 mm, and the module takes up to 9 mm as it measures it. So thicker wood stays out if the
#: measured radius is hardly ever more than this too small.
TOO_THIN_MM, TOO_THIN_SHARE = 3.0, 0.05


def sample(vertices, triangles, step_m=SAMPLE_M):
    """Points on every triangle, no farther apart than ``step_m``, and the triangle of each."""
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    size = np.max([np.linalg.norm(p - q, axis=1) for p, q in ((a, b), (b, c), (c, a))], axis=0)
    parts = np.maximum(1, np.ceil(size / step_m).astype(int))
    points, owner = [], []
    for n in np.unique(parts):
        some = np.flatnonzero(parts == n)
        w = np.array([(i / n, j / n) for i in range(n + 1) for j in range(n + 1 - i)])
        spread = w[None, :, :1] * (b - a)[some][:, None] + w[None, :, 1:] * (c - a)[some][:, None]
        points.append((a[some][:, None] + spread).reshape(-1, 3))
        owner.append(np.repeat(some, len(w)))
    return np.concatenate(points), np.concatenate(owner)


def read_wood():
    """Points on all wood with the name of the shoot (or ``tree0_BRANCH``), and ``{piece: (shoot, cylinders)}``."""
    import known_map_planner as kmp

    export = kmp.stream_export(kmp.EXPORT_DEFAULT, kmp.ISAAC_PYTHON_DEFAULT, {})
    points, names, pieces = [], [], {}
    for index, name in enumerate(str(name) for name in export["names"]):
        found = re.fullmatch(r"(tree\d)_(SPUR|BRANCH|TRUNK)", kmp.mesh_label(name))
        if not found:
            continue
        vertices, triangles = np.asarray(export[f"v{index}"], float), np.asarray(export[f"t{index}"])
        labels = np.asarray(export[f"c{index}"])
        on, triangle = sample(vertices, triangles)
        if found[2] == "SPUR":
            here = {(found[1], number): part for number, part in components(vertices, triangles, labels).items()}
            joined = shoots({key: piece(part[0]) for key, part in here.items()})
            called = {key: f"{joined[key][0]}_{joined[key][1]}" for key in here}
            pieces.update({f"{key[0]}_{key[1]}": (called[key], cylinders(*part)) for key, part in here.items()})
            of_value = {labels[number]: called[(found[1], number)] for _, number in here}
            owner = np.array([of_value[value] for value in labels[triangles[:, 0]]])[triangle]
        else:
            owner = np.full(len(on), f"{found[1]}_{found[2]}")
        key = np.unique(np.rint(on / 0.0015).astype(np.int64), axis=0, return_index=True)[1]
        points.append(on[key])
        names.append(owner[key])
    return np.concatenate(points), np.concatenate(names), pieces


def segments(pieces, shoot, to_camera):
    """Start, end, direction and radius of every cylinder of one shoot, in the camera's frame.

    Not of every piece: a piece may be a bent row of cylinders, and a line through all of it has another direction.
    """
    out = []
    for name, parts in pieces.values():
        for start, end, radius in parts if name == shoot else ():
            a, b = to_camera(np.array([start, end]))
            out.append((a, b, (b - a) / np.linalg.norm(b - a), radius))
    return out


def nearest_segment(parts, point):
    def gap(part):
        start, along = part[0], part[1] - part[0]
        return np.linalg.norm(point - start - np.clip((point - start) @ along / (along @ along), 0, 1) * along)

    return min(parts, key=gap)


class Scorer:
    """Knows the wood of one preview, in the camera's frame."""

    def __init__(self, points, names, parts, shoot, meant):
        self.tree, self.names, self.parts, self.shoot, self.meant = cKDTree(points), names, parts, shoot, meant

    def __call__(self, point, axis, radius_m, reach_m=ON_WOOD_M):
        """What the point lies on, and how far direction and radius are off if that is the right shoot."""
        apart, index = self.tree.query(point)
        name = str(self.names[index]) if apart <= reach_m else None
        if name != self.shoot:
            kind = "not wood" if name is None else name.split("_")[1].lower() if name[-1].isalpha() else "another shoot"
            return {"on": kind}
        truth = nearest_segment(self.parts, point)
        return {
            "on": "right",
            "angle_deg": round(mbn.angle(axis, truth[2]), 2),
            "radius_error_mm": round(1000 * (radius_m - truth[3]), 2),
            "along_mm": round(1000 * abs(float((point - self.meant) @ truth[2])), 1),
        }


def group(name):
    """``[(root, run, shoot, visible)]``. ``unseen``: previews of shoots without any recorded run."""
    if name == "development":
        rows = mbn.one_each(mbn.previews("development", RUNS))
        return [(RUNS, run, None, True) for run, _ in rows]
    audit = json.loads(AUDIT.read_text())
    recorded = {row["shoot"] for row in audit["targets"].values()}
    out = []
    for path in sorted(SWEEPS.glob("preview-sweep*/previews/run_*/report.json")):
        run = path.parent
        if (run / "preview_wrist.png").is_file() and (run / "preview_depth.npy").is_file():
            report = json.loads(path.read_text())
            seen = ((report.get("vision_initialization") or {}).get("visibility") or {}).get("visible") is True
            out.append((SWEEPS, str(run.relative_to(SWEEPS)), recorded, seen))
    return out


def members(name, pieces):
    """``[((root, run, visible), shoot)]`` of a group, without the previews of a shoot that has a recorded run."""
    out = []
    for root, run, recorded, seen in group(name):
        shoot = pieces[short(json.loads((root / run / "report.json").read_text())["blender_scene"]["target"]["id"])][0]
        if recorded is None:
            out.append(((root, run, seen), shoot))
            continue
        if not recorded <= {called for called, _ in pieces.values()}:
            raise ValueError("the audit names shoots that this orchard does not have")
        if shoot not in recorded:
            out.append(((root, run, seen), shoot))
    return out


def generator(run, what, draw):
    return np.random.default_rng([zlib.crc32(f"{run}|{what}".encode()), draw])


def by_network(network, rgb, depth, camera):
    """A function from a map point to the network's nearest part. The network is asked once."""
    parts, _ = network.parts(rgb, depth, camera, 1.0, "true")
    wood = [part for part in parts if part["class"] != mbn.TRUNK]

    def ask(point):
        if not wood:
            return None
        part = min(wood, key=lambda one: mbn.nearest_on_axis(one["points"], point)[0])
        line = np.asarray(part["points"], float)
        start, along = line[:-1], np.diff(line, axis=0)
        t = np.clip(((point - start) * along).sum(1) / np.maximum((along * along).sum(1), 1e-18), 0, 1)
        on = start + t[:, None] * along
        k = int(np.argmin(np.linalg.norm(on - point, axis=1)))
        return on[k], along[k] / max(np.linalg.norm(along[k]), 1e-9), float(np.median(part["radius"]))

    return ask


def score(root, run, wood, network, draws=DRAWS):
    import known_map_planner as kmp
    from replay_jaw_self_mask import preview_transform

    points, names, pieces = wood
    report = json.loads((Path(root) / run / "report.json").read_text())
    target = short(report["blender_scene"]["target"]["id"])
    shoot = pieces[target][0]
    rgb, depth, camera, truth = mbn.read_preview(run, root)
    view = np.asarray(preview_transform(report), float)
    shift, turn = kmp.placement_from_report(report)

    def to_camera(some):
        return (some @ np.asarray(turn).T + shift - view[:3, 3]) @ view[:3, :3]

    scorer = Scorer(to_camera(points), names, segments(pieces, shoot, to_camera), shoot, truth["centre"])
    ask = by_network(network, rgb, depth, camera) if network else None
    rows = []
    for error_m in MAP_ERRORS_M:
        for draw in range(draws):
            point = truth["centre"] + generator(run, f"map {error_m}", draw).normal(0, error_m, 3)
            for kind, errors in DEPTHS.items():
                given = depth
                if errors:
                    given = camera_errors.noisy_depth(depth, camera[0, 0], errors, generator(run, "depth", draw))
                for way, config in WAYS.items():
                    found = seed_from_map(given, camera, point, config)
                    row = {"error_m": error_m, "draw": draw, "depth": kind, "way": way}
                    if "refused" in found:
                        rows.append({**row, "on": "refused", "why": found["refused"]})
                    else:
                        rows.append({**row, **scorer(found["point"], found["axis"], found["radius_m"])})
            if ask:
                found = ask(point)
                row = {"error_m": error_m, "draw": draw, "depth": "exact", "way": "network"}
                rows.append(
                    {**row, **(scorer(*found, INSIDE_WOOD_M) if found else {"on": "refused", "why": "no part"})}
                )
    return {"run": run, "target": target, "shoot": shoot, "draws": rows}


def is_good(row):
    return row["on"] == "right" and row["angle_deg"] <= mbn.SQUARE_DEG


def is_wrong(row):
    return row["on"] not in ("right", "refused")


def is_too_thin(row):
    return row["on"] == "right" and row["radius_error_mm"] < -TOO_THIN_MM


def is_too_thick(row):
    return row["on"] == "right" and row["radius_error_mm"] > TOO_THIN_MM


def by_shoot(previews, test, **which):
    """The share of draws that pass ``test``: the mean over a preview's draws, then over the shoot's previews."""
    shares = defaultdict(list)
    for preview in previews:
        some = [row for row in preview["draws"] if all(row[key] == value for key, value in which.items())]
        if some:
            shares[preview["shoot"]].append(np.mean([test(row) for row in some]))
    return {shoot: float(np.mean(values)) for shoot, values in sorted(shares.items())}


def interval(values, draws=10000, seed=20261228):
    values = np.asarray(values, float)
    picks = np.random.default_rng(seed).integers(0, len(values), (draws, len(values)))
    low, high = np.percentile(values[picks].mean(1), [2.5, 97.5])
    return {"mean": float(values.mean()), "low": float(low), "high": float(high)}


def middle(rows, key, percent):
    return round(float(np.percentile([row[key] for row in rows], percent)), 2) if rows else None


def summary(previews):
    out = {"previews": len(previews), "shoots": len({one["shoot"] for one in previews}), "table": []}
    ways = [(way, kind) for way in WAYS for kind in DEPTHS] + [("network", "exact")]
    for error_m in MAP_ERRORS_M:
        for way, kind in ways:
            which = {"error_m": error_m, "way": way, "depth": kind}
            rows = [r for one in previews for r in one["draws"] if all(r[k] == v for k, v in which.items())]
            right = [row for row in rows if row["on"] == "right"]
            if not rows:
                continue
            landed = defaultdict(int)
            for row in rows:
                landed[row["on"]] += 1
            out["table"].append(
                {
                    **which,
                    "good": interval(list(by_shoot(previews, is_good, **which).values())),
                    "right_shoot": interval(list(by_shoot(previews, lambda r: r["on"] == "right", **which).values())),
                    "wrong": interval(list(by_shoot(previews, is_wrong, **which).values())),
                    "too_thin": interval(list(by_shoot(previews, is_too_thin, **which).values())),
                    "too_thick": interval(list(by_shoot(previews, is_too_thick, **which).values())),
                    "median_angle_deg": middle(right, "angle_deg", 50),
                    "median_radius_error_mm": middle(right, "radius_error_mm", 50),
                    "median_along_mm": middle(right, "along_mm", 50),
                    "p90_along_mm": middle(right, "along_mm", 90),
                    "landed": dict(sorted(landed.items(), key=lambda pair: -pair[1])),
                }
            )
    return out


def judge(previews):
    """docs/EVAL_PROTOCOL_MAP_SEED_2026-12-28.md, on the previews whose target the recorder found visible."""
    found = summary(previews)

    def row(way, kind, error_m=JUDGED_ERROR_M):
        return next(one for one in found["table"] if (one["way"], one["depth"], one["error_m"]) == (way, kind, error_m))

    main = row("geometry", "errors")
    good = {way: by_shoot(previews, is_good, way=way, depth="exact", error_m=JUDGED_ERROR_M) for way in
            ("geometry", "network")}  # fmt: skip
    ahead = interval([good["geometry"][shoot] - good["network"][shoot] for shoot in good["geometry"]])
    found["verdict"] = {
        "M1_good_in_at_least_80_percent": main["good"]["mean"] >= GOOD_SHARE,
        "M2_wrong_in_at_most_5_percent": main["wrong"]["mean"] <= WRONG_SHARE,
        "M3_radius_over_3_mm_too_small_in_at_most_5_percent": main["too_thin"]["mean"] <= TOO_THIN_SHARE,
        "M4_sensor_errors_cost_at_most_5_points": row("geometry", "exact")["good"]["mean"] - main["good"]["mean"]
        <= 0.05,
        "M5_geometry_minus_unchanged_network": ahead,
        "M5_geometry_is_ahead": ahead["low"] > 0,
    }
    found["verdict"]["a_map_point_can_stand_in_for_the_truth"] = all(
        found["verdict"][key] for key in list(found["verdict"])[:3]
    )
    return found


LETTERS = {"right": "r", "refused": "-", "branch": "b", "trunk": "t", "another shoot": "s", "not wood": "n"}


def brief(preview):
    """One preview for the evidence file: a letter a draw (G: right and within 15 degrees)."""
    lines = defaultdict(str)
    for row in preview["draws"]:
        key = f"{row['way']}|{row['depth']}|{round(1000 * row['error_m'])}mm"
        lines[key] += "G" if is_good(row) else LETTERS[row["on"]]
    return {**{key: value for key, value in preview.items() if key != "draws"}, "draws": dict(lines)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="what", required=True)
    for name in ("list", "run"):
        one = sub.add_parser(name)
        one.add_argument("--group", choices=("development", "unseen"), required=True)
    one.add_argument("--network-src", type=Path)
    one.add_argument("--checkpoint", type=Path)
    one.add_argument("--shard", default="1/1")
    one.add_argument("--output", type=Path, required=True)
    two = sub.add_parser("judge")
    two.add_argument("parts", type=Path, nargs="+")
    two.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.what == "judge":
        rows = sorted((row for path in args.parts for row in json.loads(path.read_text())["rows"]), key=str)
        visible = [row for row in rows if row["visible"]]
        found = {"visible": judge(visible)}
        if len(visible) < len(rows):
            found["hidden_not_judged"] = summary([row for row in rows if not row["visible"]])
        body = ",\n".join(json.dumps(brief(row)) for row in rows)
        args.output.write_text(f'{{"kind": "map_seed", "summary": {json.dumps(found)},\n"rows": [\n{body}\n]}}\n')
        print(json.dumps(found, indent=1))
        return 0
    wood = read_wood()
    listed = members(args.group, wood[2])
    if args.what == "list":
        for (root, run, seen), shoot in listed:
            print(shoot, "visible" if seen else "hidden", run)
        shown = [shoot for (_, _, seen), shoot in listed if seen]
        print(f"{len(listed)} previews of {len({shoot for _, shoot in listed})} shoots")
        print(f"{len(shown)} previews of {len(set(shown))} shoots are judged")
        return 0
    network = mbn.Network(args.network_src, args.checkpoint, turn=True) if args.network_src else None
    part, parts = (int(value) for value in args.shard.split("/"))
    rows = []
    for (root, run, seen), _ in listed[part - 1 :: parts]:
        rows.append({**score(root, run, wood, network), "visible": seen})
        print(run, flush=True)
    args.output.write_text(json.dumps({"group": args.group, "rows": rows}) + "\n")
    print(f"wrote {args.output}: {len(rows)} previews")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
