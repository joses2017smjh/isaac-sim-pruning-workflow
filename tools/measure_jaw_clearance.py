"""Would the jaws have hit other wood? They are drawn in the simulator and cannot touch anything.

Two boxes of 6 x 25 x 30 mm stand for the cutter's jaws. Their place in every recorded frame follows from the tool's
pose and the closure (``perception/jaw_self_mask.py``). This sets them against the orchard's own geometry, wires and
posts included, without the piece that is cut:

  runs    every recorded run that closed on its spur, from 10 cm before the spur to the end of the closing
  poses   the cut poses the known-map planner found, for every spur it found one for

  python tools/measure_jaw_clearance.py --output docs/evidence/jaw_clearance_2026-12-28.json

A measurement on known outcomes, not a test. CPU only; the known-map planner is imported and not changed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "source/isaaclab_pruning"), str(ROOT / "tools")]

RUNS = ROOT / "artifacts/vision_robustness"
TAXONOMY = ROOT / "docs/evidence/failure_taxonomy_2026-12-28.json"
SEARCH = ROOT / "docs/evidence/search_known_map_planner_2026-10-04.json"
CLOSED = ("complete", "still_returning", "piece_did_not_fall")
#: The way in is looked at from here on, and a jaw overlaps wood when it is this deep in it.
NEAR_M, OVERLAP_M = 0.10, 0.001
SAMPLE_M = 0.0015
SAME = "the same shoot"
#: How much larger the jaws could be on every side: the share of poses that would still fit.
LARGER_MM = (0, 5, 10, 20, 30)
_STATE: dict = {}


def gap_to_box(points, box):
    """Metres from each point to a box; inside it, minus the way to the nearest side."""
    centre, rotation, half = box
    out = np.abs((points - centre) @ rotation) - half
    return np.where((out < 0).all(axis=1), out.max(axis=1), np.linalg.norm(np.maximum(out, 0.0), axis=1))


def kind(mesh, piece, own_shoot, pieces):
    """What stands there: the same shoot, another shoot, thick wood, or a wire or post."""
    if "SPUR" in mesh:
        return SAME if pieces.get(f"{mesh.split('_')[0]}_{piece}", (None,))[0] == own_shoot else "another shoot"
    return "branch or trunk" if mesh.endswith(("BRANCH", "TRUNK")) else "wire or post"


class Wood:
    """Points on the surface of everything within 15 cm of the target but the piece that is cut, and what each is on."""

    def __init__(self, orchard, target, own_shoot, pieces, cloud_m=0.15):
        self.orchard, rng = orchard, np.random.default_rng(20261228)
        points, kinds = [np.zeros((0, 3))], [np.zeros(0, "<U16")]
        for k in orchard.nt_map:
            mesh, vertices, faces, parts = orchard.meshes[k]
            corners = np.asarray(vertices, float)[faces]
            sides = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max(axis=1)
            close = np.linalg.norm(corners.mean(1) - target, axis=1) < cloud_m + sides
            corners, part = corners[close], np.asarray(parts)[faces[close][:, 0]]
            size = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2
            which = np.repeat(np.arange(len(corners)), np.ceil(size / SAMPLE_M**2).astype(int))
            u, v = rng.random((2, len(which)))
            u, v = np.where(u + v > 1, 1 - u, u), np.where(u + v > 1, 1 - v, v)
            c = corners[which]
            on = c[:, 0] + u[:, None] * (c[:, 1] - c[:, 0]) + v[:, None] * (c[:, 2] - c[:, 0])
            near = np.linalg.norm(on - target, axis=1) < cloud_m
            named = {one: kind(mesh, int(np.flatnonzero(np.asarray(parts) == one)[0]), own_shoot, pieces)
                     for one in np.unique(part[which][near])}  # fmt: skip
            points.append(on[near])
            kinds.append(np.array([named[one] for one in part[which][near]], "<U16"))
        self.points, self.kinds = np.concatenate(points), np.concatenate(kinds)

    def across_the_gap(self, boxes):
        """Whether other wood stands between a jaw's middle and the middle of the mouth.

        Also the check that no jaw is hidden whole inside a trunk, where no surface point would be in it.
        """
        middle = np.mean([box[0] for box in boxes], axis=0)
        starts = np.array([middle, middle])
        ways = np.array([box[0] for box in boxes]) - middle
        hit = np.asarray(self.orchard.index_nt.cast(starts, ways / np.linalg.norm(ways, axis=1)[:, None])[0], float)
        return bool((hit < np.linalg.norm(ways, axis=1)).any())

    def clearance(self, boxes):
        """Metres to the nearest wood of each kind; negative when it is inside a jaw."""
        if not len(self.points):
            return {}
        gap = np.min([gap_to_box(self.points, box) for box in boxes], axis=0)
        return {str(name): float(gap[self.kinds == name].min()) for name in np.unique(self.kinds)}


def merged(one, two):
    return {name: min(one.get(name, np.inf), two.get(name, np.inf)) for name in {*one, *two}}


def in_mm(gaps):
    return {name: round(1000 * gap, 1) for name, gap in sorted(gaps.items())}


def _load():
    import known_map_planner as kmp
    import score_map_seed as sms

    _STATE.update(kmp=kmp, pieces=sms.read_wood()[2])
    _STATE["export"] = kmp.stream_export(kmp.EXPORT_DEFAULT, kmp.ISAAC_PYTHON_DEFAULT, {})


def opened(row):
    """A recorded run: the orchard, the wood around, the shoot of its spur, and each frame before the piece is free."""
    from isaaclab_pruning.perception.jaw_self_mask import jaw_boxes

    kmp, export, pieces = _STATE["kmp"], _STATE["export"], _STATE["pieces"]
    folder = RUNS / row["run"]
    report = json.loads((folder / "report.json").read_text())
    frames = json.loads((folder / "frames.json").read_text())
    frames = frames if isinstance(frames, list) else frames["frames"]
    scene = report["blender_scene"]
    target = np.asarray(scene["target"]["position_w_m"], float)
    vertices = scene["target"]["source_component"]["source_vertex_indices"]
    tree = scene.get("target_tree_index", 1 if str(scene.get("tree_path", "")).endswith("Tree1") else 0)
    move, turn = kmp.placement_from_report(report)
    own = pieces[f"tree{tree}_{min(vertices)}"][0]
    orchard = kmp.Orchard(export, move, turn, tree, vertices, dense=False)
    roll, radius = float(scene["visual_proxy_roll_rad"]), float(scene["target"]["radius_m"])
    near = []
    for frame in frames:
        cut = (frame.get("live_vision") or {}).get("cut") or {}
        closure = cut.get("closure_progress")
        if closure is None or cut.get("detached") or cut.get("phase") == "retreat":
            continue
        pose = np.asarray(frame["tool_pose_wxyz"], float)
        boxes = jaw_boxes(pose, roll, closure, radius)
        away = np.linalg.norm(np.mean([box[0] for box in boxes], axis=0) - target)
        if away <= NEAR_M:
            near.append((closure, pose, boxes, away))
    return orchard, Wood(orchard, target, own, pieces), own, near, (roll, radius)


def one_run(row):
    _, wood, own, near, _ = opened(row)
    legs, across = {"way_in": {}, "closing": {}}, 0
    for closure, _, boxes, _ in near:
        leg = "closing" if closure > 0 else "way_in"
        gaps = wood.clearance(boxes)
        legs[leg] = merged(legs[leg], gaps)
        across += wood.across_the_gap(boxes) and not overlapped(in_mm(gaps))
    out = {"run": row["run"], "spur": row["spur"].replace(" ", "_"), "shoot": own, "category": row["category"]}
    return {**out, **{leg: in_mm(gaps) for leg, gaps in legs.items()}, "clear_with_wood_across_the_gap": int(across)}


def beams_of(row, at_most_m=0.03):
    """What the nine beams across the jaw gap hit at the cut pose, last frame of each closure, and how they are read."""
    from isaaclab_pruning.sensors.jaw_beam_grid import beam_segments
    from isaaclab_pruning.task.jaw_reading import SPUR, JawReadingConfig, beam_kind

    orchard, wood, own, near, (roll, radius) = opened(row)
    rule, last = JawReadingConfig(), {}
    for closure, pose, boxes, away in near:
        if away < at_most_m:
            last[round(closure, 3)] = (closure, pose, boxes)
    rows = []
    for key, (closure, pose, boxes) in sorted(last.items()):
        starts, way, gap = beam_segments(pose, roll, closure, radius)
        ways = np.broadcast_to(way, starts.shape)
        first, mesh, triangle = orchard.cast(starts, ways)
        back = orchard.cast(starts + ways * gap, -ways)[0]
        beams = []
        for k in np.flatnonzero(first < gap):
            name, piece = orchard.describe(mesh[k], triangle[k])
            shoot = _STATE["pieces"].get(f"{name.split('_')[0]}_{piece}", (name,))[0]
            beams.append({
                "beam": int(k),
                "on": "the spur" if int(mesh[k]) == orchard.target_k else shoot,
                "off_the_middle_mm": round(500 * float(first[k] - back[k]), 1),
                "thickness_mm": round(1000 * float(gap - back[k] - first[k]), 1),
                "read_as": beam_kind(float(first[k]), float(back[k]), gap, radius, rule),
            })  # fmt: skip
        read = [beam["read_as"] for beam in beams]
        rows.append({
            "run": row["run"], "own_shoot": own, "closure": key, "gap_mm": round(1000 * gap, 1),
            "jaws_mm": in_mm(wood.clearance(boxes)), "beams": beams,
            "accepted": read.count(SPUR) >= rule.min_spur_beams and set(read) == {SPUR},
        })  # fmt: skip
    return rows


def one_spur(item):
    """The planner's cut poses for one spur: the jaws open around it, and closed on it."""
    from isaaclab_pruning.perception.jaw_self_mask import jaw_boxes

    key, unit = item
    kmp, export, pieces = _STATE["kmp"], _STATE["export"], _STATE["pieces"]
    tree, vertex = (int(part) for part in key.removeprefix("tree").split("_"))
    k = next(i for i, name in enumerate(export["names"]) if kmp.mesh_label(str(name)) == f"tree{tree}_SPUR")
    labels = np.asarray(export[f"c{k}"])
    own = np.flatnonzero(labels == labels[vertex])
    points = np.asarray(export[f"v{k}"], float)[own]
    move, turn = kmp.placement_from_component(points.mean(0))
    placed = points @ turn.T + move
    axis = np.linalg.svd(placed - placed.mean(0), full_matrices=False)[2][0]
    target = np.asarray(kmp.TARGET_W, float)
    wood = Wood(kmp.Orchard(export, move, turn, tree, own, dense=False), target, pieces[key][0], pieces)
    radius = float(
        np.linalg.norm((placed - placed.mean(0)) - np.outer((placed - placed.mean(0)) @ axis, axis), axis=1).max()
    )
    rows, clear_across = [], 0
    for pose in unit["search"]["kept"]:
        rotation = np.asarray(pose["R"], float)
        tool = np.r_[
            target - rotation @ kmp.MOUTH_IN_TOOL - pose["short_m"] * rotation[:, 2], kmp.R_to_quat_wxyz(rotation)
        ]
        roll = kmp.closing_roll(rotation, axis)[0]
        gaps, across = {}, False
        for closure in (0.0, 0.5, 1.0):
            boxes = jaw_boxes(tool, roll, closure, min(radius, 0.012))
            gaps, across = merged(gaps, wood.clearance(boxes)), across or wood.across_the_gap(boxes)
        rows.append(in_mm(gaps))
        clear_across += across and not overlapped(rows[-1])
    return {"target": key, "shoot": pieces[key][0], "poses": rows, "clear_with_wood_across_the_gap": int(clear_across)}


def least(gaps, same=True):
    """The nearest wood of all kinds, or without the spur's own shoot."""
    return min((gap for name, gap in gaps.items() if same or name != SAME), default=float("inf"))


def overlapped(gaps):
    return sorted(name for name, gap in gaps.items() if gap <= -1000 * OVERLAP_M)


def summary(runs, spurs):
    by_spur = {}
    for run in runs:
        by_spur.setdefault(run["spur"], []).append(run)
    table = {}
    for spur, some in sorted(by_spur.items()):
        both = [merged(run["way_in"], run["closing"]) for run in some]
        other = min(least(gaps, same=False) for gaps in both)
        table[spur] = {
            "runs": len(some),
            "runs_with_overlap": sum(bool(overlapped(gaps)) for gaps in both),
            "overlapped": sorted({name for gaps in both for name in overlapped(gaps)}),
            "least_mm": min(map(least, both)),
            "least_to_other_wood_mm": other if np.isfinite(other) else None,
        }
    first, best = [spur["poses"][0] for spur in spurs], []
    for spur in spurs:
        best.append(max(spur["poses"], key=lambda gaps: least(gaps, same=False)))
    fits = {
        name: {str(mm): sum(least(gaps, same=False) > mm - 1000 * OVERLAP_M for gaps in some) for mm in LARGER_MM}
        for name, some in (("first_pose", first), ("best_of_the_poses", best))
    }
    blocked = Counter(name for gaps in first for name in overlapped(gaps))
    return {
        "runs": len(runs),
        "runs_with_overlap": sum(one["runs_with_overlap"] for one in table.values()),
        "spurs_in_runs": table,
        "planned": {
            "spurs": len(spurs),
            "shoots": len({spur["shoot"] for spur in spurs}),
            "clear_of_other_wood_if_the_jaws_were_larger_by_mm": fits,
            "in_the_way_at_the_first_pose": dict(sorted(blocked.items())),
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--first", type=int, help="only so many of each, to try it out")
    parser.add_argument("--beams", help="only the runs on this spur, e.g. tree0_8175: what the jaw's beams hit there")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    rows = [row for row in json.loads(TAXONOMY.read_text())["rows"] if row["category"] in CLOSED]
    if args.beams:
        _load()
        found = [one for row in rows if row["spur"].replace(" ", "_") == args.beams for one in beams_of(row)]
        lines = ",\n".join("  " + json.dumps(one) for one in found)
        args.output.write_text(f'{{\n "schema_version": 1,\n "kind": "jaw_beams",\n "rows": [\n{lines}\n ]\n}}\n')
        return 0
    units = json.loads(SEARCH.read_text())["units"]
    planned = [(key, unit) for key, unit in sorted(units.items()) if (unit.get("search") or {}).get("kept")]
    with ProcessPoolExecutor(args.workers, initializer=_load) as pool:
        runs = list(pool.map(one_run, rows[: args.first], chunksize=2))
        spurs = list(pool.map(one_spur, planned[: args.first], chunksize=2))
    head = {
        "schema_version": 1,
        "kind": "jaw_clearance",
        "overlap_mm": 1000 * OVERLAP_M,
        "summary": summary(runs, spurs),
    }
    parts = [f' "{name}": [\n' + ",\n".join("  " + json.dumps(one) for one in some) + "\n ]" for name, some in
             (("runs", runs), ("spurs", spurs))]  # fmt: skip
    args.output.write_text(json.dumps(head, indent=1)[:-2] + ",\n" + ",\n".join(parts) + "\n}\n")
    print(json.dumps(head["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
