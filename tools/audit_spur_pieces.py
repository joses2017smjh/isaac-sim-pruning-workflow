#!/usr/bin/env python3
"""How the orchard's "spurs" hang together, and what is left of two confirmed results when whole shoots are counted.

docs/AUDIT_SPUR_PIECES_2026-12-28.md. A target is a connected component of the mesh ``tree<N>_SPUR``. The tree
generator draws a shoot as a row of separate cylinders, so a component is usually one cylinder of a longer shoot. Two
components belong to the same shoot here when an end of one is within 2 mm of an end of the other.

Reads the exported orchard through tools/known_map_planner.py (needs the Isaac Python for USD) and committed evidence.
CPU only. It writes no geometry: lengths, counts and names.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "source/isaaclab_pruning")]

RUNS = ROOT / "artifacts/vision_robustness"
EVIDENCE = ROOT / "docs/evidence"
SPLIT = EVIDENCE / "tracking_benchmark_split_2026-12-28.json"
TRACKING = EVIDENCE / "tracking_benchmark_held_out_2026-12-28.json"
JAW_RULE = EVIDENCE / "jaw_rule_verdict_2026-12-28.json"
JOINT_M = 0.002
#: Longer than any edge inside an end ring, shorter than a cylinder.
RING_EDGE_M = 0.030
END_SLICE_M = 0.004
MAP_ERRORS_MM = (5, 10, 15, 20, 30, 50)
DRAWS = 60


def piece(points):
    """Centre, length and the two ends of one component, along its longest direction."""
    points = np.asarray(points, float)
    centre = points.mean(0)
    axis = np.linalg.svd(points - centre, full_matrices=False)[2][0]
    along = (points - centre) @ axis
    ends = [points[along > along.max() - END_SLICE_M].mean(0), points[along < along.min() + END_SLICE_M].mean(0)]
    return {"centre": centre, "length_m": float(np.ptp(along)), "ends": ends}


def shoots(pieces, joint_m=JOINT_M):
    """``{piece: shoot}``. A shoot is named after its smallest piece."""
    names = sorted(pieces)
    ends = np.array([end for name in names for end in pieces[name]["ends"]])
    head = list(range(len(names)))

    def top(k):
        while head[k] != k:
            k = head[k]
        return k

    for one, other in sorted(cKDTree(ends).query_pairs(joint_m)):
        a, b = top(one // 2), top(other // 2)
        head[max(a, b)] = min(a, b)
    return {name: names[top(k)] for k, name in enumerate(names)}


def cylinders(vertices, triangles):
    """``[(start, end, radius)]``: the 50 mm cylinders a component is made of.

    A cylinder's surface has points only on its two end rings. Short edges stay inside a ring, long ones join two rings.
    """
    vertices, triangles = np.asarray(vertices, float), np.asarray(triangles)
    edges = np.unique(np.sort(triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    long = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1) >= RING_EDGE_M
    short = edges[~long]
    graph = coo_matrix((np.ones(len(short)), (short[:, 0], short[:, 1])), shape=(len(vertices),) * 2)
    count, ring = connected_components(graph, directed=False)
    centres = np.array([vertices[ring == k].mean(0) for k in range(count)])
    radii = [float(np.linalg.norm(vertices[ring == k] - centres[k], axis=1).max()) for k in range(count)]
    pairs = np.unique(np.sort(ring[edges[long]], axis=1), axis=0)
    return [(centres[a], centres[b], max(radii[a], radii[b])) for a, b in pairs if a != b]


def shape(vertices, triangles):
    """What the export says about a piece (one straight line through it), and what its cylinders say."""
    vertices, parts = np.asarray(vertices, float), cylinders(vertices, triangles)
    centre = vertices.mean(0)
    axis = np.linalg.svd(vertices - centre, full_matrices=False)[2][0]
    off = vertices - centre - np.outer((vertices - centre) @ axis, axis)
    turned = [np.degrees(np.arccos(min(1.0, abs((b - a) @ axis) / np.linalg.norm(b - a)))) for a, b, _ in parts]
    return {
        "cylinders": len(parts),
        "exported_radius_mm": round(1000 * float(np.linalg.norm(off, axis=1).max()), 2),
        "thickest_cylinder_mm": round(1000 * max(part[2] for part in parts), 2),
        "most_turned_cylinder_deg": round(float(max(turned)), 1),
    }


def shapes_audit(found, recorded, jaw_mm=12.0):
    """``found`` is ``{piece: shape}``. How often the exported radius is a bend and not a thickness."""
    bent = {name for name, row in found.items() if row["cylinders"] > 1}
    more = [
        found[name]["exported_radius_mm"] - found[name]["thickest_cylinder_mm"] for name in recorded if name in bent
    ]
    return {
        "schema_version": 1,
        "kind": "spur_shapes",
        "pieces": len(found),
        "pieces_of_n_cylinders": dict(sorted(Counter(row["cylinders"] for row in found.values()).items())),
        "exported_as_too_thick_for_the_jaw": sum(row["exported_radius_mm"] > jaw_mm for row in found.values()),
        "of_those_thin_enough": sum(
            row["exported_radius_mm"] > jaw_mm >= row["thickest_cylinder_mm"] for row in found.values()
        ),
        "recorded_targets": len(recorded),
        "recorded_targets_bent": len(more),
        "runs_on_bent_targets": sum(count for name, count in recorded.items() if name in bent),
        "radius_too_large_by_mm_median_max": [round(float(np.median(more)), 2), round(max(more), 2)] if more else None,
        "targets": {name: {**found[name], "recorded_runs": count} for name, count in sorted(recorded.items())},
    }


def gaps_m(pieces):
    """For every piece, how far the nearest end of another piece is from its nearer and its farther end."""
    names = sorted(pieces)
    ends = np.array([end for name in names for end in pieces[name]["ends"]])
    tree, out = cKDTree(ends), {}
    for k, name in enumerate(names):
        near = []
        for end in pieces[name]["ends"]:
            apart, which = tree.query(end, 3)
            near.append(float(min(d for d, i in zip(apart, which) if i // 2 != k)))
        out[name] = sorted(near)
    return out


def map_error(trees, seed=20261228):
    """How often the piece nearest to a wrong map point is the right piece, and is at least of the right shoot."""
    rng, out = np.random.default_rng(seed), []
    for error_mm in MAP_ERRORS_MM:
        right, same = [], []
        for pieces, shoot in trees:
            names = sorted(pieces)
            centres = np.array([pieces[name]["centre"] for name in names])
            place = {name: k for k, name in enumerate(names)}
            heads = np.array([place[shoot[name]] for name in names])
            asked = centres[None] + rng.normal(0, error_mm / 1000, (DRAWS, *centres.shape))
            found = cKDTree(centres).query(asked.reshape(-1, 3))[1].reshape(DRAWS, -1)
            right.append((found == np.arange(len(names))).mean(0))
            same.append((heads[found] == heads).mean(0))
        out.append(
            {
                "error_mm_per_axis": error_mm,
                "right_piece": float(np.concatenate(right).mean()),
                "right_shoot": float(np.concatenate(same).mean()),
            }
        )
    return out


def short(target_id):
    tree, number = re.fullmatch(r"tree(\d)_SPUR_component_(\d+)", target_id).groups()
    return f"tree{tree}_{number}"


def recorded_targets(root=RUNS):
    """``{target: number of recorded runs}``."""
    found = Counter()
    for path in Path(root).glob("*/run_*/report.json"):
        target = ((json.loads(path.read_text()).get("blender_scene") or {}).get("target") or {}).get("id") or ""
        if re.fullmatch(r"tree\d_SPUR_component_\d+", target):
            found[short(target)] += 1
    return found


def tracking_again(document, split, shoot_of):
    """The verdict of the tracking benchmark: as registered, by whole shoots, and on shoots the choice never saw."""
    from score_tracking_benchmark import compare_good

    tracker, listed = document["sets"]["held_out"]["tracker"], set(split["runs"]["held_out"])
    rows = [row for row in document["rows"] if row["run"] in listed and "skipped" not in row]
    seen = {shoot_of[short(name)] for name, row in split["spurs"].items() if row["half"] == "development"}
    whole = [{**row, "spur": shoot_of[short(row["spur"])]} for row in rows]
    cases = {
        "as_registered": rows,
        "whole_shoots": whole,
        "whole_shoots_without_a_development_target": [row for row in whole if row["spur"] not in seen],
    }
    keep = ("spurs", "runs", "good", "good_reference", "wrong", "wrong_reference", "accepted_hidden",
            "accepted_hidden_reference", "sign_test_p", "confirmed")  # fmt: skip
    out = {}
    for name, some in cases.items():
        found = compare_good(some, tracker)
        out[name] = {**{key: found[key] for key in keep}, "better": len(found["better"]), "worse": len(found["worse"])}
    return out


def jaw_rule_again(document, split, shoot_of):
    """The two shares of the jaw rule, averaged over whole shoots instead of targets."""
    seen = {shoot_of[short(name)] for name, row in split["spurs"].items() if row["half"] == "development"}

    def average(names):
        groups = defaultdict(list)
        for name in names:
            groups[shoot_of[short(name)]].append(document["by_spur"][name])
        shares = {
            key: float(np.mean([np.mean([one[key] for one in some]) for some in groups.values()]))
            for key in ("wrong_accepted", "right_kept")
        }
        return {"shoots": len(groups), **shares}

    names = sorted(document["by_spur"])
    fresh = [name for name in names if shoot_of[short(name)] not in seen]
    return {"whole_shoots": average(names), "whole_shoots_without_a_development_target": average(fresh)}


def read_orchard():
    """``[(pieces, shoots)]`` of both trees, keyed ``tree0_11607`` as in a target id."""
    import known_map_planner as kmp

    export = kmp.stream_export(kmp.EXPORT_DEFAULT, kmp.ISAAC_PYTHON_DEFAULT, {})
    out = []
    for index, name in enumerate(str(name) for name in export["names"]):
        label = re.fullmatch(r"(tree\d)_SPUR", kmp.mesh_label(name))
        if label:
            points, labels = np.asarray(export[f"v{index}"], float), np.asarray(export[f"c{index}"])
            first = {value: int(np.flatnonzero(labels == value)[0]) for value in np.unique(labels)}
            pieces = {(label[1], number): piece(points[labels == value]) for value, number in first.items()}
            out.append((pieces, shoots(pieces)))
    return out


def components(vertices, triangles, labels):
    """``{first vertex: (vertices, triangles)}``, each component with its own numbering."""
    out = {}
    for value in np.unique(labels):
        mine = np.flatnonzero(labels == value)
        number = np.full(len(vertices), -1)
        number[mine] = np.arange(len(mine))
        out[int(mine[0])] = vertices[mine], number[triangles[labels[triangles[:, 0]] == value]]
    return out


def read_shapes():
    """``{piece: shape}`` of both trees."""
    import known_map_planner as kmp

    export = kmp.stream_export(kmp.EXPORT_DEFAULT, kmp.ISAAC_PYTHON_DEFAULT, {})
    out = {}
    for index, name in enumerate(str(name) for name in export["names"]):
        label = re.fullmatch(r"(tree\d)_SPUR", kmp.mesh_label(name))
        if label:
            mesh = (
                np.asarray(export[f"v{index}"], float),
                np.asarray(export[f"t{index}"]),
                np.asarray(export[f"c{index}"]),
            )
            out.update({f"{label[1]}_{number}": shape(*part) for number, part in components(*mesh).items()})
    return out


def audit(trees, recorded, split, tracking, jaw_rule):
    def called(key):
        return f"{key[0]}_{key[1]}"

    shoot_of = {called(key): called(head) for _, shoot in trees for key, head in shoot.items()}
    lengths = {called(key): 1000 * one["length_m"] for pieces, _ in trees for key, one in pieces.items()}
    gaps = {called(key): 1000 * near[0] for pieces, _ in trees for key, near in gaps_m(pieces).items()}
    members = defaultdict(list)
    for name, head in shoot_of.items():
        members[head].append(name)
    halves = {short(name): row["half"] for name, row in split["spurs"].items()}
    seen = {shoot_of[name] for name, half in halves.items() if half == "development"}
    held = sorted(name for name, half in halves.items() if half != "development")
    targets = {
        name: {
            "shoot": shoot_of[name],
            "pieces_in_the_shoot": len(members[shoot_of[name]]),
            "piece_mm": round(lengths[name], 1),
            "nearest_other_end_mm": round(gaps[name], 2),
            "recorded_runs": recorded.get(name, 0),
            "benchmark_half": halves.get(name),
        }
        for name in sorted(set(halves) | set(recorded))
    }
    return {
        "schema_version": 1,
        "kind": "spur_pieces",
        "joint_m": JOINT_M,
        "pieces": len(shoot_of),
        "shoots": len(members),
        "pieces_in_a_shoot": dict(sorted(Counter(len(some) for some in members.values()).items())),
        "piece_length_mm_10_50_90": [round(float(v), 1) for v in np.percentile(list(lengths.values()), [10, 50, 90])],
        "pieces_with_an_end_within_2_mm_of_another": sum(gap <= 1000 * JOINT_M for gap in gaps.values()),
        "pieces_with_an_end_within_2_to_10_mm_of_another": sum(1000 * JOINT_M < g <= 10 for g in gaps.values()),
        "benchmark": {
            "targets": len(halves),
            "shoots": len({shoot_of[name] for name in halves}),
            "targets_that_are_a_whole_shoot": sum(len(members[shoot_of[name]]) == 1 for name in halves),
            "held_back_targets": len(held),
            "held_back_targets_on_a_shoot_with_a_development_target": [n for n in held if shoot_of[n] in seen],
        },
        "recorded": {
            "targets": len(recorded),
            "shoots": len({shoot_of[name] for name in recorded}),
            "runs": sum(recorded.values()),
        },
        "map_error": map_error(trees),
        "tracking_benchmark": tracking_again(tracking, split, shoot_of),
        "jaw_rule": jaw_rule_again(jaw_rule, split, shoot_of),
        "targets": targets,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shapes", action="store_true", help="the radius and the bend of the pieces instead")
    args = parser.parse_args(argv)
    if args.shapes:
        found = shapes_audit(read_shapes(), recorded_targets())
        rows = ",\n".join(f"  {json.dumps(name)}: {json.dumps(row)}" for name, row in found.pop("targets").items())
        args.output.write_text(json.dumps(found, indent=1)[:-2] + f',\n "targets": {{\n{rows}\n }}\n}}\n')
        print(json.dumps(found, indent=1))
        return 0
    split, tracking, jaw_rule = (json.loads(path.read_text()) for path in (SPLIT, TRACKING, JAW_RULE))
    found = audit(read_orchard(), recorded_targets(), split, tracking, jaw_rule)
    args.output.write_text(json.dumps(found, indent=1) + "\n")
    print(json.dumps({key: value for key, value in found.items() if key != "targets"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
