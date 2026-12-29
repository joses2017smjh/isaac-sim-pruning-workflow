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
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "source/isaaclab_pruning")]

RUNS = ROOT / "artifacts/vision_robustness"
EVIDENCE = ROOT / "docs/evidence"
SPLIT = EVIDENCE / "tracking_benchmark_split_2026-12-28.json"
TRACKING = EVIDENCE / "tracking_benchmark_held_out_2026-12-28.json"
JAW_RULE = EVIDENCE / "jaw_rule_verdict_2026-12-28.json"
JOINT_M = 0.002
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
    args = parser.parse_args(argv)
    split, tracking, jaw_rule = (json.loads(path.read_text()) for path in (SPLIT, TRACKING, JAW_RULE))
    found = audit(read_orchard(), recorded_targets(), split, tracking, jaw_rule)
    args.output.write_text(json.dumps(found, indent=1) + "\n")
    print(json.dumps({key: value for key, value in found.items() if key != "targets"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
