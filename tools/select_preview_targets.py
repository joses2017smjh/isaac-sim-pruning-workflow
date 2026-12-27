#!/usr/bin/env python3
"""Order the spurs that have never been recorded, for a preview sweep. CPU only; needs USD to read the export.

The pool is the jaw-fit pool every earlier register was drawn from (tools/enumerate_spur_targets.py). Two kinds of
spur are left out before anything is drawn:

  * a spur the ground screen of November 25 puts beneath the orchard's ground at the home pose;
  * a spur named in any earlier target register under docs/evidence, which is every spur a recording was ever
    planned on.

What is left is shuffled per tree with a fixed seed, and the two trees are interleaved, so a sweep that runs out
of time part of the way down the list has seen both trees about equally. No spur is chosen by hand, and no
image is looked at.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import enumerate_spur_targets as pool_tool  # noqa: E402

SCHEMA_VERSION = 1
GROUND_SCREEN = "docs/evidence/ground_screen_2026-11-25.json"
SCOPE = (
    "Ordered list of never-recorded spurs for a preview sweep: the start pose only, one preview per spur, as many "
    "as fit in one allocation. A measurement of cost and of how many previews are usable. Not graded, not a "
    "success rate, and no network is trained or tested on these spurs here."
)


def never_recorded(accepted_by_tree, beneath, registered):
    """Per tree, the pool's spurs that are neither beneath the ground nor in an earlier register, by vertex."""
    return {
        tree: sorted(
            (
                item
                for item in accepted
                if (tree, item["component_first_vertex"]) not in beneath
                and (tree, item["component_first_vertex"]) not in registered
            ),
            key=lambda item: item["component_first_vertex"],
        )
        for tree, accepted in accepted_by_tree.items()
    }


def interleaved(left_by_tree, per_tree, seed):
    """Shuffle each tree's spurs with its own seeded generator, take ``per_tree``, and alternate the trees."""
    drawn = {}
    for tree in sorted(left_by_tree):
        spurs = list(left_by_tree[tree])
        if len(spurs) < per_tree:
            raise ValueError(f"tree{tree} has {len(spurs)} never-recorded spurs, fewer than the requested {per_tree}")
        random.Random(f"{seed}:preview:tree{tree}").shuffle(spurs)
        drawn[tree] = spurs[:per_tree]
    ordered = []
    for position in range(per_tree):
        for tree in sorted(drawn):
            item = drawn[tree][position]
            ordered.append(
                {
                    "target_tree_index": tree,
                    "component_first_vertex": item["component_first_vertex"],
                    "max_radius_m": item["max_radius_m"],
                    "length_m": item["length_m"],
                    "axis": item["axis"],
                    "source_center_m": item["center_m"],
                }
            )
    return ordered


def earlier_registers(evidence_dir, exclude):
    """``(spurs, {file name: sha256})`` over every target register already in the evidence directory."""
    spurs, digests = set(), {}
    for path in sorted(Path(evidence_dir).glob("eval_targets_*.json")):
        if path.name == exclude:
            continue
        document = json.loads(path.read_text())
        spurs |= {(int(t["target_tree_index"]), int(t["component_first_vertex"])) for t in document["targets"]}
        digests[path.name] = pool_tool.sha256(path)
    return spurs, digests


def build(export_dir, per_tree, seed, max_radius_m, output_name):
    trees = (0, 1)
    digests = pool_tool.verify_export(export_dir, trees)
    accepted_by_tree, populations = {}, {}
    for tree in trees:
        measured = pool_tool.enumerate_tree(export_dir, tree)
        accepted, _ = pool_tool.screen_candidates(measured, max_radius_m)
        accepted_by_tree[tree] = accepted
        populations[f"tree{tree}"] = {"measured_components": len(measured), "screened_in": len(accepted)}
    screen = json.loads((ROOT / GROUND_SCREEN).read_text())
    beneath = {(int(row["tree"]), int(row["first_vertex"])) for row in screen["rows"] if row["any_beneath"]}
    registered, register_digests = earlier_registers(ROOT / "docs/evidence", output_name)
    left = never_recorded(accepted_by_tree, beneath, registered)
    for tree in trees:
        pool = {(tree, item["component_first_vertex"]) for item in accepted_by_tree[tree]}
        populations[f"tree{tree}"].update(
            beneath_the_ground=len(pool & beneath),
            in_an_earlier_register=len(pool & registered),
            never_recorded=len(left[tree]),
        )
    targets = interleaved(left, per_tree, seed)
    return {
        "schema_version": SCHEMA_VERSION,
        "scope": SCOPE,
        "export_dir": str(export_dir),
        "export_sha256": digests,
        "enumerator_sha256": pool_tool.sha256(Path(pool_tool.__file__).resolve()),
        "selector_sha256": pool_tool.sha256(Path(__file__).resolve()),
        "selection_rule": (
            "Measure every connected component of each tree's SPUR mesh; keep those with "
            f"0 < max_radius_m <= {max_radius_m}; drop every spur that {GROUND_SCREEN} puts beneath the ground and "
            "every spur named in an earlier docs/evidence/eval_targets_*.json; shuffle what is left per tree with "
            f"seed '{seed}:preview:tree<N>' over the spurs ordered by component_first_vertex; take the first "
            f"{per_tree} of each tree and alternate tree0, tree1."
        ),
        "seed": seed,
        "targets_per_tree": per_tree,
        "max_radius_m": max_radius_m,
        "populations": populations,
        "ground_screen": {"path": GROUND_SCREEN, "sha256": pool_tool.sha256(ROOT / GROUND_SCREEN)},
        "earlier_registers_sha256": register_digests,
        "target_count": len(targets),
        "targets": targets,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--export-dir", type=Path, default=Path("artifacts/blender_scene/orchard_two_trees_v1"))
    parser.add_argument("--output", required=True, type=Path, help="New JSON file; never overwritten")
    parser.add_argument("--per-tree", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--max-radius-m", type=float, default=pool_tool.DEFAULT_MAX_RADIUS_M)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    document = build(args.export_dir, args.per_tree, args.seed, args.max_radius_m, args.output.name)
    args.output.write_text(json.dumps(document, indent=2) + "\n")
    print(json.dumps({k: document[k] for k in ("populations", "target_count", "selection_rule")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
