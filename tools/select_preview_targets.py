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

``--continue-from`` builds the list of a second sweep instead (December 27, 2026). The first sweep's list was
drawn without the known-map planner's home-pose clearance, and 14 of its 23 started spurs were layouts the
recorder refused at start-up. The second list has three parts, in this order, and every spur carries what that
clearance says about it (tools/home_overlap_check.py), written down before the job:

  carried_over  the first list's spurs that were never started, all of them, in that list's order;
  near_zero     every other never-recorded spur whose clearance is from zero up to 5 mm, where the model's
                answer has been wrong before;
  fresh         never-recorded spurs with at least 5 mm of clearance, shuffled per tree and interleaved.

``--rest-of`` builds a third sweep's list (December 27, 2026): every spur no sweep has started that the same check
puts at 5 mm or more and whose seed the model sees from the home pose. One part, ``clear_and_visible``.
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
import home_overlap_check as home_tool  # noqa: E402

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


def _target(tree, item):
    return {
        "target_tree_index": tree,
        "component_first_vertex": item["component_first_vertex"],
        "max_radius_m": item["max_radius_m"],
        "length_m": item["length_m"],
        "axis": item["axis"],
        "source_center_m": item["center_m"],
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
            ordered.append(_target(tree, drawn[tree][position]))
    return ordered


def continued(earlier_targets, started, left_by_tree, home, fresh_per_tree, seed):
    """The second sweep's list: the first list's unstarted spurs, the near-zero spurs, then fresh ones.

    ``home`` is ``home_overlap_check.predictions``. Each target gets its ``list_part`` and its ``home_check``.
    A never-recorded spur the search file does not name is in no part, because nothing is predicted for it.
    """
    carried = [
        dict(target)
        for target in earlier_targets
        if (int(target["target_tree_index"]), int(target["component_first_vertex"])) not in started
    ]
    by_class = {name: {} for name in home_tool.CLASSES}
    for tree in sorted(left_by_tree):
        for item in left_by_tree[tree]:
            entry = home.get((tree, item["component_first_vertex"]))
            if entry is not None:
                by_class[entry["clearance_class"]].setdefault(tree, []).append(item)
    near_zero = [_target(tree, item) for tree in sorted(by_class["near_zero"]) for item in by_class["near_zero"][tree]]
    fresh = interleaved(by_class["clear"], fresh_per_tree, seed)
    ordered = []
    for part, targets in (("carried_over", carried), ("near_zero", near_zero), ("fresh", fresh)):
        for target in targets:
            key = (int(target["target_tree_index"]), int(target["component_first_vertex"]))
            if key not in home:
                raise ValueError(f"tree{key[0]} spur {key[1]} of the {part} part is not in the planner's search file")
            ordered.append({**target, "list_part": part, "home_check": dict(home[key])})
    keys = [(t["target_tree_index"], t["component_first_vertex"]) for t in ordered]
    if len(set(keys)) != len(keys):
        raise ValueError("a spur is in more than one part of the list")
    return ordered


def alternated(left_by_tree, seed):
    """Shuffle each tree's spurs with its own seeded generator and alternate the trees until both are used up."""
    drawn = {}
    for tree in sorted(left_by_tree):
        drawn[tree] = list(left_by_tree[tree])
        random.Random(f"{seed}:preview:tree{tree}").shuffle(drawn[tree])
    longest = max((len(spurs) for spurs in drawn.values()), default=0)
    return [_target(tree, drawn[tree][i]) for i in range(longest) for tree in sorted(drawn) if i < len(drawn[tree])]


def clear_and_visible(left_by_tree, home, seed):
    """Every spur in ``left_by_tree`` with at least ``NEAR_ZERO_M`` of clearance and a seed the model sees."""
    kept = {
        tree: [
            item
            for item in items
            if (entry := home.get((tree, item["component_first_vertex"]))) is not None
            and entry["clearance_class"] == "clear"
            and entry["visible_at_home"] is True
        ]
        for tree, items in left_by_tree.items()
    }
    return [
        {
            **target,
            "list_part": "clear_and_visible",
            "home_check": dict(home[(target["target_tree_index"], target["component_first_vertex"])]),
        }
        for target in alternated(kept, seed)
    ]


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


def build_continued(export_dir, fresh_per_tree, seed, max_radius_m, output_name, earlier_path, summary_path):
    """The register of a second sweep that continues ``earlier_path``, whose sweep ``summary_path`` describes."""
    earlier_path, summary_path = Path(earlier_path), Path(summary_path)
    left, document = survey(export_dir, max_radius_m, output_name)
    if earlier_path.name not in document["earlier_registers_sha256"]:
        raise ValueError(f"{earlier_path.name} is not among the registers in docs/evidence")
    earlier = json.loads(earlier_path.read_text())
    summary = json.loads(summary_path.read_text())
    started = {(int(row["tree"]), int(row["first_vertex"])) for row in summary["spurs"]}
    listed = {(int(t["target_tree_index"]), int(t["component_first_vertex"])) for t in earlier["targets"]}
    if not started <= listed:
        raise ValueError("the summary names spurs the earlier register does not list")
    search = home_tool.load_search()
    inputs = home_tool.require_unchanged_geometry(search)
    targets = continued(earlier["targets"], started, left, home_tool.predictions(search), fresh_per_tree, seed)
    parts = {}
    for target in targets:
        part = parts.setdefault(target["list_part"], {"listed": 0, **dict.fromkeys(home_tool.CLASSES, 0)})
        part["listed"] += 1
        part[target["home_check"]["clearance_class"]] += 1
        if target["home_check"]["visible_at_home"] is False:
            part["not_visible_at_home"] = part.get("not_visible_at_home", 0) + 1
    document.update(
        scope=SCOPE + " A second sweep: it continues the first list and adds spurs the home check expects to start.",
        selection_rule=(
            f"Three parts, in this order. carried_over: every spur of {earlier_path.name} that the sweep "
            f"summarised in {summary_path.name} never started, in that register's order. near_zero: every "
            "spur left after the first register's own rule (jaw fit, not beneath the ground, in no register, "
            f"that register included) whose home-pose clearance in {home_tool.SEARCH} is from 0 up to "
            f"{home_tool.NEAR_ZERO_M} m, by tree then vertex. fresh: of the same spurs, those with at least "
            f"{home_tool.NEAR_ZERO_M} m of clearance, shuffled per tree with seed '{seed}:preview:tree<N>' over "
            f"the spurs ordered by component_first_vertex, the first {fresh_per_tree} of each tree, alternating "
            "tree0, tree1. No spur with a clearance below zero is added; the carried-over part keeps its own."
        ),
        seed=seed,
        fresh_per_tree=fresh_per_tree,
        continues={
            "register": {"path": f"docs/evidence/{earlier_path.name}", "sha256": pool_tool.sha256(earlier_path)},
            "sweep_summary": {"path": f"docs/evidence/{summary_path.name}", "sha256": pool_tool.sha256(summary_path)},
            "listed": len(listed),
            "started": len(started),
            "carried_over": len(listed) - len(started),
        },
        home_check={
            "search": {"path": home_tool.SEARCH, "sha256": pool_tool.sha256(ROOT / home_tool.SEARCH)},
            "rule": home_tool.RULE,
            "near_zero_m": home_tool.NEAR_ZERO_M,
            "geometry_unchanged": inputs["geometry_unchanged"],
            "inputs_matched": {kind: len(inputs[kind]["matched"]) for kind in ("geometry", "home_pose")},
        },
        parts=parts,
        target_count=len(targets),
        targets=targets,
    )
    return document


def build_rest(export_dir, seed, max_radius_m, output_name, register_paths, summary_paths):
    """The register of a third sweep: what ``register_paths`` and their sweeps left, if clear and visible."""
    listed, started = set(), set()
    for path in register_paths:
        listed |= {
            (int(t["target_tree_index"]), int(t["component_first_vertex"]))
            for t in json.loads(Path(path).read_text())["targets"]
        }
    for path in summary_paths:
        started |= {(int(row["tree"]), int(row["first_vertex"])) for row in json.loads(Path(path).read_text())["spurs"]}
    if not started <= listed:
        raise ValueError("a summary names spurs none of the preview registers lists")
    # A spur that a preview register lists and no sweep started has still never been recorded.
    left, document = survey(export_dir, max_radius_m, output_name, unstarted=listed - started)
    search = home_tool.load_search()
    inputs = home_tool.require_unchanged_geometry(search)
    home = home_tool.predictions(search)
    targets = clear_and_visible(left, home, seed)
    classes = [home.get((tree, item["component_first_vertex"])) for tree in left for item in left[tree]]

    def cited(paths):
        return [{"path": f"docs/evidence/{Path(p).name}", "sha256": pool_tool.sha256(Path(p))} for p in paths]

    document.update(
        scope=SCOPE + " A third sweep: the spurs left that the home check expects to start and to show their seed.",
        selection_rule=(
            "One part, clear_and_visible: every jaw-fit spur that is not beneath the ground, is in no register other "
            "than the preview registers named under 'continues', was started by none of their sweeps, has at least "
            f"{home_tool.NEAR_ZERO_M} m of home-pose clearance in {home_tool.SEARCH}, and whose seed that file marks "
            f"visible from home. Shuffled per tree with seed '{seed}:preview:tree<N>' over the spurs ordered by "
            "component_first_vertex, alternating tree0, tree1 until both are used up."
        ),
        sweep=3,
        seed=seed,
        continues={
            "registers": cited(register_paths),
            "sweep_summaries": cited(summary_paths),
            "started": len(started),
        },
        home_check={
            "search": {"path": home_tool.SEARCH, "sha256": pool_tool.sha256(ROOT / home_tool.SEARCH)},
            "rule": home_tool.RULE,
            "near_zero_m": home_tool.NEAR_ZERO_M,
            "geometry_unchanged": inputs["geometry_unchanged"],
            "inputs_matched": {kind: len(inputs[kind]["matched"]) for kind in ("geometry", "home_pose")},
        },
        left_by_class={
            **{
                name: sum(c is not None and c["clearance_class"] == name for c in classes) for name in home_tool.CLASSES
            },
            "clear_and_seed_not_visible": sum(
                c is not None and c["clearance_class"] == "clear" and c["visible_at_home"] is not True for c in classes
            ),
            "not_in_the_search_file": sum(c is None for c in classes),
        },
        parts={"clear_and_visible": {"listed": len(targets)}},
        target_count=len(targets),
        targets=targets,
    )
    return document


def survey(export_dir, max_radius_m, output_name, unstarted=frozenset()):
    """The never-recorded spurs per tree, and the register fields that say how they were arrived at.

    ``unstarted`` are spurs a register names that no sweep has started: they count as never recorded.
    """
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
    registered -= unstarted
    left = never_recorded(accepted_by_tree, beneath, registered)
    for tree in trees:
        pool = {(tree, item["component_first_vertex"]) for item in accepted_by_tree[tree]}
        populations[f"tree{tree}"].update(
            beneath_the_ground=len(pool & beneath),
            in_an_earlier_register=len(pool & registered),
            never_recorded=len(left[tree]),
        )
    fields = {
        "schema_version": SCHEMA_VERSION,
        "scope": SCOPE,
        "export_dir": str(export_dir),
        "export_sha256": digests,
        "enumerator_sha256": pool_tool.sha256(Path(pool_tool.__file__).resolve()),
        "selector_sha256": pool_tool.sha256(Path(__file__).resolve()),
        "max_radius_m": max_radius_m,
        "populations": populations,
        "ground_screen": {"path": GROUND_SCREEN, "sha256": pool_tool.sha256(ROOT / GROUND_SCREEN)},
        "earlier_registers_sha256": register_digests,
    }
    return left, fields


def build(export_dir, per_tree, seed, max_radius_m, output_name):
    left, fields = survey(export_dir, max_radius_m, output_name)
    targets = interleaved(left, per_tree, seed)
    return {
        "schema_version": fields["schema_version"],
        "scope": fields["scope"],
        "export_dir": fields["export_dir"],
        "export_sha256": fields["export_sha256"],
        "enumerator_sha256": fields["enumerator_sha256"],
        "selector_sha256": fields["selector_sha256"],
        "selection_rule": (
            "Measure every connected component of each tree's SPUR mesh; keep those with "
            f"0 < max_radius_m <= {max_radius_m}; drop every spur that {GROUND_SCREEN} puts beneath the ground and "
            "every spur named in an earlier docs/evidence/eval_targets_*.json; shuffle what is left per tree with "
            f"seed '{seed}:preview:tree<N>' over the spurs ordered by component_first_vertex; take the first "
            f"{per_tree} of each tree and alternate tree0, tree1."
        ),
        "seed": seed,
        "targets_per_tree": per_tree,
        "max_radius_m": fields["max_radius_m"],
        "populations": fields["populations"],
        "ground_screen": fields["ground_screen"],
        "earlier_registers_sha256": fields["earlier_registers_sha256"],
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
    parser.add_argument("--continue-from", type=Path, help="An earlier preview register: build a second sweep's list")
    parser.add_argument("--started-in", type=Path, help="The earlier sweep's summary, naming the spurs it started")
    parser.add_argument("--fresh-per-tree", type=int, default=20)
    parser.add_argument("--rest-of", type=Path, nargs="+", help="Earlier preview registers: build a third list")
    parser.add_argument("--summaries", type=Path, nargs="+", help="Their sweeps' summaries, with --rest-of")
    args = parser.parse_args(argv)
    if (args.rest_of is None) != (args.summaries is None) or (args.rest_of and args.continue_from):
        parser.error("--rest-of goes with --summaries and not with --continue-from")
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    if (args.continue_from is None) != (args.started_in is None):
        parser.error("--continue-from and --started-in go together")
    if args.rest_of is not None:
        document = build_rest(
            args.export_dir, args.seed, args.max_radius_m, args.output.name, args.rest_of, args.summaries
        )
    elif args.continue_from is not None:
        document = build_continued(
            args.export_dir,
            args.fresh_per_tree,
            args.seed,
            args.max_radius_m,
            args.output.name,
            args.continue_from,
            args.started_in,
        )
    else:
        document = build(args.export_dir, args.per_tree, args.seed, args.max_radius_m, args.output.name)
    args.output.write_text(json.dumps(document, indent=2) + "\n")
    shown = ("populations", "target_count", "selection_rule", "parts", "continues", "left_by_class")
    print(json.dumps({k: document[k] for k in shown if k in document}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
