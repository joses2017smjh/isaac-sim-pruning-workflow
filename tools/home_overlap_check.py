#!/usr/bin/env python3
"""What the known-map planner's home-pose clearance says about a spur's layout. CPU only; computes no geometry.

The recorder refuses a layout when the settled robot touches the orchard with more than 5 N
(hpc/inner/render_pruning_workflow.py). For every spur of the jaw-fit pool, the known-map planner measured the
signed clearance between the robot's link hulls at the settled home and the orchard placed as the recorder
places it (``home_check`` in tools/known_map_planner.py). Those figures were committed on October 4, 2026, in
docs/evidence/search_known_map_planner_2026-10-04.json. This tool reads them and nothing else: a clearance
below zero is an overlap, and an overlap predicts a refusal. The same file says whether the model sees the
seed from the home pose.

  predictions()   the committed figures per spur
  verify_inputs() whether the geometry they were computed from is still the geometry in the repository
  cross           compare the predictions with what recorder runs did at their start-up check

A comparison is a count of agreements, not a grade: no run is scored here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = 1
SEARCH = "docs/evidence/search_known_map_planner_2026-10-04.json"
ACCEPTANCE = "docs/evidence/acceptance_known_map_planner_2026-10-04.json"
#: The recorder's rule: the largest start-up contact force on a robot link, above which the layout is refused.
STARTUP_CONTACT_LIMIT_N = 5.0
#: The layout every figure in the search file was computed for (tools/known_map_planner.py).
ORCHARD_YAW_DEG = 150.0
ROBOT_BASE_HEIGHT_M = 0.70
#: Where the search file's inputs live in a checkout, by the first directory of their path that names one.
INPUT_ROOTS = {
    "artifacts": ("geometry", ""),
    "third_party": ("geometry", ""),
    "runs": ("home_pose", "artifacts/vision_robustness"),
    "docs": ("document", ""),
}
RULE = "predicted refused when the committed home_min_clear_m is below zero, predicted to start otherwise"
#: Chosen on December 27, 2026, after the comparison with every earlier run: of the spurs recorded with a
#: clearance from zero up to this, most were refused, all against a trellis wire. Below it the model's answer
#: is not relied on. It is a reading of past runs, not a rule fixed before them.
NEAR_ZERO_M = 0.005
CLASSES = ("overlap", "near_zero", "clear")


def clearance_class(clear_m):
    """``overlap`` below zero, ``near_zero`` from zero up to ``NEAR_ZERO_M``, ``clear`` from there."""
    return "overlap" if clear_m < 0.0 else "near_zero" if clear_m < NEAR_ZERO_M else "clear"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_search(path=None):
    path = ROOT / SEARCH if path is None else Path(path)
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("kind") != "search" or "units" not in document:
        raise ValueError(f"{path} is not the known-map planner's search file")
    return document


def predictions(search):
    """``{(tree, first vertex): prediction}`` for every spur the search measured."""
    out = {}
    for key, unit in search["units"].items():
        tree, _, vertex = key.partition("_")
        if not tree.startswith("tree") or "home_min_clear_m" not in unit:
            raise ValueError(f"unexpected unit in the search file: {key}")
        clear = float(unit["home_min_clear_m"])
        overlap = clear < 0.0
        out[(int(tree[4:]), int(vertex))] = {
            "home_min_clear_m": clear,
            "home_min_link": unit["home_min_link"],
            "home_min_obj": unit["home_min_obj"],
            "predicted": "refused" if overlap else "starts",
            "clearance_class": clearance_class(clear),
            # The model looks for the seed only from a home it finds free of overlap.
            "visible_at_home": (
                None if overlap else bool(unit["seed_in_fov_home"] is True and unit["seed_los_blocked_home"] is False)
            ),
        }
    return out


def _input_location(name, root):
    """``(kind, path in this checkout)`` of one input the search file names by its path on another machine."""
    parts = Path(name).parts
    for index, part in enumerate(parts):
        if part in INPUT_ROOTS:
            kind, prefix = INPUT_ROOTS[part]
            rest = parts[index + 1 :] if part == "runs" else parts[index:]
            return kind, Path(root).joinpath(prefix, *rest)
    return "unknown", None


def verify_inputs(search, root=ROOT):
    """Compare the inputs' hashes in the search file with the files here. Returns what matched, by kind.

    ``geometry`` is the orchard export, the robot description and its collision meshes; ``home_pose`` is the
    recorded run the model took its settled home from. A document (a register or the scope note) can have had
    dated text appended since and is listed without being part of the geometry.
    """
    report = {
        kind: {"matched": [], "differs": [], "absent": []} for kind in ("geometry", "home_pose", "document", "unknown")
    }
    for name, expected in sorted(search["inputs_sha256"].items()):
        kind, path = _input_location(name, root)
        if path is None or not path.is_file():
            report[kind]["absent"].append(name)
        elif sha256(path) == expected:
            report[kind]["matched"].append(name)
        else:
            report[kind]["differs"].append(name)
    report["geometry_unchanged"] = bool(
        not report["geometry"]["differs"]
        and not report["geometry"]["absent"]
        and not report["home_pose"]["differs"]
        and report["geometry"]["matched"]
    )
    return report


def require_unchanged_geometry(search, root=ROOT):
    report = verify_inputs(search, root)
    if not report["geometry_unchanged"]:
        raise ValueError(
            "the search file's figures were computed from geometry that is not the geometry here: "
            f"differs {report['geometry']['differs'] + report['home_pose']['differs']}, "
            f"absent {report['geometry']['absent']}"
        )
    return report


def acceptance_refusals(path=None):
    """The refused layouts the model had to reproduce before it was accepted: not new evidence for it."""
    path = ROOT / ACCEPTANCE if path is None else Path(path)
    checks = json.loads(path.read_text(encoding="utf-8"))["items"]["refused_layouts"]["checks"]
    return {int(check["target"]) for check in checks}


def run_outcome(report):
    """One recorder report at the start-up check: ``None`` if it never got there or used another layout."""
    scene = report.get("blender_scene")
    force = report.get("startup_contact_force_n")
    if not isinstance(scene, dict) or force is None:
        return None
    if float(scene.get("yaw_degrees", ORCHARD_YAW_DEG)) != ORCHARD_YAW_DEG:
        return None
    if float(scene.get("robot_base_height_m", ROBOT_BASE_HEIGHT_M)) != ROBOT_BASE_HEIGHT_M:
        return None
    tree = scene.get("target_tree_index", 1 if str(scene.get("tree_path", "")).endswith("Tree1") else 0)
    vertex = scene["target"]["source_component"]["component_first_vertex"]
    force = float(force)
    return {"spur": (int(tree), int(vertex)), "force_n": force, "refused": force > STARTUP_CONTACT_LIMIT_N}


def collect_runs(report_paths):
    """Recorder reports grouped by spur. Returns ``(by spur, how many reports were read, how many reached)``."""
    by_spur, read, reached = {}, 0, 0
    for path in report_paths:
        try:
            report = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        read += 1
        outcome = run_outcome(report)
        if outcome is None:
            continue
        reached += 1
        by_spur.setdefault(outcome["spur"], []).append(
            {"run": str(Path(path).parent), "force_n": outcome["force_n"], "refused": outcome["refused"]}
        )
    return by_spur, read, reached


def _table(rows):
    names = (
        "predicted_refused_observed_refused",
        "predicted_refused_observed_started",
        "predicted_starts_observed_refused",
        "predicted_starts_observed_started",
        "observed_both",
        "not_in_the_search",
    )
    table = dict.fromkeys(names, 0)
    for row in rows:
        if row["predicted"] is None:
            table["not_in_the_search"] += 1
        elif row["observed"] == "both":
            table["observed_both"] += 1
        else:
            table[f"predicted_{row['predicted']}_observed_{row['observed']}"] += 1
    table["spurs"] = len(rows)
    table["agree"] = table["predicted_refused_observed_refused"] + table["predicted_starts_observed_started"]
    table["disagree"] = table["predicted_refused_observed_started"] + table["predicted_starts_observed_refused"]
    table["by_clearance_class"] = {
        name: {
            outcome: sum(row["clearance_class"] == name and row["observed"] == outcome for row in rows)
            for outcome in ("refused", "started")
        }
        for name in CLASSES
    }
    return table


def cross(search, by_spur, in_acceptance=frozenset(), groups=None):
    """Predictions against outcomes, one row per spur. ``groups`` names subsets of spurs to count on their own."""
    predicted = predictions(search)
    rows = []
    for spur in sorted(by_spur):
        runs = by_spur[spur]
        refused = sum(run["refused"] for run in runs)
        entry = predicted.get(spur)
        rows.append(
            {
                "tree": spur[0],
                "first_vertex": spur[1],
                "home_min_clear_m": None if entry is None else entry["home_min_clear_m"],
                "home_min_link": None if entry is None else entry["home_min_link"],
                "home_min_obj": None if entry is None else entry["home_min_obj"],
                "predicted": None if entry is None else entry["predicted"],
                "clearance_class": None if entry is None else entry["clearance_class"],
                "runs": len(runs),
                "refused_runs": refused,
                "largest_force_n": max(run["force_n"] for run in runs),
                "observed": "refused" if refused == len(runs) else "started" if refused == 0 else "both",
                "in_the_models_acceptance_test": spur[1] in in_acceptance,
            }
        )
    counts = {
        "all": _table(rows),
        "outside_the_models_acceptance_test": _table([r for r in rows if not r["in_the_models_acceptance_test"]]),
    }
    for name, spurs in (groups or {}).items():
        counts[name] = _table([row for row in rows if (row["tree"], row["first_vertex"]) in spurs])
    decided = [row for row in rows if row["predicted"] is not None and row["observed"] != "both"]
    refused_side = [row["home_min_clear_m"] for row in decided if row["observed"] == "refused"]
    started_side = [row["home_min_clear_m"] for row in decided if row["observed"] == "started"]
    return {
        "counts": counts,
        "disagreements": [row for row in decided if (row["predicted"] == "refused") != (row["observed"] == "refused")],
        "clearance_nearest_zero_m": {
            "largest_among_refused": max(refused_side) if refused_side else None,
            "smallest_among_started": min(started_side) if started_side else None,
        },
        "spurs": rows,
    }


def _shown(path):
    """A path inside the repository by its place in it; any other as given."""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--search", type=Path, default=ROOT / SEARCH)
    parser.add_argument("--runs-root", type=Path, action="append", default=[], help="<root>/<batch>/run_*/report.json")
    parser.add_argument("--sweep", type=Path, action="append", default=[], help="A preview sweep's batch directory")
    parser.add_argument("--output", required=True, type=Path, help="New JSON file; never overwritten")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    search = load_search(args.search)
    inputs = verify_inputs(search)
    paths, groups, sources = [], {}, []
    for root in args.runs_root:
        found = sorted(root.glob("*/run_*/report.json"))
        paths += found
        sources.append({"kind": "recorded_runs", "root": str(root), "run_directories_with_a_report": len(found)})
    for batch in args.sweep:
        found = sorted(batch.glob("previews/run_*/report.json"))
        paths += found
        groups[f"sweep_{batch.name}"] = set(collect_runs(found)[0])
        sources.append({"kind": "preview_sweep", "batch": str(batch), "run_directories_with_a_report": len(found)})
    by_spur, read, reached = collect_runs(paths)
    document = {
        "schema_version": SCHEMA_VERSION,
        "label": (
            "The known-map planner's home-pose clearance against the recorder's start-up check. A count of "
            "agreements made after the runs; the clearance figures were committed on October 4, 2026."
        ),
        "rule": RULE,
        "near_zero_m": NEAR_ZERO_M,
        "recorder_rule": f"refused when the largest start-up contact force on a robot link exceeds "
        f"{STARTUP_CONTACT_LIMIT_N:g} N",
        "search": {"path": _shown(args.search), "sha256": sha256(args.search)},
        "inputs_check": inputs,
        "sources": sources,
        "reports_read": read,
        "reports_that_reached_the_check": reached,
        **cross(search, by_spur, acceptance_refusals(), groups),
    }
    args.output.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: document[k] for k in ("reports_read", "reports_that_reached_the_check", "counts")}, indent=2))
    print(json.dumps({"disagreements": document["disagreements"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
