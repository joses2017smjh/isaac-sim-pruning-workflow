#!/usr/bin/env python3
"""Count what a preview sweep cost and how many of its previews are usable. CPU only; reads no image.

Reads the sweep's own record (``preview_sweep_results.json``, written by tools/run_preview_sweep.py) and each
spur's report. "Usable" is the test tools/build_branch_finder_index.py applies to a preview before a branch
finder may train or be tested on it: the two preview files exist, the recorder wrote the seed pixel and found
it visible, and the pixel is at least 8 px inside the image. Nothing is graded and no network is run.

A plan can carry, per spur, what the known-map planner's home-pose clearance expected of the recorder's
start-up check (tools/home_overlap_check.py). The summary then counts how often the check went that way, and
how often the model's "seed visible from home" matched the recorder's own verdict. These are counts of
agreement between a model and the simulator; they grade nothing.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from build_branch_finder_index import BORDER_PX, inside  # noqa: E402
from run_preview_sweep import PREVIEW_FILES, RESULTS_NAME  # noqa: E402

SCHEMA_VERSION = 1
#: The four parts of one spur's wall time, in order, and the two clock readings each lies between.
STAGES = (
    ("launch_to_recorder_start_s", "launched_unix_s", "recorder_start_unix_s"),
    ("recorder_start_to_scene_ready_s", "recorder_start_unix_s", "scene_ready_unix_s"),
    ("scene_ready_to_preview_written_s", "scene_ready_unix_s", "preview_written_unix_s"),
    ("preview_written_to_exit_s", "preview_written_unix_s", "ended_unix_s"),
)


def spur_row(batch, spur):
    """One spur: is its preview usable, and where did its seconds go."""
    output = Path(batch) / spur["output"]
    files = all((output / name).is_file() and (output / name).stat().st_size > 0 for name in PREVIEW_FILES)
    pixel = spur.get("seed_pixel_xy")
    visible = spur.get("oracle_visible") is True
    is_inside = inside(pixel)
    clock = dict(spur.get("recorder_clock") or {})
    clock.update(launched_unix_s=spur["launched_unix_s"], ended_unix_s=spur["ended_unix_s"])
    stages = {
        name: (clock[end] - clock[start] if start in clock and end in clock else None) for name, start, end in STAGES
    }
    return {
        "index": spur["index"],
        "tree": spur["target_tree_index"],
        "first_vertex": spur["component_first_vertex"],
        "mode": spur["mode"],
        "wall_s": spur["wall_s"],
        "timed_out": spur["timed_out"],
        "preview_complete": bool(spur["preview_complete"] and files),
        "oracle_visible": visible,
        "inside_border": is_inside,
        "usable": bool(spur["preview_complete"] and files and visible and is_inside),
        "stage": spur.get("stage"),
        "error": (spur.get("error") or "")[:200] or None,
        "stages_s": stages,
        "exit_code": spur.get("exit_code"),
        # Absent from the first sweep's record, which did not tell a refused layout from another failure.
        "layout_refused": spur.get("layout_refused"),
        "startup_contact_force_n": spur.get("startup_contact_force_n"),
        "list_part": spur.get("list_part"),
        "home_check": spur.get("home_check"),
        "agrees_with_home_check": spur.get("agrees_with_home_check"),
    }


def home_check_counts(rows):
    """How the start-up check and the recorder's view of the seed went, against the plan's home check."""
    predicted = [row for row in rows if row["home_check"] and row["startup_contact_force_n"] is not None]
    if not predicted:
        return None
    start_up = {
        f"predicted_{said}_observed_{'refused' if refused else 'started'}": sum(
            row["home_check"]["predicted"] == said and bool(row["layout_refused"]) is refused for row in predicted
        )
        for said in ("refused", "starts")
        for refused in (True, False)
    }
    classes = sorted({row["home_check"].get("clearance_class") for row in predicted} - {None})
    seen = [
        row for row in predicted if row["preview_complete"] and row["home_check"].get("visible_at_home") is not None
    ]
    return {
        "spurs_with_a_prediction_that_reached_the_check": len(predicted),
        "start_up": start_up,
        "start_up_agree": start_up["predicted_refused_observed_refused"]
        + start_up["predicted_starts_observed_started"],
        "by_clearance_class": {
            name: {
                "refused": sum(
                    row["home_check"].get("clearance_class") == name and bool(row["layout_refused"])
                    for row in predicted
                ),
                "started": sum(
                    row["home_check"].get("clearance_class") == name and not row["layout_refused"] for row in predicted
                ),
            }
            for name in classes
        },
        "seed_visible": {
            f"model_{'visible' if said else 'not_visible'}_recorder_{'visible' if saw else 'not_visible'}": sum(
                row["home_check"]["visible_at_home"] is said and row["oracle_visible"] is saw for row in seen
            )
            for said in (True, False)
            for saw in (True, False)
        },
    }


def by_mode(rows):
    """Per mode: how many spurs, how many previews, and what a complete one cost."""
    out = {}
    for mode in sorted({row["mode"] for row in rows}):
        of_mode = [row for row in rows if row["mode"] == mode]
        complete = [row for row in of_mode if row["preview_complete"] and not row["timed_out"]]
        codes = {}
        for row in complete:
            codes[str(row["exit_code"])] = codes.get(str(row["exit_code"]), 0) + 1
        out[mode] = {
            "started": len(of_mode),
            "complete": len(complete),
            "usable": sum(row["usable"] for row in of_mode),
            "timed_out": sum(row["timed_out"] for row in of_mode),
            "wall_s_of_complete_spurs": spread(row["wall_s"] for row in complete),
            "stages_s_of_complete_spurs": {
                name: spread(row["stages_s"][name] for row in complete) for name, _, _ in STAGES
            },
            "exit_codes_of_complete_spurs": codes,
        }
    return out


def spread(values):
    values = [float(v) for v in values if v is not None]
    if not values:
        return None
    return {"n": len(values), "min": min(values), "median": statistics.median(values), "max": max(values)}


def summarize(batch):
    batch = Path(batch)
    results = json.loads((batch / RESULTS_NAME).read_text())
    rows = [spur_row(batch, spur) for spur in results["spurs"]]
    by_tree = {}
    for tree in sorted({row["tree"] for row in rows}):
        of_tree = [row for row in rows if row["tree"] == tree]
        by_tree[f"tree{tree}"] = {
            "started": len(of_tree),
            "complete": sum(row["preview_complete"] for row in of_tree),
            "usable": sum(row["usable"] for row in of_tree),
        }
    complete = [row for row in rows if row["preview_complete"] and not row["timed_out"]]
    usable = sum(row["usable"] for row in rows)
    refused = [row for row in rows if row["layout_refused"]]
    parts = {}
    for row in rows:
        if row["list_part"] is not None:
            part = parts.setdefault(row["list_part"], {"started": 0, "refused": 0, "complete": 0, "usable": 0})
            part["started"] += 1
            part["refused"] += bool(row["layout_refused"])
            part["complete"] += row["preview_complete"]
            part["usable"] += row["usable"]
    loop_s = (results.get("ended_unix_s") or results["spurs"][-1]["ended_unix_s"]) - results["started_unix_s"]
    return {
        "schema_version": SCHEMA_VERSION,
        "label": "Preview sweep: a measurement. Never graded, and nothing was trained on it.",
        "batch": batch.name,
        "code_revision": results["code_revision"],
        "job_id": results["job_id"],
        "node": results["node"],
        "gpu": results["gpu"],
        "usable_definition": {
            "border_px": BORDER_PX,
            "rule": "preview files exist, seed pixel written, recorder found the seed visible, pixel inside the border",
        },
        "mode_at_end": results["mode"],
        "fallback": results["fallback"],
        "stopped": results["stopped"],
        "spurs_started": len(rows),
        "previews_complete": sum(row["preview_complete"] for row in rows),
        "previews_usable": usable,
        "by_tree": by_tree,
        "not_visible": sum(row["preview_complete"] and not row["oracle_visible"] for row in rows),
        "outside_border": sum(
            row["preview_complete"] and row["oracle_visible"] and not row["inside_border"] for row in rows
        ),
        "failed_or_timed_out": sum(not row["preview_complete"] for row in rows),
        # Of those: layouts the recorder refused at start-up, and everything else.
        "layouts_refused": len(refused),
        "failed_for_another_reason": sum(not row["preview_complete"] and not row["layout_refused"] for row in rows),
        "wall_s_of_refused_spurs": spread(row["wall_s"] for row in refused),
        "by_list_part": parts or None,
        "by_mode": by_mode(rows),
        "home_check": home_check_counts(rows),
        "loop_seconds": loop_s,
        "seconds_per_spur_started": loop_s / len(rows) if rows else None,
        "seconds_per_usable_preview": loop_s / usable if usable else None,
        "wall_s_of_complete_spurs": spread(row["wall_s"] for row in complete),
        "stages_s_of_complete_spurs": {
            name: spread(row["stages_s"][name] for row in complete) for name, _, _ in STAGES
        },
        "spurs": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New JSON file; never overwritten")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    document = summarize(args.batch_dir)
    args.output.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in document.items() if k != "spurs"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
