#!/usr/bin/env python3
"""Count what a preview sweep cost and how many of its previews are usable. CPU only; reads no image.

Reads the sweep's own record (``preview_sweep_results.json``, written by tools/run_preview_sweep.py) and each
spur's report. "Usable" is the test tools/build_branch_finder_index.py applies to a preview before a branch
finder may train or be tested on it: the two preview files exist, the recorder wrote the seed pixel and found
it visible, and the pixel is at least 8 px inside the image. Nothing is graded and no network is run.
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
    }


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
