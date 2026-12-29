#!/usr/bin/env python3
"""How every recorded closed-loop run ended, each in exactly one category, and the one-page summary of it.

  classify   read the recordings and write the evidence file
  page       write docs/FAILURES.md and its figure from that file

The category comes from what the run recorded: its outcome, the reason it stopped, and for a stop of the tracker the
check that refused. A run that fits no category, or a reason that is not listed here, is an error and not an "other".
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "artifacts/vision_robustness"
EVIDENCE = ROOT / "docs/evidence/failure_taxonomy_2026-12-28.json"
PAGE = ROOT / "docs/FAILURES.md"
FIGURE = ROOT / "docs/demo/failure_taxonomy.svg"

#: category -> (stage, label, what it means). The order is the order of an approach.
CATEGORIES = {
    "layout_not_audited": ("setup", "Layout refused by the audit", "the start check did not know this set of trees"),
    "start_in_contact": ("setup", "Robot would start in contact", "the arm's start pose touches the orchard"),
    "hidden_at_start": ("seeing", "Spur hidden at the start", "the wrist camera does not see the spur"),
    "never_tracked": ("seeing", "Tracking never started", "too little texture around the spur's pixel"),
    "flow_lost": ("seeing", "Tracking points lost", "too few points match between two frames, or they disagree"),
    "looks_different": ("seeing", "Spur looks different", "the patch no longer matches the first image"),
    "depth_unusable": ("seeing", "Depth unusable", "the small depth window has holes or sees two surfaces"),
    "jaw_covers_spur": ("seeing", "Jaw covers the spur", "fewer than 140 of 169 patch elements are visible"),
    "target_jumped": ("seeing", "Target jumped", "the measured 3D position moved too far in one frame"),
    "low_confidence": ("seeing", "Low confidence", "every check passed, but the combined confidence was low"),
    "too_close": ("path", "Too close to something", "a range sensor read less than its minimum"),
    "touched_wood": ("path", "Touched other wood", "contact with something that is not the target"),
    "pose_lost_while_closing": ("cut", "Cut pose lost while closing", "the certificate failed after the jaw started"),
    "jaw_reading_refused": ("cut", "Other wood between the jaws", "the jaw's own range reading refused the cut"),
    "piece_did_not_fall": ("cut", "Cut, but the piece stayed", "released, and it did not drop"),
    "reply_late": ("system", "Gate's answer came late", "the ROS 2 loop timed out"),
    "still_returning": ("done", "Cut, recording ended early", "the piece fell; the arm was still on its way home"),
    "complete": ("done", "Complete", "cut, the piece fell, the arm returned home"),
    "deliberate_stop": ("test", "Stopped on purpose", "a person held it, or the gate was killed as a test"),
}
STAGES = {
    "setup": "Before the start",
    "seeing": "Seeing the spur",
    "path": "Moving to it",
    "cut": "Cutting",
    "system": "Software",
    "done": "Done",
    "test": "Tests of the stop itself",
}
STOPS = {
    "initial_target_not_visible": "hidden_at_start",
    "tof_minimum_clearance": "too_close",
    "both_tof_missing_4_frames": "too_close",
    "hazard_contact": "touched_wood",
    "gate_lost_during_closure": "pose_lost_while_closing",
    "jaw_reading_refused_during_closure": "jaw_reading_refused",
    "ros2_loop_timeout": "reply_late",
    "operator_hold": "deliberate_stop",
}
TRACKER = {
    "explicit_initialization_required": "never_tracked",
    "too_few_roundtrip_inliers": "flow_lost",
    "incoherent_motion": "flow_lost",
    "forward_lk_failed": "flow_lost",
    "backward_lk_failed": "flow_lost",
    "appearance_changed_or_occluded": "looks_different",
    "mixed_surfaces": "depth_unusable",
    "insufficient_valid_samples": "depth_unusable",
    "invalid_or_inconsistent_center": "depth_unusable",
    "too_few_unmasked_patch_pixels": "jaw_covers_spur",
    "world_target_jump_or_wrong_surface": "target_jumped",
    "low_confidence": "low_confidence",
}


def tracker_refusal(frames):
    """The check that refused in the first frame the tracker did not accept."""
    for frame in frames:
        seen = (frame.get("live_vision") or {}).get("measurement") or {}
        if seen and seen.get("state") != "tracking":
            return seen.get("flow_reason") or seen.get("depth_reason") or seen.get("reason")
    return None


def classify(name, report, checks, frames):
    outcome, reason = report.get("task_outcome"), report.get("stopped_reason")
    if outcome == "runtime_failure":
        error = str(report.get("error"))
        if "require a new geometry audit" in error:
            return "layout_not_audited"
        if "startup robot contact" in error:
            return "start_in_contact"
        raise ValueError(f"{name}: unlisted error {error[:120]}")
    if reason is not None:
        if "_gatekill" in name and reason == "ros2_loop_timeout":
            return "deliberate_stop"
        if reason == "vision_invalid":
            refusal = tracker_refusal(frames)
            if refusal not in TRACKER:
                raise ValueError(f"{name}: unlisted tracker refusal {refusal}")
            return TRACKER[refusal]
        if reason not in STOPS:
            raise ValueError(f"{name}: unlisted stop {reason}")
        return STOPS[reason]
    failed = {check for check, passed in checks.items() if passed is not True}
    if not failed:
        return "complete"
    if failed == {"piece_dropped_after_release"}:
        return "piece_did_not_fall"
    if failed == {"returned_home_and_final_phase_complete"}:
        return "still_returning"
    raise ValueError(f"{name}: no stop was recorded, and these checks failed: {sorted(failed)}")


def spur_name(run, report):
    target = ((report.get("blender_scene") or {}).get("target") or {}).get("id")
    if target:
        return target.replace("_SPUR_component_", " ")
    found = re.search(r"_(tree\d+)_v(\d+)", run)
    if not found:
        raise ValueError(f"{run}: no spur in the report or the name")
    return " ".join(found.groups())


def read_run(path):
    report = json.loads((path / "report.json").read_text())
    name = f"{path.parent.name}/{path.name}"
    if report.get("task_outcome") == "not_started":
        return {"run": name, "unfinished": True}
    grade = path / "sequence_grade.json"
    checks = json.loads(grade.read_text())["checks"] if grade.is_file() else {}
    frames = []
    if report.get("stopped_reason") == "vision_invalid":
        frames = json.loads((path / "frames.json").read_text())["frames"]
    return {
        "run": name,
        "spur": spur_name(name, report),
        "category": classify(name, report, checks, frames),
        "stopped_reason": report.get("stopped_reason"),
    }


def summarise(rows):
    """Runs per category, and each spur once: complete if any of its runs was, else by its most frequent ending.

    A refused start or a test of the stop decides only for a spur that has nothing else.
    """
    kinds = defaultdict(list)
    for row in rows:
        kinds[row["spur"]].append(row["category"])
    order = list(CATEGORIES)
    spurs = {}
    for spur, seen in sorted(kinds.items()):
        counts = Counter(kind for kind in seen if CATEGORIES[kind][0] not in ("setup", "test")) or Counter(seen)
        best = "complete" if "complete" in counts else min(counts, key=lambda k: (-counts[k], order.index(k)))
        spurs[spur] = {"category": best, "runs": len(seen), "endings": dict(sorted(Counter(seen).items()))}
    return {
        "runs": {kind: sum(row["category"] == kind for row in rows) for kind in order},
        "spurs": {kind: sum(one["category"] == kind for one in spurs.values()) for kind in order},
        "by_spur": spurs,
    }


def figure(summary):
    """Each spur once. One colour, because length is the only thing the bars say."""
    shown = [kind for kind in CATEGORIES if summary["spurs"][kind]]
    longest = max(summary["spurs"].values())
    left, scale, row, top = 250, 330 / longest, 24, 64
    ink, soft, surface, bar = "#191919", "#666666", "#ffffff", "#257de0"
    body, y, stage = [], top, None
    for kind in shown:
        if CATEGORIES[kind][0] != stage:
            stage = CATEGORIES[kind][0]
            y += 12
            body.append(f'<text x="24" y="{y + 12}" font-weight="600" fill="{ink}">{STAGES[stage]}</text>')
            y += row
        width = summary["spurs"][kind] * scale
        corner = min(4, width / 2)
        body.append(f'<text x="{left - 10}" y="{y + 12}" text-anchor="end" fill="{soft}">{CATEGORIES[kind][1]}</text>')
        body.append(
            f'<path fill="{bar}" d="M{left} {y}h{width - corner:.1f}a{corner} {corner} 0 0 1 {corner} {corner}'
            f'v{16 - 2 * corner}a{corner} {corner} 0 0 1 -{corner} {corner}h-{width - corner:.1f}z"/>'
        )
        body.append(f'<text x="{left + width + 8:.1f}" y="{y + 12}" fill="{ink}">{summary["spurs"][kind]}</text>')
        y += row
    height, total = y + 20, sum(summary["spurs"].values())
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 660 {height}" width="660" height="{height}" role="img" '
        f'aria-label="Where {total} spurs ended, by cause" font-family="system-ui, sans-serif" font-size="13">\n'
        f'<rect width="660" height="{height}" fill="{surface}"/>\n'
        f'<text x="24" y="30" font-size="17" font-weight="600" fill="{ink}">Where {total} spurs ended</text>\n'
        f'<text x="24" y="50" fill="{soft}">Spurs, each counted once: complete if any run was, else its most frequent '
        "ending</text>\n" + "\n".join(body) + f'\n<path d="M{left} {top + 8}V{y}" stroke="#d8d7d2"/>\n</svg>\n'
    )


def page(document):
    summary = document["summary"]
    runs, spurs = summary["runs"], summary["spurs"]
    table = ["| Stage | Ending | What it means | Spurs | Runs |", "|---|---|---|---:|---:|"]
    for kind, (stage, label, meaning) in CATEGORIES.items():
        table.append(f"| {STAGES[stage]} | {label} | {meaning} | {spurs[kind]} | {runs[kind]} |")
    table.append(f"| | **All** | | **{sum(spurs.values())}** | **{sum(runs.values())}** |")
    by_stage = Counter()
    for kind, count in spurs.items():
        by_stage[CATEGORIES[kind][0]] += count
    started = sum(spurs.values()) - by_stage["setup"]
    return f"""# How the recorded runs ended

Written by `tools/failure_taxonomy.py` from
[the evidence file](evidence/{EVIDENCE.name}). Do not edit it by hand.

This page covers the {sum(runs.values())} closed-loop runs recorded up to {document["as_of"]}. Each is in exactly one
category, by a committed script. A run that fits none is an error, not an "other".

![Where the spurs ended](demo/{FIGURE.name})

**Of the {started} spurs whose runs got past the start check, {spurs["complete"]} have at least one complete run.
{by_stage["seeing"]} ended because the spur could not be seen or followed, {by_stage["path"]} because the path came too
close to something or touched it, and {by_stage["cut"]} at the cut.**

{chr(10).join(table)}

## How to read it

- **These are not success rates.** The spurs were not drawn at random, and many were
  run again because they had worked or because they had failed. The runs also used
  different trackers, paths and lighting.
- **Spurs and runs differ a lot.** A few spurs were run more than ten times, which is
  why the figure counts each spur once.
- **"Complete" is generous.** One complete run is enough, whatever the other runs of
  that spur did. `by_spur` in the evidence file lists every ending.
- **A stop of the tracker can be the right answer.** When something hides the spur, the
  tracker should refuse. This page says which check refused, not whether it had to.
- **Runs only.** Camera previews, in which the robot does not move, are not here.
- Every run is in the simulator.
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("classify")
    one.add_argument("--runs-root", type=Path, default=RUNS)
    one.add_argument("--as-of", required=True, help='e.g. "December 28, 2026"')
    one.add_argument("--output", type=Path, default=EVIDENCE)
    sub.add_parser("page")
    args = parser.parse_args(argv)
    if args.command == "page":
        document = json.loads(EVIDENCE.read_text())
        PAGE.write_text(page(document))
        FIGURE.write_text(figure(document["summary"]))
        return 0
    if args.output.exists():
        raise SystemExit(f"{args.output} exists")
    folders = sorted(path.parent for path in args.runs_root.glob("*/run_*/report.json"))
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(read_run, folders))
    unfinished = [row["run"] for row in rows if row.get("unfinished")]
    rows = [row for row in rows if not row.get("unfinished")]
    document = {
        "schema_version": 1,
        "kind": "failure_taxonomy",
        "as_of": args.as_of,
        "unfinished": unfinished,
        "summary": summarise(rows),
        "rows": rows,
    }
    args.output.write_text(json.dumps(document, indent=1) + "\n")
    print(f"wrote {args.output}: {len(rows)} runs, {len(unfinished)} unfinished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
