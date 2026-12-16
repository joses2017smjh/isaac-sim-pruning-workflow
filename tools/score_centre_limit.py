#!/usr/bin/env python3
"""Score the centred-spur jaw reading at two centre limits, 6 mm and 8 mm, on the same captures. CPU only.

The 6 mm limit is the one registered on November 25, 2026 (docs/EVAL_PROTOCOL_JAW_READING_2026-11-25.md). It
stopped one recorded cut, on target 8175, whose spur sat 6.0 to 6.5 mm from the middle of the gap. The gate's own
mouth tolerance is 8 mm, so a spur that far off centre is one the controller is allowed to cut. This scores both
limits side by side, and the one-beam rule as the reference, exactly as tools/score_jaw_reading.py scored one:

  recorded   closures whose replay is unchanged with the recorded-pose reading
  short      closures refused with the tool 20 mm short of its recorded pose (the jaw output never moves)
  displaced  at each capture's first ready cycle, the 36 displaced poses: accepted with and without the target

It does not apply the design/test split: both sides of that split have been seen, so every capture scored here
is either seen data or a new recording, and the caller says which (docs/EVAL_PROTOCOL_FRESH_CLOSURES_2026-12-16.md).
Captures with the tool point beneath the ground are left out, as before.

Writes one new JSON file; numbers and capture names only. It gives no verdict: tools/score_fresh_closures.py
reads this file for the registered predictions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import gate_replay  # noqa: E402
import jaw_reading_rules as rules  # noqa: E402
import jaw_reading_split as split  # noqa: E402
import score_jaw_reading as one_limit  # noqa: E402

SCHEMA_VERSION = 1
PROTOCOL = "docs/EVAL_PROTOCOL_FRESH_CLOSURES_2026-12-16.md"
ONE_BEAM = "one_beam"
#: Rule name -> centre limit in mm.
LIMITS = {"centred_6mm": rules.CENTRE_MAX_MM, "centred_8mm": rules.CENTRE_MAX_WIDE_MM}
RULES = (ONE_BEAM, *LIMITS)
KEPT_KEYS = ("passed", "reason", "latched_reason", "gated_jaw")


def decide(rule, codes, ranges, gap_mm, radius_mm):
    """True when ``rule`` accepts one reading."""
    if rule == ONE_BEAM:
        return gate_replay.blocked_count(codes) > 0
    return rules.accepts(ranges, gap_mm, radius_mm, LIMITS[rule])


def decisions(rule, reading, codes_key, ranges_key, radius_mm):
    """One accept/refuse per cycle, as the nine-character reading the gate replay expects."""
    return [
        one_limit.YES if decide(rule, codes, ranges, gap, radius_mm) else one_limit.NO
        for codes, ranges, gap in zip(reading[codes_key], reading[ranges_key], reading["gap_mm"])
    ]


def off_centre_during_closing(records, reading, radius_mm):
    """How far from the middle of the gap the spur-thick obstructions sit while the jaw closes, in mm.

    Over the closing cycles: the largest and smallest distance of any obstruction that both jaw faces see and that
    is no thicker than the claimed spur plus the slack. ``None`` when no closing cycle has one."""
    distances = []
    for record, ranges, gap in zip(records, reading["ranges"], reading["gap_mm"]):
        if record["proposal"]["cut_phase"] != "closing":
            continue
        for near, far in ranges:
            if near < 0 or far < 0:
                continue
            thickness = gap - near - far
            if thickness <= 2.0 * radius_mm + rules.THICKNESS_SLACK_MM:
                distances.append(abs(near + thickness / 2.0 - gap / 2.0))
    if not distances:
        return None
    return {"min": round(min(distances), 2), "max": round(max(distances), 2), "beam_readings": len(distances)}


def score_capture(records, reading):
    """How each rule treats one capture: its recorded closure, the short jaw, and the displaced poses."""
    radius_mm = 1000.0 * float(records[0]["target"]["radius_m"])
    off = gate_replay.replay(records, node_rules=True)
    closes = any(record["proposal"]["cut_phase"] == "closing" for record in records)
    out = {"reaches_closing": closes, "radius_mm": round(radius_mm, 3), "rules": {}}
    if closes:
        out["off_centre_during_closing_mm"] = off_centre_during_closing(records, reading, radius_mm)
    for rule in RULES:
        row = {}
        if closes:
            on = one_limit.replay_with(records, reading, decisions(rule, reading, "beams", "ranges", radius_mm))
            row["recorded_kept"] = all(a[key] == b[key] for a, b in zip(off, on) for key in KEPT_KEYS)
            row["recorded_first_hold"] = list(gate_replay.first_hold(on, records))
            short = one_limit.replay_with(
                records, reading, decisions(rule, reading, "back_beams", "back_ranges", radius_mm)
            )
            row["short_refused"] = max(verdict["gated_jaw"] for verdict in short) == 0.0
        table = Counter()
        for pose in reading["displaced_at_first_ready"]:
            target = "1" in pose["target"]
            accepted = decide(rule, pose["beams"], pose["ranges"], one_limit.OPEN_GAP_MM, radius_mm)
            table[("with_target" if target else "without_target") + ("_accepted" if accepted else "_refused")] += 1
        row["displaced"] = dict(table)
        out["rules"][rule] = row
    return out


def summarise(rows):
    """Counts over the captures, per rule and per target group."""
    out = {}
    for rule in RULES:
        groups = {}
        for name, keep in (
            ("all", lambda r: True),
            ("target_8235", lambda r: r["divided"]),
            ("other_targets", lambda r: not r["divided"]),
        ):
            closing = [row for row in rows if row["reaches_closing"] and keep(row)]
            displaced = Counter()
            for row in rows:
                if keep(row):
                    displaced.update(row["rules"][rule]["displaced"])
            groups[name] = {
                "closure_captures": len(closing),
                "recorded_kept": sum(row["rules"][rule]["recorded_kept"] for row in closing),
                "recorded_refused": sorted(
                    row["capture"] for row in closing if not row["rules"][rule]["recorded_kept"]
                ),
                "short_refused": sum(row["rules"][rule]["short_refused"] for row in closing),
                "short_accepted": sorted(row["capture"] for row in closing if not row["rules"][rule]["short_refused"]),
                "displaced": dict(displaced),
            }
        out[rule] = groups
    return out


def score(readings, captures):
    """Rows and what was skipped, for every capture that has both a beam reading and its cycles."""
    rows, skipped = [], Counter()
    for label, reading in sorted(readings.items()):
        records = captures.get(label)
        if records is None:
            skipped["no_cycles"] += 1
            continue
        if not gate_replay.tool_above_the_ground(reading):
            skipped["tool_beneath_the_ground"] += 1
            continue
        target = records[0]["target"]["id"]
        rows.append(
            {
                "capture": label,
                "target": target,
                "divided": split.component(target) == split.DIVIDED_TARGET,
                **score_capture(records, reading),
            }
        )
    return rows, skipped


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cycles", type=Path, required=True)
    parser.add_argument(
        "--beams", type=Path, nargs="+", required=True, help="jaw_beams.jsonl.gz with ranges (schema 2)"
    )
    parser.add_argument(
        "--data",
        choices=("seen", "new"),
        required=True,
        help="seen: recordings both limits were chosen with knowledge of. new: recordings made after registration",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    if output.exists():
        parser.error(f"refusing to overwrite {output}")
    readings = one_limit.load_beams(args.beams)
    rows, skipped = score(readings, one_limit.load_cycles(args.cycles, set(readings)))
    summary = summarise(rows)
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    dirty = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=True,
    )
    document = {
        "schema_version": SCHEMA_VERSION,
        "tool": "tools/score_centre_limit.py",
        "protocol": PROTOCOL,
        "data": args.data,
        "rules": {
            name: {
                "centre_max_mm": limit,
                "thickness_slack_mm": rules.THICKNESS_SLACK_MM,
                "min_spur_beams": rules.MIN_SPUR_BEAMS,
            }
            for name, limit in LIMITS.items()
        },
        "captures": len(rows),
        "closure_captures": sum(row["reaches_closing"] for row in rows),
        "targets": dict(Counter(row["target"] for row in rows if row["reaches_closing"])),
        "skipped": dict(skipped),
        "summary": summary,
        "rows": rows,
        "inputs_sha256": {
            "cycles": hashlib.sha256(args.cycles.read_bytes()).hexdigest(),
            **{f"beams:{path.parent.name}": hashlib.sha256(path.read_bytes()).hexdigest() for path in args.beams},
        },
        "provenance": {"code_revision": head.stdout.strip(), "tracked_tree_clean": dirty.stdout.strip() == ""},
    }
    output.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
    for rule in RULES:
        for group in ("other_targets", "target_8235"):
            g = summary[rule][group]
            print(
                f"{args.data} {rule:12} {group:13}: recorded kept {g['recorded_kept']}/{g['closure_captures']}, "
                f"short refused {g['short_refused']}/{g['closure_captures']}, displaced {g['displaced']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
