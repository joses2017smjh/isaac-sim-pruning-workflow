"""Reconcile the gate's built-in jaw reading with the per-capture outcomes scored on November 25, 2026.

For every capture either half scored, replay the gate's Python reference with the ranged channel on (6 mm) and
off, joined to the same casts, and compare with the scored row: the recorded cut kept or changed and its first held
cycle, the closure with the tool 20 mm short refused, and the displaced open-jaw poses accepted with and without
the target. An unregistered check that the join and the built-in rule reproduce what was scored; it is not new
evidence about the rule. CPU only:

    python tools/reconcile_jaw_reading_gate.py --cycles cycles.jsonl.gz \
        --side design docs/evidence/jaw_reading_design_2026-11-25.json design/jaw_beams.jsonl.gz \
        --side test docs/evidence/jaw_reading_verdicts_2026-11-25.json test/jaw_beams.jsonl.gz --output out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "tools"), str(REPO / "source/isaaclab_pruning")]
import gate_replay  # noqa: E402
import score_jaw_reading as scored  # noqa: E402

from isaaclab_pruning.task import jaw_reading  # noqa: E402
from isaaclab_pruning.task.jaw_reading import JawRanges, JawReadingConfig  # noqa: E402

CONFIG = JawReadingConfig(centre_max_m=0.006)
KEYS = ("passed", "reason", "latched_reason", "gated_jaw")


def displaced_table(reading, radius_m):
    table = Counter()
    for pose in reading["displaced_at_first_ready"]:
        ranges = JawRanges(
            gap_m=scored.OPEN_GAP_MM / 1000.0,
            near_m=tuple(near / 1000.0 for near, _ in pose["ranges"]),
            far_m=tuple(far / 1000.0 for _, far in pose["ranges"]),
        )
        accepted = jaw_reading.accepts(ranges, radius_m, CONFIG)
        table[
            ("with_target" if "1" in pose["target"] else "without_target") + ("_accepted" if accepted else "_refused")
        ] += 1
    return dict(table)


def reconcile_side(cycles, verdict_path, beams_path):
    registered = {row["capture"]: row for row in json.loads(Path(verdict_path).read_text())["rows"]}
    readings = scored.load_beams([beams_path])
    captures = scored.load_cycles(cycles, set(registered))
    tally, differences = Counter(), []
    for label, row in sorted(registered.items()):
        reading, records = readings[label], captures[label]
        scored_row = row["rules"]["centred_spur"]
        radius_m = float(records[0]["target"]["radius_m"])
        if len({float(record["target"]["radius_m"]) for record in records}) > 1:
            raise ValueError(f"{label}: the target radius changes within the capture")
        if row["reaches_closing"]:
            off = gate_replay.replay(records, node_rules=True)
            on = gate_replay.replay(
                gate_replay.attach_ranges(records, reading, "ranges"),
                node_rules=True,
                jaw_reading=CONFIG,
                ranges_key="jaw_ranges",
            )
            short = gate_replay.replay(
                gate_replay.attach_ranges(records, reading, "back_ranges"),
                node_rules=True,
                jaw_reading=CONFIG,
                ranges_key="jaw_ranges",
            )
            kept = all(a[key] == b[key] for a, b in zip(off, on) for key in KEYS)
            first = list(gate_replay.first_hold(on, records))
            short_refused = max(verdict["gated_jaw"] for verdict in short) == 0.0
            same = (
                kept == scored_row["recorded_kept"]
                and first[0] == scored_row["recorded_first_hold"][0]
                and short_refused == scored_row["short_refused"]
            )
            tally["closure_captures"] += 1
            tally["closure_captures_same"] += same
            tally["recorded_kept"] += kept
            tally["short_refused"] += short_refused
            if not same:
                differences.append(
                    {
                        "capture": label,
                        "recorded_kept": [kept, scored_row["recorded_kept"]],
                        "first_hold": [first, scored_row["recorded_first_hold"]],
                        "short_refused": [short_refused, scored_row["short_refused"]],
                    }
                )
        table = displaced_table(reading, radius_m)
        if table != scored_row["displaced"]:
            differences.append({"capture": label, "displaced": [table, scored_row["displaced"]]})
        for key, value in table.items():
            tally[f"displaced_{key}"] += value
    return {"tally": dict(tally), "differences": differences}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cycles", required=True)
    parser.add_argument("--side", nargs=3, action="append", metavar=("NAME", "VERDICTS", "BEAMS"), required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    report = {
        "tool": "tools/reconcile_jaw_reading_gate.py",
        "centre_max_m": CONFIG.centre_max_m,
        "sides": {name: reconcile_side(args.cycles, verdicts, beams) for name, verdicts, beams in args.side},
    }
    Path(args.output).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({name: side["tally"] for name, side in report["sides"].items()}, indent=1))
    print("differences:", sum(len(side["differences"]) for side in report["sides"].values()))


if __name__ == "__main__":
    main()
