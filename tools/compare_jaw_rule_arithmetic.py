"""Where the gate's jaw reading and the registered rule code decide differently, on one set of casts.

The fresh-closures protocol (December 16, 2026) scores the 6 and 8 mm centre limits with the registered rule code
(``tools/jaw_reading_rules.py``, millimetres, float). The gate's built-in rule compares the same limits in metres,
inclusively with a 1 nm allowance, and gives the exact decimal answer on every recorded reading. Ranges are cast to
0.1 mm, so a reading can sit exactly on a limit, where the two can differ. This tool reports, for one cycles file and
its casts:

* per reading: how often the registered code and the gate's rule differ from the exact answer, at each limit;
* per capture: whether the recorded cut is kept, the first held cycle, the tool-short refusal and the displaced-pose
  counts, decided by the registered scorer and by the gate, at each limit, and every capture where they differ.

An unregistered side note. It never changes a verdict and is not one. CPU only::

    python tools/compare_jaw_rule_arithmetic.py --cycles cycles.jsonl.gz --beams jaw_beams.jsonl.gz --output out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "tools"), str(REPO / "source/isaaclab_pruning")]
import build_jaw_reading_fixture as fixture  # noqa: E402
import gate_replay  # noqa: E402
import score_centre_limit as registered_scorer  # noqa: E402
import score_jaw_reading as loaders  # noqa: E402

from isaaclab_pruning.task import jaw_reading  # noqa: E402
from isaaclab_pruning.task.jaw_reading import JawRanges, JawReadingConfig  # noqa: E402

#: Registered rule name -> the gate's centre limit in metres.
LIMITS_M = {"centred_6mm": 0.006, "centred_8mm": 0.008}
KEPT_KEYS = registered_scorer.KEPT_KEYS


def gate_capture(records, reading, config):
    """The registered scorer's per-capture fields, decided by the gate's built-in rule."""
    radius_m = float(records[0]["target"]["radius_m"])
    row = {}
    if any(record["proposal"]["cut_phase"] == "closing" for record in records):
        off = gate_replay.replay(records, node_rules=True)
        on = gate_replay.replay(
            gate_replay.attach_ranges(records, reading, "ranges"),
            node_rules=True,
            jaw_reading=config,
            ranges_key="jaw_ranges",
        )
        short = gate_replay.replay(
            gate_replay.attach_ranges(records, reading, "back_ranges"),
            node_rules=True,
            jaw_reading=config,
            ranges_key="jaw_ranges",
        )
        row["recorded_kept"] = all(a[key] == b[key] for a, b in zip(off, on) for key in KEPT_KEYS)
        row["recorded_first_hold"] = list(gate_replay.first_hold(on, records))
        row["short_refused"] = max(verdict["gated_jaw"] for verdict in short) == 0.0
    table = Counter()
    for pose in reading["displaced_at_first_ready"]:
        ranges = JawRanges(
            gap_m=loaders.OPEN_GAP_MM / 1000.0,
            near_m=tuple(near / 1000.0 for near, _ in pose["ranges"]),
            far_m=tuple(far / 1000.0 for _, far in pose["ranges"]),
        )
        accepted = jaw_reading.accepts(ranges, radius_m, config)
        table[
            ("with_target" if "1" in pose["target"] else "without_target") + ("_accepted" if accepted else "_refused")
        ] += 1
    row["displaced"] = dict(table)
    return row


def differences(registered, gate):
    """Fields where the two decide differently; the first held cycle is compared by index (the reasons differ)."""
    out = {}
    for key in ("recorded_kept", "short_refused", "displaced"):
        if key in registered and registered[key] != gate[key]:
            out[key] = {"registered": registered[key], "gate": gate[key]}
    if "recorded_first_hold" in registered and registered["recorded_first_hold"][0] != gate["recorded_first_hold"][0]:
        out["recorded_first_hold"] = {
            "registered": registered["recorded_first_hold"],
            "gate": gate["recorded_first_hold"],
        }
    return out


def compare(cycles, beams_paths):
    readings = loaders.load_beams(beams_paths)
    captures = loaders.load_cycles(cycles, set(readings))
    tally, flips, skipped = Counter(), [], Counter()
    for label, reading in sorted(readings.items()):
        records = captures.get(label)
        if records is None:
            skipped["no_cycles"] += 1
            continue
        if not gate_replay.tool_above_the_ground(reading):
            skipped["tool_beneath_the_ground"] += 1
            continue
        if len({float(record["target"]["radius_m"]) for record in records}) > 1:
            raise ValueError(f"{label}: the target radius changes within the capture")
        registered = registered_scorer.score_capture(records, reading)["rules"]
        tally["captures"] += 1
        for rule, limit_m in LIMITS_M.items():
            differ = differences(
                registered[rule], gate_capture(records, reading, JawReadingConfig(centre_max_m=limit_m))
            )
            tally[f"{rule}_captures_differing"] += bool(differ)
            if differ:
                flips.append({"capture": label, "rule": rule, "fields": differ})
    _, readings_summary, gate_vs_exact, registered_vs_exact = fixture.build(cycles, beams_paths)
    return {
        "tool": "tools/compare_jaw_rule_arithmetic.py",
        "unregistered": True,
        "readings": {
            "candidate_readings": readings_summary["candidate_readings"],
            "gate_vs_exact": len(gate_vs_exact),
            "registered_code_vs_exact": len(registered_vs_exact),
            "registered_code_vs_exact_lines": registered_vs_exact,
        },
        "captures": dict(tally),
        "skipped": dict(skipped),
        "capture_differences": flips,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cycles", required=True)
    parser.add_argument("--beams", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output)
    if output.exists():
        raise SystemExit(f"{output} exists; refusing to overwrite")
    report = compare(args.cycles, args.beams)
    output.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("readings", "captures", "skipped")}, indent=1)[:2000])
    print("capture differences:", len(report["capture_differences"]))


if __name__ == "__main__":
    main()
