#!/usr/bin/env python3
"""What the per-sensor ToF rule would have done on recorded cycles. CPU only, no ROS.

The gate's time-of-flight check pools both sensors, so one sensor that reports nothing is invisible while the
other still sees something. The optional per-sensor rule (``tof_sensor_missing_frames`` in
``isaaclab_pruning.task.safety_gate``) stops when either sensor goes that many consecutive cycles without a
usable zone. This tool replays the Python reference on stored cycles (``tools/export_gate_parity.py``) with the
rule off and on, and reports for each limit:

  * how many captures get a different first hold, and how many of those the gate otherwise never holds
    (a run the rule would newly stop);
  * how often one sensor alone was blind in the recordings, and for how long.

It measures the rule's cost on recordings. They show working sensors, so they cannot show what the rule is for:
that is the injected one-sensor faults in ``tools/validate_safety_gate.py --tof-per-sensor``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import socket
import subprocess
import sys
import time
from collections import Counter, OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "tools", ROOT / "source/isaaclab_pruning"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import gate_replay  # noqa: E402

SCHEMA_VERSION = 1
#: The pooled rule's limit, and the one the harness runs the node with.
REGISTERED_LIMIT = 4
LIMITS = (1, 2, 3, 4, 5, 6, 8)


def usable_zones(grid):
    return sum(1 for value in grid if value is not None and math.isfinite(value) and value > 0.0)


def longest_run(flags):
    best = current = 0
    for flag in flags:
        current = current + 1 if flag else 0
        best = max(best, current)
    return best


def load_captures(paths):
    """Records by capture, in file order. A capture that appears in two files is taken from the first."""
    captures, digests = OrderedDict(), {}
    for path in paths:
        digests[str(path)] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        seen_here = set()
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                label = record["capture"]
                if label in captures and label not in seen_here:
                    continue
                seen_here.add(label)
                captures.setdefault(label, []).append(record)
    return captures, digests


def capture_row(label, records, limits=LIMITS):
    left = [usable_zones(record["tof_left"]) == 0 for record in records]
    right = [usable_zones(record["tof_right"]) == 0 for record in records]
    plain = gate_replay.first_hold(gate_replay.replay(records), records)
    row = {
        "capture": label,
        "target": records[0]["target"]["id"],
        "cycles": len(records),
        "cycles_left_blind_only": sum(a and not b for a, b in zip(left, right)),
        "cycles_right_blind_only": sum(b and not a for a, b in zip(left, right)),
        "cycles_both_blind": sum(a and b for a, b in zip(left, right)),
        "longest_blind_run": {"left": longest_run(left), "right": longest_run(right)},
        "first_hold_without_the_rule": {"index": plain[0], "reason": plain[1]},
        "with_the_rule": {},
    }
    for limit in limits:
        # A sensor never blind for `limit` cycles in a row cannot trip the rule: the replay would repeat `plain`.
        if max(row["longest_blind_run"].values()) < limit:
            held = plain
        else:
            held = gate_replay.first_hold(gate_replay.replay(records, tof_sensor_missing_frames=limit), records)
        row["with_the_rule"][str(limit)] = {
            "index": held[0],
            "reason": held[1],
            "changed": held != plain,
            "new_stop": held != plain and plain[0] is None,
        }
    return row


def summarise(rows, limits=LIMITS):
    out = {
        "captures": len(rows),
        "cycles": sum(row["cycles"] for row in rows),
        "captures_the_gate_never_holds": sum(row["first_hold_without_the_rule"]["index"] is None for row in rows),
        "cycles_left_blind_only": sum(row["cycles_left_blind_only"] for row in rows),
        "cycles_right_blind_only": sum(row["cycles_right_blind_only"] for row in rows),
        "cycles_both_blind": sum(row["cycles_both_blind"] for row in rows),
        "captures_with_one_sensor_blind_in_some_cycle": sum(
            bool(row["cycles_left_blind_only"] or row["cycles_right_blind_only"]) for row in rows
        ),
        "longest_blind_run_of_one_sensor": max((max(row["longest_blind_run"].values()) for row in rows), default=0),
        "by_limit": {},
    }
    for limit in limits:
        changed = [row for row in rows if row["with_the_rule"][str(limit)]["changed"]]
        out["by_limit"][str(limit)] = {
            "first_hold_changed": len(changed),
            "new_stops_on_captures_the_gate_never_holds": sum(
                row["with_the_rule"][str(limit)]["new_stop"] for row in changed
            ),
            "reasons": dict(Counter(row["with_the_rule"][str(limit)]["reason"] for row in changed)),
            "captures": [row["capture"] for row in changed],
        }
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cycles", nargs="+", required=True, type=Path, help="cycles .jsonl.gz files")
    parser.add_argument("--output", required=True, type=Path, help="New JSON file")
    parser.add_argument(
        "--seen",
        required=True,
        help="What had been looked at before this run, in words; goes into the output unchanged",
    )
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    started = time.time()
    captures, digests = load_captures(args.cycles)
    rows = [capture_row(label, records) for label, records in captures.items()]
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True
    )
    document = {
        "schema_version": SCHEMA_VERSION,
        "tool": "tools/replay_tof_per_sensor.py",
        "scope": (
            "The Python reference gate replayed on recorded cycles with the per-sensor ToF rule off and on. "
            "It counts what the rule would have changed on recordings of working sensors. It is not a fault "
            "test and not a simulator run."
        ),
        "seen_before_this_run": args.seen,
        "limits_frames": list(LIMITS),
        "limit_the_harness_uses": REGISTERED_LIMIT,
        "summary": summarise(rows),
        "captures": rows,
        "inputs_sha256": digests,
        "provenance": {
            "code_revision": head.stdout.strip(),
            "tracked_tree_clean": dirty.stdout.strip() == "",
            "host": socket.gethostname(),
            "elapsed_s": round(time.time() - started, 1),
        },
    }
    args.output.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
    brief = dict(document["summary"])
    brief["by_limit"] = {
        limit: {key: value for key, value in entry.items() if key != "captures"}
        for limit, entry in brief["by_limit"].items()
    }
    print(json.dumps(brief, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
