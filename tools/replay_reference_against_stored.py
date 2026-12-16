"""Replay today's Python safety-gate reference, jaw channels off, against the verdicts stored in a cycles file.

``tools/export_gate_parity.py`` stores the reference's verdict with every cycle it exports. When the reference
changes, this checks that, with every optional channel off, it still gives the stored call on every cycle: pass or
hold, reason, latched reason, ToF result and counter, closure authorization, and the cut certificate's readiness and
reasons. CPU only::

    python tools/replay_reference_against_stored.py --cycles cycles.jsonl.gz
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate_replay  # noqa: E402

KEYS = ("passed", "reason", "latched_reason", "tof_reason", "tof_missing_frames", "closure_authorized")


def same(verdict, stored):
    return (
        all((verdict[key] or None) == (stored.get(key) or None) for key in KEYS)
        and verdict["certificate"]["reasons"] == stored["certificate"]["reasons"]
        and verdict["certificate"]["ready_to_close"] == stored["certificate"]["ready_to_close"]
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cycles", required=True)
    args = parser.parse_args(argv)
    captures = defaultdict(list)
    with gzip.open(args.cycles, "rt", encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            captures[record["capture"]].append(record)
    tally, examples = Counter(), []
    for label, records in sorted(captures.items()):
        records.sort(key=lambda record: record["index"])
        for record, verdict in zip(records, gate_replay.replay(records)):
            ok = same(verdict, record["python"])
            tally["cycles"] += 1
            tally["same"] += ok
            if not ok and len(examples) < 20:
                examples.append({"capture": label, "index": record["index"]})
        tally["captures"] += 1
    print(json.dumps({"tally": dict(tally), "examples": examples}, indent=1))
    return 0 if tally["cycles"] and tally["same"] == tally["cycles"] else 1


if __name__ == "__main__":
    sys.exit(main())
