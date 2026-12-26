#!/usr/bin/env python3
"""How long the gate took to answer a sensor bundle in stored live runs. CPU only, no ROS.

In the live ROS 2 loop the simulator's arm side publishes a sensor bundle and waits for the safety gate's answer
(``hpc/inner/ros2_loop_bridge.py``). The wait is wall-clock time, and its limit (``ANSWER_WAIT_S``) decides two
things: how long a silent gate costs, and how slow an answer may be before the run is stopped for it. This tool
reads what the stored live runs recorded, so the limit can be sized from them:

  * every run under the given roots whose report says the ROS 2 loop was on;
  * the round trip of its first bundle (``report.json``) and of every frame's bundle (``frames.json``);
  * whether any report names a timeout.

What it is and is not. The round trip is the wall-clock time from publishing a bundle to having the gate's command,
jaw command and decision and the controller's evidence. The loop is lockstep, so none of it is simulated time, and
it is no latency guarantee: it was measured on a shared cluster node with both sides on loopback. It says how slow
an answer has been, not how slow one can be.

Writes one new JSON file; numbers and run names only.
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "hpc/inner") not in sys.path:
    sys.path.insert(0, str(ROOT / "hpc/inner"))

from ros2_loop_bridge import ANSWER_WAIT_S  # noqa: E402

SCHEMA_VERSION = 1


def run_round_trips(run_dir):
    """One run's answered bundles as (label, seconds), or None when the run did not use the ROS 2 loop.

    The label is "first" for the bundle published before frame 0, else the frame's index."""
    report_path = Path(run_dir) / "report.json"
    try:
        text = report_path.read_text(encoding="utf-8")
        report = json.loads(text)
    except (OSError, ValueError):
        return None
    loop = report.get("ros2_loop") or {}
    if loop.get("enabled") is not True:
        return None
    trips = []
    first = (loop.get("initial_cycle") or {}).get("round_trip_s")
    if first is not None:
        trips.append(("first", float(first)))
    frames_path = Path(run_dir) / "frames.json"
    if frames_path.exists():
        for frame in json.loads(frames_path.read_text(encoding="utf-8"))["frames"]:
            trip = (frame.get("ros2_loop") or {}).get("round_trip_s")
            if trip is not None:
                trips.append((int(frame["index"]), float(trip)))
    return {
        "trips": trips,
        "timed_out": loop.get("timed_out"),
        "names_a_timeout": "ros2_loop_timeout" in text,
        "answer_wait_s": loop.get("answer_wait_s"),
    }


def summarise(runs, limit_s=ANSWER_WAIT_S):
    """Counts over runs: ``runs`` maps a run's name to what ``run_round_trips`` returned for it."""
    timed = {name: run for name, run in runs.items() if run["trips"]}
    every = sorted(seconds for run in timed.values() for _, seconds in run["trips"])
    after_first = sorted(seconds for run in timed.values() for label, seconds in run["trips"] if label != "first")
    slowest = max(
        ((seconds, name, label) for name, run in timed.items() for label, seconds in run["trips"]), default=None
    )

    def at(values, fraction):
        return values[min(len(values) - 1, int(fraction * len(values)))] if values else None

    return {
        "live_runs": len(runs),
        "live_runs_with_timing": len(timed),
        "answered_bundles": len(every),
        "slowest_answer_s": None if slowest is None else slowest[0],
        "slowest_answer_run": None if slowest is None else slowest[1],
        "slowest_answer_bundle": None if slowest is None else slowest[2],
        "slowest_answer_after_the_first_bundle_s": after_first[-1] if after_first else None,
        "median_s": at(every, 0.5),
        "p99_s": at(every, 0.99),
        "runs_that_timed_out": sorted(name for name, run in runs.items() if run["timed_out"] or run["names_a_timeout"]),
        "limit_s": limit_s,
        "limit_over_slowest": None if slowest is None else limit_s / slowest[0],
        "answers_slower_than_the_limit": sum(seconds > limit_s for seconds in every),
    }


def provenance(started):
    def git(*args):
        return subprocess.run(
            ["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=False
        ).stdout.strip()

    return {
        "code_revision": git("rev-parse", "HEAD"),
        "tracked_tree_clean": git("status", "--porcelain", "--untracked-files=no") == "",
        "host": socket.gethostname(),
        "elapsed_s": round(time.monotonic() - started, 1),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--roots", nargs="+", required=True, type=Path, help="batch directories holding run_* dirs")
    parser.add_argument("--output", required=True, type=Path, help="New JSON file")
    parser.add_argument("--seen", default="", help="what had been seen of these numbers before this run")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"{args.output} exists; this tool does not overwrite")
    started = time.monotonic()
    runs, batches = {}, {}
    for root in args.roots:
        for run_dir in sorted(root.glob("run_*")):
            found = run_round_trips(run_dir)
            if found is None:
                continue
            name = f"{root.name}/{run_dir.name}"
            runs[name] = found
            batches.setdefault(root.name, {})[name] = found
    document = {
        "schema_version": SCHEMA_VERSION,
        "tool": "tools/live_round_trips.py",
        "scope": (
            "Wall-clock round trips recorded by stored live ROS 2 runs: from publishing a sensor bundle to having "
            "the gate's answer. Lockstep, on a shared cluster node, both sides on loopback. Not simulated time and "
            "not a latency guarantee."
        ),
        "seen_before_this_run": args.seen,
        "summary": summarise(runs),
        "by_batch": {name: summarise(batch) for name, batch in sorted(batches.items())},
        "roots": [str(root) for root in args.roots],
        "provenance": provenance(started),
    }
    args.output.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(document["summary"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
