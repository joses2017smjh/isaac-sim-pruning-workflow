#!/usr/bin/env python3
"""How long the arm needs to stop after somebody asks for it, when messages are late, uneven or lost.

Protocol: docs/EVAL_PROTOCOL_REAL_TIME_2026-12-28.md. The processes, the made-up cut and the arm in memory are those of
``rehearse_arm_side.py``. New is a network between the sensors and the gate: each message has its own delay and may be
lost. Everything runs on the wall clock and nothing waits for an answer.

  python3 tools/rehearse_real_time.py --install <workspace>/install --repeats 20 --shard 1/8 --output <part.json>
  python3 tools/rehearse_real_time.py --join <parts> --output docs/evidence/<name>.json

Two kinds of run: ``press`` (an operator asks for a stop on the way) and ``undisturbed`` (nobody does). Two arms:
``gate``, where a stop is what the gate sends, and ``arm``, where the arm's controller also hears it itself.
"""

from __future__ import annotations

import argparse
import heapq
import json
import os
import random
import sys
import tempfile
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import rehearse_arm_side as arm_side  # noqa: E402

#: Messages in a bundle, in the order the bench sends them, and which of them is the contact force.
BUNDLE, CONTACT = 6, 3


@dataclass(frozen=True)
class Network:
    """Every message takes ``delay_s`` plus an even draw up to ``jitter_s``. A sensor message is lost with ``loss``.

    ``holes`` are bundles that lose their contact message for certain, counted from the first one.
    """

    delay_s: float = 0.0
    jitter_s: float = 0.0
    loss: float = 0.0
    holes: tuple = ()

    def digs(self, number):
        """Whether the ``number``-th message (from 0) is one of those."""
        return number // BUNDLE in self.holes and number % BUNDLE == CONTACT

    def draw(self, rng, may_be_lost=True):
        """Seconds under way, or ``None`` for a lost message. Always two numbers, so runs stay comparable."""
        late, lost = rng.random(), rng.random()
        return None if may_be_lost and lost < self.loss else self.delay_s + late * self.jitter_s


LEVELS = {
    "clean": Network(),
    "delay_50": Network(0.050),
    "delay_100": Network(0.100),
    "delay_200": Network(0.200),
    "jitter_50": Network(0.0, 0.050),
    "jitter_100": Network(0.0, 0.100),
    "jitter_200": Network(0.0, 0.200),
    "loss_0.1": Network(0.0, 0.0, 0.001),
    "loss_1": Network(0.0, 0.0, 0.01),
    "loss_5": Network(0.0, 0.0, 0.05),
    "mixed": Network(0.050, 0.050, 0.001),
}
#: Not part of any study: one hole, two apart, and two in a row, to see the rule at work without chance.
HOLES = {
    "hole": Network(holes=(12,)),
    "holes_apart": Network(holes=(12, 14)),
    "holes_in_a_row": Network(holes=(12, 13)),
}
KINDS = ("press/gate", "press/arm", "undisturbed/gate", "undisturbed/arm")
#: The same through a gate that passes over a bundle with a hole (docs/EVAL_PROTOCOL_HOLES_2026-12-28.md).
PASS_KINDS = ("press/pass", "undisturbed/pass")
#: At rest: less than this between two updates, which is 1 mm/s.
REST_M = 1e-5
#: How long the arm is watched after the press.
WATCH_S = 3.0
#: It has to be at rest for this long at the end, or it did not stop.
STILL_S = 1.0


class LateLink:
    """A publisher whose messages arrive when the network says so."""

    def __init__(self, bench, publisher, may_be_lost=True):
        self.bench, self.publisher, self.may_be_lost = bench, publisher, may_be_lost

    def publish(self, message):
        late = self.bench.network.draw(self.bench.draws, self.may_be_lost)
        if self.may_be_lost and self.bench.network.digs(self.bench.sent):
            late = None
        self.bench.sent += 1
        if late is None:
            self.bench.lost += 1
            return
        heapq.heappush(self.bench.under_way, (time.monotonic() + late, self.bench.sent, self.publisher, message))
        self.bench.deliver()

    def get_subscription_count(self):
        return self.publisher.get_subscription_count()


class LateBench(arm_side.Bench):
    def __init__(self, install, folder, network, seed, stop_at_the_arm, pass_over=False, deadline_s=None):
        super().__init__(
            install, folder, deadline_s, gate_parameters={"pass_over_holes": "true"} if pass_over else None
        )
        from pruning_sil_msgs.msg import OperatorHold
        from rclpy.qos import DurabilityPolicy, QoSProfile

        self.network, self.draws, self.stop_at_the_arm = network, random.Random(seed * 7919 + 1), stop_at_the_arm
        self.under_way, self.sent, self.lost, self.first_hold = [], 0, 0, None
        self.hold_type = OperatorHold
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pubs = {name: LateLink(self, publisher) for name, publisher in self.pubs.items()}
        # The press is late like everything else, but a stop button that loses presses is another study.
        self.button = LateLink(self, self.node.create_publisher(OperatorHold, "/pruning/operator/hold", latched), False)

    def arm(self):
        # Said both ways, so that a run through the gate stays one whatever the controller's own default is.
        self.arm_parameters["stop_at_the_arm"] = "true" if self.stop_at_the_arm else "false"
        return super().arm()

    def deliver(self):
        while self.under_way and self.under_way[0][0] <= time.monotonic():
            _, _, publisher, message = heapq.heappop(self.under_way)
            publisher.publish(message)

    def spin(self, seconds):
        self.deliver()
        super().spin(seconds)
        self.deliver()

    def _on_decision(self, m):
        super()._on_decision(m)
        if not m.passed and self.first_hold is None:
            self.first_hold = m.reason or m.latched_reason

    def press(self):
        message = self.hold_type(hold=True, source="rehearse_real_time")
        now = self.node.get_clock().now().nanoseconds
        message.header.stamp = arm_side.stamp_of(now)
        self.button.publish(message)
        return now * 1e-9

    def stopped_already(self):
        return self.first_hold is not None or (self.status and self.status[-1]["state"] == "held")

    def why_stopped(self):
        """Whose hold came first. The arm's own deadline can beat the gate's answer."""
        if self.first_hold is not None:
            return f"gate: {self.first_hold}"
        return f"arm: {self.status[-1]['reason']}"


def stop_after(status, pressed_at, rest_m=REST_M, still_s=STILL_S):
    """From the arm's own log: when it came to rest after ``pressed_at``, and how far it was away in between.

    ``rest_ms`` is ``None`` if the arm still moves in the last ``still_s`` of the log: it did not stop.
    """
    after = [one for one in status if one["at"] >= pressed_at]
    if len(after) < 2:
        return {"rest_ms": None, "watched_s": 0.0}
    places, when = np.array([one["measured"] for one in after]), np.array([one["at"] for one in after])
    moving = np.linalg.norm(np.diff(places, axis=0), axis=1) > rest_m
    last = int(np.flatnonzero(moving)[-1]) + 1 if moving.any() else 0
    away = np.linalg.norm(places - places[0], axis=1)
    rested = when[-1] - when[last] >= still_s
    path = float(np.linalg.norm(np.diff(places, axis=0), axis=1).sum())
    return {
        "rest_ms": round(1000 * float(when[last] - pressed_at), 1) if rested else None,
        "furthest_mm": round(1000 * float(away.max()), 2),
        "path_mm": round(1000 * path, 2),
        "end_mm": round(1000 * float(away[-1]), 2),
        "watched_s": round(float(when[-1] - pressed_at), 2),
        "longest_gap_ms": round(1000 * float(np.diff(when).max()), 1),
        "arm_state": after[-1]["state"],
        "arm_reason": after[-1]["reason"],
    }


def press(bench, rng):
    arm_side.ready(bench)
    go = rng.uniform(0.02, 0.09)
    bench.until(lambda: bench.pose[2] >= go or bench.stopped_already(), 15, sensors=True)
    bench.run(rng.uniform(0.0, arm_side.TICK_S))
    if bench.stopped_already():
        return {"pressed": False, "stopped_before": bench.why_stopped(), "after_m": round(float(bench.pose[2]), 4)}
    pressed_at = bench.press()
    bench.run(WATCH_S)
    return {"pressed": True, **stop_after(bench.status, pressed_at)}


def undisturbed(bench, rng):
    del rng
    arm_side.ready(bench)
    start = time.monotonic()
    home = lambda: bench.detached and np.linalg.norm(bench.pose) < 0.01  # noqa: E731
    bench.until(lambda: home() or bench.stopped_already(), 25, sensors=True)
    return {
        "cut_and_back": bool(home()),
        "stopped_by": None if home() or not bench.stopped_already() else bench.why_stopped(),
        "seconds": round(time.monotonic() - start, 2),
    }


def play(level, kind, seed, install, keep=None, deadline_s=None):
    what, where = kind.split("/")
    with tempfile.TemporaryDirectory(prefix="real-time.") as folder:
        bench = LateBench(
            install, keep or folder, {**LEVELS, **HOLES}[level], seed, where == "arm", where == "pass", deadline_s
        )
        try:
            row = {"press": press, "undisturbed": undisturbed}[what](bench, random.Random(seed))
        except (AssertionError, RuntimeError) as problem:
            row = {"error": str(problem) or repr(problem)}
        finally:
            bench.close()
        gate_log = "".join(path.read_text() for path in Path(keep or folder).glob("safety_gate_node_*.log"))
        if keep:
            (Path(keep) / "status.json").write_text(json.dumps(bench.status))
    counts = {"sent": bench.sent, "lost": bench.lost}
    if where == "pass":
        counts["passed_over"] = gate_log.count(" passed over, without ")
    return {"level": level, "kind": kind, "seed": seed, **row, **counts}


def spread(values):
    if not values:
        return None
    middle, high = np.percentile(values, [50, 95])
    return {"median": round(float(middle), 1), "p95": round(float(high), 1), "most": round(float(max(values)), 1)}


def summary(rows):
    out = {}
    for level in LEVELS:
        one = {}
        for kind in KINDS + PASS_KINDS:
            mine = [row for row in rows if row["level"] == level and row["kind"] == kind]
            if not mine:
                continue
            fine = [row for row in mine if "error" not in row]
            it = one[kind] = {"runs": len(mine), "errors": len(mine) - len(fine)}
            if kind.startswith("press"):
                pressed = [row for row in fine if row["pressed"]]
                rested = [row for row in pressed if row["rest_ms"] is not None]
                it.update(
                    pressed=len(pressed),
                    stopped=len(rested),
                    rest_ms=spread([row["rest_ms"] for row in rested]),
                    furthest_mm=spread([row["furthest_mm"] for row in pressed]),
                    path_mm=spread([row["path_mm"] for row in pressed]),
                    stopped_before=dict(Counter(row["stopped_before"] for row in fine if not row["pressed"])),
                )
            else:
                if kind.endswith("/pass"):
                    it["bundles_passed_over"] = sum(row["passed_over"] for row in fine)
                it.update(
                    cut_and_back=sum(row["cut_and_back"] for row in fine),
                    stopped_by=dict(Counter(row["stopped_by"] for row in fine if row["stopped_by"])),
                )
        if one:
            out[level] = one
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--install", type=Path)
    parser.add_argument("--level", choices=("all", *LEVELS, *HOLES), default="all")
    parser.add_argument("--kind", choices=("all", "holes", *KINDS, *PASS_KINDS), default="all")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--shard", default="1/1")
    parser.add_argument("--arm-deadline", type=float, help="another deadline for the arm's own watch; for CI")
    parser.add_argument("--expect", choices=("cut_and_back", "stopped"), help="for undisturbed runs: fail otherwise")
    parser.add_argument("--keep", type=Path, help="a folder for the logs and every status message; one run only")
    parser.add_argument("--join", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    head = {
        "schema_version": 1,
        "kind": "real_time_rehearsal",
        "levels": {name: asdict(level) for name, level in LEVELS.items()},
        "rest_m_per_update": REST_M,
    }
    if args.join:
        parts = [json.loads(path.read_text()) for path in args.join]
        rows = sorted((row for part in parts for row in part["rows"]), key=lambda r: (r["level"], r["kind"], r["seed"]))
        if len({(row["level"], row["kind"], row["seed"]) for row in rows}) != len(rows):
            raise SystemExit("a run is in two parts")
        found = summary(rows)
        body = ",\n".join("  " + json.dumps(row) for row in rows)
        text = json.dumps({**head, "hosts": sorted({part["host"] for part in parts}), "summary": found}, indent=1)
        args.output.write_text(text[:-2] + f',\n "rows": [\n{body}\n ]\n}}\n')
        print(json.dumps(found, indent=1))
        return 0
    levels = list(LEVELS) if args.level == "all" else [args.level]
    kinds = {"all": KINDS, "holes": ("press/gate", "undisturbed/gate", *PASS_KINDS)}.get(args.kind, [args.kind])
    k, n = map(int, args.shard.split("/"))
    todo = [(level, kind, args.seed + index) for index in range(args.repeats) for level in levels for kind in kinds]
    rows = []
    for level, kind, seed in todo[k - 1 :: n]:
        if args.keep:
            args.keep.mkdir(parents=True, exist_ok=True)
        rows.append(play(level, kind, seed, args.install, args.keep, args.arm_deadline))
        print(json.dumps(rows[-1]), flush=True)
    if args.output:
        args.output.write_text(json.dumps({**head, "host": os.uname().nodename, "rows": rows}, indent=1) + "\n")
    surprises = [row for row in rows if args.expect and row.get("cut_and_back") != (args.expect == "cut_and_back")]
    return int(any("error" in row for row in rows) or bool(surprises))


if __name__ == "__main__":
    sys.exit(main())
