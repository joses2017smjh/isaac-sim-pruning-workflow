#!/usr/bin/env python3
"""Build the jaw-reading fixture both gates are tested against, from recorded jaw-range casts. CPU only.

The ranged jaw rule was registered on November 25, 2026 in millimetres (``tools/jaw_reading_rules.py``) and
scored on readings cast offline from the recordings. The gates (``isaaclab_pruning.task.jaw_reading`` and the C++
``read_jaw_ranges``) work in metres. The fixture holds real readings with the rule's **exact** answer, computed in
decimal arithmetic with inclusive limits, at the registered 6 mm centre limit and at the 8 mm limit under test. A
gate that disagrees fails its tests, in Python and in C++.

Why exact and not the registered code's own answer: casts quantise ranges to 0.1 mm, so many beams sit exactly on
a limit, and floating-point arithmetic then decides. The registered code differs from the exact answer on one
recorded reading (a displaced open-jaw pose at exactly 6.0 mm, which it refused); the tool reports every such
reading and keeps it in the fixture.

Readings come from the casts of every recorded closure (design and test halves, both already scored): the
recorded cycles, the same cycles with the tool 20 mm short, and the displaced open-jaw poses. Only readings in
which some beam sees something are kept, duplicates are dropped, and the sample is chosen by a hash of the line so
that it does not depend on file order. Every reading where 6 mm and 8 mm disagree is kept.

Before writing, every candidate reading (not only the sample) is decided three ways: exactly, by the registered
code in millimetres, and by the gate's rule in metres. The tool refuses to write if the gate's rule and the exact
answer disagree on any.

    python tools/build_jaw_reading_fixture.py --cycles cycles.jsonl.gz --beams design/jaw_beams.jsonl.gz \\
        test/jaw_beams.jsonl.gz --output ros2/pruning_sil_cpp/test/jaw_reading_fixture.txt

Line format, after a header line ``pruning_jaw_reading_fixture 1`` and ``#`` comments:
    <radius_m> <gap_mm> <accept_6mm> <accept_8mm> <beams> <near_mm> <far_mm> ...
Ranges are in millimetres as cast (negative: no return); a test divides by 1000.0 to get metres.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
if str(REPO / "source/isaaclab_pruning") not in sys.path:
    sys.path.insert(0, str(REPO / "source/isaaclab_pruning"))

import jaw_reading_rules as registered  # noqa: E402

from isaaclab_pruning.task import jaw_reading as gate_rule  # noqa: E402

HEADER = "pruning_jaw_reading_fixture 1"
#: The registered limit, and the wider one under test from December 16, 2026.
LIMITS_MM = (registered.CENTRE_MAX_MM, registered.CENTRE_MAX_WIDE_MM)
OPEN_GAP_MM = 32.0
PER_CLASS = 120


def radii(cycles_path, wanted):
    """The selected spur's radius per capture, from the rebuilt cycle records."""
    out = {}
    with gzip.open(cycles_path, "rt", encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            label = record["capture"]
            if label in wanted and label not in out and record.get("target"):
                out[label] = float(record["target"]["radius_m"])
    return out


def candidates(reading):
    """``(gap_mm, ranges)`` of every cast reading in one capture in which some beam sees something."""
    if any(flags[0] == "1" for flags in reading["beneath"]):
        return
    for key in ("ranges", "back_ranges"):
        for gap, ranges in zip(reading["gap_mm"], reading[key]):
            yield float(gap), ranges
    for pose in reading["displaced_at_first_ready"]:
        yield OPEN_GAP_MM, pose["ranges"]


def exact_accepts(gap_mm, ranges, radius_m, centre_mm):
    """The rule in exact decimal arithmetic on the values as cast, limits inclusive."""
    gap, radius = Fraction(repr(gap_mm)), Fraction(radius_m) * 1000
    limit, slack = Fraction(repr(centre_mm)), Fraction(repr(registered.THICKNESS_SLACK_MM))
    spur = foreign = 0
    for near_mm, far_mm in ranges:
        if near_mm < 0 and far_mm < 0:
            continue
        if near_mm < 0 or far_mm < 0:
            foreign += 1
            continue
        near, far = Fraction(repr(near_mm)), Fraction(repr(far_mm))
        thickness = gap - near - far
        centre = near + thickness / 2 - gap / 2
        if abs(centre) <= limit and thickness <= 2 * radius + slack:
            spur += 1
        else:
            foreign += 1
    return spur >= registered.MIN_SPUR_BEAMS and foreign == 0


def gate_accepts(gap_mm, ranges, radius_m, centre_mm):
    reading = gate_rule.JawRanges(
        gap_m=gap_mm / 1000.0,
        near_m=tuple(near / 1000.0 for near, _ in ranges),
        far_m=tuple(far / 1000.0 for _, far in ranges),
    )
    config = gate_rule.JawReadingConfig(centre_max_m=centre_mm / 1000.0)
    return gate_rule.usable(reading) and gate_rule.accepts(reading, radius_m, config)


def line_of(radius_m, gap_mm, ranges, accepts):
    values = " ".join(f"{near!r} {far!r}" for near, far in ranges)
    flags = " ".join("1" if accept else "0" for accept in accepts)
    return f"{radius_m!r} {gap_mm!r} {flags} {len(ranges)} {values}"


def build(cycles_path, beam_paths):
    readings = {}
    for path in beam_paths:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                reading = json.loads(line)
                readings[reading["capture"]] = reading
    radius_of = radii(cycles_path, set(readings))
    seen, rows, disagreements, registered_ties = set(), {}, [], []
    for label in sorted(readings):
        if label not in radius_of:
            continue
        radius_m = radius_of[label]
        radius_mm = 1000.0 * radius_m
        for gap_mm, ranges in candidates(readings[label]):
            if all(near < 0 and far < 0 for near, far in ranges):
                continue
            accepts = [exact_accepts(gap_mm, ranges, radius_m, limit) for limit in LIMITS_MM]
            metres = [gate_accepts(gap_mm, ranges, radius_m, limit) for limit in LIMITS_MM]
            code = [registered.accepts(ranges, gap_mm, radius_mm, limit) for limit in LIMITS_MM]
            line = line_of(radius_m, gap_mm, ranges, accepts)
            if accepts != metres:
                disagreements.append(line)
            if accepts != code and line not in registered_ties:
                registered_ties.append(line)
            if line not in seen:
                seen.add(line)
                rows.setdefault(tuple(accepts), []).append(line)
    sample = []
    for key in sorted(rows):
        ordered = sorted(rows[key], key=lambda text: hashlib.sha256(text.encode()).hexdigest())
        sample += ordered if key == (False, True) else ordered[:PER_CLASS]
    sample += [line for line in registered_ties if line not in sample]
    summary = {
        "captures": len(radius_of),
        "candidate_readings": len(seen),
        "by_class": {f"accept_6mm={int(a)} accept_8mm={int(b)}": len(v) for (a, b), v in sorted(rows.items())},
        "in_fixture": len(sample),
        "gate_vs_exact_disagreements": len(disagreements),
        "registered_code_vs_exact": len(registered_ties),
    }
    return sample, summary, disagreements, registered_ties


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cycles", type=Path, required=True)
    parser.add_argument("--beams", type=Path, nargs="+", required=True, help="jaw_beams.jsonl.gz with ranges")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    sample, summary, disagreements, registered_ties = build(args.cycles, args.beams)
    print(json.dumps(summary, indent=1))
    if disagreements:
        print("the gate's rule and the exact answer disagree on:", *disagreements[:5], sep="\n")
        return 1
    sources = [hashlib.sha256(path.read_bytes()).hexdigest()[:16] for path in args.beams]
    header = [
        HEADER,
        "# Recorded jaw-range readings with the exact answer of the ranged rule (tools/jaw_reading_rules.py,",
        f"# limits inclusive) at centre limits {LIMITS_MM[0]} and {LIMITS_MM[1]} mm. Built by",
        f"# tools/build_jaw_reading_fixture.py from beam casts {' '.join(sources)} (sha256 prefixes).",
        f"# {summary['in_fixture']} readings of {summary['candidate_readings']}. The registered code's float",
        f"# arithmetic differs from the exact answer on {len(registered_ties)} of them, all on a limit; included.",
        "# radius_m gap_mm accept_6mm accept_8mm beams near_mm far_mm ...",
    ]
    args.output.write_text("\n".join(header + sample) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
