#!/usr/bin/env python3
"""Split the recordings, choose a tracker on one half, and score that choice once on the other.

  split    put the spurs into a development and a held-out half, by the recorded outcome alone
  choose   the registered rule of round 1, on the development half
  choose-2 the registered rule of round 2, on the development half
  verdict  the choice against the reference, on the held-out half and on the runs of the corrected arm

Everything is counted by spur, not by run: many spurs were recorded several times, and those runs are near copies.
Each spur counts once, as the share of its runs. See docs/EVAL_PROTOCOL_TRACKING_BENCHMARK_2026-12-28.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from math import comb
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from run_vision_experiment import run_label  # noqa: E402
from tracking_benchmark import DEPTHS, JOINED, POINTS, RUNS, horizon_of, list_runs, measurement  # noqa: E402

#: Recorded on the corrected arm after the tracker's failures were studied, so no part of that study saw them.
NEW_BATCHES = ("arm-repeats-straight-20261228", "arm-repeats-planned-20261228")
#: Spurs whose recordings were used to try the code before the split was made.
TRIED = ("tree0_SPUR_component_12261", "tree0_SPUR_component_8235")
PARTS = {"points": POINTS, "depth": DEPTHS}
#: The second round's candidates, simplest first.
ROUND_2 = ("prior", "depth_r2_g10", *JOINED)
#: One-sided, over spurs, on the held-out half.
SIGN_TEST_P = 0.05


def recorded_class(frames):
    """Why the recorded tracker first refused before the horizon, or ``kept``."""
    last, _ = horizon_of(frames)
    for frame in frames[: last + 1]:
        seen = measurement(frame)
        if seen.get("state") != "tracking":
            return seen.get("flow_reason") or seen.get("depth_reason") or seen.get("reason") or "none"
    return "kept"


def split_spurs(classes):
    """``{spur: class}`` -> ``{spur: half}``: within each class the spurs alternate, in the order of their hash."""
    halves = {spur: "development" for spur in TRIED if spur in classes}
    for kind in sorted(set(classes.values())):
        members = sorted(spur for spur in classes if classes[spur] == kind and spur not in halves)
        members.sort(key=lambda spur: hashlib.sha256(spur.encode()).hexdigest())
        for index, spur in enumerate(members):
            halves[spur] = ("development", "held_out")[index % 2]
    return halves


def planned_runs(root, batch):
    """A batch's runs by its frozen plan, so that a run still being recorded is in the list."""
    plan = json.loads((Path(root) / batch / "plan.json").read_text())
    return [f"{batch}/{run_label(index, row)}" for index, row in enumerate(plan["runs"])]


def split(root=RUNS):
    seen, runs = defaultdict(list), {"development": [], "held_out": [], "corrected_arm": []}
    runs["corrected_arm"] = [run for batch in NEW_BATCHES for run in planned_runs(root, batch)]
    spur_of = {}
    for run in list_runs(root):
        if run.split("/")[0] in NEW_BATCHES:
            continue
        report = json.loads((Path(root) / run / "report.json").read_text())
        spur_of[run] = report["blender_scene"]["target"]["id"]
        frames = json.loads((Path(root) / run / "frames.json").read_text())["frames"]
        seen[spur_of[run]].append(recorded_class(frames))
    # A spur recorded in several ways belongs to its most frequent class, the first in the alphabet when tied.
    classes = {spur: max(sorted(set(kinds)), key=kinds.count) for spur, kinds in seen.items()}
    halves = split_spurs(classes)
    for run, spur in spur_of.items():
        runs[halves[spur]].append(run)
    return {
        "schema_version": 1,
        "kind": "tracking_benchmark_split",
        "spurs": {
            spur: {"class": classes[spur], "half": halves[spur], "runs": len(seen[spur])} for spur in sorted(halves)
        },
        "runs": runs,
    }


def by_spur(rows, tracker):
    """Per spur, the share of its runs that show each fault, and the median largest error."""
    groups = defaultdict(list)
    for row in rows:
        if "skipped" not in row:
            groups[row["spur"]].append(row)
    table = {}
    for spur, members in groups.items():
        results = [row["trackers"][tracker] for row in members]
        share = lambda test: sum(map(test, results)) / len(results)  # noqa: E731
        table[spur] = {
            # Refused while the true point could be seen. That stop was not needed.
            "false_stop": share(lambda r: r["refused"] is not None and not r["refused"]["hidden"]),
            "wrong": share(lambda r: r["wrong"] > 0),
            "accepted_hidden": share(lambda r: r["hidden"] > 0),
            "largest_error_m": median(r["largest_error_m"] for r in results),
        }
    return table


def compare(rows, tracker, reference="reference"):
    mine, theirs = by_spur(rows, tracker), by_spur(rows, reference)
    total = lambda table, key: sum(row[key] for row in table.values())  # noqa: E731
    out = {"tracker": tracker, "spurs": len(mine)}
    for key in ("false_stop", "wrong", "accepted_hidden"):
        out[key] = total(mine, key)
        out[f"{key}_reference"] = total(theirs, key)
    out["recovered"] = sorted(s for s in mine if mine[s]["false_stop"] < theirs[s]["false_stop"])
    out["newly_lost"] = sorted(s for s in mine if mine[s]["false_stop"] > theirs[s]["false_stop"])
    out["median_largest_error_m"] = median(row["largest_error_m"] for row in mine.values())
    out["median_largest_error_m_reference"] = median(row["largest_error_m"] for row in theirs.values())
    out["qualifies"] = bool(
        not out["newly_lost"]
        and out["wrong"] <= out["wrong_reference"] + 1e-9
        and out["accepted_hidden"] <= out["accepted_hidden_reference"] + 1e-9
    )
    return out


def choose(rows, part):
    """Among the trackers that qualify: the fewest false stops, then the smallest error, then the first listed."""
    table = [compare(rows, name) for name in PARTS[part]]
    able = [row for row in table if row["qualifies"] and row["false_stop"] < row["false_stop_reference"] - 1e-9]
    best = min(able, key=lambda row: (round(row["false_stop"], 9), row["median_largest_error_m"]), default=None)
    return {"part": part, "chosen": best["tracker"] if best else None, "table": table}


def good(result):
    """Never wrong, nothing accepted while hidden, and no stop unless the true point was hidden."""
    refused = result["refused"]
    return not result["wrong"] and not result["hidden"] and (refused is None or refused["hidden"] is True)


def compare_good(rows, tracker, reference="reference"):
    """Round 2: the share of good runs per spur, with an exact one-sided sign test of better against worse."""
    groups = defaultdict(list)
    for row in rows:
        if "skipped" not in row:
            groups[row["spur"]].append(row["trackers"])
    table = {}
    for spur, members in sorted(groups.items()):
        table[spur] = {
            name: {
                "good": sum(good(one[key]) for one in members) / len(members),
                "wrong": sum(one[key]["wrong"] > 0 for one in members) / len(members),
                "accepted_hidden": sum(one[key]["hidden"] > 0 for one in members) / len(members),
                "largest_error_m": median(one[key]["largest_error_m"] for one in members),
            }
            for name, key in (("mine", tracker), ("theirs", reference))
        }
    out = {"tracker": tracker, "spurs": len(table), "runs": sum(map(len, groups.values()))}
    for key in ("good", "wrong", "accepted_hidden"):
        out[key], out[f"{key}_reference"] = (sum(row[who][key] for row in table.values()) for who in ("mine", "theirs"))
    out["better"] = [spur for spur, row in table.items() if row["mine"]["good"] > row["theirs"]["good"]]
    out["worse"] = [spur for spur, row in table.items() if row["mine"]["good"] < row["theirs"]["good"]]
    out["more_wrong"] = [spur for spur, row in table.items() if row["mine"]["wrong"] > row["theirs"]["wrong"]]
    differ = len(out["better"]) + len(out["worse"])
    out["sign_test_p"] = sum(comb(differ, k) for k in range(len(out["better"]), differ + 1)) / 2**differ
    for who, key in (("mine", "median_largest_error_m"), ("theirs", "median_largest_error_m_reference")):
        out[key] = median(row[who]["largest_error_m"] for row in table.values())
    out["qualifies"] = bool(
        out["good"] > out["good_reference"] + 1e-9
        and not out["more_wrong"]
        and out["accepted_hidden"] <= out["accepted_hidden_reference"] + 1e-9
    )
    out["confirmed"] = bool(
        out["good"] > out["good_reference"] + 1e-9
        and out["wrong"] <= out["wrong_reference"] + 1e-9
        and out["accepted_hidden"] <= out["accepted_hidden_reference"] + 1e-9
        and out["sign_test_p"] <= SIGN_TEST_P
    )
    return out


def choose_good(rows, names=ROUND_2):
    """Most good spurs, then the smaller median of the largest error, then the simpler one."""
    table = [compare_good(rows, name) for name in names]
    able = [row for row in table if row["qualifies"]]
    best = min(able, key=lambda row: (-round(row["good"], 9), row["median_largest_error_m"]), default=None)
    return {"round": 2, "chosen": best["tracker"] if best else None, "table": table}


def read_rows(paths, expected):
    rows, trackers = {}, None
    for path in paths:
        part = json.loads(Path(path).read_text())
        if trackers is not None and part["source_sha256"] != trackers:
            raise ValueError("the parts were computed with different trackers")
        trackers = part["source_sha256"]
        for row in part["rows"]:
            if row["run"] in rows:
                raise ValueError(f"{row['run']} is there twice")
            rows[row["run"]] = row
    if set(rows) != set(expected):
        raise ValueError(
            f"{len(set(expected) - set(rows))} runs are missing, {len(set(rows) - set(expected))} are extra"
        )
    changed = [run for run, row in rows.items() if row.get("replay_differs_at") is not None]
    return list(rows.values()), changed, trackers


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("split")
    one.add_argument("--output", type=Path, required=True)
    for name in ("choose", "choose-2", "verdict"):
        one = sub.add_parser(name)
        one.add_argument("--split", type=Path, required=True)
        one.add_argument("--parts", type=Path, nargs="+", required=True)
        one.add_argument("--output", type=Path, required=True)
        if name == "verdict":
            one.add_argument("--tracker", required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"{args.output} exists")
    if args.command == "split":
        document = split()
        print({half: len(runs) for half, runs in document["runs"].items()})
    else:
        runs = json.loads(args.split.read_text())["runs"]
        halves = ["development"] if args.command.startswith("choose") else ["held_out", "corrected_arm"]
        rows, changed, trackers = read_rows(args.parts, [run for half in halves for run in runs[half]])
        document = {"schema_version": 1, "source_sha256": trackers, "replay_differs": changed}
        skipped = sorted(row["run"] for row in rows if "skipped" in row)
        document.update(kind=f"tracking_benchmark_{args.command}", runs=len(rows), skipped=skipped)
        if args.command == "choose":
            document["choices"] = [choose(rows, part) for part in PARTS]
            print([(choice["part"], choice["chosen"]) for choice in document["choices"]])
        elif args.command == "choose-2":
            document["choice"] = choose_good(rows)
            print(document["choice"]["chosen"])
        else:
            names = {half: set(runs[half]) for half in halves}
            document["sets"] = {
                half: compare_good([row for row in rows if row["run"] in names[half]], args.tracker) for half in halves
            }
        document["rows"] = rows
    args.output.write_text(json.dumps(document, indent=1, allow_nan=False) + "\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
