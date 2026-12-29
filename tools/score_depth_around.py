"""Does it help to read the depth beside the tracked pixel when the pixel has none? On held-back recordings.

  follow   one share of the recordings, with the confirmed tracker, the bridge, and the one that looks around
  verdict  the registered statements over all shares (docs/EVAL_PROTOCOL_DEPTH_AROUND_2026-12-29.md)

CPU only, no simulator. Each depth error is the one of tools/sensor_error_ladder.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "source/isaaclab_pruning")]
import sensor_error_ladder as ladder  # noqa: E402

from isaaclab_pruning.perception.depth_around import AroundTracker  # noqa: E402

SPLIT = ROOT / "docs/evidence/tracking_benchmark_split_2026-12-28.json"
PIECES = ROOT / "docs/evidence/spur_pieces_2026-12-28.json"
RADIUS_PX, GAP_M = 5, 0.012
TRACKERS = {
    "confirmed": ladder.TRACKERS["confirmed"],
    "bridged": ladder.TRACKERS["bridged"],
    "around": (partial(AroundTracker, radius_px=RADIUS_PX, gap_m=GAP_M), *ladder.CONFIRMED),
}
#: Judged spurs that are pieces of one shoot (tools/score_map_seed.py names the shoots). An interval draws shoots.
ONE_SHOOT = (("tree0_28493", "tree0_28610"), ("tree1_3433", "tree1_3493", "tree1_3673"))
RUNGS = ("clean", "holes_1", "holes_2", "holes_3", "all_1")
#: Not the draws of the earlier study.
SEEDS = (10, 11, 12)
#: At most one spur more may be misled than on clean images. A tracker that goes on meets the mistakes it makes there.
KEPT, MORE_MISLED_SPURS = 0.90, 1.0


def spur_name(row):
    return row["spur"].replace("_SPUR_component_", "_")


def shares(rows, rung, name, test):
    """For each spur, the share of its draws that pass ``test``; every recording counts the same."""
    return ladder.by_spur(rows, lambda row: float(np.mean([test(draw[name]) for draw in row["rungs"][rung]])))


def by_shoot(values):
    """``{spur: value}`` as one mean for each shoot."""
    groups = {}
    for spur, value in values.items():
        name = spur.replace("_SPUR_component_", "_")
        groups.setdefault(next((shoot for shoot in ONE_SHOOT if name in shoot), name), []).append(value)
    return [float(np.mean(group)) for group in groups.values()]


def good(found):
    return found["good"]


def misled(found):
    return bool(found["wrong"] or found["hidden"])


def summary(rows):
    table = {}
    for rung in RUNGS:
        followed = {name: shares(rows, rung, name, good) for name in TRACKERS}
        table[rung] = {
            name: {
                "spurs_followed": round(sum(followed[name].values()), 2),
                "spurs_misled": round(sum(shares(rows, rung, name, misled).values()), 2),
            }
            for name in TRACKERS
        }
        for other in ("confirmed", "bridged"):
            gain = {spur: followed["around"][spur] - followed[other][spur] for spur in followed["around"]}
            table[rung][f"around_minus_{other}"] = ladder.interval(by_shoot(gain))
    return {"recordings": len(rows), "spurs": len({row["spur"] for row in rows}), "rungs": table}


def verdict(rows):
    found = summary(rows)
    rungs, clean = found["rungs"], found["rungs"]["clean"]["confirmed"]
    worst = max(rungs[rung]["around"]["spurs_misled"] for rung in ("holes_1", "holes_2"))
    same = all(draw["around"] == draw["confirmed"] for row in rows for draw in row["rungs"]["clean"])
    kept = rungs["holes_2"]["around"]["spurs_followed"] / clean["spurs_followed"]
    found["statements"] = {
        "D1 with 2% of the wood missing it follows more spurs": rungs["holes_2"]["around_minus_confirmed"]["low"] > 0,
        "D2 with the strip alone it follows no fewer": rungs["holes_1"]["around_minus_confirmed"]["mean"] >= 0,
        "D3 with 2% missing it keeps 90% of what clean images allow": kept >= KEPT,
        "D4 at most one spur more is misled than on clean images": worst <= clean["spurs_misled"] + MORE_MISLED_SPURS,
        "D5 on clean images it gives the same answers": same,
    }
    found["kept_with_2_percent_missing"] = round(kept, 3)
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("follow", "verdict"))
    parser.add_argument("parts", type=Path, nargs="*")
    parser.add_argument("--shard", default="1/1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "follow":
        share, shares_in_all = (int(part) for part in args.shard.split("/"))
        runs = json.loads(SPLIT.read_text())["runs"]["held_out"][share - 1 :: shares_in_all]
        rows = [ladder.score(run, rungs=RUNGS, seeds=SEEDS, trackers=TRACKERS) for run in runs]
        args.output.write_text(json.dumps(rows) + "\n")
        return 0
    every = [row for path in args.parts for row in json.loads(path.read_text())]
    listed = json.loads(SPLIT.read_text())["runs"]["held_out"]
    if sorted(row["run"] for row in every) != sorted(listed):
        raise SystemExit("the parts do not hold every held-back recording once")
    rows = [row for row in every if "skipped" not in row]
    shared = set(json.loads(PIECES.read_text())["benchmark"]["held_back_targets_on_a_shoot_with_a_development_target"])
    judged = [row for row in rows if spur_name(row) not in shared]
    out = {
        "schema_version": 1,
        "kind": "depth_around",
        "judged": "held-back spurs on shoots without a development spur",
        "summary": verdict(judged),
        "all_held_back_spurs_not_judged": summary(rows),
        "rows": [
            {
                "run": row["run"],
                "spur": spur_name(row),
                "judged": spur_name(row) not in shared,
                **{
                    r: {n: "".join(map(ladder.letter, (d[n] for d in row["rungs"][r]))) for n in TRACKERS}
                    for r in RUNGS
                },
            }
            for row in rows
        ],
    }
    args.output.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
