"""The start-view study once more, without two faults of the geometry under it.

docs/EVAL_PROTOCOL_START_VIEW_2026-12-28.md, addendum of December 29, 2026. Spurs, rule, map errors and judge are those
of tools/choose_start_view.py. Two things change, both explained in tools/plan_from_start.py: whether a point is inside
a part of the arm comes from that part's planes (``SureSign``), and the depth picture shows the target spur and not its
convex hull (``SeenPlace``). ``compare`` sets the result beside the committed one, spur by spur.

  python tools/recheck_start_view.py run --shard 1/47 --output part_1.json
  python tools/recheck_start_view.py compare part_*.json --output docs/evidence/start_view_recheck_2026-12-29.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "source/isaaclab_pruning"), str(ROOT / "tools")]

import choose_start_view as view  # noqa: E402
import plan_from_start as pfs  # noqa: E402

COMMITTED = ROOT / "docs/evidence/start_view_2026-12-28.json"


def differences(before, after):
    """What changed for one spur: rooms by more than a millimetre, and what a seed lies on."""
    out = {"target": before["target"]}
    if (before["home_room_mm"] >= 1000 * view.CLEAR_M) != (after["home_room_mm"] >= 1000 * view.CLEAR_M):
        out["home_room_mm"] = [before["home_room_mm"], after["home_room_mm"]]
    if before.get("start") != after.get("start"):
        out["start"] = [before.get("start"), after.get("start")]
    for start in ("home", "chosen"):
        pairs = list(zip(before.get(start) or (), after.get(start) or ()))
        if start == "chosen" and "start" in out:
            continue
        rooms = [[old["room_mm"], new["room_mm"]] for old, new in pairs if abs(old["room_mm"] - new["room_mm"]) > 1]
        seeds = [[old["on"], new["on"]] for old, new in pairs if old["on"] != new["on"]]
        out |= {f"{start}_{name}": some for name, some in (("rooms_mm", rooms), ("seeds", seeds)) if some}
    return out if len(out) > 1 else None


def compare(before, after):
    after = {row["target"]: row for row in after}
    if sorted(after) != sorted(row["target"] for row in before):
        raise SystemExit("not the same spurs")
    changed = [one for one in (differences(row, after[row["target"]]) for row in before) if one]
    rows = [after[row["target"]] for row in before]

    def landed(some):
        """What the seeds from the chosen starts lie on."""
        on = [draw["on"] for row in some for draw in row.get("chosen") or ()]
        return {one: on.count(one) for one in sorted(set(on))}

    return {
        "before": view.summary(before),
        "after": view.summary(rows),
        "seeds_from_chosen_starts": {"before": landed(before), "after": landed(rows)},
        "spurs_changed": len(changed),
        "changes": changed,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "compare"))
    parser.add_argument("parts", type=Path, nargs="*")
    parser.add_argument("--shard", default="1/1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        import known_map_planner as kmp

        load_robot = kmp.load_robot

        def surely(*given, **named):
            robot, more = load_robot(*given, **named)
            return pfs.with_sure_signs(kmp, robot), more

        kmp.load_robot, view.Place = surely, pfs.SeenPlace
        return view.main(["run", "--shard", args.shard, "--output", str(args.output)])
    rows = [row for path in args.parts for row in json.loads(path.read_text())["rows"]]
    found = {
        "schema_version": 1,
        "kind": "start_view_recheck",
        **compare(json.loads(COMMITTED.read_text())["rows"], rows),
    }
    args.output.write_text(json.dumps(found, indent=1) + "\n")
    print(json.dumps({key: value for key, value in found.items() if key != "changes"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
