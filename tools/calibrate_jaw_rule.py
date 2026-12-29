#!/usr/bin/env python3
"""When may the tracker go on while the jaw covers part of its patch? A limit from data, with a stated error bound.

The default tracker stops when fewer than 140 of the 169 patch elements are visible. This tool sets the other rule in
``tracker_repairs.py``, "count_and_match": go on while at least 30 are visible and those still match. The match limit
comes from recorded frames whose truth is known:

  right place   the patch at the tracked pixel, one frame after the other, while the target is within 10 mm of the truth
  wrong place   the same first patch against another surface near the spur: what the tracker would see if something
                had come in front of it. 12 places a frame, each at least 10 mm from the spur

A straight edge, or two with a slit between them, is laid over both patches. The jaws are boxes, so over 13 pixels
their outline is just that. ``choose`` takes the lowest limit whose false-accept rate, counted by spur and corrected
for the number of spurs (conformal risk control), is at most 5%. ``verdict`` checks it on spurs held back.

  sample   python tools/calibrate_jaw_rule.py sample --runs <list.json> --shard 1/4 --output <part.json>
  choose   python tools/calibrate_jaw_rule.py choose --parts <development parts> --output <choice.json>
  verdict  python tools/calibrate_jaw_rule.py verdict --choice <choice.json> --parts <held-out parts> \
               --replays <parts of tracking_benchmark.py> --output <out.json>
"""

from __future__ import annotations

import argparse
import json
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "source/isaaclab_pruning"))

import score_tracking_benchmark as scoring  # noqa: E402
import tracking_benchmark as benchmark  # noqa: E402

from isaaclab_pruning.perception.depth_appearance import backproject  # noqa: E402
from isaaclab_pruning.perception.visual_servo import PATCH_ELEMENTS, PATCH_SIZE_PX, VisualServoConfig  # noqa: E402

TRACKER = "prior_dense_depth"
#: The highest accepted share of wrong places, averaged over spurs. A new spur's expected share is at most this.
ALPHA = 0.05
#: Fewer visible elements than this always stop the tracker. Fixed before the match limit was chosen.
MIN_ELEMENTS = 30
#: Visible elements at which each pair of patches is looked at. The default rule accepts none of these.
LEVELS = (35, 50, 65, 80, 95, 110, 125, 138)
LIMITS = tuple(round(0.35 + 0.01 * k, 2) for k in range(65))
WRONG_PLACES, REACH_PX, APART_M = 12, 60, 0.010
EVERY = 3
KEPT_AT_LEAST = 0.80


def patch(image, pixel):
    import cv2

    return cv2.getRectSubPix(np.asarray(image, np.float32), (PATCH_SIZE_PX,) * 2, tuple(map(float, pixel)))


def match(old, new, keep, min_std=VisualServoConfig.min_patch_std):
    """The tracker's own correlation, over the elements in ``keep``."""
    old, new = old[keep], new[keep]
    spread = float(old.std()), float(new.std())
    if min(spread) < min_std:
        return 0.0
    return float(np.clip(np.mean((old - old.mean()) * (new - new.mean())) / (spread[0] * spread[1]), -1.0, 1.0))


def cover(level, angle, slit):
    """The ``level`` elements left visible by one straight edge, or by two with a slit between them."""
    half = PATCH_SIZE_PX // 2
    y, x = np.mgrid[-half : half + 1, -half : half + 1]
    across = x * np.cos(angle) + y * np.sin(angle)
    order = np.argsort(np.abs(across) if slit else across, axis=None, kind="stable")
    keep = np.zeros(PATCH_ELEMENTS, bool)
    keep[order[:level]] = True
    return keep.reshape(PATCH_SIZE_PX, PATCH_SIZE_PX)


def wrong_places(depth, pixel, camera, transform, truth, rng):
    """Pixels near the tracked one that show a surface at least 10 mm from the spur's point."""
    found, edge = [], PATCH_SIZE_PX // 2 + 2
    for _ in range(400):
        place = np.asarray(pixel) + rng.uniform(-REACH_PX, REACH_PX, 2)
        u, v = np.rint(place).astype(int)
        if not (edge <= u < depth.shape[1] - edge and edge <= v < depth.shape[0] - edge):
            continue
        z = float(depth[v, u])
        if not 0.05 < z < 2.0:
            continue
        if np.linalg.norm(backproject([[u, v]], [z], camera, transform)[0] - truth) >= APART_M:
            found.append((place, z))
            if len(found) == WRONG_PLACES:
                break
    return found


def pairs(tape, states):
    """The frames that count: tracked within 10 mm here and one frame before, the spur in view in both."""
    good = []
    for seen, view in zip(states, tape["views"], strict=True):
        on = seen["state"] == "tracking" and not view["hidden"]
        on = on and np.linalg.norm(np.asarray(seen["target_position_world_m"]) - tape["truth"]) <= APART_M
        good.append(bool(on))
    return [index for index in range(1, len(good)) if good[index] and good[index - 1]]


def sample(name):
    import cv2

    tape = benchmark.recording(name)
    if tape is None:
        return {"run": name, "skipped": "no seed, or the spur was hidden at the start"}
    _, states = benchmark.follow(tape, *benchmark.CANDIDATES[TRACKER])
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    grey = [cv2.cvtColor(view["rgb"], cv2.COLOR_RGB2GRAY) for view in tape["views"]]
    rows = []

    def look(index, new, places):
        old = patch(grey[index - 1], states[index - 1]["pixel_xy"])
        for level in LEVELS:
            keep = cover(level, rng.uniform(0, 2 * np.pi), bool(rng.integers(2)))
            right = None if new is None else match(old, patch(grey[index], new), keep)
            yield level, right, [match(old, patch(grey[index], place), keep) for place, _ in places]

    whole = np.ones((PATCH_SIZE_PX,) * 2, bool)
    for index in pairs(tape, states)[::EVERY]:
        view, new = tape["views"][index], np.asarray(states[index]["pixel_xy"], float)
        depth = np.asarray(view["depth"], float).reshape(grey[index].shape)
        places = wrong_places(depth, new, tape["camera"], view["transform"], tape["truth"], rng)
        if len(places) < WRONG_PLACES:
            continue
        old = patch(grey[index - 1], states[index - 1]["pixel_xy"])
        in_full = [match(old, patch(grey[index], place), whole) for place, _ in places]
        near = [z < tape["views"][index]["true_z"] for _, z in places]
        row = {"frame": index - 1, "nearer": near, "whole": [match(old, patch(grey[index], new), whole), in_full]}
        rows.append({**row, "covered": [list(one) for one in look(index, new, places)]})
    # The first frame in which something really is in front of the spur, seen from where the tracker last was right.
    real = None
    first = next((i for i, view in enumerate(tape["views"]) if view["hidden"]), None)
    if first and states[first - 1]["state"] == "tracking" and first - 1 in {0, *pairs(tape, states)}:
        real = {"frame": first - 1, "covered": []}
        there = [(tape["views"][first]["true_pixel"], None)]
        real["covered"] = [[level, wrong[0]] for level, _, wrong in look(first, None, there)]
    return {"run": name, "spur": tape["spur"], "rows": rows, "really_hidden": real}


def shares(samples, limit):
    """Per spur, the accepted share of wrong places and of right ones, over all covers that leave enough to see."""
    groups = defaultdict(lambda: ([], []))
    for one in samples:
        for row in one.get("rows", ()):
            for level, right, wrong in row["covered"]:
                enough = level >= MIN_ELEMENTS
                groups[one["spur"]][0].extend(enough and value >= limit for value in wrong)
                groups[one["spur"]][1].append(enough and right >= limit)
    return {spur: (float(np.mean(wrong)), float(np.mean(right))) for spur, (wrong, right) in sorted(groups.items())}


def bound(risks):
    """Conformal risk control: what a new spur's expected share is at most, given these spurs' shares."""
    return (sum(risks) + 1.0) / (len(risks) + 1)


def choose(samples):
    """The lowest match limit whose bound is at most ALPHA, or ``None``."""
    table = []
    for limit in LIMITS:
        by_spur = shares(samples, limit)
        wrong, right = zip(*by_spur.values(), strict=True)
        row = {"limit": limit, "wrong_accepted": float(np.mean(wrong)), "bound": bound(wrong)}
        table.append({**row, "right_kept": float(np.mean(right))})
    # The share of wrong places falls as the limit rises, so the first one that holds is the lowest.
    return next((row["limit"] for row in table if row["bound"] <= ALPHA), None), table


def in_full(samples, limit=VisualServoConfig.min_patch_correlation):
    """The same two shares with the whole patch in view and the default tracker's match limit."""
    groups = defaultdict(lambda: ([], []))
    for one in samples:
        for row in one.get("rows", ()):
            right, wrong = row["whole"]
            groups[one["spur"]][0].extend(value >= limit for value in wrong)
            groups[one["spur"]][1].append(right >= limit)
    wrong, right = zip(*[(np.mean(a), np.mean(b)) for a, b in groups.values()], strict=True)
    return {"limit": limit, "wrong_accepted": float(np.mean(wrong)), "right_kept": float(np.mean(right))}


def really_hidden(samples, limit):
    """Per spur, how often the patch is accepted in the first frame in which a branch really covers the spur."""
    groups = defaultdict(list)
    for one in samples:
        if one.get("really_hidden"):
            groups[one["spur"]] += [
                level >= MIN_ELEMENTS and v >= limit for level, v in one["really_hidden"]["covered"]
            ]
    return {spur: float(np.mean(seen)) for spur, seen in sorted(groups.items())}


def verdict(samples, limit):
    by_spur = shares(samples, limit)
    wrong, right = zip(*by_spur.values(), strict=True)
    out = {
        "limit": limit,
        "spurs": len(by_spur),
        "wrong_accepted": float(np.mean(wrong)),
        "right_kept": float(np.mean(right)),
        "worst_spur": max(by_spur, key=lambda spur: by_spur[spur][0]),
        "by_spur": {spur: {"wrong_accepted": a, "right_kept": b} for spur, (a, b) in by_spur.items()},
        "whole_patch_at_the_default_limit": in_full(samples),
        "whole_patch_at_this_limit": in_full(samples, limit),
        "really_hidden": really_hidden(samples, limit),
    }
    out["error_bound_holds"] = out["wrong_accepted"] <= ALPHA
    out["keeps_enough"] = out["right_kept"] >= KEPT_AT_LEAST
    return out


def whole_runs(rows, ours="combined", count=f"{TRACKER}_count", without=TRACKER):
    """The recordings made with the jaw's mask, followed under three jaw rules: this one, the count, and none."""
    rows = [row for row in rows if row.get("masked")]
    out = {"runs": len(rows), "spurs": len({row["spur"] for row in rows})}
    for name, tracker in (("this_rule", ours), ("count_rule", count), ("no_rule", without)):
        table = scoring.compare_good(rows, tracker, reference=count)
        out[name] = {key: table[key] for key in ("good", "wrong", "accepted_hidden", "better", "worse")}
    mine, theirs = out["this_rule"], out["count_rule"]
    # The parts are sums over spurs of shares, so equal results may differ in the last digits.
    out["no_worse"] = mine["good"] >= theirs["good"] - 1e-9 and all(
        mine[key] <= theirs[key] + 1e-9 for key in ("wrong", "accepted_hidden")
    )
    return out


def read(paths):
    samples = [one for path in paths for one in json.loads(Path(path).read_text())["samples"]]
    names = [one["run"] for one in samples]
    if len(set(names)) != len(names):
        raise SystemExit("a run is in two parts")
    return samples


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("sample", "choose", "verdict"):
        one = sub.add_parser(name)
        one.add_argument("--output", type=Path, required=True)
        if name == "sample":
            one.add_argument("--runs", type=Path, required=True)
            one.add_argument("--shard", default="1/1")
        else:
            one.add_argument("--parts", type=Path, nargs="+", required=True)
        if name == "verdict":
            one.add_argument("--choice", type=Path, required=True)
            one.add_argument("--replays", type=Path, nargs="+", required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"{args.output} exists")
    if args.command == "sample":
        k, n = (int(part) for part in args.shard.split("/"))
        document = {"samples": []}
        for name in json.loads(args.runs.read_text())[k - 1 :: n]:
            document["samples"].append(sample(name))
            print(name, file=sys.stderr, flush=True)
    else:
        samples = read(args.parts)
        skipped = sorted(one["run"] for one in samples if "skipped" in one)
        head = {"schema_version": 1, "kind": f"jaw_rule_{args.command}", "runs": len(samples), "skipped": skipped}
        head.update(alpha=ALPHA, min_elements=MIN_ELEMENTS, levels=LEVELS, tracker=TRACKER)
        if args.command == "choose":
            limit, table = choose(samples)
            spurs = len(shares(samples, LIMITS[0]))
            whole = in_full(samples)
            document = {
                **head,
                "limit": limit,
                "spurs": spurs,
                "whole_patch_at_the_default_limit": whole,
                "table": table,
            }
        else:
            document = {**head, **verdict(samples, json.loads(args.choice.read_text())["limit"])}
            rows = [row for path in args.replays for row in json.loads(path.read_text())["rows"]]
            document["whole_runs"] = whole_runs(rows)
            held = document["error_bound_holds"], document["keeps_enough"], document["whole_runs"]["no_worse"]
            document["confirmed"] = all(held)
        print(json.dumps({key: value for key, value in document.items() if key not in ("table", "skipped")}, indent=1))
    args.output.write_text(json.dumps(document, indent=1, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
