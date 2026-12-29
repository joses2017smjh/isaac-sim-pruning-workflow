#!/usr/bin/env python3
"""How much of the tracker's work survives a camera that is not perfect. Offline: no robot moves.

Every recorded image is given to the tracker with one perfect input less (perception/camera_errors.py). The
levels are 1 (a well set up camera), 2 and 3 (worse on purpose).

  noise        the depth of a stereo camera is off, the more the farther
  holes        pixels without depth: beside near things (1), and here and there on the wood (2 and 3)
  calibration  the camera is a little beside and turned from where the robot believes
  all_1        level 1 of all three

Only what the tracker is given is disturbed. The true point and whether it is hidden come from the clean images. The
jaw's mask is drawn with the calibration the robot believes, because that is all it has.

Two things are kept apart:

  lost  the tracker's own doing. Its point is more than 10 mm from where a perfect tracker with the same wrong
        calibration would put it, or it stopped although the spur is in view
  bias  the calibration's doing. How far that perfect tracker's point is from the true one. No tracker can remove it,
        and nothing on the robot sees it

The range sensors are asked apart from that, because they act through a check of their own: the arm stops when any zone
is nearer than 60 mm. Their accuracy is in the data sheet (VL53L8CX, DS14161, table 20, at 2.7 sigma). The question is
how often the check stops a run that it let through with exact ranges.

A run is good when it is not lost: never more than 10 mm wrong, no hidden frame accepted, no stop unless the spur is
hidden. This is the measure of round 2 of the tracking benchmark. A spur counts once, as the share of its good runs.
"""

from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "source/isaaclab_pruning")]
import tracking_benchmark as bench  # noqa: E402

from isaaclab_pruning.perception.camera_errors import (  # noqa: E402
    CALIBRATION_LEVELS,
    HOLE_LEVELS,
    NOISE_LEVELS,
    DepthErrors,
    noisy_depth,
    wrong_calibration,
)
from isaaclab_pruning.perception.depth_bridge import BridgingTracker  # noqa: E402
from isaaclab_pruning.perception.jaw_self_mask import (  # noqa: E402
    JAW_OPEN_GAP_M,
    jaw_boxes,
    jaw_mask,
    proxy_roll_rad,
)
from isaaclab_pruning.perception.tracker_repairs import RepairConfig, RepairedTracker  # noqa: E402
from isaaclab_pruning.task.safety_gate import MINIMUM_CLEARANCE_M  # noqa: E402

CONFIRMED = bench.CANDIDATES["prior_dense_depth"]
#: Today's tracker, the one the benchmark confirmed, and that one with gaps in the depth bridged for two images.
TRACKERS = {
    "today": (RepairedTracker, *bench.CANDIDATES["reference"]),
    "confirmed": (RepairedTracker, *CONFIRMED),
    "bridged": (BridgingTracker, *CONFIRMED),
}
DEPTH = {
    **{f"noise_{level}": errors for level, errors in NOISE_LEVELS.items()},
    **{f"holes_{level}": errors for level, errors in HOLE_LEVELS.items()},
    "all_1": DepthErrors(NOISE_LEVELS[1].subpixel_px, True),
}
CALIBRATION = {**{f"calibration_{level}": e for level, e in CALIBRATION_LEVELS.items()}, "all_1": CALIBRATION_LEVELS[1]}
RUNGS = ("clean", *(f"{kind}_{level}" for kind in ("noise", "holes", "calibration") for level in (1, 2, 3)), "all_1")
SEEDS = (0, 1, 2)
#: Range accuracy of the VL53L8CX with 8 x 8 zones: below 200 mm in metres, beyond that as a share. Level 1 is a light
#: target, level 2 a grey one in the worse of the two light conditions, level 3 twice that. 2.7 sigma each.
RANGE_LEVELS = {1: (0.012, 0.05), 2: (0.014, 0.08), 3: (0.028, 0.16)}
RANGE_SIGMAS = 2.7
RANGE_DRAWS = 20
WRONG_M = bench.WRONG_M
STARTS = 50


def generator(run, rung, seed):
    """The same numbers for the same run, rung and seed, whatever else is computed and in which order."""
    return np.random.default_rng([zlib.crc32(f"{run}|{rung}".encode()), seed])


def depth_around(depth, pixel):
    """Whether every pixel of the smallest window about ``pixel`` has a depth."""
    x, y = np.rint(pixel).astype(int)
    around = np.asarray(depth).reshape(np.shape(depth)[:2])[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2]
    return bool((np.isfinite(around) & (around > 0)).all())


def disturbed(tape, rung, rng):
    """What the robot has on this rung: its camera matrix and, for each image, depth, camera pose and jaw mask.

    With each image comes the point a perfect tracker would name from it."""
    camera, offset = tape["camera"], np.eye(4)
    if rung in CALIBRATION:
        camera, offset = wrong_calibration(tape["camera"], CALIBRATION[rung], rng)
    report = tape["report"]
    roll = proxy_roll_rad(tuple(report["initial_live_vision"]["closing_axis_tool"]))
    radius = report["blender_scene"]["target"]["radius_m"]
    views = []
    for view, pose in zip(tape["views"], tape["tool_poses"], strict=True):
        depth, transform, mask = view["depth"], view["transform"] @ offset, view["mask"]
        if rung in DEPTH:
            clean = depth
            depth = noisy_depth(clean, tape["camera"][0, 0], DEPTH[rung], rng)
            # The tracker is started on an image that has depth at the chosen pixel. An operator would wait for one.
            for _ in range(STARTS if not views else 0):
                if depth_around(depth, tape["seed"]):
                    break
                depth = noisy_depth(clean, tape["camera"][0, 0], DEPTH[rung], rng)
        if mask is not None and rung in CALIBRATION:
            mask = jaw_mask(jaw_boxes(pose, roll, 0.0, radius), camera, transform, depth.shape[:2])
        ray = np.linalg.inv(camera) @ np.append(view["true_pixel"], 1.0)
        named = transform[:3, :3] @ (ray * view["true_z"]) + transform[:3, 3]
        views.append({**view, "depth": depth, "transform": transform, "mask": mask, "named": named})
    return camera, views


def follow(tape, camera, views, name, trackers=None):
    """One tracker over one disturbed recording."""
    kind, options, repairs = (trackers or TRACKERS)[name]
    tracker = kind(bench.tracker_config(tape["report"], options), RepairConfig(**repairs))
    first = views[0]
    tracker.initialize(first["rgb"], tape["seed"], first["depth"], exclusion_mask=first["mask"])
    out = {"accepted": 0, "wrong": 0, "hidden": 0, "stopped": None, "largest_error_m": 0.0, "largest_step_m": 0.0}
    last = None
    for index, view in enumerate(views, start=-1):
        seen = tracker.update(view["rgb"], view["depth"], camera, view["transform"], view["mask"])
        if seen["state"] != "tracking":
            why = seen.get("flow_reason") or seen.get("depth_reason") or seen["reason"]
            out["stopped"] = {"frame": index, "why": why, "hidden": view["hidden"]}
            break
        target = np.asarray(seen["target_position_world_m"], float)
        error = float(np.linalg.norm(target - view["named"]))
        out["accepted"] += 1
        out["wrong"] += error > WRONG_M
        out["hidden"] += view["hidden"] is True
        out["largest_error_m"] = max(out["largest_error_m"], error)
        if last is not None:
            out["largest_step_m"] = max(out["largest_step_m"], float(np.linalg.norm(target - last)))
        last = target
    false_stop = out["stopped"] is not None and out["stopped"]["hidden"] is not True
    out["good"] = not (out["wrong"] or out["hidden"] or false_stop)
    return out


def bias(tape, views):
    """How far a perfect tracker's point is from the true one at the last image, and that across the open jaw."""
    apart = views[-1]["named"] - tape["truth"]
    return {
        "bias_m": float(np.linalg.norm(apart)),
        "bias_across_the_jaw_m": abs(float(apart @ tape["closing_axis_w"])),
        "bias_start_m": float(np.linalg.norm(views[0]["named"] - tape["truth"])),
    }


def measured_ranges(run, root=bench.RUNS):
    """Every cycle's ranges up to the cut or the stop, both sensors in one row, with NaN where a zone saw nothing."""
    rows = []
    for frame in json.loads((Path(root) / run / "frames.json").read_text())["frames"]:
        values = [np.nan if v is None else v for v in (*frame["tof_left_m"], *frame["tof_right_m"])]
        seen = np.asarray([*frame["tof_left_valid"], *frame["tof_right_valid"]], bool)
        rows.append(np.where(seen, np.asarray(values, float), np.nan))
        if frame["live_vision"]["cut"]["phase"] in ("stopped", "retreat"):
            break
    return np.asarray(rows)


def range_stops(ranges, rng, draws=RANGE_DRAWS):
    """How often the 60 mm check stops a run, for each level. ``each``: every reading is off by itself. ``all``: one
    error for the whole run. ``each_twice``: as ``each``, when the check asks for two cycles in a row."""
    out = {}
    for level, (near_m, far_share) in RANGE_LEVELS.items():
        sigma = np.where(ranges < 0.200, near_m, far_share * ranges) / RANGE_SIGMAS
        stops = {"each": 0, "all": 0, "each_twice": 0}
        for _ in range(draws):
            each = np.nanmin(ranges + sigma * rng.standard_normal(ranges.shape), axis=1, initial=np.inf)
            every = np.nanmin(ranges + sigma * rng.standard_normal(), axis=1, initial=np.inf)
            low = each < MINIMUM_CLEARANCE_M
            stops["each"] += bool(low.any())
            stops["all"] += bool((every < MINIMUM_CLEARANCE_M).any())
            stops["each_twice"] += bool((low[1:] & low[:-1]).any())
        out[str(level)] = {name: count / draws for name, count in stops.items()}
    return out


def recording(run, root=bench.RUNS):
    tape = bench.recording(run, root)
    if tape is None:
        return None
    report = tape["report"]
    frames = json.loads((Path(root) / run / "frames.json").read_text())["frames"][: tape["horizon"] + 1]
    poses = [report["initial_tool_pose_wxyz"][0], *(frame["tool_pose_wxyz"] for frame in frames)]
    tape["tool_poses"] = np.asarray(poses, float)
    w, x, y, z = tape["tool_poses"][-1][3:]
    turn = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
    tape["closing_axis_w"] = turn @ np.asarray(report["initial_live_vision"]["closing_axis_tool"], float)
    return tape


def score(run, rungs=RUNGS, seeds=SEEDS, root=bench.RUNS, trackers=None):
    tape = recording(run, root)
    if tape is None:
        return {"run": run, "skipped": "no seed, or the spur was hidden at the start"}
    out = {
        "run": run,
        "spur": tape["spur"],
        "ends": tape["ends"],
        "room_beside_the_branch_m": JAW_OPEN_GAP_M / 2 - tape["report"]["blender_scene"]["target"]["radius_m"],
        "rungs": {},
    }
    ranges = measured_ranges(run, root)
    out["nearest_range_m"] = float(np.nanmin(ranges, initial=np.inf))
    if out["nearest_range_m"] >= MINIMUM_CLEARANCE_M:
        out["range_stops"] = range_stops(ranges, generator(run, "ranges", 0))
    for rung in rungs:
        draws = []
        for seed in seeds[:1] if rung == "clean" else seeds:
            camera, views = disturbed(tape, rung, generator(run, rung, seed))
            draws.append(
                {
                    "seed": seed,
                    **bias(tape, views),
                    **{name: follow(tape, camera, views, name, trackers) for name in trackers or TRACKERS},
                }
            )
        out["rungs"][rung] = draws
    return out


def by_spur(rows, value):
    """The mean of ``value(row)`` over each spur's recordings."""
    spurs = {}
    for row in rows:
        spurs.setdefault(row["spur"], []).append(value(row))
    return {spur: float(np.mean(values)) for spur, values in sorted(spurs.items())}


def interval(values, draws=10000, seed=20261228):
    """The mean and its 95% interval when the spurs are drawn again."""
    values = np.asarray(values, float)
    picks = np.random.default_rng(seed).integers(0, len(values), (draws, len(values)))
    low, high = np.percentile(values[picks].mean(1), [2.5, 97.5])
    return {"mean": float(values.mean()), "low": float(low), "high": float(high)}


def summary(rows):
    used = [row for row in rows if "skipped" not in row]
    out = {"recordings": len(used), "spurs": len({row["spur"] for row in used}), "rungs": {}}
    clean = {name: by_spur(used, lambda row, n=name: row["rungs"]["clean"][0][n]["good"]) for name in TRACKERS}
    for rung in RUNGS:

        def share(row, test, rung=rung):
            return float(np.mean([test(draw) for draw in row["rungs"][rung]]))

        good = {name: by_spur(used, lambda row, n=name: share(row, lambda draw: draw[n]["good"])) for name in TRACKERS}
        entry = {}
        for name in TRACKERS:
            change = [good[name][spur] - clean[name][spur] for spur in good[name]]
            whys = {}
            for row in used:
                for draw in row["rungs"][rung]:
                    stopped = draw[name]["stopped"]
                    if stopped and stopped["hidden"] is not True:
                        whys[stopped["why"]] = whys.get(stopped["why"], 0) + 1
            entry[name] = {
                "good_spurs": sum(good[name].values()),
                "good_share": interval(list(good[name].values())),
                "change_from_clean": interval(change),
                "wrong_share": float(
                    np.mean(list(by_spur(used, lambda row, n=name: share(row, lambda d: d[n]["wrong"] > 0)).values()))
                ),
                "false_stops": dict(sorted(whys.items(), key=lambda pair: -pair[1])),
            }
        for better, worse in (("confirmed", "today"), ("bridged", "confirmed")):
            entry[f"{better}_minus_{worse}"] = interval(
                [good[better][spur] - good[worse][spur] for spur in good[worse]]
            )
        ends = [(row, draw) for row in used if row["ends"] == "jaw_closing" for draw in row["rungs"][rung]]
        entry["bias_at_the_end_m"] = [float(v) for v in np.percentile([d["bias_m"] for _, d in ends], [50, 95, 100])]
        entry["branch_would_be_outside_the_jaw_share"] = float(
            np.mean([draw["bias_across_the_jaw_m"] > row["room_beside_the_branch_m"] for row, draw in ends])
        )
        out["rungs"][rung] = entry
    asked = [row for row in used if row["ends"] == "jaw_closing" and "range_stops" in row]
    out["ranges"] = {
        "recordings_that_reach_the_closure": len(asked),
        "nearest_range_m": [float(v) for v in np.percentile([row["nearest_range_m"] for row in asked], [0, 50, 100])],
        "stopped_share": {
            level: {
                name: interval(list(by_spur(asked, lambda row, k=level, n=name: row["range_stops"][k][n]).values()))
                for name in ("each", "all", "each_twice")
            }
            for level in map(str, RANGE_LEVELS)
        },
    }
    return out


def verdict(found):
    """The registered expectations and the decision on the bridge (docs/EVAL_PROTOCOL_SENSOR_ERRORS_2026-12-28.md)."""
    rungs = found["rungs"]

    def lost(name, rung):
        clean = rungs["clean"][name]["good_spurs"]
        return (clean - rungs[rung][name]["good_spurs"]) / clean

    def ahead(better, worse, rung):
        return rungs[rung][f"{better}_minus_{worse}"]["low"] > 0

    gains = ahead("bridged", "confirmed", "holes_2")
    no_worse = all(
        rungs[rung]["bridged"]["wrong_share"] <= rungs[rung]["confirmed"]["wrong_share"]
        for rung in ("holes_1", "holes_2", "all_1")
    )
    inside = all(rungs[f"calibration_{k}"]["branch_would_be_outside_the_jaw_share"] == 0 for k in (1, 2))
    return {
        "share_lost": {name: {rung: lost(name, rung) for rung in RUNGS[1:]} for name in TRACKERS},
        "S1_noise_costs_little": all(lost(name, "noise_2") <= 0.05 for name in TRACKERS),
        "S2_holes_cost_the_most": lost("today", "holes_2") >= 0.5,
        "S3_calibration_costs_the_trackers_little": all(lost(name, "calibration_2") <= 0.10 for name in TRACKERS),
        "S3_the_bias_stays_inside_the_jaw": inside,
        "S4_the_confirmed_tracker_stays_ahead": all(
            ahead("confirmed", "today", rung) for rung in ("noise_2", "calibration_2")
        ),
        "S5_the_range_check_rarely_stops": found["ranges"]["stopped_share"]["1"]["each"]["mean"] < 0.05,
        "bridge_gains": gains,
        "bridge_is_wrong_no_more_often": no_worse,
        "bridge_may_go_into_a_set_for_live_runs": gains and no_worse,
    }


def letter(found):
    """One draw of one tracker: W wrong, H took an image with the spur hidden, S stopped too early, G good."""
    return "W" if found["wrong"] else "H" if found["hidden"] else "G" if found["good"] else "S"


def short(row):
    """One recording for the evidence file: a letter for every draw, and the bias in millimetres."""
    if "skipped" in row:
        return row
    rungs = {
        rung: {
            **{name: "".join(letter(draw[name]) for draw in draws) for name in TRACKERS},
            "bias_mm": [round(1000 * draw["bias_m"], 2) for draw in draws],
        }
        for rung, draws in row["rungs"].items()
    }
    return {**row, "rungs": rungs}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, help="A JSON list of runs to follow")
    parser.add_argument("--parts", type=Path, nargs="+", help="Instead of following: put these parts together")
    parser.add_argument("--shard", default="1/1")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--runs-root", type=Path, default=bench.RUNS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.parts:
        rows = sorted((row for p in args.parts for row in json.loads(p.read_text())["rows"]), key=lambda r: r["run"])
        found = summary(rows)
        found["verdict"] = verdict(found)
        body = ",\n".join(json.dumps(short(row)) for row in rows)
        args.output.write_text(f'{{"summary": {json.dumps(found)},\n"rows": [\n{body}\n]}}\n')
        print(json.dumps(found, indent=1))
        return 0
    part, parts = (int(value) for value in args.shard.split("/"))
    rows = [
        score(run, seeds=tuple(args.seeds), root=args.runs_root)
        for run in json.loads(args.runs.read_text())[part - 1 :: parts]
    ]
    args.output.write_text(json.dumps({"seeds": args.seeds, "rows": rows}) + "\n")
    print(f"wrote {args.output}: {len(rows)} runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
