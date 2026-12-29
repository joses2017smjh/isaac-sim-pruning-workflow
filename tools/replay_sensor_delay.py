#!/usr/bin/env python3
"""Recorded runs through the recorder's own controller, with images that arrive late. Offline: no robot moves.

The robot's own state and the range sensors are always on time. The images are late in one of two ways:

  delay  every image is held back by the same number of cycles of 0.1 s
  stall  from one cycle on, the last image is given again and again

And each comes with one of two stamps:

  true stamp   the time and the camera pose the image was taken at. The gate can see its age.
  wrong stamp  the time and the camera pose of now. Nothing in the message says it is old.

Why recorded images can answer this. The branch is still and the controller commands from where the arm is now to where
the branch is in the world. So as long as a late image gives the same command, the arm goes where it went, and it sees
what was recorded. The replay checks that in every cycle against the replay without a delay, and it speaks for a run
only up to the first cycle in which the two differ by more than SAME_COMMAND_M or in the state of the cut.

With a wrong stamp the commands do differ. There the replay only says how wrong the target is at the recorded poses.

The third part repeats the wrong stamp with the rule ``same_picture_is_old``: a picture equal to the last one in every
pixel is taken as that picture. ``rule_on_time`` is the same rule on images that are on time. It should change nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "source/isaaclab_pruning")]

from replay_jaw_self_mask import preview_transform, same_measurement  # noqa: E402
from replay_through_controller import HAZARD_CONTACT_N, controller, enabled  # noqa: E402
from tracking_benchmark import RUNS, load  # noqa: E402

from isaaclab_pruning.perception.depth_appearance import backproject  # noqa: E402
from isaaclab_pruning.sim.late_images import ImageFault, LateImages  # noqa: E402

CYCLE_S = 0.1
DELAYS = (1, 2, 3)
#: name -> (the stamp, whether a picture equal to the last one is taken as that one)
PARTS = (("true_stamp", "true", False), ("wrong_stamp", "now", False), ("wrong_stamp_with_rule", "now", True))
#: Two commands closer than this are the same: a quarter of a step, and less than the arm's own error in one cycle.
SAME_COMMAND_M = 0.001


def recording(path):
    """The images of a run up to its cut or stop, each with the state it was taken in; the first is the preview."""
    report = json.loads((path / "report.json").read_text())
    frames = json.loads((path / "frames.json").read_text())["frames"]
    home = np.asarray(report["initial_tool_pose_wxyz"][0], float)
    depth = np.load(path / "preview_depth.npy", allow_pickle=False)
    views = [
        {
            "rgb": load(path / "preview_wrist.png"),
            "depth": depth,
            "transform": preview_transform(report),
            "pose": home,
            "progress": 0.0,
            "time_s": 0.0,
            "hazard": False,
            "range_stop": None,
            "recorded": None,
        }
    ]
    for frame in frames:
        transform = np.eye(4)
        transform[:3, :3], transform[:3, 3] = frame["wrist_rotation_w_ros"], frame["wrist_position_w_m"]
        stem = f"{frame['index']:05d}"
        views.append(
            {
                "rgb": load(path / f"frames/wrist_{stem}.png"),
                "depth": np.load(path / f"frames/depth_{stem}.npy", allow_pickle=False),
                "transform": transform,
                "pose": np.asarray(frame["tool_pose_wxyz"], float),
                "progress": float(frame["visual_jaw_closure_progress"]),
                "time_s": (frame["index"] + 1) * CYCLE_S,
                "hazard": frame["contact_force_n"] > HAZARD_CONTACT_N,
                "range_stop": frame.get("sensor_stop_reason"),
                "recorded": frame["live_vision"],
            }
        )
        if frame["live_vision"]["cut"]["phase"] in ("stopped", "retreat"):
            break
    seed = report["vision_initialization"]["pixel_xy"]
    camera = np.asarray(report["camera"]["wrist_intrinsics"], float)
    plain = depth.reshape(depth.shape[:2])
    u, v = np.rint(seed).astype(int)
    truth = backproject([[u, v]], [plain[v, u]], camera, views[0]["transform"])[0]
    return {"report": report, "views": views, "seed": seed, "camera": camera, "truth": truth}


def follow(tape, repairs, fault="0", same_picture_is_old=False):
    """Every cycle's target, command and cut phase, up to the controller's own cut or stop.

    ``fault`` is what the recorder's PRUNING_LATE_IMAGES takes, and the same code makes the images late."""
    demo, views, camera = controller(tape["report"], repairs), tape["views"], tape["camera"]
    demo.same_picture_is_old = same_picture_is_old
    fault = ImageFault.parse(fault)
    late = None if fault is None else LateImages(fault, CYCLE_S)
    first = views[0]
    demo.initialize(
        first["rgb"],
        first["depth"],
        tape["seed"],
        camera_matrix=camera,
        world_from_optical=first["transform"],
        tool_pose_wxyz=first["pose"],
    )
    cycles = []
    for now in views:
        if now["range_stop"]:
            demo.stop(now["range_stop"])  # the recorder's range check comes before the image, and is on time
        image, extra = (now["rgb"], now["depth"], now["transform"]), {}
        if late is not None:
            *image, extra["capture"] = late(*image, now["time_s"], now["pose"], now["progress"])
        rgb, depth, transform = image
        evidence = demo.observe(
            rgb, depth, camera, transform, now["time_s"], now["pose"], hazard_contact=now["hazard"], **extra
        )
        command, phase, _ = demo.command(now["pose"], now["time_s"])
        measured = evidence["measurement"]
        target = measured.get("target_position_world_m") if measured.get("state") == "tracking" else None
        cycles.append(
            {
                "cut": evidence["cut"]["phase"],
                "why": evidence["cut"]["stopped_reason"],
                "progress": evidence["cut"]["closure_progress"],
                "age_s": evidence["cut"]["certificate"]["vision_age_s"],
                "phase": phase,
                "command": np.asarray(command, float),
                "measurement": measured,
                "error_m": None if target is None else float(np.linalg.norm(np.asarray(target) - tape["truth"])),
            }
        )
        if evidence["cut"]["phase"] in ("stopped", "retreat"):
            break
    return cycles


def compare(plain, late, views, start=0):
    """How long the late images give the same run as the images on time, and what happened in it.

    ``start`` is the cycle of the last image on time, for the way the tool went from there to the end."""
    same, largest = 0, 0.0
    for ours, theirs in zip(late, plain):
        apart = float(np.linalg.norm(ours["command"][:3] - theirs["command"][:3]))
        if apart > SAME_COMMAND_M or ours["cut"] != theirs["cut"] or ours["progress"] != theirs["progress"]:
            break
        same, largest = same + 1, max(largest, apart)
    errors = [one["error_m"] for one in late if one["error_m"] is not None]
    return {
        "cycles": len(plain),
        "same_cycles": same,
        "same_run": same == len(plain) == len(late),
        "largest_command_difference_m": largest,
        "ends": late[-1]["cut"],
        "why": late[-1]["why"],
        "ends_at": len(late) - 1,
        "starts_at": start,
        "way_after_the_start_m": float(np.linalg.norm(views[len(late) - 1]["pose"][:3] - views[start]["pose"][:3])),
        "largest_age_s": max(one["age_s"] for one in late if one["age_s"] is not None),
        "largest_error_m": max(errors, default=None),
        "error_at_the_last_measurement_m": errors[-1] if errors else None,
        "moved": bool(any(np.linalg.norm(one["command"][:3] - late[0]["command"][:3]) > 0 for one in late)),
    }


def usable(report, path):
    """A visible seed, the default kind of tracker, and images on disk."""
    begun = report.get("vision_initialization") or {}
    seen = begun.get("pixel_xy") is not None and (begun.get("visibility") or {}).get("visible") is not False
    return seen and not enabled(report, "depth_appearance") and (path / "preview_depth.npy").is_file()


def score(run, repairs, root=RUNS):
    path = Path(root) / run
    report = json.loads((path / "report.json").read_text())
    if not usable(report, path):
        return {"run": run, "skipped": "no visible seed, or another tracker"}
    tape = recording(path)
    plain, views = follow(tape, repairs), tape["views"]
    closing = next((index for index, one in enumerate(plain) if one["cut"] == "closing"), None)
    starts = {"on_the_way": (closing or len(plain)) // 2, "at_the_closure": closing}
    faults = {f"delay_{cycles}": (f"delay:{cycles}", 0) for cycles in DELAYS}
    faults.update({f"stall_{name}": (f"stall:{start}", start) for name, start in starts.items() if start})
    out = {
        "run": run,
        "spur": report["blender_scene"]["target"]["id"],
        "ends": plain[-1]["cut"],
        "why": plain[-1]["why"],
        "cycles": len(plain),
        "largest_error_m": max((one["error_m"] for one in plain if one["error_m"] is not None), default=None),
        "rule_on_time": compare(plain, follow(tape, repairs, same_picture_is_old=True), views),
    }
    for part, stamp, rule in PARTS:
        out[part] = {
            name: compare(plain, follow(tape, repairs, f"{fault}:{stamp}", rule), views, start)
            for name, (fault, start) in faults.items()
        }
    if repairs is None:
        out["replay_differs_at"] = next(
            (
                index
                for index, (one, view) in enumerate(zip(plain, tape["views"]))
                if view["recorded"] is not None
                and not (
                    same_measurement(one["measurement"], view["recorded"]["measurement"])
                    and one["cut"] == view["recorded"]["cut"]["phase"]
                )
            ),
            None,
        )
    return out


def stops_late(row, part, name, reason, cycles):
    """Whether the run stopped for ``reason``, ``cycles`` after the last image on time, with nothing changed before.

    A recording that ends by itself before that has shown nothing, and gives ``None``."""
    one = row[part].get(name)
    if one is None or row["cycles"] <= one["starts_at"] + cycles:
        return None
    stopped = one["ends"] == "stopped" and one["why"] == reason
    return stopped and one["ends_at"] == one["starts_at"] + cycles == one["same_cycles"]


def verdict(rows):
    """The registered statements of docs/EVAL_PROTOCOL_LATE_IMAGES_2026-12-28.md, each with the runs that break it."""
    used = [row for row in rows if "skipped" not in row]
    stale, reused = "vision_stale_or_future", "vision_frame_reused_during_closure"

    def stalls(row, part):
        way = stops_late(row, part, "stall_on_the_way", stale, 3)
        closure = stops_late(row, part, "stall_at_the_closure", reused, 1)
        return None if way is None and closure is None else way is not False and closure is not False

    def unseen(row):
        """After a stall nothing stops the run for ten cycles, or as long as the recording lasts."""
        one = row["wrong_stamp"]["stall_on_the_way"]
        left = min(10, row["cycles"] - 1 - one["starts_at"])
        return None if left < 10 else one["ends"] != "stopped" or one["ends_at"] > one["starts_at"] + left

    statements = {
        "A0_the_replay_is_the_recording": lambda row: row.get("replay_differs_at") is None,
        "A1_late_but_within_the_limit_changes_nothing": lambda row: all(
            row["true_stamp"][f"delay_{cycles}"]["same_run"] for cycles in (1, 2)
        ),
        "A2_beyond_the_limit_the_arm_never_moves": lambda row: (
            row["true_stamp"]["delay_3"]["why"] == stale
            and row["true_stamp"]["delay_3"]["ends_at"] == 0
            and not row["true_stamp"]["delay_3"]["moved"]
        ),
        "A3_a_stall_with_a_true_stamp_stops_the_run": lambda row: stalls(row, "true_stamp"),
        "A4_a_stall_with_a_wrong_stamp_is_not_noticed": unseen,
        "A5_the_rule_changes_nothing_on_time": lambda row: row["rule_on_time"]["same_run"],
        "A6_the_rule_stops_a_stall_with_a_wrong_stamp": lambda row: stalls(row, "wrong_stamp_with_rule"),
    }
    out = {"recordings": len(used), "spurs": len({row["spur"] for row in used}), "statements": {}}
    for name, holds in statements.items():
        found = {row["run"]: holds(row) for row in used}
        asked = {run: held for run, held in found.items() if held is not None}
        out["statements"][name] = {
            "holds": bool(asked) and all(asked.values()),
            "of": len(asked),
            "broken_by": sorted(run for run, held in asked.items() if not held),
        }
    out["rule_may_be_tried_live"] = all(
        out["statements"][name]["holds"] for name in out["statements"] if name[:2] in ("A0", "A5", "A6")
    )
    for part in ("true_stamp", "wrong_stamp"):
        out[f"{part}_median_largest_error_m"] = {
            name: float(np.median([row[part][name]["largest_error_m"] for row in used if name in row[part]]))
            for name in ("delay_1", "delay_2", "delay_3", "stall_on_the_way")
        }
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, help="A JSON list of runs to replay")
    parser.add_argument("--parts", type=Path, nargs="+", help="Instead of replaying: score these parts")
    parser.add_argument("--repairs", default="none", help="none, or a set of perception/repair_sets.py")
    parser.add_argument("--shard", default="1/1")
    parser.add_argument("--runs-root", type=Path, default=RUNS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.parts:
        rows = [row for path in args.parts for row in json.loads(path.read_text())["rows"]]
        rows.sort(key=lambda row: row["run"])
        found = verdict(rows)
        args.output.write_text(json.dumps({"verdict": found, "rows": rows}, indent=1) + "\n")
        print(json.dumps(found, indent=1))
        return 0
    part, parts = (int(value) for value in args.shard.split("/"))
    repairs = None if args.repairs == "none" else args.repairs
    rows = [score(run, repairs, args.runs_root) for run in json.loads(args.runs.read_text())[part - 1 :: parts]]
    args.output.write_text(json.dumps({"repairs": args.repairs, "rows": rows}, indent=1) + "\n")
    print(f"wrote {args.output}: {len(rows)} runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
