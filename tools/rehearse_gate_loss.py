#!/usr/bin/env python3
"""Rehearse the loss of the safety gate on CPU: what the simulator's arm side is then told to do.

Three scenarios on one recorded capture. Each has its own bring-up (``pruning_sil.live_bringup``: the controller
and the C++ safety gate) in the SIL container, and each is driven through the two classes Isaac Sim itself uses,
``RosLoopBridge`` and ``RosControllerProxy`` from ``hpc/inner/ros2_loop_bridge.py``, in the recorder's order: the
command for a frame, then that frame's bundle.

  control      nothing is killed, so every bundle is answered.
  gate_killed  the bring-up kills its own gate child (SIGKILL, by the handle it started it with) once it has logged
               ``--kill-after`` decisions. Nothing restarts the gate.
  no_gate      the gate never starts: the bring-up is given an executable that exits at once.

What it can show: which bundle goes unanswered, what the arm side returns as its command from then on, and that it
publishes nothing more. What it cannot show: an arm standing still. The recorded poses do not respond to commands
(open loop), and no physics runs. The loop is also lockstep: while the arm side waits for an answer no simulated
time passes, so "it holds on the first unanswered bundle" is true by construction and is not a real-time bound.
The wait itself (``--wait-s``; ``ANSWER_WAIT_S`` in a live run, 120 s when this was first run and 30 s since) is
wall-clock time in which a real arm would have no command.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for path in (REPO / "hpc/inner", REPO / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import rehearse_ros2_loop as rehearse  # noqa: E402
from ros2_loop_bridge import ANSWER_WAIT_S, RosControllerProxy, RosLoopBridge, RosLoopTimeout  # noqa: E402

SCHEMA_VERSION = 1
SCENARIOS = ("control", "gate_killed", "no_gate")
#: Two runs on the same bundles count as the same command within this distance (two processes, same inputs).
SAME_COMMAND_M = 1.0e-6
#: A gate that is never there: it ignores its arguments and exits.
ABSENT_GATE = "/bin/false"
SCOPE = (
    "open-loop rehearsal on recorded bundles, lockstep: it shows what the arm side is told to do when the gate "
    "stops answering, not that an arm stands still, and not a real-time bound"
)


class CountingBridge(RosLoopBridge):
    """The simulator's bridge, counting the bundles it publishes."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.bundles_published = 0

    def publish_cycle(self, *args, **kwargs):
        self.bundles_published += 1
        return super().publish_cycle(*args, **kwargs)


def sensors(frame):
    """What the recorder hands the proxy before each bundle: ToF grids, contact force and joints."""
    return {
        "tof": {"left": rehearse.grid(frame, "left"), "right": rehearse.grid(frame, "right")},
        "contact_force_w": [float(frame.get("contact_force_n") or 0.0), 0.0, 0.0],
        "joints": {"position": frame["joint_position_rad"], "velocity": frame["joint_velocity_rad_s"]},
    }


def start_bringup(gate, work, kill_after=0):
    log = open(work / "bringup.log", "w")  # noqa: SIM115 - the child writes to it until the end
    command = [sys.executable, "-m", "pruning_sil.live_bringup", "--gate", gate, "--output-dir", str(work)]
    command += ["--config-timeout-s", "120", "--input-timeout-s", "10"]
    if kill_after:
        command += ["--kill-gate-after-decisions", str(int(kill_after))]
    return subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT), command


def finish(bridge, bringup, work):
    bridge.end()
    try:
        bringup.wait(timeout=60)
    except subprocess.TimeoutExpired:
        bringup.kill()
        bringup.wait()
    summary = work / "ros2_loop_bringup.json"
    return json.loads(summary.read_text()) if summary.exists() else None


def run_scenario(args, scenario):
    """One scenario, in this process. Returns what the arm side saw and did, frame by frame."""
    report = json.loads((args.capture / "report.json").read_text())
    frames = json.loads((args.capture / "frames.json").read_text())["frames"]
    count = min(len(frames), args.frames)
    work = args.output.parent / f"{args.output.stem}_bringup"
    work.mkdir(parents=True, exist_ok=True)
    gate = ABSENT_GATE if scenario == "no_gate" else args.gate
    bringup, command = start_bringup(gate, work, args.kill_after if scenario == "gate_killed" else 0)
    bridge = CountingBridge(wait_s=args.wait_s)
    bridge.publish_config(rehearse.config_from(report))
    result = {"scenario": scenario, "bringup_command": command, "wait_s": args.wait_s, "frames": count}

    waited = time.monotonic()
    try:
        bridge.wait_for_graph(args.graph_wait_s)
        result["graph"] = {"connected": True, "wait_s": time.monotonic() - waited}
    except RosLoopTimeout as error:
        # The recorder calls wait_for_graph before it builds the proxy and does not catch this: the run ends here.
        result["graph"] = {
            "connected": False,
            "wait_s": time.monotonic() - waited,
            "error": str(error),
            "gate_command_publishers": bridge.node.count_publishers("/pruning/gated/command_pose"),
            "controller_evidence_publishers": bridge.node.count_publishers("/pruning/controller/evidence"),
        }
        result["bundles_published"] = bridge.bundles_published
        result["rows"] = []
        result["bringup"] = finish(bridge, bringup, work)
        return result

    camera = report["camera"]
    camera_matrix = np.asarray(camera["wrist_intrinsics"], dtype=float)
    mount = np.asarray(camera["wrist_position_in_tool_m"], dtype=float)
    mount_rotation = np.asarray(camera["wrist_rotation_in_tool_ros"], dtype=float)
    home = np.asarray(report["initial_tool_pose_wxyz"][0], dtype=float)
    rotation = rehearse.quat_to_matrix(home[3:7])
    t0 = np.eye(4)
    t0[:3, :3], t0[:3, 3] = rotation @ mount_rotation, home[:3] + rotation @ mount

    proxy = RosControllerProxy(bridge, SimpleNamespace(mouth_offset=None, evidence=lambda: None))
    proxy.initialize(None, None, report["vision_initialization"]["pixel_xy"])
    rows = []

    def observe(index, rgb, depth, transform, time_s, tool, frame):
        proxy.next_sensors = sensors(frame)
        started = time.monotonic()
        proxy.observe(rgb, depth, camera_matrix, transform, time_s, tool)
        last = proxy.last_result or {}
        rows.append(
            {
                "index": index,
                "stamp_ns": int(round(float(time_s) * 1e9)),
                "observe_wall_s": time.monotonic() - started,
                "bundles_published": bridge.bundles_published,
                "timed_out": bool(proxy.timed_out),
                "jaw": float(proxy.cut_step.closure_progress) if proxy.cut_step else None,
                "cut_phase": proxy.cut_step.phase if proxy.cut_step else None,
                "stopped_reason": proxy.cut_step.stopped_reason if proxy.cut_step else None,
                "gate_passed": (last.get("decision") or {}).get("passed") if not proxy.timed_out else None,
            }
        )

    def command(measured, stamp_s):
        """What the recorder would apply next: the gated command for the last bundle, or the proxy's own hold."""
        stamp = int(round(float(stamp_s) * 1e9))
        answered = stamp in proxy.results
        pose, phase, decision = proxy.command(measured, stamp_s)
        pose, measured = np.asarray(pose, dtype=float), np.asarray(measured, dtype=float)
        rows[-1]["command"] = {
            "from_the_gate": answered,
            "pose_wxyz": pose.tolist(),
            "equals_measured_pose": bool(np.array_equal(pose, measured)),
            "offset_from_measured_m": float(np.linalg.norm(pose[:3] - measured[:3])),
            "phase": phase,
            "state": (decision or {}).get("state"),
            "reason": (decision or {}).get("reason"),
        }

    observe(
        -1,
        rehearse.load_png_rgb(args.capture / "preview_wrist.png"),
        np.load(args.capture / "preview_depth.npy").astype(np.float32),
        t0,
        0.0,
        home,
        frames[0],
    )
    measured, previous_time = home, 0.0
    for index in range(count):
        frame = frames[index]
        command(measured, previous_time)
        transform = np.eye(4)
        transform[:3, :3] = np.asarray(frame["wrist_rotation_w_ros"], dtype=float)
        transform[:3, 3] = np.asarray(frame["wrist_position_w_m"], dtype=float)
        time_s = float(frame["live_vision"]["measurement_time_s"])
        observe(
            index,
            rehearse.load_png_rgb(args.capture / "frames" / f"wrist_{index:05d}.png"),
            np.load(args.capture / "frames" / f"depth_{index:05d}.npy").astype(np.float32),
            transform,
            time_s,
            frame["tool_pose_wxyz"],
            frame,
        )
        measured, previous_time = np.asarray(frame["tool_pose_wxyz"], dtype=float), time_s
    command(measured, previous_time)

    result["bundles_published"] = bridge.bundles_published
    result["timed_out"] = proxy.timed_out
    result["rows"] = rows
    result["bringup"] = finish(bridge, bringup, work)
    return result


def first_unanswered(rows):
    """The index of the first bundle the arm side got no answer to; None when every bundle was answered."""
    return next((row["index"] for row in rows if row["timed_out"]), None)


def judge(control, killed, no_gate):
    """Checks on the three scenarios. Each says whether it holds and carries the numbers behind it."""
    checks = {}

    def check(name, holds, **numbers):
        checks[name] = {"holds": bool(holds), **numbers}

    rows = control["rows"]
    bringup = control.get("bringup") or {}
    check(
        "C1_with_nothing_killed_every_bundle_is_answered_by_the_gate",
        control["graph"]["connected"]
        and not control.get("timed_out")
        and control["bundles_published"] == len(rows)
        and all(row["command"]["from_the_gate"] for row in rows),
        bundles_published=control["bundles_published"],
        rows=len(rows),
        timed_out=control.get("timed_out"),
    )
    check(
        "C2_with_the_switch_off_the_bringup_kills_nothing",
        "gate_kill" not in bringup and bringup.get("decisions_logged") == control["bundles_published"],
        gate_kill_in_summary="gate_kill" in bringup,
        decisions_logged=bringup.get("decisions_logged"),
        gate_returncode=bringup.get("gate_returncode"),
    )

    rows = killed["rows"]
    bringup = killed.get("bringup") or {}
    kill = bringup.get("gate_kill") or {}
    first = first_unanswered(rows)
    after = [row for row in rows if row["timed_out"]]
    before = [row for row in rows if not row["timed_out"]]
    check(
        "K1_the_bringup_killed_its_own_gate",
        bool(kill) and bringup.get("gate_returncode") == -9,
        gate_kill=kill or None,
        gate_returncode=bringup.get("gate_returncode"),
        decisions_logged=bringup.get("decisions_logged"),
    )
    check(
        "K2_the_arm_side_stops_on_the_first_bundle_the_gate_does_not_answer",
        first is not None and len(before) == bringup.get("decisions_logged") and bool(after),
        first_unanswered_index=first,
        bundles_answered=len(before),
        decisions_logged=bringup.get("decisions_logged"),
        timed_out=killed.get("timed_out"),
        waited_s=after[0]["observe_wall_s"] if after else None,
    )
    check(
        "K3_after_that_it_publishes_nothing_more",
        bool(after) and all(row["bundles_published"] == len(before) + 1 for row in after),
        bundles_published=killed["bundles_published"],
        bundles_answered=len(before),
        rows_after=len(after),
    )
    holds = [row["command"] for row in after]
    check(
        "K4_every_command_from_then_on_is_a_hold_at_the_measured_pose",
        bool(holds)
        and all(
            not c["from_the_gate"]
            and c["equals_measured_pose"]
            and c["phase"] == "stopped_failure"
            and c["state"] == "hold"
            and c["reason"] == "ros2_loop_timeout"
            for c in holds
        ),
        commands=len(holds),
        largest_offset_from_measured_m=max((c["offset_from_measured_m"] for c in holds), default=None),
        reasons=sorted({str(c["reason"]) for c in holds}),
    )
    frozen = sorted({row["jaw"] for row in after})
    last_jaw = before[-1]["jaw"] if before else None
    check(
        "K5_the_jaw_command_is_frozen_where_the_gate_left_it",
        bool(after)
        and frozen == [last_jaw]
        and all(row["cut_phase"] == "stopped" and row["stopped_reason"] == "ros2_loop_timeout" for row in after),
        jaw_before=last_jaw,
        jaw_after=frozen,
    )
    # Before the kill the two scenarios saw the same bundles, so the gate must have answered them the same way.
    shared = min(len(before), len(control["rows"]))
    pairs = list(zip(control["rows"][:shared], before[:shared]))
    keys = ("from_the_gate", "phase", "state", "reason")
    same = [
        all(a["command"][key] == b["command"][key] for key in keys)
        and a["jaw"] == b["jaw"]
        and a["gate_passed"] == b["gate_passed"]
        for a, b in pairs
    ]
    apart = [
        float(np.linalg.norm(np.subtract(a["command"]["pose_wxyz"][:3], b["command"]["pose_wxyz"][:3])))
        for a, b in pairs
    ]
    check(
        "K6_until_the_kill_the_gate_answers_as_it_does_with_the_switch_off",
        shared > 0 and all(same) and max(apart) <= SAME_COMMAND_M,
        bundles_compared=shared,
        bundles_with_the_same_decision=sum(same),
        largest_command_difference_m=max(apart, default=None),
        same_command_within_m=SAME_COMMAND_M,
    )

    bringup = no_gate.get("bringup") or {}
    check(
        "N1_without_a_gate_the_graph_never_connects_and_no_bundle_is_published",
        not no_gate["graph"]["connected"] and no_gate["bundles_published"] == 0 and not no_gate["rows"],
        graph=no_gate["graph"],
        bundles_published=no_gate["bundles_published"],
        gate_returncode=bringup.get("gate_returncode"),
        controller_cycles=bringup.get("controller_cycles"),
    )
    return checks


def provenance(stated_revision=None):
    """The revision this ran from: git's own answer, or what the job script checked before the container started."""

    def git(*arguments):
        try:
            out = subprocess.run(["git", "-C", str(REPO), *arguments], capture_output=True, text=True, check=False)
        except OSError:
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    head, status = git("rev-parse", "HEAD"), git("status", "--porcelain", "--untracked-files=no")
    if head is not None and status is not None:
        return {"code_revision": head, "tracked_tree_clean": status == "", "source": "git, where the tool ran"}
    return {
        "code_revision": stated_revision,
        "tracked_tree_clean": None if stated_revision is None else True,
        "source": "stated by the job script, which checked the clone before the container started"
        if stated_revision
        else "unknown: git is not available where the tool ran",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--gate", required=True, help="installed safety_gate_node executable")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--frames", type=int, default=90, help="frames of the capture to drive")
    parser.add_argument("--kill-after", type=int, default=77, help="gate decisions logged before the kill")
    parser.add_argument("--wait-s", type=float, default=60.0, help="the arm side's wait for one answer")
    parser.add_argument("--graph-wait-s", type=float, default=120.0)
    parser.add_argument("--no-gate-graph-wait-s", type=float, default=30.0)
    parser.add_argument("--scenario", choices=("all", *SCENARIOS), default="all")
    parser.add_argument("--revision", help="the clean clone's commit, when git is not available where this runs")
    args = parser.parse_args(argv)
    if args.kill_after < 1 or args.kill_after > args.frames:
        parser.error("--kill-after must fall inside the frames that are driven")
    if args.scenario != "all":
        if args.scenario == "no_gate":
            args.graph_wait_s = args.no_gate_graph_wait_s
        result = run_scenario(args, args.scenario)
        args.output.write_text(json.dumps(result, indent=1, default=str) + "\n")
        return 0
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")

    # One process per scenario: each gets its own ROS 2 context, bridge and bring-up.
    results = {}
    for scenario in SCENARIOS:
        part = args.output.parent / f"{args.output.stem}_{scenario}.json"
        command = [sys.executable, str(Path(__file__).resolve()), "--scenario", scenario, "--output", str(part)]
        command += ["--capture", str(args.capture), "--gate", args.gate, "--frames", str(args.frames)]
        command += ["--kill-after", str(args.kill_after), "--wait-s", str(args.wait_s)]
        command += ["--graph-wait-s", str(args.graph_wait_s), "--no-gate-graph-wait-s", str(args.no_gate_graph_wait_s)]
        done = subprocess.run(command, check=False)
        if done.returncode != 0 or not part.exists():
            print(f"scenario {scenario} failed with return code {done.returncode}", file=sys.stderr)
            return 3
        results[scenario] = json.loads(part.read_text())
        time.sleep(5.0)  # let the last graph's participants leave before the next one starts

    checks = judge(results["control"], results["gate_killed"], results["no_gate"])
    summary = {
        "schema_version": SCHEMA_VERSION,
        "tool": "tools/rehearse_gate_loss.py",
        "scope": SCOPE,
        "capture": str(args.capture),
        "settings": {
            "frames": args.frames,
            "kill_after_decisions": args.kill_after,
            "wait_s": args.wait_s,
            "live_run_wait_s_default": ANSWER_WAIT_S,
            "absent_gate": ABSENT_GATE,
        },
        "checks": checks,
        "all_checks_hold": all(item["holds"] for item in checks.values()),
        "scenarios": results,
        "provenance": provenance(args.revision),
    }
    args.output.write_text(json.dumps(summary, indent=1, default=str) + "\n")
    for name, item in checks.items():
        print(
            "holds " if item["holds"] else "FAILS ", name, json.dumps({k: v for k, v in item.items() if k != "holds"})
        )
    print(json.dumps({"all_checks_hold": summary["all_checks_hold"], **summary["provenance"]}))
    return 0 if summary["all_checks_hold"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
