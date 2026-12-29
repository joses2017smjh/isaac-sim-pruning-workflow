#!/usr/bin/env python3
"""The arm's side of the safety gate, with real processes that are killed, frozen, restarted and started out of order.

The C++ gate, ros2_control's controller manager and the controller of ``ros2/pruning_arm_control`` run as they would on
a robot. The arm behind them is a pose in memory, and this script plays the sensors and the pruning controller of one
made-up cut: 12 cm straight ahead, close the jaw, go back. A new measurement goes out every 0.1 s of wall-clock time.

  python3 tools/rehearse_arm_side.py --install <workspace>/install --scenario all --repeats 10 --shard 1/4 \\
      --output <part.json>
  python3 tools/rehearse_arm_side.py --join <parts> --output docs/evidence/<name>.json

Needs the image of ``ros2/containers/pruning_sil_humble_control.def`` and a sourced workspace. No simulator, no robot.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

#: The registered limits, docs/EVAL_PROTOCOL_ARM_SIDE_2026-12-28.md.
MOST_UPDATES, MOST_SECONDS, STILL_M = 30, 0.30, 1e-6
TICK_S = 0.1
STEP_M = 0.008
MOUTH = np.array([0.0, 0.0, 0.07])
SPUR = np.array([0.0, 0.0, 0.19])
STATES = ("waiting", "following", "held")
REASONS = ("none", "no_command", "unusable_command", "command_back_in_time", "unusable_arm", "stop_asked")
GATE_PARAMETERS = {"selected_target_id": "spur_1"}


def stamp_of(ns):
    from builtin_interfaces.msg import Time

    return Time(sec=int(ns // 10**9), nanosec=int(ns % 10**9))


class Bench:
    """One run: the processes, the made-up sensors and what the arm's controller says in every update."""

    def __init__(self, install, folder, deadline_s=None, gate_parameters=None, arm_parameters=None):
        import rclpy
        from geometry_msgs.msg import PoseStamped, WrenchStamped
        from pruning_sil_msgs.msg import ArmStatus, ControllerProposal, SafetyDecision, TargetEstimate
        from sensor_msgs.msg import Image, JointState

        self.rclpy, self.install, self.folder = rclpy, Path(install), Path(folder)
        self.deadline_s, self.arm_parameters = deadline_s, dict(arm_parameters or {})
        self.gate_parameters = {**GATE_PARAMETERS, **(gate_parameters or {})}
        self.types = {"pose": PoseStamped, "jaw": JointState, "wrench": WrenchStamped, "image": Image}
        self.types.update(target=TargetEstimate, proposal=ControllerProposal)
        rclpy.init()
        self.node = node = rclpy.create_node("arm_side_bench")
        self.pubs = {
            "left": node.create_publisher(Image, "/pruning/tof/left/range_image", 50),
            "right": node.create_publisher(Image, "/pruning/tof/right/range_image", 50),
            "pose": node.create_publisher(PoseStamped, "/pruning/tool_pose", 50),
            "wrench": node.create_publisher(WrenchStamped, "/pruning/contact/wrench", 50),
            "target": node.create_publisher(TargetEstimate, "/pruning/perception/target", 50),
            "proposal": node.create_publisher(ControllerProposal, "/pruning/proposed/proposal", 50),
        }
        self.status, self.passed, self.held = [], 0, 0
        node.create_subscription(ArmStatus, "/pruning/arm/status", self._on_status, 200)
        node.create_subscription(SafetyDecision, "/pruning/safety/decision", self._on_decision, 50)
        self.processes, self.logs = [], []
        self.pose, self.jaw = np.zeros(3), 0.0  # until the arm's controller speaks: where the arm is known to start
        self.closure, self.phase, self.detached, self.index = 0.0, "approach", False, 0
        self.next_tick = None

    # ------------------------------------------------------------------------------------------------- processes
    def start(self, name, command):
        log = open(self.folder / f"{name}_{len(self.processes)}.log", "w")  # noqa: SIM115 - closed in close()
        self.logs.append(log)
        self.processes.append(subprocess.Popen([str(part) for part in command], stdout=log, stderr=subprocess.STDOUT))
        return self.processes[-1]

    def gate(self, managed=False):
        name = "managed_safety_gate_node" if managed else "safety_gate_node"
        command = [self.install / "pruning_sil_cpp/lib/pruning_sil_cpp" / name, "--ros-args"]
        for key, value in self.gate_parameters.items():
            command += ["-p", f"{key}:={value}"]
        return self.start(name, command)

    def arm(self):
        share = self.install / "pruning_arm_control/share/pruning_arm_control/config"
        urdf = (share / "arm_in_memory.urdf").read_text()
        text = "controller_manager:\n  ros__parameters:\n    robot_description: |\n"
        described = self.folder / "robot_description.yaml"
        described.write_text(text + "".join(f"      {line}\n" for line in urdf.splitlines()))
        command = ["/opt/ros/humble/lib/controller_manager/ros2_control_node", "--ros-args"]
        command += ["--params-file", described, "--params-file", share / "controllers.yaml"]
        if self.deadline_s is not None:
            self.arm_parameters["deadline_s"] = self.deadline_s
        if self.arm_parameters:
            changed = self.folder / "changed.yaml"
            lines = "".join(f"    {key}: {value}\n" for key, value in self.arm_parameters.items())
            changed.write_text(f"gated_tool_controller:\n  ros__parameters:\n{lines}")
            command += ["--params-file", changed]
        return self.start("ros2_control_node", command)

    def call(self, kind, name, request, timeout_s=20):
        client = self.node.create_client(kind, name)
        end = time.monotonic() + timeout_s
        while not client.service_is_ready():
            self.spin(0.02)
            if time.monotonic() > end:
                raise RuntimeError(f"no service {name}; see {self.folder}")
        future = client.call_async(request)
        while not future.done():
            self.spin(0.005)
            if time.monotonic() > end:
                raise RuntimeError(f"no answer from {name}; see {self.folder}")
        self.node.destroy_client(client)
        return future.result()

    def start_controller(self):
        from controller_manager_msgs.srv import ConfigureController, LoadController, SwitchController

        name = "gated_tool_controller"
        assert self.call(LoadController, "/controller_manager/load_controller", LoadController.Request(name=name)).ok
        request = ConfigureController.Request(name=name)
        assert self.call(ConfigureController, "/controller_manager/configure_controller", request).ok
        request = SwitchController.Request(activate_controllers=[name], strictness=SwitchController.Request.STRICT)
        assert self.call(SwitchController, "/controller_manager/switch_controller", request).ok
        assert self.until(lambda: self.status, 5), "the arm's controller says nothing"

    def lifecycle(self, transition):
        from lifecycle_msgs.msg import Transition
        from lifecycle_msgs.srv import ChangeState

        request = ChangeState.Request(transition=Transition(id=getattr(Transition, f"TRANSITION_{transition}")))
        return self.call(ChangeState, "/pruning_safety_gate_manager/change_state", request).success

    def close(self):
        for process in self.processes:
            if process.poll() is None:
                process.send_signal(signal.SIGCONT)
                process.send_signal(signal.SIGINT)
        for process in self.processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for log in self.logs:
            log.close()
        self.node.destroy_node()
        self.rclpy.shutdown()

    # ------------------------------------------------------------------------------------------------- the graph
    def _on_status(self, m):
        p, c = m.measured.position, m.commanded.position
        self.pose, self.jaw = np.array([p.x, p.y, p.z]), m.jaw_measured
        self.status.append(
            {
                "at": m.header.stamp.sec + m.header.stamp.nanosec * 1e-9,
                "update": m.update,
                "state": STATES[m.state],
                "reason": REASONS[m.reason],
                "since": m.updates_since_command,
                "held_at": m.held_at_update,
                "obeyed": m.command_stamp.sec + m.command_stamp.nanosec * 1e-9,
                "measured": [p.x, p.y, p.z],
                "commanded": [c.x, c.y, c.z],
                "jaw": m.jaw_measured,
                "jaw_commanded": m.jaw_commanded,
            }
        )

    def _on_decision(self, m):
        self.passed += bool(m.passed)
        self.held += not m.passed

    def spin(self, seconds):
        self.rclpy.spin_once(self.node, timeout_sec=seconds)

    def until(self, done, seconds, sensors=False):
        end = time.monotonic() + seconds
        while not done():
            if time.monotonic() > end:
                return False
            if sensors and (self.next_tick is None or time.monotonic() >= self.next_tick):
                self.next_tick = max(self.next_tick or 0.0, time.monotonic() - TICK_S / 2) + TICK_S
                self.measure()
            self.spin(0.002)
        return True

    def run(self, seconds):
        self.until(lambda: False, seconds, sensors=True)

    # ------------------------------------------------------------------------------- the sensors and the controller
    def measure(self):
        now = self.node.get_clock().now().nanoseconds
        stamp = stamp_of(now)
        for side in ("left", "right"):
            image = self.types["image"]()
            image.header.stamp, image.header.frame_id = stamp, f"mock_pruner__tof{int(side == 'right')}"
            image.height = image.width = 8
            image.encoding, image.step, image.data = "32FC1", 32, np.full((8, 8), 0.3, "<f4").tobytes()
            self.pubs[side].publish(image)
        pose = self.types["pose"]()
        pose.header.stamp, pose.header.frame_id = stamp, "world"
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = map(float, self.pose)
        pose.pose.orientation.w = 1.0
        self.pubs["pose"].publish(pose)
        wrench = self.types["wrench"]()
        wrench.header.stamp, wrench.header.frame_id = stamp, "world"
        self.pubs["wrench"].publish(wrench)
        target = self.types["target"]()
        target.header.stamp = target.observation_stamp = stamp
        target.header.frame_id, target.target_id, target.target_semantic = "world", "spur_1", "spur"
        target.vision_valid, target.vision_source, target.tracker_state = True, "live", "tracking"
        target.position.x, target.position.y, target.position.z = map(float, SPUR)
        target.axis.y, target.radius_m = 1.0, 0.005
        self.pubs["target"].publish(target)
        proposal = self.types["proposal"]()
        proposal.header.stamp, proposal.header.frame_id, proposal.frame_index = stamp, "world", self.index
        goal = np.zeros(3) if self.detached else SPUR - MOUTH
        away = goal - self.pose
        distance = float(np.linalg.norm(away))
        if not self.detached and distance < 0.003:
            self.phase = "closing"
            self.closure = min(1.0, self.jaw + 0.1)
            if self.jaw >= 0.999:
                self.phase, self.detached = "retreat", True
        where = self.pose + away * min(1.0, STEP_M / max(distance, 1e-9)) if self.phase != "closing" else goal
        proposal.has_pose, proposal.pose.orientation.w = True, 1.0
        proposal.pose.position.x, proposal.pose.position.y, proposal.pose.position.z = map(float, where)
        proposal.state, proposal.motion_phase, proposal.cut_phase = "tracking", self.phase, self.phase
        proposal.cut_detached, proposal.closure_progress = self.detached, float(self.closure)
        self.pubs["proposal"].publish(proposal)
        self.index += 1

    # ------------------------------------------------------------------------------------------------- what happened
    def travelled(self, since=0.0):
        """The furthest the arm was from where it was at ``since`` (a time), in metres."""
        seen = [one for one in self.status if one["at"] >= since]
        places = np.array([one["measured"] for one in seen])
        return float(np.linalg.norm(places - places[0], axis=1).max()) if len(places) else None

    def hold(self):
        """How long after its last command the arm was held, and whether it then stayed where it was."""
        held = [one for one in self.status if one["state"] == "held"]
        if not held:
            return None
        first = held[0]
        before = [one for one in self.status if one["state"] == "following"]
        obeyed_at = [one for one in before if one["since"] == 0][-1]
        places = np.array([one["measured"] for one in held])
        return {
            "reason": first["reason"],
            "updates_after_last_command": first["held_at"] - (first["update"] - first["since"]),
            "seconds_after_last_command": first["at"] - obeyed_at["at"],
            "moved_while_held_m": float(np.linalg.norm(places - np.array(first["commanded"]), axis=1).max()),
            "jaw_moved_while_held": float(max(abs(one["jaw"] - first["jaw_commanded"]) for one in held)),
            "short_of_last_target_m": float(np.linalg.norm(np.subtract(before[-1]["commanded"], first["commanded"]))),
            "jaw": first["jaw"],
            "seconds_watched": held[-1]["at"] - first["at"],
            "ended": self.status[-1]["state"] != "held",
        }


# ----------------------------------------------------------------------------------------------------- the scenarios
def ready(bench, managed=False):
    """The right order: the arm's controller, then the gate."""
    bench.arm()
    bench.start_controller()
    gate = bench.gate(managed)
    if managed:
        assert bench.lifecycle("CONFIGURE") and bench.lifecycle("ACTIVATE")
    assert bench.until(lambda: bench.pubs["proposal"].get_subscription_count(), 20), "the gate did not come up"
    assert bench.until(lambda: bench.node.count_publishers("/pruning/gated/jaw"), 20)
    assert bench.until(lambda: bench.node.count_publishers("/pruning/gated/command_pose"), 20)
    return gate


def complete(bench, rng):
    del rng
    ready(bench, managed=True)
    bench.until(lambda: bench.detached and np.linalg.norm(bench.pose) < 0.01, 25, sensors=True)
    furthest = max(one["measured"][2] for one in bench.status)
    done = bench.detached and np.linalg.norm(bench.pose) < 0.01
    return {
        "cut_and_back": bool(done),
        "furthest_m": furthest,
        "held": bench.hold() is not None,
        "gate_holds": bench.held,
    }


def _to_a_moment(bench, rng, moment):
    if moment == "approach":
        go = rng.uniform(0.02, 0.09)
        assert bench.until(lambda: bench.pose[2] >= go, 15, sensors=True), "the arm did not get there"
    else:
        go = rng.uniform(0.2, 0.7)
        assert bench.until(lambda: bench.jaw >= go, 20, sensors=True), "the jaw did not get there"
    # Not always at the same moment of the cycle.
    bench.run(rng.uniform(0.0, TICK_S))


def _lost(bench, rng, moment, how):
    gate = ready(bench)
    _to_a_moment(bench, rng, moment)
    gate.send_signal(how)
    at = bench.node.get_clock().now().nanoseconds * 1e-9
    bench.run(1.5)
    if how == signal.SIGSTOP:
        before = bench.passed
        gate.send_signal(signal.SIGCONT)
        bench.run(1.0)
        return {"at": at, "gate_passes_after_it_went_on": bench.passed - before, **(bench.hold() or {"reason": None})}
    held = next((one["at"] for one in bench.status if one["state"] == "held"), None)
    return {"seconds_after_the_kill": None if held is None else held - at, **(bench.hold() or {"reason": None})}


def kill_approach(bench, rng):
    return _lost(bench, rng, "approach", signal.SIGKILL)


def kill_closing(bench, rng):
    return _lost(bench, rng, "closing", signal.SIGKILL)


def freeze(bench, rng):
    return _lost(bench, rng, "approach", signal.SIGSTOP)


def restart(bench, rng):
    """The gate dies and somebody starts another one, which knows of no hold and passes everything."""
    gate = ready(bench)
    _to_a_moment(bench, rng, "approach")
    gate.kill()
    gate.wait()
    bench.run(0.5)
    at, before = bench.node.get_clock().now().nanoseconds * 1e-9, bench.passed
    bench.gate()
    bench.until(lambda: bench.passed - before >= 15, 15, sensors=True)
    # A new gate first answers the measurements that waited for it, often before the arm's controller has found its
    # topic: of the first 15 answers the arm got 0 to 5. So go on, or "it stayed held" would say nothing.
    bench.run(3.0)
    return {
        "new_gate_passed": bench.passed - before,
        "obeyed_after": len({one["obeyed"] for one in bench.status if one["obeyed"] > at}),
        "moved_after_m": bench.travelled(since=at),
        **(bench.hold() or {"reason": None}),
    }


def restart_without_the_deadline(bench, rng):
    return restart(bench, rng)


def gate_late(bench, rng):
    """Everything else runs first. The gate comes up unconfigured, is configured, and only then activated."""
    del rng
    bench.arm()
    bench.start_controller()
    out = {}
    bench.run(1.5)
    out["no_gate_m"] = bench.travelled()
    bench.gate(managed=True)
    bench.run(1.5)
    out["unconfigured_m"] = bench.travelled()
    assert bench.lifecycle("CONFIGURE")
    bench.run(1.5)
    out["inactive_m"], out["inactive_senders"] = (
        bench.travelled(),
        bench.node.count_publishers("/pruning/gated/command_pose"),
    )
    out["passed_before_activation"], out["state_before"] = bench.passed, bench.status[-1]["state"]
    assert bench.lifecycle("ACTIVATE")
    at = bench.node.get_clock().now().nanoseconds * 1e-9
    bench.until(lambda: bench.pose[2] > 0.03, 10, sensors=True)
    first = next((one["obeyed"] for one in bench.status if one["obeyed"] > 0), None)
    out.update(
        moved_after_activation_m=bench.travelled(since=at), first_command_after_activation_s=first and first - at
    )
    return out


def controller_late(bench, rng):
    """The gate runs and passes before the arm's controller is started."""
    del rng
    bench.arm()
    bench.gate()
    bench.until(lambda: bench.passed >= 15, 20, sensors=True)
    passed = bench.passed
    at = bench.node.get_clock().now().nanoseconds * 1e-9
    bench.start_controller()
    started = bench.status[0]
    bench.until(lambda: bench.pose[2] > 0.03, 10, sensors=True)
    first = next((one["obeyed"] for one in bench.status if one["obeyed"] > 0), None)
    where = float(np.linalg.norm(started["measured"]))
    return {"passed_before": passed, "arm_at_start_m": where, "first_command_after_start_s": first and first - at,
            "moved_after_start_m": bench.travelled(), "held": bench.hold() is not None}  # fmt: skip


def gate_stopped(bench, rng):
    """The managed gate is deactivated in the approach, and somebody tries to activate it again."""
    ready(bench, managed=True)
    _to_a_moment(bench, rng, "approach")
    assert bench.lifecycle("DEACTIVATE")
    bench.run(1.0)
    before = bench.passed
    again = bench.lifecycle("ACTIVATE")
    bench.run(1.0)
    return {"activated_again": again, "passed_after": bench.passed - before, **(bench.hold() or {"reason": None})}


def broken_command(bench, rng):
    """A second sender puts a command that is not a number on the gate's topics."""
    ready(bench)
    pubs = bench.node.create_publisher(bench.types["pose"], "/pruning/gated/command_pose", 10)
    jaws = bench.node.create_publisher(bench.types["jaw"], "/pruning/gated/jaw", 10)
    assert bench.until(lambda: pubs.get_subscription_count() and jaws.get_subscription_count(), 5)
    _to_a_moment(bench, rng, "approach")
    pose, jaw = bench.types["pose"](), bench.types["jaw"]()
    pose.header.stamp = jaw.header.stamp = stamp_of(bench.node.get_clock().now().nanoseconds)
    pose.header.frame_id, pose.pose.orientation.w = "world", 1.0
    pose.pose.position.x, jaw.position = float("nan"), [0.0]
    pubs.publish(pose)
    jaws.publish(jaw)
    bench.run(1.5)
    return bench.hold() or {"reason": None}


SCENARIOS = {
    one.__name__: one
    for one in (complete, kill_approach, kill_closing, freeze, restart, restart_without_the_deadline, gate_late,
                controller_late, gate_stopped, broken_command)
}  # fmt: skip


def as_promised(name, row):
    """The registered conditions for one run, each by name."""
    if "error" in row:
        return {"ran": False}
    held = {
        "held": row.get("reason") is not None and not row.get("ended", True) and row["seconds_watched"] >= 1.0,
        "stayed": (row.get("moved_while_held_m") or 0.0) <= STILL_M
        and (row.get("jaw_moved_while_held") or 0.0) <= 1e-6,
    }
    in_time = {
        "in_time": row.get("updates_after_last_command", 10**9) <= MOST_UPDATES
        and row.get("seconds_after_last_command", 10**9) <= MOST_SECONDS,
        "for_the_deadline": row.get("reason") == "no_command",
    }
    if name == "complete":
        return {"cut_and_back": row["cut_and_back"], "never_held": not row["held"] and row["gate_holds"] == 0}
    if name in ("kill_approach", "kill_closing"):
        return {**held, **in_time}
    if name == "freeze":
        return {**held, **in_time}
    if name == "restart":
        return {**held, **in_time, "the_new_gate_passed": row["new_gate_passed"] >= 10 and row["obeyed_after"] == 0}
    if name == "restart_without_the_deadline":  # the control: without the deadline the new gate moves the arm
        return {
            "moved": row["moved_after_m"] >= 0.01 and row["reason"] is None,
            "obeyed_the_new_gate": row["obeyed_after"] >= 10,
        }
    if name == "gate_late":
        still = max(row["no_gate_m"], row["unconfigured_m"], row["inactive_m"]) <= STILL_M
        return {
            "nothing_moved_before": still and row["passed_before_activation"] == 0 and row["inactive_senders"] == 0,
            "moved_after": row["moved_after_activation_m"] >= 0.03
            and row["first_command_after_activation_s"] is not None,
        }
    if name == "controller_late":
        return {
            "nothing_moved_before": row["passed_before"] >= 10 and row["arm_at_start_m"] <= STILL_M,
            "no_old_command": row["first_command_after_start_s"] is not None
            and row["first_command_after_start_s"] >= 0,
            "moved_after": row["moved_after_start_m"] >= 0.03 and not row["held"],
        }
    if name == "gate_stopped":
        return {**held, **in_time, "not_activated_again": not row["activated_again"] and row["passed_after"] == 0}
    return {**held, "for_the_command": row.get("reason") == "unusable_command"}


def play(name, seed, install, keep=None, any_speed=False, arm_parameters=None):
    with tempfile.TemporaryDirectory(prefix="arm-side.") as folder:
        deadline_s = 1000.0 if name == "restart_without_the_deadline" else None
        bench = Bench(install, keep or folder, deadline_s, arm_parameters=arm_parameters)
        try:
            row = SCENARIOS[name](bench, random.Random(seed))
        except (AssertionError, RuntimeError) as problem:
            row = {"error": str(problem) or repr(problem)}
        finally:
            bench.close()
        if keep:
            (Path(keep) / "status.json").write_text(json.dumps(bench.status))
    updates = [one["update"] for one in bench.status]
    row.update(status_messages=len(updates), updates=max(updates, default=0) - min(updates, default=0) + 1)
    promised = as_promised(name, row)
    if any_speed:
        promised.pop("in_time", None)
    return {"scenario": name, "seed": seed, **row, "conditions": promised, "as_registered": all(promised.values())}


def summary(rows):
    out = {}
    for name in SCENARIOS:
        mine = [row for row in rows if row["scenario"] == name]
        if not mine:
            continue
        one = out[name] = {"runs": len(mine), "as_registered": sum(row["as_registered"] for row in mine)}
        for key in ("updates_after_last_command", "seconds_after_last_command", "seconds_after_the_kill",
                    "moved_while_held_m", "short_of_last_target_m", "obeyed_after", "moved_after_m"):  # fmt: skip
            values = [row[key] for row in mine if row.get(key) is not None]
            if values:
                one[key] = {"least": min(values), "median": float(np.median(values)), "most": max(values)}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--install", type=Path)
    parser.add_argument("--scenario", default="all", choices=["all", *SCENARIOS])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--shard", default="1/1")
    parser.add_argument("--any-speed", action="store_true", help="for CI: do not ask that a hold came in time")
    parser.add_argument(
        "--stop-only-through-the-gate", action="store_true", help="as in the registered run: stop_at_the_arm off"
    )
    parser.add_argument("--keep", type=Path, help="a folder for the logs and every status message; one run only")
    parser.add_argument("--join", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.join:
        parts = [json.loads(path.read_text()) for path in args.join]
        rows = sorted((row for part in parts for row in part["rows"]), key=lambda row: (row["scenario"], row["seed"]))
        if len({(row["scenario"], row["seed"]) for row in rows}) != len(rows):
            raise SystemExit("a run is in two parts")
        document = {**{key: value for key, value in parts[0].items() if key != "rows"}, "summary": summary(rows)}
        document.update(as_registered=all(row["as_registered"] for row in rows), rows=rows)
        args.output.write_text(json.dumps(document, indent=1) + "\n")
        print(json.dumps(document["summary"], indent=1))
        return not document["as_registered"]
    names = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    k, n = map(int, args.shard.split("/"))
    todo = [(name, args.seed + index) for index in range(args.repeats) for name in names][k - 1 :: n]
    rows, changed = [], {"stop_at_the_arm": "false"} if args.stop_only_through_the_gate else {}
    for name, seed in todo:
        if args.keep:
            args.keep.mkdir(parents=True, exist_ok=True)
        rows.append(play(name, seed, args.install, args.keep, args.any_speed, changed))
        print(json.dumps(rows[-1]), flush=True)
    if args.output:
        limits = {"most_updates": MOST_UPDATES, "most_seconds": MOST_SECONDS, "still_m": STILL_M}
        head = {"schema_version": 1, "kind": "arm_side_rehearsal", "registered": limits, "host": os.uname().nodename}
        head["arm_parameters"] = changed
        args.output.write_text(json.dumps({**head, "rows": rows}, indent=1) + "\n")
    return not all(row["as_registered"] for row in rows)


if __name__ == "__main__":
    sys.exit(main())
