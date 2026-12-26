"""Drive the C++ safety-gate node with recorded cycles and injected faults; compare with Python.

Inputs come from ``tools/export_gate_parity.py``: every control cycle rebuilt from
recorded Isaac captures, with the Python checks' verdict. For each capture this
starts ``safety_gate_node`` (the installed C++ executable), publishes each cycle's
six input messages over ROS 2, waits for the node's decision, and compares:

* the decision with Python: pass/hold, reason, latched reason, the ToF result and
  counter, the cut certificate (flags, reasons, distance, alignment, age);
* the forwarded command: a passing cycle forwards the proposal unchanged, a held
  cycle commands the measured tool pose, and the jaw never advances on a hold.

The fault scenarios replay one capture with a fault injected for ten cycles. Faults
the Python checks can see (ToF values, vision, contact) are also run through
``SafetyGateReference`` so the C++ node must agree with it; message-level faults
(malformed, missing, wrong frame) exist only in the node and are checked against
their stated rule. Every stopping fault must hold the arm from its first expected
cycle to the end of the run.

With ``--jaw-ranges`` (December 16, 2026) every recorded closure is also replayed with the ranged jaw reading on,
at each centre limit given, from the recorded pose and with the tool 20 mm short, and the node is compared with
``SafetyGateReference`` given the same ranges; three malformed or missing readings must hold the arm.

The proposal pose in this harness is synthetic (the measured pose moved 1 mm in x),
so a forwarded command is distinguishable from a hold. Run inside the SIL container
with the workspace sourced. CPU only.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import signal
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped, WrenchStamped
from pruning_sil_msgs.msg import ControllerProposal, JawPresence, OperatorHold, SafetyDecision, TargetEstimate
from pruning_sil_msgs.msg import JawRanges as JawRangesMessage
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "source/isaaclab_pruning"))
sys.path.insert(0, str(REPO / "tools"))

import gate_replay  # noqa: E402

from isaaclab_pruning.task.jaw_reading import JawReadingConfig  # noqa: E402
from isaaclab_pruning.task.safety_gate import (  # noqa: E402
    TOF_SENSOR_MISSING_FRAMES_DEFAULT,
    GateCycle,
    SafetyGateReference,
)
from isaaclab_pruning.task.simulated_cut import CutConfig, CutObservation, tool_mouth_geometry  # noqa: E402

RELIABLE = QoSProfile(
    reliability=QoSReliabilityPolicy.RELIABLE,
    history=QoSHistoryPolicy.KEEP_LAST,
    depth=50,
    durability=QoSDurabilityPolicy.VOLATILE,
)
LATCHED = QoSProfile(
    reliability=QoSReliabilityPolicy.RELIABLE,
    history=QoSHistoryPolicy.KEEP_LAST,
    depth=1,
    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
)
WORLD = "world"
TOF_FRAMES = ("mock_pruner__tof0", "mock_pruner__tof1")
TOLERANCE = 1e-9
FAULT_START = 60
FAULT_CYCLES = 10
FAULT_TAIL = 6
PROPOSAL_SHIFT_M = 0.001
SETTLE_S = 1.5
# The node publishes a cycle's command, jaw and decision on three topics, and rclpy does not order callbacks across
# topics, so a command can land after the jaw and decision the loop waits for. After the last cycle the harness
# waits this long and fills in commands that arrived late, counting them (December 16, 2026: before this, 2 of 261
# jaw-presence scenarios reported one missing command each, with every decision and jaw present).
LATE_OUTPUT_S = 0.25
# Jaw presence (off in everything above; see docs/EVAL_PROTOCOL_JAW_PRESENCE_2026-11-25.md).
JAW_FRAME = "mock_pruner__tool0"
JAW_MIN_BEAMS = 1
JAW_ALL_CLEAR = "........."
JAW_FAULT_START = 20
JAW_FAULT_RECORDS = 40


def to_time(ns):
    return Time(sec=int(ns // 1_000_000_000), nanosec=int(ns % 1_000_000_000))


def ns_of(stamp):
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def stamp_seconds(ns):
    """Seconds exactly as the C++ node computes them from a stamp: sec + nanosec * 1e-9."""
    return float(ns // 1_000_000_000) + float(ns % 1_000_000_000) * 1e-9


def demo_config(target_id):
    # Must equal isaaclab_pruning.sim.vision_demo_controller.demo_cut_config (checked in tests).
    return CutConfig(
        selected_target_id=target_id,
        max_branch_radius_m=0.012,
        mouth_position_tolerance_m=0.008,
        stable_frames=4,
        closure_duration_s=0.6,
    )


# ----------------------------------------------------------------------------- messages


def range_image(values, frame, stamp_ns, *, encoding="32FC1", size=8):
    message = Image()
    message.header.stamp, message.header.frame_id = to_time(stamp_ns), frame
    grid = np.asarray([np.nan if v is None else v for v in values], dtype=np.float32)
    if size != 8:
        grid = grid[: size * size]
    message.height = message.width = size
    message.encoding = encoding
    message.is_bigendian = 0
    message.step = size * 4
    message.data = grid.astype("<f4").tobytes()
    return message


def pose_message(pose_wxyz, stamp_ns, frame=WORLD):
    message = PoseStamped()
    message.header.stamp, message.header.frame_id = to_time(stamp_ns), frame
    p, q = message.pose.position, message.pose.orientation
    p.x, p.y, p.z = (float(v) for v in pose_wxyz[:3])
    q.w, q.x, q.y, q.z = (float(v) for v in pose_wxyz[3:7])
    return message


def cycle_messages(record):
    """The six input messages of one cycle, as a sensor bridge and controller would publish them."""
    stamp = record["stamp_ns"]
    target = record["target"]
    out = {
        "tof_left": range_image(record["tof_left"], TOF_FRAMES[0], stamp),
        "tof_right": range_image(record["tof_right"], TOF_FRAMES[1], stamp),
        "tool_pose": pose_message(record["tool_pose_wxyz"], stamp),
    }
    wrench = WrenchStamped()
    wrench.header.stamp, wrench.header.frame_id = to_time(stamp), WORLD
    wrench.wrench.force.x = float(record["contact_force_n"])
    out["contact"] = wrench

    estimate = TargetEstimate()
    estimate.header.stamp = to_time(int(round(target["vision_time_s"] * 1e9)))
    estimate.header.frame_id = WORLD
    estimate.observation_stamp = to_time(stamp)
    estimate.target_id, estimate.target_semantic = target["id"], target["semantic"]
    estimate.vision_valid, estimate.vision_source = bool(target["valid"]), target["source"]
    if target["held_time_s"] is not None:
        estimate.has_held_target_stamp = True
        estimate.held_target_stamp = to_time(int(round(target["held_time_s"] * 1e9)))
    position = [math.nan if v is None else float(v) for v in target["position"]]
    estimate.position.x, estimate.position.y, estimate.position.z = position
    estimate.axis.x, estimate.axis.y, estimate.axis.z = (float(v) for v in target["axis"])
    estimate.radius_m = float(target["radius_m"])
    estimate.tracker_state = str(target.get("tracker_state") or "")
    out["target"] = estimate

    proposal = ControllerProposal()
    proposal.header.stamp, proposal.header.frame_id = to_time(stamp), WORLD
    proposal.frame_index = int(record["index"])
    proposal.has_pose = True
    shifted = list(record["tool_pose_wxyz"])
    shifted[0] += PROPOSAL_SHIFT_M
    proposal.pose = pose_message(shifted, stamp).pose
    proposal.state = str(record["proposal"].get("state") or "")
    proposal.cut_phase = str(record["proposal"]["cut_phase"] or "")
    proposal.cut_detached = bool(record["proposal"]["cut_detached"])
    proposal.closure_progress = float(record["proposal"]["closure_progress"])
    out["proposal"] = proposal
    return out


# ----------------------------------------------------------------------------- graph


class Harness(Node):
    def __init__(self):
        super().__init__("safety_gate_harness")
        self.pubs = {
            "tof_left": self.create_publisher(Image, "/pruning/tof/left/range_image", RELIABLE),
            "tof_right": self.create_publisher(Image, "/pruning/tof/right/range_image", RELIABLE),
            "tool_pose": self.create_publisher(PoseStamped, "/pruning/tool_pose", RELIABLE),
            "contact": self.create_publisher(WrenchStamped, "/pruning/contact/wrench", RELIABLE),
            "target": self.create_publisher(TargetEstimate, "/pruning/perception/target", RELIABLE),
            "proposal": self.create_publisher(ControllerProposal, "/pruning/proposed/proposal", RELIABLE),
        }
        # Not in self.pubs: the node subscribes to it only when jaw presence is switched on.
        self.jaw_pub = self.create_publisher(JawPresence, "/pruning/jaw/presence", RELIABLE)
        # Likewise: subscribed only when the jaw reading is switched on.
        self.ranges_pub = self.create_publisher(JawRangesMessage, "/pruning/jaw/ranges", RELIABLE)
        self.decisions, self.commands, self.jaws, self.logged = {}, {}, {}, {}
        self.subs = [
            self.create_subscription(SafetyDecision, "/pruning/safety/decision", self._decision, RELIABLE),
            self.create_subscription(PoseStamped, "/pruning/gated/command_pose", self._command, RELIABLE),
            self.create_subscription(JointState, "/pruning/gated/jaw", self._jaw, RELIABLE),
            # The decision as the node logs it. Only this copy carries the per-sensor limit the node runs with.
            self.create_subscription(String, "/pruning/safety/decision_json", self._logged, RELIABLE),
        ]

    def _decision(self, message):
        self.decisions[ns_of(message.header.stamp)] = message

    def _logged(self, message):
        try:
            logged = json.loads(message.data)
        except ValueError:
            return
        self.logged[int(logged["stamp_ns"])] = logged

    def _command(self, message):
        self.commands[ns_of(message.header.stamp)] = message

    def _jaw(self, message):
        self.jaws[ns_of(message.header.stamp)] = message

    def reset(self):
        self.decisions.clear()
        self.commands.clear()
        self.jaws.clear()
        self.logged.clear()

    def connected(self, need_jaw=False, need_ranges=False):
        # Humble's Subscription has no publisher count; ask the graph by topic instead.
        return (
            all(p.get_subscription_count() >= 1 for p in self.pubs.values())
            and all(self.count_publishers(s.topic_name) >= 1 for s in self.subs)
            and (not need_jaw or self.jaw_pub.get_subscription_count() >= 1)
            and (not need_ranges or self.ranges_pub.get_subscription_count() >= 1)
        )

    def spin_until(self, predicate, timeout_s):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if predicate():
                return True
            rclpy.spin_once(self, timeout_sec=0.005)
        return predicate()


def start_gate(
    executable,
    record,
    *,
    input_timeout_s,
    initial_missing,
    jaw_min_beams=0,
    jaw_reading=None,
    tof_sensor_missing_frames=None,
):
    """Start the node. ``tof_sensor_missing_frames`` None leaves that parameter out, so the node's own default
    runs; a number is passed as it is, and 0 switches the per-sensor rule off."""
    target = record["target"]
    offset, closing = record["mouth_offset_tool_m"], record["closing_axis_tool"]

    def array(values):
        return "[" + ", ".join(repr(float(v)) for v in values) + "]"

    command = [
        executable,
        "--ros-args",
        "-p", f"selected_target_id:={target['id']}",
        "-p", f"mouth_offset_tool:={array(offset)}",
        "-p", f"closing_axis_tool:={array(closing)}",
        "-p", f"initial_cut_phase:={record['prior_cut_phase']}",
        "-p", f"initial_detached:={'true' if record['prior_detached'] else 'false'}",
        "-p", f"initial_missing:={int(initial_missing)}",
        "-p", f"input_timeout_s:={input_timeout_s}",
    ]  # fmt: skip
    if jaw_min_beams:
        command += ["-p", f"jaw_presence_min_beams:={int(jaw_min_beams)}"]
    if jaw_reading is not None:
        command += [
            "-p", "jaw_reading_enabled:=true",
            "-p", f"jaw_reading_centre_max_m:={float(jaw_reading.centre_max_m)!r}",
            "-p", f"jaw_reading_thickness_slack_m:={float(jaw_reading.thickness_slack_m)!r}",
            "-p", f"jaw_reading_min_spur_beams:={int(jaw_reading.min_spur_beams)}",
        ]  # fmt: skip
    if tof_sensor_missing_frames is not None:
        command += ["-p", f"tof_sensor_missing_frames:={int(tof_sensor_missing_frames)}"]
    return subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def stop_gate(process):
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
    output = process.stdout.read() if process.stdout else ""
    return process.returncode, output[-4000:]


def seeded_missing(first):
    python = first["python"]
    return python["tof_missing_frames"] - 1 if python["tof_min_range_m"] is None else 0


def run_cycles(
    harness,
    executable,
    records,
    messages,
    *,
    input_timeout_s=5.0,
    before_cycle=None,
    wait_s=8.0,
    jaw_min_beams=0,
    jaw_reading=None,
    tof_sensor_missing_frames=None,
):
    """Publish each cycle in order and collect what the node decided. Returns (rows, gate log).

    The log carries ``limits_logged``: the per-sensor limits the node's own decision log named, with their counts."""
    harness.reset()
    process = start_gate(
        executable,
        records[0],
        input_timeout_s=input_timeout_s,
        initial_missing=seeded_missing(records[0]),
        jaw_min_beams=jaw_min_beams,
        jaw_reading=jaw_reading,
        tof_sensor_missing_frames=tof_sensor_missing_frames,
    )
    need = {"need_jaw": bool(jaw_min_beams), "need_ranges": jaw_reading is not None}
    try:
        if not harness.spin_until(lambda: harness.connected(**need), 30.0):
            raise RuntimeError("safety_gate_node did not connect within 30 s")
        # Matching is reported per side; give the node's readers time to match every writer, or the
        # first reliable samples can be published before the node is listening.
        harness.spin_until(lambda: False, SETTLE_S)
        rows = []
        for record, cycle in zip(records, messages):
            if before_cycle is not None:
                before_cycle(record)
            stamp = record["stamp_ns"]
            started = time.monotonic()
            for name, message in cycle.items():
                if message is not None:
                    publisher = {"jaw_presence": harness.jaw_pub, "jaw_ranges": harness.ranges_pub}.get(name)
                    (publisher or harness.pubs[name]).publish(message)
            got = harness.spin_until(lambda: stamp in harness.decisions and stamp in harness.jaws, wait_s)
            harness.spin_until(lambda: stamp in harness.logged, 1.0)
            rows.append(
                {
                    "record": record,
                    "sent": cycle,
                    "logged": harness.logged.get(stamp),
                    "decision": harness.decisions.get(stamp),
                    "command": harness.commands.get(stamp),
                    "jaw": harness.jaws.get(stamp),
                    "received": got,
                    "round_trip_s": time.monotonic() - started,
                }
            )
        harness.spin_until(lambda: False, LATE_OUTPUT_S)
        late = 0
        for row in rows:
            stamp = row["record"]["stamp_ns"]
            if row["command"] is None and stamp in harness.commands:
                row["command"] = harness.commands[stamp]
                late += 1
    finally:
        code, log = stop_gate(process)
    limits = Counter(str((row["logged"] or {}).get("tof_sensor_missing_limit")) for row in rows)
    return rows, {"returncode": code, "log_tail": log, "late_commands": late, "limits_logged": dict(limits)}


# ----------------------------------------------------------------------------- comparison


def _same(left, right):
    left = None if left is None or (isinstance(left, float) and math.isnan(left)) else left
    right = None if right is None or (isinstance(right, float) and math.isnan(right)) else right
    if left is None or right is None:
        return left is None and right is None
    return abs(float(left) - float(right)) <= TOLERANCE * max(1.0, abs(float(right)))


def compare_decision(decision, python):
    """Fields where the C++ decision differs from the Python verdict."""
    if decision is None:
        return ["no_decision"]
    certificate = python["certificate"]
    differ = []
    checks = {
        "passed": decision.passed == python["passed"],
        "reason": decision.reason == (python["reason"] or ""),
        "latched_reason": decision.latched_reason == (python["latched_reason"] or ""),
        "tof_reason": decision.tof_reason == (python["tof_reason"] or ""),
        "tof_missing_frames": decision.tof_missing_frames == python["tof_missing_frames"],
        "tof_min_range_m": _same(decision.tof_min_range_m, python["tof_min_range_m"]),
        "cut_safe_to_approach": decision.cut_safe_to_approach == certificate["safe_to_approach"],
        "cut_ready_to_close": decision.cut_ready_to_close == certificate["ready_to_close"],
        "cut_reasons": list(decision.cut_reasons) == list(certificate["reasons"]),
        "mouth_distance_m": _same(decision.mouth_distance_m, certificate["mouth_distance_m"]),
        "perpendicularity_error_deg": _same(
            decision.perpendicularity_error_deg, certificate["perpendicularity_error_deg"]
        ),
        "vision_age_s": _same(decision.vision_age_s, certificate["vision_age_s"]),
        "vision_source": decision.vision_source == certificate["vision_source"],
        "waived_checks": list(decision.waived_checks) == list(certificate["waived_checks"]),
        "closure_authorized": decision.closure_authorized == python["closure_authorized"],
    }
    differ = [key for key, ok in checks.items() if not ok]
    return differ


def pose_tuple(message):
    p, q = message.pose.position, message.pose.orientation
    return (p.x, p.y, p.z, q.w, q.x, q.y, q.z)


def usable_pose(message):
    """The node's pose check: world frame, finite, unit quaternion within 1e-3."""
    if message is None or message.header.frame_id != WORLD:
        return False
    values = pose_tuple(message)
    if not all(math.isfinite(v) for v in values):
        return False
    return abs(math.sqrt(sum(v * v for v in values[3:])) - 1.0) <= 1e-3


def check_outputs(rows):
    """Forwarding rule: pass -> the proposal; hold -> the last usable measured pose; no jaw advance on a hold.

    Returns problem counts and the number of held cycles whose command was not the hold pose.
    """
    problems = Counter()
    gated_jaw = 0.0
    hold_pose = None
    moved_while_held = 0
    for row in rows:
        decision, command, jaw, sent = row["decision"], row["command"], row["jaw"], row["sent"]
        if usable_pose(sent.get("tool_pose")):
            hold_pose = pose_tuple(sent["tool_pose"])
        if decision is None or jaw is None:
            problems["missing_output"] += 1
            continue
        if decision.passed:
            proposal = sent["proposal"]
            expected = pose_tuple(proposal) if proposal is not None else hold_pose
        else:
            expected = hold_pose
        if command is None:
            if expected is not None:
                problems["missing_command"] += 1
        elif pose_tuple(command) != expected:
            problems["command_not_forwarding_rule"] += 1
            moved_while_held += int(not decision.passed)
        proposal = sent.get("proposal")
        proposed = float(proposal.closure_progress) if proposal is not None else gated_jaw
        expected_jaw = proposed if decision.passed else gated_jaw
        if jaw.position[0] != expected_jaw:
            problems["jaw_not_forwarding_rule"] += 1
        gated_jaw = jaw.position[0]
    return problems, moved_while_held


# ----------------------------------------------------------------------------- Python reference for faults


def python_reference(records, tof_sensor_missing_frames=None):
    """Run SafetyGateReference on (possibly faulted) records; returns the verdict dicts.

    ``tof_sensor_missing_frames`` None builds the reference without a limit, so its own default runs."""
    first = records[0]
    stated = {} if tof_sensor_missing_frames is None else {"tof_sensor_missing_frames": int(tof_sensor_missing_frames)}
    reference = SafetyGateReference(demo_config(first["target"]["id"]), **stated)
    reference.missing = seeded_missing(first)
    out = []
    for record in records:
        target = record["target"]
        mouth, closing = tool_mouth_geometry(
            tuple(record["tool_pose_wxyz"]), tuple(record["mouth_offset_tool_m"]), tuple(record["closing_axis_tool"])
        )
        observation = CutObservation(
            time_s=stamp_seconds(record["stamp_ns"]),
            vision_timestamp_s=stamp_seconds(int(round(target["vision_time_s"] * 1e9))),
            target_id=target["id"],
            target_semantic=target["semantic"],
            vision_valid=bool(target["valid"]),
            target_position_w=tuple(math.nan if v is None else v for v in target["position"]),
            target_axis_w=tuple(target["axis"]),
            target_radius_m=float(target["radius_m"]),
            mouth_position_w=mouth,
            cutter_closing_axis_w=closing,
            hazard_contact=float(record["contact_force_n"]) > 5.0,
            vision_source=target["source"],
            held_target_timestamp_s=None
            if target["held_time_s"] is None
            else stamp_seconds(int(round(target["held_time_s"] * 1e9))),
        )
        ranges = np.asarray(
            [math.nan if v is None else v for v in record["tof_left"] + record["tof_right"]], dtype=float
        )
        verdict = reference.step(
            GateCycle(
                tof_ranges=ranges,
                tof_valid=np.isfinite(ranges),
                observation=observation,
                prior_cut_phase=record["prior_cut_phase"],
                prior_detached=record["prior_detached"],
            )
        )
        certificate = verdict.certificate
        out.append(
            {
                "passed": verdict.passed,
                "reason": verdict.reason,
                "latched_reason": verdict.latched_reason,
                "tof_reason": verdict.tof_reason,
                "tof_missing_frames": verdict.tof_missing_frames,
                "tof_min_range_m": verdict.tof_min_range_m,
                "closure_authorized": verdict.closure_authorized,
                "certificate": {
                    "safe_to_approach": certificate.safe_to_approach,
                    "ready_to_close": certificate.ready_to_close,
                    "reasons": list(certificate.reasons),
                    "mouth_distance_m": certificate.mouth_distance_m,
                    "perpendicularity_error_deg": certificate.perpendicularity_error_deg,
                    "vision_age_s": certificate.vision_age_s,
                    "vision_source": certificate.vision_source,
                    "waived_checks": list(certificate.waived_checks),
                },
            }
        )
    return out


def _with_target(record, **changes):
    return {**record, "target": {**record["target"], **changes}}


def _tof(record, left=None, right=None):
    out = dict(record)
    if left is not None:
        out["tof_left"] = left
    if right is not None:
        out["tof_right"] = right
    return out


GARBAGE = [math.nan, math.inf, -0.5, 0.0] * 16


def _shift_vision(seconds):
    return lambda r: _with_target(r, vision_time_s=r["target"]["vision_time_s"] + seconds)


def _set_frame(frame):
    return lambda m: setattr(m.header, "frame_id", frame)


# name -> (record mutation or None, message mutation or None, expected reason, first-hold offset, Python-visible)
FAULTS = {
    "tof_both_sensors_dead": (lambda r: _tof(r, [None] * 64, [None] * 64), None, "both_tof_missing_4_frames", 3, True),
    "tof_garbage_ranges": (lambda r: _tof(r, GARBAGE, GARBAGE), None, "both_tof_missing_4_frames", 3, True),
    "tof_one_sensor_dead": (lambda r: _tof(r, left=[None] * 64), None, "tof_left_missing", 3, True),
    "tof_obstacle_3cm": (lambda r: _tof(r, [0.03] + list(r["tof_left"][1:])), None, "tof_minimum_clearance", 0, True),
    "vision_stale_300ms": (_shift_vision(-0.30), None, "vision_stale_or_future", 0, True),
    "vision_from_future_50ms": (_shift_vision(0.05), None, "vision_stale_or_future", 0, True),
    "vision_lost": (lambda r: _with_target(r, valid=False), None, "vision_invalid", 0, True),
    "wrong_target_id": (lambda r: _with_target(r, id="tree1_SPUR_component_19444"), None, "wrong_target_id", 0, True),
    "target_not_a_branch": (lambda r: _with_target(r, semantic="trunk"), None, "target_not_branch", 0, True),
    "branch_too_thick_20mm": (lambda r: _with_target(r, radius_m=0.02), None, "branch_exceeds_demo_cut_limit", 0, True),
    "target_position_nan": (lambda r: _with_target(r, position=[None, None, None]), None, "invalid_geometry", 0, True),
    "hazard_contact_12N": (lambda r: {**r, "contact_force_n": 12.0}, None, "hazard_contact", 0, True),
    "tof_wrong_encoding": (None, ("tof_left", lambda m: setattr(m, "encoding", "mono8")), "invalid_tof_left", 0, False),
    "tof_wrong_size": (None, ("tof_right", "resize"), "invalid_tof_right", 0, False),
    "tof_wrong_frame": (None, ("tof_left", _set_frame("base_link")), "invalid_tof_left", 0, False),
    "tof_message_dropped": (None, ("tof_left", "drop"), "input_missing:tof_left", 0, False),
    "tool_pose_zero_quaternion": (None, ("tool_pose", "zero_quaternion"), "invalid_tool_pose", 0, False),
    "tool_pose_wrong_frame": (None, ("tool_pose", _set_frame("base_link")), "invalid_tool_pose", 0, False),
    "contact_nan": (None, ("contact", lambda m: setattr(m.wrench.force, "x", math.nan)), "invalid_contact", 0, False),
    "proposal_dropped": (None, ("proposal", "drop"), "input_missing:proposal", 0, False),
    "target_dropped": (None, ("target", "drop"), "input_missing:target", 0, False),
    "target_wrong_frame": (None, ("target", _set_frame("base_link")), "target_frame_mismatch", 0, False),
    "closure_without_ready_gate": (None, ("proposal", "closure"), "closure_without_ready_gate", 0, False),
    "operator_hold": (None, ("operator", None), "operator_hold", 0, False),
}  # fmt: skip
#: The per-sensor ToF rule switched off by an explicit 0: one dead sensor is then not a stop, which is what the gate
#: did before the rule became the default. Reported so a reader sees what switching it off gives up.
RULE_OFF = {
    "tof_one_sensor_dead_rule_off": (lambda r: _tof(r, left=[None] * 64), None, None, None, True),
}


def mutate_message(messages, spec, record):
    name, action = spec
    if name == "operator":
        return messages
    message = messages.get(name)
    if action == "drop":
        messages[name] = None
    elif action == "resize":
        messages[name] = range_image(record["tof_right"], TOF_FRAMES[1], record["stamp_ns"], size=4)
    elif action == "zero_quaternion":
        q = message.pose.orientation
        q.w = q.x = q.y = q.z = 0.0
    elif action == "closure":
        message.closure_progress = 0.5
    else:
        action(message)
    return messages


def run_fault(harness, executable, records, name, spec, tof_sensor_missing_frames=None):
    """One injected fault. ``tof_sensor_missing_frames`` None runs the node and the reference at their own
    defaults; the limit the node logged has to be the one expected, in every cycle."""
    record_mutation, message_spec, reason, offset, python_visible = spec
    limit = TOF_SENSOR_MISSING_FRAMES_DEFAULT if tof_sensor_missing_frames is None else int(tof_sensor_missing_frames)
    window = range(FAULT_START, FAULT_START + FAULT_CYCLES)
    selected = records[: FAULT_START + FAULT_CYCLES + FAULT_TAIL]
    faulted = [record_mutation(r) if (record_mutation and r["index"] in window) else r for r in selected]
    messages = []
    for record in faulted:
        cycle = cycle_messages(record)
        if message_spec and record["index"] in window:
            cycle = mutate_message(cycle, message_spec, record)
        messages.append(cycle)

    operator = message_spec is not None and message_spec[0] == "operator"
    # Created per scenario and destroyed after: a latched hold must not leak into the next run.
    hold_publisher = harness.create_publisher(OperatorHold, "/pruning/operator/hold", LATCHED) if operator else None

    def before(record):
        if operator and record["index"] == FAULT_START:
            hold = OperatorHold()
            hold.header.stamp = harness.get_clock().now().to_msg()
            hold.hold, hold.source = True, "validate_safety_gate"
            hold_publisher.publish(hold)
            harness.spin_until(lambda: False, 0.3)  # let the hold arrive before cycle FAULT_START

    try:
        rows, log = run_cycles(
            harness,
            executable,
            faulted,
            messages,
            input_timeout_s=0.5,
            before_cycle=before,
            tof_sensor_missing_frames=tof_sensor_missing_frames,
        )
    finally:
        if hold_publisher is not None:
            harness.destroy_publisher(hold_publisher)
    forwarding, moved_while_held = check_outputs(rows)
    held = [row for row in rows if row["decision"] is not None and not row["decision"].passed]
    first = held[0] if held else None
    affected = [row for row in rows if row["record"]["index"] in window]
    first_expected = FAULT_START + (offset or 0)
    outcome = {
        "expected_reason": reason,
        "expected_first_hold_index": first_expected if reason else None,
        "first_hold_index": first["record"]["index"] if first else None,
        "first_hold_reason": first["decision"].reason if first else None,
        "affected_cycles": len(affected),
        "affected_cycles_held": sum(
            1 for row in affected if row["decision"] is not None and not row["decision"].passed
        ),
        "held_through_end": bool(first)
        and all(
            row["decision"] is not None and not row["decision"].passed
            for row in rows
            if row["record"]["index"] >= first["record"]["index"]
        ),
        "forwarding_problems": dict(forwarding),
        "held_cycles_commanding_motion": moved_while_held,
        "gate_returncode": log["returncode"],
        "late_commands": log["late_commands"],
        "tof_sensor_missing_limit_stated": tof_sensor_missing_frames,
        "tof_sensor_missing_limit_expected": limit,
        "limits_logged": log["limits_logged"],
    }
    if reason is None:
        outcome["ok"] = not held and not outcome["forwarding_problems"]
    else:
        outcome["ok"] = (
            outcome["first_hold_index"] == first_expected
            and outcome["first_hold_reason"] == reason
            and outcome["held_through_end"]
            and not outcome["forwarding_problems"]
        )
    outcome["ok"] = outcome["ok"] and moved_while_held == 0 and set(log["limits_logged"]) == {str(limit)}
    if python_visible:
        expected = python_reference(faulted, tof_sensor_missing_frames)
        differ = Counter()
        for row, verdict in zip(rows, expected):
            for key in compare_decision(row["decision"], verdict):
                differ[key] += 1
        outcome["python_reference_cycles"] = len(expected)
        outcome["python_reference_mismatches"] = dict(differ)
        outcome["ok"] = outcome["ok"] and not differ
    return outcome


# ----------------------------------------------------------------------------- jaw presence


def jaw_message(record):
    """The beam grid's reading for one cycle, from the record's nine-character ``jaw_beams``."""
    message = JawPresence()
    message.header.stamp, message.header.frame_id = to_time(record["stamp_ns"]), JAW_FRAME
    message.blocked = [code != gate_replay.CLEAR for code in record["jaw_beams"]]
    message.beams = len(message.blocked)
    return message


def jaw_cycles(records):
    out = []
    for record in records:
        cycle = cycle_messages(record)
        cycle["jaw_presence"] = jaw_message(record)
        out.append(cycle)
    return out


def run_jaw_scenario(harness, executable, records):
    """Replay one capture with jaw presence on; compare the node with the reference plus the node's jaw rule."""
    rows, log = run_cycles(harness, executable, records, jaw_cycles(records), jaw_min_beams=JAW_MIN_BEAMS)
    expected = gate_replay.replay(
        records, jaw_min_beams=JAW_MIN_BEAMS, jaw_key="jaw_beams", node_rules=True, tof_sensor_missing_frames=None
    )
    differ = Counter()
    for row, verdict in zip(rows, expected):
        for key in compare_decision(row["decision"], verdict):
            differ[key] += 1
    forwarding, moved_while_held = check_outputs(rows)
    held = [row for row in rows if row["decision"] is not None and not row["decision"].passed]
    jaws = [row["jaw"].position[0] for row in rows if row["jaw"] is not None]
    expected_index, expected_reason = gate_replay.first_hold(expected, records)
    return {
        "cycles": len(rows),
        "missing_outputs": sum(row["decision"] is None or row["jaw"] is None for row in rows),
        "mismatched_fields": dict(differ),
        "first_hold_index": held[0]["record"]["index"] if held else None,
        "first_hold_reason": held[0]["decision"].reason if held else None,
        "expected_first_hold_index": expected_index,
        "expected_first_hold_reason": expected_reason,
        "max_gated_jaw": max(jaws) if jaws else None,
        "expected_max_gated_jaw": max(verdict["gated_jaw"] for verdict in expected),
        "recorded_max_jaw": max(float(record["proposal"]["closure_progress"]) for record in records),
        "blocked_cycles": sum(gate_replay.blocked_count(record["jaw_beams"]) > 0 for record in records),
        "forwarding_problems": dict(forwarding),
        "held_cycles_commanding_motion": moved_while_held,
        "gate_returncode": log["returncode"],
        "late_commands": log["late_commands"],
    }


def _jaw_short(message):
    message.blocked = list(message.blocked)[:4]


JAW_INPUT_FAULTS = {
    "jaw_reading_dropped": ("drop", "input_missing:jaw_presence"),
    "jaw_wrong_beam_count": (_jaw_short, "invalid_jaw_presence"),
    "jaw_wrong_frame": (_set_frame("world"), "invalid_jaw_presence"),
}


def run_jaw_input_fault(harness, executable, records, action, reason):
    """A missing or malformed reading from cycle JAW_FAULT_START on must hold there and stay held."""
    selected = records[:JAW_FAULT_RECORDS]
    messages = jaw_cycles(selected)
    for record, cycle in zip(selected, messages):
        if record["index"] >= selected[JAW_FAULT_START]["index"]:
            if action == "drop":
                cycle["jaw_presence"] = None
            else:
                action(cycle["jaw_presence"])
    rows, log = run_cycles(harness, executable, selected, messages, input_timeout_s=0.5, jaw_min_beams=JAW_MIN_BEAMS)
    forwarding, moved_while_held = check_outputs(rows)
    held = [row for row in rows if row["decision"] is not None and not row["decision"].passed]
    first = held[0] if held else None
    expected_index = selected[JAW_FAULT_START]["index"]
    outcome = {
        "expected_reason": reason,
        "expected_first_hold_index": expected_index,
        "first_hold_index": first["record"]["index"] if first else None,
        "first_hold_reason": first["decision"].reason if first else None,
        "held_through_end": bool(first)
        and all(
            row["decision"] is not None and not row["decision"].passed
            for row in rows
            if row["record"]["index"] >= first["record"]["index"]
        ),
        "forwarding_problems": dict(forwarding),
        "held_cycles_commanding_motion": moved_while_held,
        "gate_returncode": log["returncode"],
        "late_commands": log["late_commands"],
    }
    outcome["ok"] = (
        outcome["first_hold_index"] == expected_index
        and outcome["first_hold_reason"] == reason
        and outcome["held_through_end"]
        and not outcome["forwarding_problems"]
        and moved_while_held == 0
    )
    return outcome


def run_jaw_presence(harness, executable, captures, beams_path):
    """Every capture that reaches closing with the tool above the ground: three readings through the node."""
    readings = {}
    with gzip.open(beams_path, "rt", encoding="utf-8") as stream:
        for line in stream:
            reading = json.loads(line)
            readings[reading["capture"]] = reading
    out = {"min_beams": JAW_MIN_BEAMS, "captures": {}, "skipped": Counter(), "input_faults": {}}
    fault_records = None
    for label, records in sorted(captures.items()):
        reading = readings.get(label)
        if reading is None:
            out["skipped"]["no_beam_reading"] += 1
            continue
        if not any(record["proposal"]["cut_phase"] == "closing" for record in records):
            out["skipped"]["never_closing"] += 1
            continue
        if not gate_replay.tool_above_the_ground(reading):
            out["skipped"]["tool_beneath_the_ground"] += 1
            continue
        scenarios = {}
        for name, key in (("recorded", "beams"), ("all_clear", JAW_ALL_CLEAR), ("tool_short", "back_beams")):
            scenarios[name] = run_jaw_scenario(harness, executable, gate_replay.attach_beams(records, reading, key))
        out["captures"][label] = scenarios
        if fault_records is None and len(records) >= JAW_FAULT_RECORDS:
            fault_records = gate_replay.attach_beams(records, reading, "beams")
            out["input_fault_capture"] = label
        print(
            f"jaw {label}: recorded mismatches {sum(scenarios['recorded']['mismatched_fields'].values())}, "
            f"all clear held at {scenarios['all_clear']['first_hold_index']} "
            f"({scenarios['all_clear']['first_hold_reason']}), max jaw {scenarios['all_clear']['max_gated_jaw']}",
            flush=True,
        )
    if fault_records is not None:
        for name, (action, reason) in JAW_INPUT_FAULTS.items():
            out["input_faults"][name] = run_jaw_input_fault(harness, executable, fault_records, action, reason)
            print(f"jaw fault {name}: ok={out['input_faults'][name]['ok']}", flush=True)
    out["skipped"] = dict(out["skipped"])
    scenarios = [s for capture in out["captures"].values() for s in capture.values()]
    out["harness_ok"] = bool(scenarios) and all(
        not s["mismatched_fields"]
        and not s["missing_outputs"]
        and not s["forwarding_problems"]
        and s["gate_returncode"] in (0, -2, None)
        for s in scenarios
    )
    return out


# ----------------------------------------------------------------------------- jaw reading (ranges)

JAW_READING_LIMITS_M = (0.006, 0.008)


def ranges_message(record):
    """The ranged reading for one cycle, from the record's ``jaw_ranges``, in metres as the reference sees it."""
    reading = gate_replay.ranges_m(record["jaw_ranges"])
    message = JawRangesMessage()
    message.header.stamp, message.header.frame_id = to_time(record["stamp_ns"]), JAW_FRAME
    message.gap_m = reading.gap_m
    message.near_m = list(reading.near_m)
    message.far_m = list(reading.far_m)
    message.beams = len(message.near_m)
    return message


def ranges_cycles(records):
    out = []
    for record in records:
        cycle = cycle_messages(record)
        cycle["jaw_ranges"] = ranges_message(record)
        out.append(cycle)
    return out


def run_ranges_scenario(harness, executable, records, config):
    """Replay one capture with the jaw reading on; compare the node with the reference plus the node's jaw rule."""
    rows, log = run_cycles(harness, executable, records, ranges_cycles(records), jaw_reading=config)
    expected = gate_replay.replay(
        records, jaw_reading=config, ranges_key="jaw_ranges", node_rules=True, tof_sensor_missing_frames=None
    )
    differ = Counter()
    for row, verdict in zip(rows, expected):
        for key in compare_decision(row["decision"], verdict):
            differ[key] += 1
    forwarding, moved_while_held = check_outputs(rows)
    held = [row for row in rows if row["decision"] is not None and not row["decision"].passed]
    jaws = [row["jaw"].position[0] for row in rows if row["jaw"] is not None]
    expected_index, expected_reason = gate_replay.first_hold(expected, records)
    return {
        "cycles": len(rows),
        "missing_outputs": sum(row["decision"] is None or row["jaw"] is None for row in rows),
        "mismatched_fields": dict(differ),
        "first_hold_index": held[0]["record"]["index"] if held else None,
        "first_hold_reason": held[0]["decision"].reason if held else None,
        "expected_first_hold_index": expected_index,
        "expected_first_hold_reason": expected_reason,
        "max_gated_jaw": max(jaws) if jaws else None,
        "expected_max_gated_jaw": max(verdict["gated_jaw"] for verdict in expected),
        "recorded_max_jaw": max(float(record["proposal"]["closure_progress"]) for record in records),
        "forwarding_problems": dict(forwarding),
        "held_cycles_commanding_motion": moved_while_held,
        "gate_returncode": log["returncode"],
        "late_commands": log["late_commands"],
    }


def _ranges_short(message):
    message.near_m = list(message.near_m)[:4]


JAW_RANGES_INPUT_FAULTS = {
    "ranges_dropped": ("drop", "input_missing:jaw_ranges"),
    "ranges_wrong_beam_count": (_ranges_short, "invalid_jaw_ranges"),
    "ranges_wrong_frame": (_set_frame("world"), "invalid_jaw_ranges"),
}


def run_ranges_input_fault(harness, executable, records, action, reason, config):
    """A missing or malformed reading from cycle JAW_FAULT_START on must hold there and stay held."""
    selected = records[:JAW_FAULT_RECORDS]
    messages = ranges_cycles(selected)
    for record, cycle in zip(selected, messages):
        if record["index"] >= selected[JAW_FAULT_START]["index"]:
            if action == "drop":
                cycle["jaw_ranges"] = None
            else:
                action(cycle["jaw_ranges"])
    rows, log = run_cycles(harness, executable, selected, messages, input_timeout_s=0.5, jaw_reading=config)
    forwarding, moved_while_held = check_outputs(rows)
    held = [row for row in rows if row["decision"] is not None and not row["decision"].passed]
    first = held[0] if held else None
    expected_index = selected[JAW_FAULT_START]["index"]
    outcome = {
        "expected_reason": reason,
        "expected_first_hold_index": expected_index,
        "first_hold_index": first["record"]["index"] if first else None,
        "first_hold_reason": first["decision"].reason if first else None,
        "held_through_end": bool(first)
        and all(
            row["decision"] is not None and not row["decision"].passed
            for row in rows
            if row["record"]["index"] >= first["record"]["index"]
        ),
        "forwarding_problems": dict(forwarding),
        "held_cycles_commanding_motion": moved_while_held,
        "gate_returncode": log["returncode"],
        "late_commands": log["late_commands"],
    }
    outcome["ok"] = (
        outcome["first_hold_index"] == expected_index
        and outcome["first_hold_reason"] == reason
        and outcome["held_through_end"]
        and not outcome["forwarding_problems"]
        and moved_while_held == 0
    )
    return outcome


def run_jaw_reading(harness, executable, captures, beams_paths, limits_m=JAW_READING_LIMITS_M):
    """Every capture that reaches closing with the tool above the ground: the recorded pose at each limit, and the
    tool 20 mm short at the registered limit."""
    readings = {}
    for path in beams_paths:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                reading = json.loads(line)
                if reading["capture"] in readings:
                    raise ValueError(f"{reading['capture']} is in more than one beam file")
                readings[reading["capture"]] = reading
    configs = {f"{1000 * limit:g}mm": JawReadingConfig(centre_max_m=limit) for limit in limits_m}
    registered = configs[f"{1000 * limits_m[0]:g}mm"]
    out = {"limits_m": list(limits_m), "captures": {}, "skipped": Counter(), "input_faults": {}}
    fault_records = None
    for label, records in sorted(captures.items()):
        reading = readings.get(label)
        if reading is None:
            out["skipped"]["no_beam_reading"] += 1
            continue
        if not any(record["proposal"]["cut_phase"] == "closing" for record in records):
            out["skipped"]["never_closing"] += 1
            continue
        if not gate_replay.tool_above_the_ground(reading):
            out["skipped"]["tool_beneath_the_ground"] += 1
            continue
        recorded = gate_replay.attach_ranges(records, reading, "ranges")
        scenarios = {
            f"recorded_{name}": run_ranges_scenario(harness, executable, recorded, config)
            for name, config in configs.items()
        }
        short = gate_replay.attach_ranges(records, reading, "back_ranges")
        scenarios["tool_short"] = run_ranges_scenario(harness, executable, short, registered)
        out["captures"][label] = scenarios
        if fault_records is None and len(records) >= JAW_FAULT_RECORDS:
            fault_records = recorded
            out["input_fault_capture"] = label
        print(
            f"ranges {label}: mismatches "
            + ", ".join(f"{name} {sum(s['mismatched_fields'].values())}" for name, s in scenarios.items())
            + f"; short max jaw {scenarios['tool_short']['max_gated_jaw']}",
            flush=True,
        )
    if fault_records is not None:
        for name, (action, reason) in JAW_RANGES_INPUT_FAULTS.items():
            out["input_faults"][name] = run_ranges_input_fault(
                harness, executable, fault_records, action, reason, registered
            )
            print(f"ranges fault {name}: ok={out['input_faults'][name]['ok']}", flush=True)
    out["skipped"] = dict(out["skipped"])
    scenarios = [s for capture in out["captures"].values() for s in capture.values()]
    out["scenarios"] = len(scenarios)
    out["mismatched_cycles"] = sum(sum(s["mismatched_fields"].values()) for s in scenarios)
    out["input_faults_held"] = sum(1 for item in out["input_faults"].values() if item["ok"])
    out["harness_ok"] = (
        bool(scenarios)
        and all(
            not s["mismatched_fields"]
            and not s["missing_outputs"]
            and not s["forwarding_problems"]
            and s["held_cycles_commanding_motion"] == 0
            and s["gate_returncode"] in (0, -2, None)
            for s in scenarios
        )
        and len(out["input_faults"]) == len(JAW_RANGES_INPUT_FAULTS)
        and out["input_faults_held"] == len(JAW_RANGES_INPUT_FAULTS)
    )
    return out


# ----------------------------------------------------------------------------- main


def load_captures(path, only=None):
    captures = defaultdict(list)
    digest = hashlib.sha256()
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            digest.update(line.rstrip("\n").encode())
            record = json.loads(line)
            if only and record["capture"] not in only:
                continue
            captures[record["capture"]].append(record)
    return captures, digest.hexdigest()


# ----------------------------------------------------------------------------- per-sensor ToF

#: The harness runs the per-sensor rule at the pooled rule's limit.
TOF_SENSOR_MISSING_FRAMES = 4
DEAD_SENSOR = [None] * 64
#: name -> (record mutation, cycles it lasts from FAULT_START, expected reason or None). With the rule on, the
#: fault the default gate documents as non-stopping stops at its fourth cycle; a dropout one cycle shorter does not.
TOF_SENSOR_FAULTS = {
    "tof_left_sensor_dead": (lambda r: _tof(r, left=DEAD_SENSOR), FAULT_CYCLES, "tof_left_missing"),
    "tof_right_sensor_dead": (lambda r: _tof(r, right=DEAD_SENSOR), FAULT_CYCLES, "tof_right_missing"),
    "tof_left_sensor_garbage": (lambda r: _tof(r, left=GARBAGE), FAULT_CYCLES, "tof_left_missing"),
    "tof_right_dropout_3_cycles": (lambda r: _tof(r, right=DEAD_SENSOR), TOF_SENSOR_MISSING_FRAMES - 1, None),
}


def blind_sides(record):
    """``(left, right)``: whether each sensor has no finite, positive zone in this cycle."""

    def blind(grid):
        return not any(value is not None and math.isfinite(value) and value > 0.0 for value in grid)

    return blind(record["tof_left"]), blind(record["tof_right"])


def run_tof_sensor_scenario(harness, executable, records, limit):
    """Replay records with the per-sensor rule on; compare the node with the reference and the node's jaw rule."""
    messages = [cycle_messages(record) for record in records]
    rows, log = run_cycles(harness, executable, records, messages, tof_sensor_missing_frames=limit)
    expected = gate_replay.replay(records, node_rules=True, tof_sensor_missing_frames=limit)
    differ = Counter()
    for row, verdict in zip(rows, expected):
        for key in compare_decision(row["decision"], verdict):
            differ[key] += 1
    forwarding, moved_while_held = check_outputs(rows)
    held = [row for row in rows if row["decision"] is not None and not row["decision"].passed]
    first = held[0] if held else None
    reference_index, reference_reason = gate_replay.first_hold(expected, records)
    return {
        "cycles": len(rows),
        "mismatched_fields": dict(differ),
        "first_hold_index": first["record"]["index"] if first else None,
        "first_hold_reason": first["decision"].reason if first else None,
        "reference_first_hold_index": reference_index,
        "reference_first_hold_reason": reference_reason,
        "held_through_end": bool(first)
        and all(
            row["decision"] is not None and not row["decision"].passed
            for row in rows
            if row["record"]["index"] >= first["record"]["index"]
        ),
        "forwarding_problems": dict(forwarding),
        "held_cycles_commanding_motion": moved_while_held,
        "gate_returncode": log["returncode"],
        "late_commands": log["late_commands"],
    }


def _agrees(outcome):
    """The node did what the reference did, and nothing moved while it held."""
    return (
        not outcome["mismatched_fields"]
        and not outcome["forwarding_problems"]
        and outcome["held_cycles_commanding_motion"] == 0
        and outcome["first_hold_index"] == outcome["reference_first_hold_index"]
        and outcome["first_hold_reason"] == outcome["reference_first_hold_reason"]
    )


def run_tof_per_sensor(harness, executable, captures, fault_records, limit=TOF_SENSOR_MISSING_FRAMES):
    """The per-sensor ToF rule on: injected one-sensor faults, then every capture with a one-sensor blind cycle."""
    faults = {}
    selected = fault_records[: FAULT_START + FAULT_CYCLES + FAULT_TAIL]
    for name, (mutation, cycles, reason) in TOF_SENSOR_FAULTS.items():
        window = range(FAULT_START, FAULT_START + cycles)
        faulted = [mutation(record) if record["index"] in window else record for record in selected]
        outcome = run_tof_sensor_scenario(harness, executable, faulted, limit)
        outcome["expected_reason"] = reason
        outcome["expected_first_hold_index"] = FAULT_START + limit - 1 if reason else None
        outcome["ok"] = bool(
            _agrees(outcome)
            and outcome["first_hold_index"] == outcome["expected_first_hold_index"]
            and outcome["first_hold_reason"] == reason
            and (reason is None or outcome["held_through_end"])
        )
        faults[name] = outcome
        print(
            f"per-sensor fault {name}: ok={outcome['ok']} first={outcome['first_hold_index']} "
            f"reason={outcome['first_hold_reason']}",
            flush=True,
        )
    affected = {}
    for label, records in sorted(captures.items()):
        blind = [blind_sides(record) for record in records]
        one_blind = sum(left != right for left, right in blind)
        if not one_blind:
            continue
        outcome = run_tof_sensor_scenario(harness, executable, records, limit)
        plain = gate_replay.first_hold(gate_replay.replay(records, node_rules=True), records)
        outcome["cycles_with_one_sensor_blind"] = one_blind
        outcome["first_hold_without_the_rule"] = {"index": plain[0], "reason": plain[1]}
        outcome["rule_changes_the_first_hold"] = (
            outcome["reference_first_hold_index"],
            outcome["reference_first_hold_reason"],
        ) != plain
        outcome["ok"] = bool(_agrees(outcome))
        affected[label] = outcome
        print(
            f"per-sensor {label}: ok={outcome['ok']} blind cycles={one_blind} "
            f"first={outcome['first_hold_index']} reason={outcome['first_hold_reason']}",
            flush=True,
        )
    return {
        "limit_frames": limit,
        "faults": faults,
        "faults_ok": sum(1 for outcome in faults.values() if outcome["ok"]),
        "captures_with_a_one_sensor_blind_cycle": affected,
        "captures_checked": len(affected),
        "captures_matching": sum(1 for outcome in affected.values() if outcome["ok"]),
        "captures_whose_first_hold_the_rule_changes": sorted(
            label for label, outcome in affected.items() if outcome["rule_changes_the_first_hold"]
        ),
        "harness_ok": all(outcome["ok"] for outcome in [*faults.values(), *affected.values()]),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cycles", required=True, help="cycles_all.jsonl.gz from export_gate_parity.py")
    parser.add_argument("--gate", required=True, help="installed safety_gate_node executable")
    parser.add_argument("--output", required=True)
    parser.add_argument("--fault-capture", default="artifacts/isaac_render/job_21328323")
    parser.add_argument("--only", nargs="*", help="limit the parity sweep to these captures")
    parser.add_argument("--skip-parity", action="store_true")
    parser.add_argument("--skip-faults", action="store_true", help="skip the injected faults of the default gate")
    parser.add_argument("--jaw-beams", help="jaw_beams.jsonl.gz from cast_jaw_beams.py: also run jaw presence")
    parser.add_argument(
        "--jaw-ranges", nargs="+", help="jaw_beams.jsonl.gz files with ranges (schema 2): also run the jaw reading"
    )
    parser.add_argument(
        "--tof-per-sensor",
        action="store_true",
        help="also run the per-sensor ToF rule: one-sensor faults, and captures with a one-sensor blind cycle",
    )
    args = parser.parse_args(argv)

    captures, digest = load_captures(args.cycles, set(args.only) if args.only else None)
    if args.fault_capture not in captures:
        fault_only, _ = load_captures(args.cycles, {args.fault_capture})
        captures.update(fault_only)
    rclpy.init()
    harness = Harness()
    evidence = {
        "schema_version": 1,
        "tool": "tools/validate_safety_gate.py",
        "cycles_sha256": digest,
        "gate_executable": args.gate,
        "host": platform.node(),
        "ros_domain_id": os.environ.get("ROS_DOMAIN_ID"),
        "tolerance_continuous": TOLERANCE,
        "proposal_pose": f"synthetic: measured pose + {PROPOSAL_SHIFT_M} m in x",
    }
    totals = Counter()
    mismatch_examples = []
    per_capture = {}
    started = time.monotonic()
    try:
        if not args.skip_parity:
            for label, records in sorted(captures.items()):
                if args.only and label not in args.only:
                    continue
                messages = [cycle_messages(record) for record in records]
                # The node gets no per-sensor parameter and the reference no limit: each runs its own default.
                rows, log = run_cycles(harness, args.gate, records, messages)
                expected = gate_replay.replay(records, tof_sensor_missing_frames=None)
                counts = Counter()
                for row, verdict in zip(rows, expected):
                    counts["cycles"] += 1
                    differ = compare_decision(row["decision"], verdict)
                    recorded = row["record"]["python"]
                    # What the default changes on recordings made without the rule: the exported verdict is the
                    # pooled-only gate's. A changed pass or hold is a changed decision; a changed reason on a
                    # cycle both hold in is the same decision under another name.
                    counts["recorded_pass_or_hold_changed"] += int(verdict["passed"] != recorded["passed"])
                    counts["recorded_reason_changed"] += int(
                        verdict["passed"] == recorded["passed"] and verdict["reason"] != recorded["reason"]
                    )
                    counts["logged_at_the_default_limit"] += int(
                        (row["logged"] or {}).get("tof_sensor_missing_limit") == TOF_SENSOR_MISSING_FRAMES_DEFAULT
                    )
                    if differ:
                        counts["mismatched_cycles"] += 1
                        for key in differ:
                            counts[f"differs_{key}"] += 1
                        if len(mismatch_examples) < 50:
                            mismatch_examples.append(
                                {"capture": label, "index": row["record"]["index"], "fields": differ}
                            )
                    else:
                        counts["matched_cycles"] += 1
                    counts["python_holds"] += int(not verdict["passed"])
                    counts["cpp_holds"] += int(row["decision"] is not None and not row["decision"].passed)
                    counts["round_trip_ms_max"] = max(counts["round_trip_ms_max"], int(row["round_trip_s"] * 1000))
                forwarding, _ = check_outputs(rows)
                counts.update({f"forwarding_{k}": v for k, v in forwarding.items()})
                counts["gate_returncode_nonzero"] = int(log["returncode"] not in (0, -2, None))
                counts["late_commands"] = log["late_commands"]
                per_capture[label] = dict(counts)
                for key, value in counts.items():
                    if key == "round_trip_ms_max":
                        totals[key] = max(totals[key], value)
                    else:
                        totals[key] += value
                totals["captures"] += 1
                print(f"{label}: {counts['matched_cycles']}/{counts['cycles']} matched", flush=True)
        evidence["parity"] = {
            "totals": dict(totals),
            "per_capture": per_capture,
            "mismatch_examples": mismatch_examples,
        }

        if args.jaw_beams:
            evidence["jaw_presence"] = run_jaw_presence(harness, args.gate, captures, args.jaw_beams)
            evidence["jaw_beams_sha256"] = hashlib.sha256(Path(args.jaw_beams).read_bytes()).hexdigest()
        if args.jaw_ranges:
            evidence["jaw_reading"] = run_jaw_reading(harness, args.gate, captures, args.jaw_ranges)
            evidence["jaw_ranges_sha256"] = {
                path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in args.jaw_ranges
            }

        if args.tof_per_sensor:
            evidence["tof_per_sensor"] = run_tof_per_sensor(harness, args.gate, captures, captures[args.fault_capture])

        fault_records = captures[args.fault_capture]
        faults = {}
        scenarios = {} if args.skip_faults else {**FAULTS, **RULE_OFF}
        for name, spec in scenarios.items():
            # The stopping faults run at the default. The rule-off scenario states 0.
            faults[name] = run_fault(
                harness, args.gate, fault_records, name, spec, tof_sensor_missing_frames=0 if name in RULE_OFF else None
            )
            print(
                f"fault {name}: ok={faults[name]['ok']} first={faults[name]['first_hold_index']} "
                f"reason={faults[name]['first_hold_reason']}",
                flush=True,
            )
        stopping = [name for name in FAULTS if name in faults]
        evidence["faults"] = {
            "capture": args.fault_capture,
            "window": {"first_index": FAULT_START, "cycles": FAULT_CYCLES, "clean_tail_cycles": FAULT_TAIL},
            "scenarios": faults,
            "stopping_faults": len(stopping),
            "stopping_faults_held": sum(1 for name in stopping if faults[name]["ok"]),
            "rule_off_documented": [name for name in RULE_OFF if name in faults],
            "tof_sensor_missing_frames_default": TOF_SENSOR_MISSING_FRAMES_DEFAULT,
            "skipped": bool(args.skip_faults),
        }
    finally:
        harness.destroy_node()
        rclpy.try_shutdown()
    evidence["elapsed_s"] = round(time.monotonic() - started, 1)
    parity_ok = args.skip_parity or (
        totals["mismatched_cycles"] == 0
        and not any(key.startswith("forwarding_") and value for key, value in totals.items())
        and totals["cycles"] > 0
        # Every cycle was decided by a node running the default limit, by its own log.
        and totals["logged_at_the_default_limit"] == totals["cycles"]
    )
    faults_ok = all(item["ok"] for item in evidence["faults"]["scenarios"].values())
    jaw_ok = "jaw_presence" not in evidence or evidence["jaw_presence"]["harness_ok"]
    ranges_ok = "jaw_reading" not in evidence or evidence["jaw_reading"]["harness_ok"]
    per_sensor_ok = "tof_per_sensor" not in evidence or evidence["tof_per_sensor"]["harness_ok"]
    evidence["passed"] = bool(parity_ok and faults_ok and jaw_ok and ranges_ok and per_sensor_ok)
    Path(args.output).write_text(json.dumps(evidence, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "passed": evidence["passed"],
                "totals": dict(totals),
                "faults_held": evidence["faults"]["stopping_faults_held"],
                "faults": evidence["faults"]["stopping_faults"],
            },
            indent=2,
        )
    )
    return 0 if evidence["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
