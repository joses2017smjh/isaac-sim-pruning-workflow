"""Bring up the ROS 2 side of the live Isaac loop: controller, C++ safety gate, optional panel.

Waits for the simulator's latched ``/pruning/controller/config``, starts
``safety_gate_node`` with that run's target and jaw geometry, runs the
``LiveController`` in this process, and optionally starts the Qt/QML operator
panel. When the run's config asks for the jaw reading, the gate is started with
``jaw_reading_enabled`` and that run's limits, and ``jaw_range_relay`` is started
as its own process to carry the simulated sensor's readings to the gate; the
controller never sees them. Every gate decision (JSON mirror) is appended to
``<output>/ros2_loop_decisions.jsonl`` with its receive time, and a summary is
written to ``<output>/ros2_loop_bringup.json`` when the simulator sends its end
marker. Runs inside the SIL container on the same node as Isaac Sim.

``--record-bag`` also records the run as an MCAP bag, ``<output>/gate_bag``:
everything the gate reads, what it decided and what it let through, without
pictures. ``tools/gate_bags.py check`` replays such a bag through the gate, so a
live run can become a regression test. The recorder is a process of its own that
only listens. The gate starts once the recorder hears the simulator, because the
simulator sends its first bundle as soon as it sees the gate.

``--kill-gate-after-decisions N`` is fault injection for the gate-loss test and is
off at its default of 0. With N > 0 this process kills its own gate child (SIGKILL,
by the handle it started it with) once N decisions are logged, and the summary
says when. Nothing restarts the gate.
"""

from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String

from . import topics as T
from .live_controller import LATCHED, RELIABLE, LiveController

#: What a run's bag holds. The first is latched, so the bag has it although the recorder starts after it was sent.
BAG_TOPICS = (
    T.TOPIC_CONTROLLER_CONFIG,
    T.TOPIC_TOF_LEFT_RANGE,
    T.TOPIC_TOF_RIGHT_RANGE,
    T.TOPIC_TOOL_POSE,
    T.TOPIC_CONTACT_WRENCH,
    T.TOPIC_TARGET_ESTIMATE,
    T.TOPIC_PROPOSAL,
    T.TOPIC_JAW_RANGES,
    T.TOPIC_OPERATOR_HOLD,
    T.TOPIC_SAFETY_DECISION,
    T.TOPIC_GATED_COMMAND,
    T.TOPIC_GATED_JAW,
)


class DecisionLog(Node):
    def __init__(self, path):
        super().__init__("pruning_loop_decision_log")
        self.stream = open(path, "a", encoding="utf-8")  # noqa: SIM115 - closed in close()
        self.count = 0
        self.create_subscription(String, T.TOPIC_SAFETY_DECISION_JSON, self._on_decision, RELIABLE)

    def _on_decision(self, message):
        record = json.loads(message.data)
        record["log_receive_wall_ns"] = time.time_ns()
        self.stream.write(json.dumps(record, sort_keys=True) + "\n")
        self.stream.flush()
        self.count += 1

    def close(self):
        self.stream.close()


class ConfigWaiter(Node):
    def __init__(self):
        super().__init__("pruning_loop_config_waiter")
        self.config = None
        self.create_subscription(String, T.TOPIC_CONTROLLER_CONFIG, self._on_config, LATCHED)

    def _on_config(self, message):
        self.config = json.loads(message.data)


def _array(values):
    return "[" + ", ".join(repr(float(v)) for v in values) + "]"


def jaw_reading_of(config):
    """The run's jaw-reading limits when its config turns the reading on, else None.

    All three limits must be stated: a run with the reading on never falls back to the node's defaults."""
    block = config.get("jaw_reading") or {}
    if not block.get("enabled"):
        return None
    return {
        "centre_max_m": float(block["centre_max_m"]),
        "thickness_slack_m": float(block["thickness_slack_m"]),
        "min_spur_beams": int(block["min_spur_beams"]),
    }


def tof_sensor_missing_frames_of(config):
    """The per-sensor ToF limit the run's config states, or None when it states none.

    None leaves the parameter off the gate's command line, so the gate runs its own default. 0 is a statement:
    the rule off."""
    value = config.get("tof_sensor_missing_frames")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"tof_sensor_missing_frames must be 0 (off) or a whole number of cycles, not {value!r}")
    return value


def gate_command(executable, config, input_timeout_s):
    """The safety gate's command line for one run's config."""
    command = [
        executable,
        "--ros-args",
        "-p", f"selected_target_id:={config['target_id']}",
        "-p", f"mouth_offset_tool:={_array(config['mouth_offset_tool_m'])}",
        "-p", f"closing_axis_tool:={_array(config['closing_axis_tool'])}",
        "-p", f"input_timeout_s:={float(input_timeout_s)}",
    ]  # fmt: skip
    reading = jaw_reading_of(config)
    if reading is not None:
        command += [
            "-p", "jaw_reading_enabled:=true",
            "-p", f"jaw_reading_centre_max_m:={reading['centre_max_m']!r}",
            "-p", f"jaw_reading_thickness_slack_m:={reading['thickness_slack_m']!r}",
            "-p", f"jaw_reading_min_spur_beams:={reading['min_spur_beams']}",
        ]  # fmt: skip
    limit = tof_sensor_missing_frames_of(config)
    if limit is not None:
        command += ["-p", f"tof_sensor_missing_frames:={limit}"]
    return command


def start_gate(executable, config, input_timeout_s, log_path):
    command = gate_command(executable, config, input_timeout_s)
    stream = open(log_path, "w", encoding="utf-8")  # noqa: SIM115 - handed to the child
    return subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, text=True), stream


def start_relay(summary_path, log_path):
    """The jaw-range sensor's driver, in its own process: it must not share a node with the controller."""
    command = [sys.executable, "-m", "pruning_sil.jaw_range_relay", "--summary", str(summary_path)]
    stream = open(log_path, "w", encoding="utf-8")  # noqa: SIM115 - handed to the child
    return subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, text=True), stream


def bag_command(bag):
    return ["ros2", "bag", "record", "--storage", "mcap", "--output", str(bag), *BAG_TOPICS]


def start_recorder(bag, log_path):
    """The run's bag, in its own process. A recorder that cannot start does not stop the run."""
    stream = open(log_path, "w", encoding="utf-8")  # noqa: SIM115 - handed to the child
    try:
        return subprocess.Popen(bag_command(bag), stdout=stream, stderr=subprocess.STDOUT, text=True), stream
    except OSError as error:
        stream.write(f"{error!r}\n")
        return None, stream


def wait_for_recorder(node, recorder, timeout_s=15.0):
    """Whether the recorder listens to what the simulator and the controller send. Asked before the gate starts,
    when nobody else listens to these topics."""
    topics = (T.TOPIC_CONTACT_WRENCH, T.TOPIC_TARGET_ESTIMATE, T.TOPIC_PROPOSAL)
    deadline = time.monotonic() + timeout_s
    while recorder is not None and recorder.poll() is None and time.monotonic() < deadline:
        if all(node.count_subscribers(topic) for topic in topics):
            return True
        time.sleep(0.05)
    return False


def stop(process, timeout=10):
    if process is None or process.poll() is not None:
        return None if process is None else process.returncode
    process.send_signal(signal.SIGINT)
    try:
        return process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        return process.wait()


def gate_kill_due(limit, decisions_logged):
    """Fault injection for the gate-loss test: never at the default limit of 0."""
    return limit > 0 and decisions_logged >= limit


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gate", required=True, help="installed safety_gate_node executable")
    parser.add_argument("--output-dir", type=Path, help="default: the run directory the simulator publishes")
    parser.add_argument("--input-timeout-s", type=float, default=10.0)
    parser.add_argument("--config-timeout-s", type=float, default=1800.0)
    parser.add_argument("--run-timeout-s", type=float, default=3600.0)
    parser.add_argument(
        "--kill-gate-after-decisions",
        type=int,
        default=0,
        help="fault injection, off at 0: SIGKILL the gate child once this many decisions are logged",
    )
    parser.add_argument("--record-bag", action="store_true", help="also record the run as <output>/gate_bag (MCAP)")
    # Last: everything after --panel belongs to the panel.
    parser.add_argument("--panel", nargs=argparse.REMAINDER, help="panel executable and its arguments")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.kill_gate_after_decisions < 0:
        parser.error("--kill-gate-after-decisions is a count; 0 turns it off")

    rclpy.init()
    waiter = ConfigWaiter()
    started = time.monotonic()
    while waiter.config is None and time.monotonic() - started < args.config_timeout_s:
        rclpy.spin_once(waiter, timeout_sec=0.2)
    config = waiter.config
    waiter.destroy_node()
    summary = {"schema_version": 1, "config_received": config is not None}
    if config is None:
        print(json.dumps(summary), flush=True)
        rclpy.try_shutdown()
        return 2
    if args.output_dir is None:
        args.output_dir = Path(config["output_dir"])
    args.output_dir.mkdir(parents=True, exist_ok=True)

    bag, recorder, recorder_log = args.output_dir / "gate_bag", None, None
    controller = None
    if args.record_bag:
        recorder, recorder_log = start_recorder(bag, args.output_dir / "gate_bag.log")
        controller = LiveController()
        summary["gate_bag"] = {"path": str(bag), "listening": wait_for_recorder(controller, recorder)}
    gate, gate_log = start_gate(args.gate, config, args.input_timeout_s, args.output_dir / "safety_gate_node.log")
    relay = relay_log = None
    relay_summary = args.output_dir / "jaw_range_relay.json"
    if jaw_reading_of(config) is not None:
        relay, relay_log = start_relay(relay_summary, args.output_dir / "jaw_range_relay.log")
    panel = panel_log = None
    if args.panel:
        panel_log = open(args.output_dir / "operator_panel.log", "w", encoding="utf-8")  # noqa: SIM115
        # "{output_dir}" in the panel's arguments is the run directory, known only from the config.
        command = [part.replace("{output_dir}", str(args.output_dir)) for part in args.panel]
        panel = subprocess.Popen(command, stdout=panel_log, stderr=subprocess.STDOUT, text=True)

    controller = controller or LiveController()
    log = DecisionLog(args.output_dir / "ros2_loop_decisions.jsonl")
    executor = SingleThreadedExecutor()
    executor.add_node(controller)
    executor.add_node(log)
    loop_started = time.monotonic()
    gate_kill = None
    try:
        while rclpy.ok() and not controller.finished and time.monotonic() - loop_started < args.run_timeout_s:
            executor.spin_once(timeout_sec=0.05)
            if gate_kill is None and gate_kill_due(args.kill_gate_after_decisions, log.count):
                gate.kill()  # this process's own child, by its handle; never by name
                gate_kill = {
                    "after_decisions": args.kill_gate_after_decisions,
                    "decisions_logged_at_kill": log.count,
                    "signal": "SIGKILL",
                    "wall_ns": time.time_ns(),
                }
        # Drain the last decisions after the end marker.
        drain = time.monotonic()
        while time.monotonic() - drain < 2.0:
            executor.spin_once(timeout_sec=0.05)
    finally:
        timings = np.asarray(controller.timings or [0.0])
        summary.update(
            target_id=config.get("target_id"),
            ended_by_marker=controller.finished,
            controller_cycles=controller.cycles,
            controller_errors=controller.errors,
            controller_cycle_s={
                "p50": float(np.percentile(timings, 50)),
                "p95": float(np.percentile(timings, 95)),
                "max": float(timings.max()),
            },
            decisions_logged=log.count,
            gate_returncode=stop(gate),
            panel_returncode=stop(panel),
            input_timeout_s=args.input_timeout_s,
            gate_command=gate_command(args.gate, config, args.input_timeout_s),
            jaw_reading=jaw_reading_of(config),
            tof_sensor_missing_frames=tof_sensor_missing_frames_of(config),
        )
        if gate_kill is not None:
            summary["gate_kill"] = gate_kill
        if relay is not None:
            summary["jaw_range_relay_returncode"] = stop(relay)
            relay_log.close()
            summary["jaw_range_relay"] = (
                json.loads(relay_summary.read_text(encoding="utf-8")) if relay_summary.exists() else None
            )
        if recorder_log is not None:
            summary["gate_bag"]["recorder_returncode"] = stop(recorder)
            recorder_log.close()
        log.close()
        gate_log.close()
        if panel_log:
            panel_log.close()
        executor.shutdown()
        controller.destroy_node()
        log.destroy_node()
        rclpy.try_shutdown()
        (args.output_dir / "ros2_loop_bringup.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    return 0 if controller.finished and not controller.errors else 1


if __name__ == "__main__":
    sys.exit(main())
