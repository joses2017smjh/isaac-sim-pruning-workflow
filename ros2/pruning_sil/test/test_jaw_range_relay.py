"""The jaw-range relay on a real ROS graph, and the gate command line the live bringup builds."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
rclpy = pytest.importorskip("rclpy")
pytest.importorskip("pruning_sil_msgs.msg")

from pruning_sil import jaw_range_relay, live_bringup  # noqa: E402
from pruning_sil import topics as T  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def ros():
    rclpy.init()
    yield
    rclpy.try_shutdown()


def _spin(nodes, condition, timeout_s=10.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        for node in nodes:
            rclpy.spin_once(node, timeout_sec=0.01)
        if condition():
            return True
    return False


def test_the_relay_retypes_readings_in_order_and_waits_for_the_gate():
    from pruning_sil_msgs.msg import JawRanges
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, QoSReliabilityPolicy
    from std_msgs.msg import String

    qos = QoSProfile(depth=50, reliability=QoSReliabilityPolicy.RELIABLE)
    relay = jaw_range_relay.create_relay()
    simulator = Node("jaw_relay_test_simulator")
    publisher = simulator.create_publisher(String, T.TOPIC_JAW_RANGES_RAW, qos)
    assert _spin([relay, simulator], lambda: publisher.get_subscription_count() >= 1)

    def raw(stamp, near):
        message = String()
        message.data = json.dumps({"stamp_ns": stamp, "gap_m": 0.032, "near_m": near, "far_m": [0.011] * len(near)})
        return message

    # Nobody listens to the typed topic yet: readings wait, nothing is lost.
    publisher.publish(raw(100_000_000, [0.011, -1.0]))
    publisher.publish(raw(200_000_000, [0.012, -1.0]))
    assert _spin([relay, simulator], lambda: relay.received == 2)
    assert relay.relayed == 0 and len(relay.backlog) == 2

    gate = Node("jaw_relay_test_gate")
    heard = []
    gate.create_subscription(JawRanges, T.TOPIC_JAW_RANGES, heard.append, qos)
    assert _spin([relay, simulator, gate], lambda: len(heard) == 2)
    first, second = heard
    assert (first.header.stamp.sec, first.header.stamp.nanosec) == (0, 100_000_000)
    assert (second.header.stamp.sec, second.header.stamp.nanosec) == (0, 200_000_000)
    assert first.header.frame_id == T.FRAME_TOOL and first.beams == 2 and first.gap_m == 0.032
    assert list(first.near_m) == [0.011, -1.0] and list(first.far_m) == [0.011, 0.011]
    assert list(second.near_m) == [0.012, -1.0]

    # A malformed reading is dropped and counted; the next good one still goes through.
    bad = String()
    bad.data = '{"stamp_ns": 300000000, "gap_m": 0.032, "near_m": [0.01], "far_m": []}'
    publisher.publish(bad)
    publisher.publish(raw(1_400_000_000, [0.013, -1.0]))
    assert _spin([relay, simulator, gate], lambda: len(heard) == 3)
    assert (heard[2].header.stamp.sec, heard[2].header.stamp.nanosec) == (1, 400_000_000)
    summary = relay.summary()
    assert (summary["received"], summary["relayed"], summary["rejected"], summary["never_delivered"]) == (4, 3, 1, 0)
    assert summary["topic"] == "/pruning/jaw/ranges" and len(summary["rejections"]) == 1
    for node in (relay, simulator, gate):
        node.destroy_node()


CONFIG = {
    "target_id": "tree1_SPUR_component_14944",
    "mouth_offset_tool_m": [0.0, 0.0, 0.07],
    "closing_axis_tool": [1.0, 0.0, 0.0],
}


def test_the_gate_is_started_with_the_runs_own_jaw_limits_or_without_the_reading():
    plain = live_bringup.gate_command("gate", CONFIG, 30)
    assert not any("jaw_reading" in part for part in plain)
    assert live_bringup.jaw_reading_of(CONFIG) is None
    assert live_bringup.jaw_reading_of({**CONFIG, "jaw_reading": {"enabled": False}}) is None

    limits = {"enabled": True, "centre_max_m": 0.008, "thickness_slack_m": 0.002, "min_spur_beams": 2}
    command = live_bringup.gate_command("gate", {**CONFIG, "jaw_reading": limits}, 30)
    assert command[: len(plain)] == plain
    assert command[len(plain) :] == [
        "-p", "jaw_reading_enabled:=true",
        "-p", "jaw_reading_centre_max_m:=0.008",
        "-p", "jaw_reading_thickness_slack_m:=0.002",
        "-p", "jaw_reading_min_spur_beams:=2",
    ]  # fmt: skip
    # A run with the reading on states every limit; a missing one is an error, not the node's default.
    with pytest.raises(KeyError):
        live_bringup.gate_command("gate", {**CONFIG, "jaw_reading": {"enabled": True, "centre_max_m": 0.008}}, 30)


def test_the_gate_gets_the_per_sensor_tof_limit_only_from_a_run_that_states_it():
    # A run that states no limit leaves the parameter out: the gate runs its own default.
    plain = live_bringup.gate_command("gate", CONFIG, 30)
    assert not any("tof_sensor_missing_frames" in part for part in plain)
    assert live_bringup.tof_sensor_missing_frames_of(CONFIG) is None
    # 0 is a statement, the rule off, and it reaches the gate as one.
    off = live_bringup.gate_command("gate", {**CONFIG, "tof_sensor_missing_frames": 0}, 30)
    assert off == [*plain, "-p", "tof_sensor_missing_frames:=0"]
    assert live_bringup.tof_sensor_missing_frames_of({**CONFIG, "tof_sensor_missing_frames": 0}) == 0

    command = live_bringup.gate_command("gate", {**CONFIG, "tof_sensor_missing_frames": 4}, 30)
    assert command == [*plain, "-p", "tof_sensor_missing_frames:=4"]
    # After the jaw limits when a run has both, and neither changes the other's parameters.
    limits = {"enabled": True, "centre_max_m": 0.008, "thickness_slack_m": 0.002, "min_spur_beams": 2}
    both = live_bringup.gate_command("gate", {**CONFIG, "jaw_reading": limits, "tof_sensor_missing_frames": 4}, 30)
    assert both[-2:] == ["-p", "tof_sensor_missing_frames:=4"]
    assert both[:-2] == live_bringup.gate_command("gate", {**CONFIG, "jaw_reading": limits}, 30)
    # A limit that is not a whole number of cycles is an error, not a rule quietly left at the default.
    for bad in (-1, 4.0, "4", True, False):
        with pytest.raises(ValueError, match="tof_sensor_missing_frames"):
            live_bringup.gate_command("gate", {**CONFIG, "tof_sensor_missing_frames": bad}, 30)
