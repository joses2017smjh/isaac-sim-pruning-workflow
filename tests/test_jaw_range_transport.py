"""How a jaw reading leaves the simulator and reaches the gate: the raw JSON, the relay's parser, the recorder's use."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from isaaclab_pruning.sensors import jaw_range_sensor as jrs

ROOT = Path(__file__).resolve().parents[1]
IDENTITY = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def bridge():
    # Importing the bridge needs no ROS 2: it imports rclpy only when a bridge is built.
    return _load("ros2_loop_bridge_for_test", ROOT / "hpc/inner/ros2_loop_bridge.py")


@pytest.fixture(scope="module")
def relay():
    return _load("jaw_range_relay_for_test", ROOT / "ros2/pruning_sil/pruning_sil/jaw_range_relay.py")


def _quad(a, b, c, d):
    return np.array([a, b, c, d], float), np.array([[0, 1, 2], [0, 2, 3]])


def _sensor():
    target = _quad([0, -0.02, 0.075], [0, 0.02, 0.075], [0, 0.02, 0.09], [0, -0.02, 0.09])
    twig = _quad([0.00437, 0.006, 0.055], [0.00437, 0.01, 0.055], [0.00437, 0.01, 0.065], [0.00437, 0.006, 0.065])
    start = [0.0, 0.0, 0.08, 1.0, 0.0, 0.0, 0.0]
    return jrs.JawRangeSensor(jrs.TriangleSoup(*twig), jrs.TriangleSoup(*target), 0.0, 0.005, start)


def test_a_reading_survives_the_raw_topic_bit_for_bit(bridge, relay):
    reading = _sensor().read(IDENTITY, 0.25).as_dict()
    stamp = 7_300_000_000
    text = bridge.jaw_ranges_json(stamp, reading)
    got_stamp, gap, near, far = relay.parse_reading(text)
    assert got_stamp == stamp and gap == reading["gap_m"]
    assert near == reading["near_m"] and far == reading["far_m"]  # exact: JSON round-trips a double
    assert len(near) == 9 and -1.0 in near and any(value > 0 for value in near)
    assert json.loads(text).keys() == {"stamp_ns", "gap_m", "near_m", "far_m"}


def test_the_raw_topic_and_the_typed_topic_have_one_name_each(bridge, relay):
    topics = _load("pruning_sil_topics_for_test", ROOT / "ros2/pruning_sil/pruning_sil/topics.py")
    assert bridge.TOPIC_JAW_RANGES_RAW == relay.TOPIC_JAW_RANGES_RAW == topics.TOPIC_JAW_RANGES_RAW
    assert bridge.TOPIC_JAW_RANGES == relay.TOPIC_JAW_RANGES == topics.TOPIC_JAW_RANGES == "/pruning/jaw/ranges"
    assert relay.FRAME_TOOL == topics.FRAME_TOOL
    # The gate subscribes to the typed topic and expects that frame.
    node = (ROOT / "ros2/pruning_sil_cpp/src/safety_gate_node.cpp").read_text()
    assert f'"{relay.TOPIC_JAW_RANGES}"' in node and f'"jaw_reading_frame", "{relay.FRAME_TOOL}"' in node
    # The controller reads neither: the reading is not an input it may touch.
    controller = (ROOT / "ros2/pruning_sil/pruning_sil/live_controller.py").read_text()
    assert "JAW_RANGES" not in controller and "jaw_ranges" not in controller and "jaw/ranges" not in controller


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        "[1, 2]",
        '{"gap_m": 0.032, "near_m": [0.01], "far_m": [0.01]}',  # no stamp
        '{"stamp_ns": -1, "gap_m": 0.032, "near_m": [0.01], "far_m": [0.01]}',
        '{"stamp_ns": 1.5, "gap_m": 0.032, "near_m": [0.01], "far_m": [0.01]}',
        '{"stamp_ns": true, "gap_m": 0.032, "near_m": [0.01], "far_m": [0.01]}',
        '{"stamp_ns": 1, "near_m": [0.01], "far_m": [0.01]}',  # no gap
        '{"stamp_ns": 1, "gap_m": "0.032", "near_m": [0.01], "far_m": [0.01]}',
        '{"stamp_ns": 1, "gap_m": 0.032, "near_m": [], "far_m": []}',
        '{"stamp_ns": 1, "gap_m": 0.032, "near_m": [0.01, 0.02], "far_m": [0.01]}',
        '{"stamp_ns": 1, "gap_m": 0.032, "near_m": [0.01], "far_m": [null]}',
        '{"stamp_ns": 1, "gap_m": 0.032, "near_m": 0.01, "far_m": 0.01}',
        '{"stamp_ns": 1, "gap_m": 0.032, "near_m": [true], "far_m": [0.01]}',
    ],
)
def test_the_relay_refuses_a_malformed_reading_instead_of_repairing_it(relay, text):
    with pytest.raises(relay.BadReading):
        relay.parse_reading(text)


def test_the_relay_passes_on_values_only_the_gate_may_refuse(relay):
    # Shape is the relay's business; whether a value is usable is the gate's, which holds on these.
    _, gap, near, far = relay.parse_reading(
        '{"stamp_ns": 0, "gap_m": 0.0, "near_m": [NaN, -1], "far_m": [Infinity, 5]}'
    )
    assert gap == 0.0 and math.isnan(near[0]) and near[1] == -1.0 and math.isinf(far[0]) and far[1] == 5.0
    with pytest.raises(relay.BadReading):
        relay.parse_reading(json.dumps({"stamp_ns": 0, "gap_m": 0.03, "near_m": [0.0] * 256, "far_m": [0.0] * 256}))


def test_the_bridge_refuses_a_reading_without_a_range_per_beam(bridge):
    with pytest.raises(ValueError, match="per beam"):
        bridge.jaw_ranges_json(0, {"gap_m": 0.032, "near_m": [0.01, 0.02], "far_m": [0.01]})
    with pytest.raises(ValueError, match="per beam"):
        bridge.jaw_ranges_json(0, {"gap_m": 0.032, "near_m": [], "far_m": []})


def test_the_recorder_reads_the_sensor_at_the_frame_it_publishes(monkeypatch):
    """The recorder's own lines, checked as text: the sensor is read with the measured pose and the drawn closure
    of the frame being published, with the piece where the simulation has it, and only simulator state."""
    source = (ROOT / "hpc/inner/render_pruning_workflow.py").read_text()
    assert "demo.next_sensors = frame_sensors = ros_sensor_snapshot(tool, proxy_closure)" in source
    assert "ros_sensor_snapshot(initial_tool[0].detach().cpu().numpy(), 0.0)" in source
    assert "env.blender_scene.measured_piece_pose_wxyz()," in source
    assert 'target_start_pose_wxyz=report["initial_piece_pose_wxyz"]' in source
    # The limit has no default in the recorder, and the reading needs the ROS 2 gate.
    assert 'os.environ.get("PRUNING_JAW_CENTRE_MAX_MM")' in source
    assert 'if jaw_reading == "1" and ros2_loop != "1":' in source
    # The frame's pose and closure are the ones the offline cast reads back from the record.
    assert "visual_jaw_closure_progress=proxy_closure," in source and '"tool_pose_wxyz": tool.tolist(),' in source


def test_readings_for_a_capture_follow_its_recorded_poses(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    export = _load("export_jaw_readings_for_test", ROOT / "tools/export_jaw_readings.py")
    sensor = _sensor()
    start = [0.0, 0.0, 0.08, 1.0, 0.0, 0.0, 0.0]
    report = {"initial_tool_pose_wxyz": [[0.0, 0.0, -0.05, 1.0, 0.0, 0.0, 0.0]], "initial_piece_pose_wxyz": start}
    frames = [
        {"index": 0, "tool_pose_wxyz": IDENTITY, "visual_jaw_closure_progress": 0.0, "selected_piece_pose_wxyz": start},
        {"index": 1, "tool_pose_wxyz": IDENTITY, "visual_jaw_closure_progress": 1.0, "selected_piece_pose_wxyz": start},
        {
            "index": 2,
            "tool_pose_wxyz": IDENTITY,
            "visual_jaw_closure_progress": 1.0,
            "selected_piece_pose_wxyz": [0.0, 0.0, -0.4, 1.0, 0.0, 0.0, 0.0],
        },
    ]
    initial, per_frame = export.capture_readings(sensor, report, frames)
    assert set(initial["near_m"]) == {-1.0} and initial["gap_m"] == 0.032  # 50 mm short: nothing between the jaws
    assert per_frame[0] == sensor.read(IDENTITY, 0.0).as_dict() and per_frame[0]["near_m"][6] == 0.016
    assert per_frame[1]["gap_m"] == 0.01 and per_frame[1]["near_m"][6] == 0.005
    assert per_frame[2]["near_m"][6] == -1.0  # the piece has fallen away
    with pytest.raises(ValueError, match="drawn jaw closure"):
        export.capture_readings(sensor, report, [{"index": 0, "tool_pose_wxyz": IDENTITY}])
