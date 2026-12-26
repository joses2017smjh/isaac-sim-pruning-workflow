"""The jaw-range sensor's driver in the live Isaac loop: JSON in, a typed ``JawRanges`` out.

Isaac Sim's bundled rclpy cannot load ``pruning_sil_msgs``, so the simulator publishes each reading of its
simulated jaw-range sensor (``isaaclab_pruning.sensors.jaw_range_sensor``) as JSON on
``/pruning/sim/jaw_ranges_raw``. This node republishes it as ``pruning_sil_msgs/JawRanges`` on
``/pruning/jaw/ranges``, the topic the C++ safety gate reads when ``jaw_reading_enabled`` is true.

It is a separate process on purpose. The reading is an input the controller must not be able to touch, so it
does not pass through the controller's node, and nothing here imports the controller. The relay changes no
value: it copies the stamp, the gap and the ranges, and names the tool frame. A message it cannot parse is
counted and dropped, never repaired; the gate then holds that cycle on ``input_missing:jaw_ranges``.

A reading is published only once the gate's subscription is matched, so the first one cannot be lost to
discovery; readings wait in order until then.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from pathlib import Path

FRAME_TOOL = "mock_pruner__tool0"
TOPIC_JAW_RANGES_RAW = "/pruning/sim/jaw_ranges_raw"
TOPIC_JAW_RANGES = "/pruning/jaw/ranges"
MAX_BEAMS = 255  # JawRanges.beams is a uint8


class BadReading(ValueError):
    """A raw reading that is not one stamp, one gap and two equal lists of numbers."""


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BadReading(f"{name} is not a number")
    return float(value)


def parse_reading(text):
    """``(stamp_ns, gap_m, near_m, far_m)`` from one raw JSON reading; ``BadReading`` if it is malformed.

    Only the shape is checked. A value the gate cannot use (a non-finite range, a gap of zero) is passed on
    unchanged: refusing it is the gate's decision, and the gate holds on it."""
    try:
        record = json.loads(text)
    except (TypeError, ValueError) as error:
        raise BadReading(f"not JSON: {error}") from None
    if not isinstance(record, dict):
        raise BadReading("not a JSON object")
    stamp = record.get("stamp_ns")
    if isinstance(stamp, bool) or not isinstance(stamp, int) or stamp < 0:
        raise BadReading("stamp_ns is not a non-negative integer")
    near, far = record.get("near_m"), record.get("far_m")
    if not isinstance(near, list) or not isinstance(far, list):
        raise BadReading("near_m and far_m must be lists")
    if not near or len(near) != len(far) or len(near) > MAX_BEAMS:
        raise BadReading("near_m and far_m must hold one value per beam, 1 to 255 beams")
    gap = _number(record.get("gap_m"), "gap_m")
    return stamp, gap, [_number(v, "near_m") for v in near], [_number(v, "far_m") for v in far]


def create_relay():
    """The relay node. ROS 2 is imported here, so ``parse_reading`` can be used and tested without it."""
    from builtin_interfaces.msg import Time
    from pruning_sil_msgs.msg import JawRanges
    from rclpy.node import Node
    from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
    from std_msgs.msg import String

    reliable = QoSProfile(
        reliability=QoSReliabilityPolicy.RELIABLE,
        history=QoSHistoryPolicy.KEEP_LAST,
        depth=50,
        durability=QoSDurabilityPolicy.VOLATILE,
    )

    class JawRangeRelay(Node):
        def __init__(self):
            super().__init__("pruning_jaw_range_driver")
            self.backlog = deque()
            self.received = self.relayed = self.rejected = 0
            self.rejections = []
            self.publisher = self.create_publisher(JawRanges, TOPIC_JAW_RANGES, reliable)
            self.create_subscription(String, TOPIC_JAW_RANGES_RAW, self._on_raw, reliable)
            self.create_timer(0.005, self.flush)

        def _on_raw(self, message):
            self.received += 1
            try:
                stamp, gap, near, far = parse_reading(message.data)
            except BadReading as error:
                self.rejected += 1
                if len(self.rejections) < 20:
                    self.rejections.append(str(error))
                self.get_logger().error(f"Dropped a malformed jaw reading: {error}")
                return
            out = JawRanges()
            out.header.stamp = Time(sec=stamp // 1_000_000_000, nanosec=stamp % 1_000_000_000)
            out.header.frame_id = FRAME_TOOL
            out.beams = len(near)
            out.gap_m, out.near_m, out.far_m = gap, near, far
            self.backlog.append(out)
            self.flush()

        def flush(self):
            # Hold readings until the gate is listening: a reliable, volatile topic drops what nobody hears.
            while self.backlog and self.publisher.get_subscription_count() >= 1:
                self.publisher.publish(self.backlog.popleft())
                self.relayed += 1

        def summary(self):
            return {
                "schema_version": 1,
                "node": "pruning_jaw_range_driver",
                "raw_topic": TOPIC_JAW_RANGES_RAW,
                "topic": TOPIC_JAW_RANGES,
                "frame_id": FRAME_TOOL,
                "received": self.received,
                "relayed": self.relayed,
                "rejected": self.rejected,
                "rejections": self.rejections,
                "never_delivered": len(self.backlog),
            }

    return JawRangeRelay()


def main(argv=None):
    import rclpy
    from rclpy.executors import ExternalShutdownException

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--summary", type=Path, help="write the relay's counts here on exit")
    args, ros_args = parser.parse_known_args(argv)
    rclpy.init(args=ros_args)
    node = create_relay()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if args.summary:
            args.summary.write_text(json.dumps(node.summary(), indent=2) + "\n", encoding="utf-8")
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
