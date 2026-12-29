"""The running node: which pictures it measures, and what it says about ones it cannot use.

That its numbers are the Python tracker's is checked by ``tools/tracker_parity.py --node``. Run with the workspace
sourced: ``python3 -m pytest ros2/pruning_tracker_cpp/test``."""

import math
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
packages = pytest.importorskip("ament_index_python.packages")
messages = pytest.importorskip("pruning_sil_msgs.msg")
from geometry_msgs.msg import PoseStamped  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image  # noqa: E402

TOPICS = {"image_raw": Image, "depth": Image, "camera_info": CameraInfo, "camera_pose": PoseStamped}
SETTINGS = {"seed_pixel": "[80.0, 60.0]", "target_axis": "[0.0, 1.0, 0.0]", "target_id": "spur_1"}


def command(**changes):
    prefix = Path(packages.get_package_prefix("pruning_tracker_cpp"))
    out = [str(prefix / "lib/pruning_tracker_cpp/point_tracker_node"), "--ros-args"]
    for name, value in {**SETTINGS, **changes}.items():
        out += ["-p", f"{name}:={value}"] if value is not None else []
    return out


class Bench:
    """Sends the four parts of a bundle, any of them, and collects the answers by stamp in tenths of a second."""

    def __init__(self, node):
        self.node, self.answers = node, []
        self.send = {name: node.create_publisher(kind, f"/pruning/wrist/{name}", 10) for name, kind in TOPICS.items()}
        node.create_subscription(messages.TargetEstimate, "/pruning/perception/target_cpp", self.answers.append, 10)
        self.picture = np.kron(np.random.default_rng(1).integers(0, 255, (20, 27), np.uint8), np.ones((6, 6), np.uint8))

    def until(self, done, seconds):
        end = time.monotonic() + seconds
        while not done() and time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.02)
        return done()

    def bundle(self, tenth, parts=tuple(TOPICS), encoding="rgb8"):
        for name in parts:
            one = TOPICS[name]()
            one.header.stamp.sec, one.header.stamp.nanosec = 1 + tenth // 10, tenth % 10 * 10**8
            one.header.frame_id = "world"
            if name in ("image_raw", "depth"):
                colour = np.repeat(self.picture[..., None], 3, axis=2)
                array = colour if name == "image_raw" else np.full(self.picture.shape, 0.3, "<f4")
                one.height, one.width = array.shape[:2]
                one.encoding = encoding if name == "image_raw" else "32FC1"
                one.step, one.data = array.strides[0], array.tobytes()
            elif name == "camera_info":
                one.k = [200.0, 0.0, 80.0, 0.0, 200.0, 60.0, 0.0, 0.0, 1.0]
            else:
                one.pose.orientation.w = 1.0
            self.send[name].publish(one)

    def tenths(self):
        stamps = [answer.observation_stamp for answer in self.answers]
        return [(stamp.sec - 1) * 10 + stamp.nanosec // 10**8 for stamp in stamps]


@pytest.fixture
def bench(tmp_path):
    rclpy.init()
    log = tmp_path / "node.log"
    with log.open("w") as stream:
        process = subprocess.Popen(command(), stdout=stream, stderr=subprocess.STDOUT)
    node = rclpy.create_node("point_tracker_bench")
    one = Bench(node)
    one.said = log.read_text
    try:
        assert one.until(lambda: all(p.get_subscription_count() for p in one.send.values()), 20)
        assert one.until(lambda: node.count_publishers("/pruning/perception/target_cpp"), 20)
        yield one
    finally:
        process.terminate()
        process.wait(timeout=10)
        node.destroy_node()
        rclpy.shutdown()


def test_measures_complete_bundles_only_and_each_once(bench):
    bench.bundle(0)
    assert bench.until(lambda: len(bench.answers) == 1, 5)
    bench.bundle(1, parts=("image_raw", "camera_info", "camera_pose"))  # no depth
    assert not bench.until(lambda: len(bench.answers) > 1, 0.5)
    bench.bundle(2)
    assert bench.until(lambda: len(bench.answers) == 2, 5)
    bench.bundle(1, parts=("depth",))  # too late: a later picture has been measured
    bench.bundle(2)  # again
    bench.bundle(3)
    assert bench.until(lambda: len(bench.answers) == 3, 5)
    assert not bench.until(lambda: len(bench.answers) > 3, 0.5)
    assert bench.tenths() == [0, 2, 3]
    for answer in bench.answers:
        assert answer.vision_valid and answer.tracker_state == "tracking" and answer.target_id == "spur_1"
        assert answer.position.z == pytest.approx(0.3) and answer.axis.y == 1.0


def test_an_unusable_picture_is_answered_as_invalid_and_the_next_one_measured(bench):
    bench.bundle(0)
    bench.bundle(1, encoding="mono8")
    bench.bundle(2)
    assert bench.until(lambda: len(bench.answers) == 3, 5)
    assert [answer.vision_valid for answer in bench.answers] == [True, False, True]
    assert bench.answers[1].tracker_state == "invalid_input" and math.isnan(bench.answers[1].position.x)


def test_a_silent_topic_is_named_and_the_node_goes_on_when_it_returns(bench):
    bench.bundle(0)
    for tenth in range(1, 16):
        bench.bundle(tenth, parts=("image_raw", "camera_info", "camera_pose"))
        bench.until(lambda: False, 0.02)
    assert bench.until(lambda: "no depth for 11 bundles" in bench.said(), 5)
    assert bench.tenths() == [0]
    bench.bundle(16)
    assert bench.until(lambda: bench.tenths() == [0, 16], 5)


@pytest.mark.parametrize(
    "changes, says",
    [
        ({"target_id": None}, "target_id is required"),
        ({"seed_pixel": "[80.0]"}, "seed_pixel needs 2 numbers"),
        ({"tracker.pixel_centre": 0.25}, "pixel_centre is 0.0 or 0.5"),
    ],
)
def test_does_not_start_with_settings_it_cannot_use(changes, says):
    done = subprocess.run(command(**changes), capture_output=True, text=True, timeout=20)
    assert done.returncode == 1 and says in done.stderr + done.stdout
