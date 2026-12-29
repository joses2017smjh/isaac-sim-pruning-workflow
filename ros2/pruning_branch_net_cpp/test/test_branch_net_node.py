"""The running branch network node: which pictures it labels, and that its labels are the library's.

It runs the small model beside this file, which has learned nothing. Run with the workspace sourced:
``python3 -m pytest ros2/pruning_branch_net_cpp/test``."""

import contextlib
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
packages = pytest.importorskip("ament_index_python.packages")
from rclpy.qos import QoSProfile, QoSReliabilityPolicy  # noqa: E402
from sensor_msgs.msg import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tools"))
import branch_net_parity as parity  # noqa: E402

MODEL = HERE / "tiny_branch_net.onnx"
LABELS = "/pruning/perception/branch_labels"
PREFIX = Path(packages.get_package_prefix("pruning_branch_net_cpp"))
NODE = PREFIX / "lib/pruning_branch_net_cpp/branch_net_node"
if not NODE.is_file():
    pytest.skip("built without ONNX Runtime", allow_module_level=True)


class Bench:
    def __init__(self, node, reliability):
        self.node, self.answers = node, []
        quality = QoSProfile(depth=10, reliability=reliability)
        topics = {name: f"/pruning/wrist/{name}" for name in ("image_raw", "depth")}
        self.send = {name: node.create_publisher(Image, topic, quality) for name, topic in topics.items()}
        node.create_subscription(Image, LABELS, self.answers.append, 10)
        self.rgb, self.depth = next(parity.made_up_pictures())[1:]

    def until(self, done, seconds):
        end = time.monotonic() + seconds
        while not done() and time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.02)
        return done()

    def picture(self, second, parts=("image_raw", "depth"), encoding="rgb8"):
        for name in parts:
            array, one = self.rgb if name == "image_raw" else self.depth, Image()
            one.header.stamp.sec, one.header.frame_id = second, "wrist"
            one.height, one.width = array.shape[:2]
            one.encoding = encoding if name == "image_raw" else "32FC1"
            one.step, one.data = array.strides[0], array.tobytes()
            self.send[name].publish(one)

    def seconds(self):
        return [answer.header.stamp.sec for answer in self.answers]


def start(*settings):
    command = [str(NODE), "--ros-args"]
    for setting in settings:
        command += ["-p", setting]
    return command


@contextlib.contextmanager
def running(reliability):
    reliable = str(reliability == "RELIABLE").lower()
    rclpy.init()
    process = subprocess.Popen(start(f"model_path:={MODEL}", "threads:=1", f"reliable_pictures:={reliable}"))
    node = rclpy.create_node("branch_net_bench")
    one = Bench(node, QoSReliabilityPolicy[reliability])
    try:
        assert one.until(lambda: all(p.get_subscription_count() for p in one.send.values()), 20)
        assert one.until(lambda: node.count_publishers(LABELS), 20)
        yield one
    finally:
        process.terminate()
        process.wait(timeout=10)
        node.destroy_node()
        rclpy.shutdown()


@pytest.fixture
def bench():
    with running("RELIABLE") as one:
        yield one


def test_the_labels_are_those_of_the_library(bench):
    bench.picture(1)
    assert bench.until(lambda: bench.answers, 10)
    answer = bench.answers[0]
    assert (answer.encoding, answer.header.frame_id, answer.header.stamp.sec) == ("mono8", "wrist", 1)
    got = np.frombuffer(bytes(answer.data), np.uint8).reshape(answer.height, answer.width)
    library = parity.Library(PREFIX / "lib/libbranch_net_c.so", MODEL, 1)
    wanted = library.run(np.ascontiguousarray(bench.rgb), np.ascontiguousarray(bench.depth))[1]
    assert np.array_equal(got, wanted) and len(np.unique(got)) > 1


def test_it_waits_for_both_parts_and_answers_each_pair_once(bench):
    bench.picture(1)
    assert bench.until(lambda: bench.seconds() == [1], 10)
    bench.picture(2, parts=("image_raw",))
    assert not bench.until(lambda: len(bench.answers) > 1, 0.5)
    bench.picture(3)
    assert bench.until(lambda: bench.seconds() == [1, 3], 10)
    bench.picture(2, parts=("depth",))  # too late: a later picture has been answered
    bench.picture(3)  # again
    assert not bench.until(lambda: len(bench.answers) > 2, 0.5)


def test_a_picture_it_cannot_read_gets_no_labels_and_the_next_one_does(bench):
    bench.picture(1, encoding="mono8")
    assert not bench.until(lambda: bench.answers, 0.5)
    bench.picture(2)
    assert bench.until(lambda: bench.seconds() == [2], 10)


def test_a_camera_that_only_offers_best_effort_can_be_used():
    with running("BEST_EFFORT") as bench:
        # Any single picture may be lost, so this sends until one is answered.
        for second in range(1, 30):
            bench.picture(second)
            if bench.until(lambda: bench.answers, 0.5):
                break
        assert bench.answers


def test_it_does_not_start_without_a_branch_network(tmp_path):
    (tmp_path / "other.onnx").write_bytes(b"not a model")
    for settings in ([], [f"model_path:={tmp_path / 'other.onnx'}"], [f"model_path:={MODEL}", "threads:=0"]):
        assert subprocess.run(start(*settings), timeout=30, capture_output=True).returncode == 1
