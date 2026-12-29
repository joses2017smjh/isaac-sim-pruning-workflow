"""Images that reach the controller late, and the rule that notices a picture that is given again."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from isaaclab_pruning.sim.late_images import Capture, ImageFault, LateImages
from isaaclab_pruning.sim.vision_demo_controller import VisionPruningDemo

ROOT = Path(__file__).resolve().parents[1]
POSE = np.array([1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0])


def test_a_fault_is_read_strictly():
    assert ImageFault.parse("0") is None
    assert ImageFault.parse("delay:2:true") == ImageFault("delay", 2, "true")
    assert ImageFault.parse("stall:36:now") == ImageFault("stall", 36, "now")
    for text in (
        "",
        "delay",
        "delay:0:true",
        "delay:2",
        "delay:2:old",
        "hold:2:true",
        "delay:-1:true",
        " delay:2:true",
    ):
        with pytest.raises(ValueError):
            ImageFault.parse(text)


def given(fault, cycles=6):
    """(image, camera pose, capture) for each cycle; image, camera and tool of cycle k are all k."""
    late = LateImages(ImageFault.parse(fault), 0.1)
    out = []
    for k in range(cycles):
        rgb, depth, camera, capture = late(f"rgb{k}", f"depth{k}", k, k * 0.1, [float(k)] * 7, k / 10)
        assert rgb[3:] == depth[5:]
        out.append((int(rgb[3:]), camera, capture))
    return out


def test_a_delay_gives_the_image_of_that_many_cycles_ago_with_everything_it_was_taken_with():
    out = given("delay:2:true")
    assert [image for image, _, _ in out] == [0, 0, 0, 1, 2, 3] == [camera for _, camera, _ in out]
    # Before the first cycle the robot stood still: the same picture, taken earlier.
    assert [round(capture.time_s, 9) for _, _, capture in out] == [-0.2, -0.1, 0.0, 0.1, 0.2, 0.3]
    assert out[5][2] == Capture(pytest.approx(0.3), (3.0,) * 7, 0.3)


def test_a_stall_gives_the_last_image_again_and_a_wrong_stamp_says_it_is_new():
    assert [image for image, _, _ in given("stall:3:true")] == [0, 1, 2, 3, 3, 3]
    assert given("stall:3:true")[5][2].time_s == pytest.approx(0.3)
    image, camera, capture = given("stall:3:now")[5]
    assert (image, camera) == (3, 5)
    assert capture == Capture(0.5, (5.0,) * 7, 0.5)


class StubTracker:
    """Says the target is at the camera's own position, so a wrong camera pose shows."""

    def __init__(self, config):
        self.config, self.cameras = config, []

    def initialize(self, rgb, pixel, depth):
        return {"state": "initialized", "target_position_world_m": None}

    def update(self, rgb, depth, matrix, transform):
        self.cameras.append(transform[0, 3])
        return {"state": "tracking", "target_position_world_m": [transform[0, 3], 2.0, 3.5], "confidence": 1.0}


def camera_at(x):
    transform = np.eye(4)
    transform[0, 3] = x
    return transform


def controller(**options):
    demo = VisionPruningDemo("branch_7", (0, 0, 1), 0.004, POSE, **options)
    demo.tracker = StubTracker(demo.tracker.config)
    return demo


def test_the_controller_takes_the_age_of_an_image_from_its_capture():
    demo = controller()
    picture = np.zeros((4, 4, 3), np.uint8)
    demo.observe(picture, None, np.eye(3), camera_at(1.0), 0.2, POSE, capture=Capture(0.0, tuple(POSE), 0.0))
    assert demo.cut_step.certificate.vision_age_s == pytest.approx(0.2)
    assert demo.command(POSE, 0.2)[2]["state"] != "hold"
    demo.observe(picture, None, np.eye(3), camera_at(1.0), 0.3, POSE, capture=Capture(0.0, tuple(POSE), 0.0))
    assert demo.cut_step.stopped_reason == "vision_stale_or_future"
    np.testing.assert_array_equal(demo.command(POSE, 0.3)[0], POSE)


def pictures(*values):
    return [np.full((4, 4, 3), value, np.uint8) for value in values]


def drive(demo, images):
    """One observation every 0.1 s, the camera 10 mm further each time, every image stamped as new."""
    for k, image in enumerate(images):
        step = demo.observe(image, None, np.eye(3), camera_at(1.0 + 0.01 * k), 0.1 * k, POSE) and demo.cut_step
        if step.phase == "stopped":
            return k, step.stopped_reason
    return None


def test_a_picture_that_is_given_again_is_noticed_only_with_the_rule():
    frozen = pictures(1, 2, 3, 3, 3, 3, 3)
    assert drive(controller(), frozen) is None
    demo = controller(same_picture_is_old=True)
    # The last new picture came in cycle 2. Its age is 0.1 and 0.2 s in the next two, and 0.3 s in cycle 5.
    assert drive(demo, frozen) == (5, "vision_stale_or_future")
    assert demo.tracker.cameras == pytest.approx([1.0, 1.01, 1.02, 1.02, 1.02, 1.02])
    assert demo.evidence()["same_picture_is_old"] == {"enabled": True, "pictures_given_again": 3}


def test_the_rule_does_nothing_while_every_picture_is_new_and_is_off_by_default():
    fresh = pictures(*range(8))
    fresh[4][:] = fresh[3]
    fresh[4][0, 0, 0] += 1  # one value of one pixel is enough
    with_rule, without = controller(same_picture_is_old=True), controller()
    assert drive(with_rule, fresh) is drive(without, fresh) is None
    assert with_rule.tracker.cameras == without.tracker.cameras
    assert "same_picture_is_old" not in without.evidence()
    with pytest.raises(ValueError, match="same_picture_is_old"):
        controller(same_picture_is_old=1)


def test_a_picture_that_is_changed_in_place_afterwards_is_not_taken_for_a_new_one():
    demo = controller(same_picture_is_old=True)
    buffer = np.zeros((4, 4, 3), np.uint8)
    demo.observe(buffer, None, np.eye(3), camera_at(1.0), 0.0, POSE)
    buffer[:] = 9  # a driver that writes into the same memory
    demo.observe(buffer, None, np.eye(3), camera_at(1.0), 0.1, POSE)
    assert demo.same_pictures == 0


@pytest.fixture(scope="module")
def tool():
    pytest.importorskip("cv2")
    spec = importlib.util.spec_from_file_location("replay_sensor_delay", ROOT / "tools/replay_sensor_delay.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def row(name="a", cycles=79):
    def one(same_run=False, ends="retreat", why=None, ends_at=cycles - 1, starts_at=0, same=None, moved=True):
        same = ends_at if same is None else same
        return {
            "same_run": same_run,
            "same_cycles": cycles if same_run else same,
            "ends": ends,
            "why": why,
            "ends_at": ends_at,
            "starts_at": starts_at,
            "moved": moved,
            "largest_error_m": 0.002,
        }

    stale, reused = "vision_stale_or_future", "vision_frame_reused_during_closure"
    honest = {
        "delay_1": one(True),
        "delay_2": one(True),
        "delay_3": one(ends="stopped", why=stale, ends_at=0, moved=False),
        "stall_on_the_way": one(ends="stopped", why=stale, ends_at=39, starts_at=36),
        "stall_at_the_closure": one(ends="stopped", why=reused, ends_at=73, starts_at=72),
    }
    wrong = {name: one(same=68) for name in ("delay_1", "delay_2", "delay_3")}
    wrong["stall_on_the_way"] = one(ends="approach", starts_at=36, same=68)
    wrong["stall_at_the_closure"] = one(True, starts_at=72)
    return {
        "run": name,
        "spur": f"spur_{name}",
        "cycles": cycles,
        "replay_differs_at": None,
        "rule_on_time": one(True),
        "true_stamp": honest,
        "wrong_stamp": wrong,
        "wrong_stamp_with_rule": {key: dict(value) for key, value in honest.items()},
    }


def test_the_verdict_names_the_statement_that_breaks_and_the_run_that_breaks_it(tool):
    found = tool.verdict([row("a"), row("b"), {"run": "c", "skipped": "hidden"}])
    assert (found["recordings"], found["spurs"]) == (2, 2)
    assert all(one["holds"] and one["of"] == 2 for one in found["statements"].values())
    assert found["rule_may_be_tried_live"]
    breaks = {
        "A0": lambda one: one.update(replay_differs_at=4),
        "A1": lambda one: one["true_stamp"]["delay_2"].update(same_run=False),
        "A2": lambda one: one["true_stamp"]["delay_3"].update(moved=True),
        "A3": lambda one: one["true_stamp"]["stall_on_the_way"].update(ends_at=40),
        "A4": lambda one: one["wrong_stamp"]["stall_on_the_way"].update(ends="stopped", ends_at=44),
        "A5": lambda one: one["rule_on_time"].update(same_run=False),
        "A6": lambda one: one["wrong_stamp_with_rule"]["stall_at_the_closure"].update(why="unstable_during_closure"),
    }
    for name, change in breaks.items():
        broken = row("b")
        change(broken)
        found = tool.verdict([row("a"), broken])
        assert [key[:2] for key, one in found["statements"].items() if not one["holds"]] == [name]
        assert next(one for one in found["statements"].values() if not one["holds"])["broken_by"] == ["b"]
        assert found["rule_may_be_tried_live"] is (name not in ("A0", "A5", "A6"))


def test_a_recording_that_ends_by_itself_first_is_not_asked(tool):
    short = row("short", cycles=20)
    for part in ("true_stamp", "wrong_stamp_with_rule"):
        short[part].pop("stall_at_the_closure")
        short[part]["stall_on_the_way"].update(starts_at=18, ends_at=19, why=None, ends="stopped")
    short["wrong_stamp"]["stall_on_the_way"].update(starts_at=18, ends_at=19, ends="stopped")
    found = tool.verdict([row("a"), short])["statements"]
    assert all(one["holds"] for one in found.values())
    assert [one["of"] for one in found.values()] == [2, 2, 2, 1, 1, 2, 1]
