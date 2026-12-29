"""The tracker that gets over short gaps in the depth, on a small made-up scene with a known answer."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "source/isaaclab_pruning"), str(ROOT / "tests")]
pytest.importorskip("cv2")

from test_tracking_benchmark import CAMERA, SETTINGS, wall  # noqa: E402

from isaaclab_pruning.perception.depth_around import AroundTracker  # noqa: E402
from isaaclab_pruning.perception.depth_bridge import BridgingTracker  # noqa: E402
from isaaclab_pruning.perception.tracker_repairs import RepairConfig, RepairedTracker  # noqa: E402


def moving_views(gaps, count=8, shift=0.002):
    """The wall from a camera that moves on; in the images of ``gaps`` the middle has no depth."""
    views = []
    for k in range(count):
        rgb, depth, camera = wall(shift * k)
        if k in gaps:
            depth[60:100, 60:180] = 0.0
        views.append((rgb, depth, CAMERA, camera))
    return views


def followed(views, frames, **changes):
    tracker = BridgingTracker(SETTINGS, RepairConfig(motion_prior=True, **changes), frames)
    tracker.initialize(views[0][0], (120.0, 80.0), views[0][1])
    return [tracker.update(*view) for view in views]


@pytest.mark.parametrize("rule", ["window", "nearest_cluster"])
def test_a_gap_in_the_depth_is_bridged_for_as_many_frames_as_allowed(rule):
    truth = np.array([0.0, 0.0, 0.30])
    for frames, gaps, first_refused in ((0, {3}, 3), (1, {3}, None), (2, {3, 4}, None), (2, {3, 4, 5}, 5)):
        seen = followed(moving_views(gaps), frames, depth_rule=rule)
        states = [one["state"] for one in seen]
        refused = next((k for k, state in enumerate(states) if state != "tracking"), None)
        assert refused == first_refused, (frames, gaps, states)
        for one in seen[:refused]:
            assert np.linalg.norm(np.asarray(one["target_position_world_m"]) - truth) < 0.001
    # The count starts again after a frame that has a depth.
    seen = followed(moving_views({2, 3, 5, 6}), 2, depth_rule=rule)
    assert [one.get("depth_bridged_frames") for one in seen] == [None, None, 1, 2, None, 1, 2, None]


def test_while_the_depth_is_bridged_new_points_come_from_the_branch_and_not_from_the_hole():
    views = moving_views({3})
    views[3][1][60:100, 60:180] = 0.30
    views[3][1][78:83, 105:119] = 0.0  # a small hole about the tracked pixel, (112, 80) in this image
    tracker = BridgingTracker(SETTINGS, RepairConfig(motion_prior=True, dense_points=True))
    tracker.initialize(views[0][0], (120.0, 80.0), views[0][1])
    for view in views[:3]:
        tracker.update(*view)
    tracker._points, tracker._initial_count = tracker._points[:12], 20  # so that there is room for new ones
    seen = tracker.update(*views[3])
    assert seen["depth_bridged_frames"] == 1
    added = np.rint(seen["pending_feature_pixels_for_next_frame"]).astype(int)
    assert len(added) and (views[3][1][added[:, 1], added[:, 0]] > 0).all()


def test_the_bridge_is_for_missing_depth_only():
    views = moving_views(set())
    plain = RepairedTracker(SETTINGS, RepairConfig(motion_prior=True))
    plain.initialize(views[0][0], (120.0, 80.0), views[0][1])
    # Nothing missing: the answers of the tracker it is built on, and no trace of the bridge.
    assert [plain.update(*view) for view in views] == followed(views, 0) == followed(views, 2)
    views[3][1][77:84, 113:] = 0.60  # another surface in the window: a depth, and a mixed one
    assert followed(views, 2)[3]["state"] == "invalid_depth" == followed(views, 0)[3]["state"]
    first = moving_views({0, 1})
    assert followed(first, 2)[0]["state"] != "tracking"  # there is no last point to take the depth from
    with pytest.raises(ValueError, match="frames"):
        BridgingTracker(SETTINGS, RepairConfig(), 3)


def small_hole(frames, half=5, count=8, shift=0.004):
    """The wall again; in the images of ``frames`` only the pixels about the tracked one have no depth."""
    views = moving_views(set(), count, shift)
    for k in frames:
        x = int(round(120 - k * shift * CAMERA[0, 0] / 0.30))
        views[k][1][80 - half : 81 + half, x - half : x + half + 1] = 0.0
    return views


@pytest.mark.parametrize("kind, extra", [(BridgingTracker, {}), (AroundTracker, {"radius_px": 8})])
def test_after_a_small_hole_the_point_goes_on_with_the_picture(kind, extra):
    """The points around the hole have a depth and the pixel has none: it once stood still while the picture moved."""
    views = small_hole({3})
    repairs = RepairConfig(motion_prior=True, dense_points=True, depth_rule="nearest_cluster")
    tracker = kind(SETTINGS, repairs, **extra)
    tracker.initialize(views[0][0], (120.0, 80.0), views[0][1])
    seen = [tracker.update(*view) for view in views]
    assert [one["state"] for one in seen] == ["tracking"] * 8
    for one in seen:
        assert np.linalg.norm(np.asarray(one["target_position_world_m"]) - [0.0, 0.0, 0.30]) < 0.001


def around(views, **settings):
    tracker = AroundTracker(SETTINGS, RepairConfig(motion_prior=True, depth_rule="nearest_cluster"), **settings)
    tracker.initialize(views[0][0], (120.0, 80.0), views[0][1])
    return [tracker.update(*view) for view in views]


def test_the_depth_beside_the_pixel_is_used_for_as_long_as_it_agrees():
    views = small_hole(range(2, 8), half=2)
    seen = around(views, radius_px=5)
    assert [one["state"] for one in seen] == ["tracking"] * 8
    assert [one.get("depth_from_pixels_around", 0) > 0 for one in seen] == [False] * 2 + [True] * 6
    for one in seen:
        assert np.linalg.norm(np.asarray(one["target_position_world_m"]) - [0.0, 0.0, 0.30]) < 0.001
    # Another surface around the hole is not the branch, and too small a circle finds nothing.
    other = small_hole({3}, half=2)
    other[3][1][other[3][1] > 0] += 0.02
    assert around(other, radius_px=5)[3]["state"] != "tracking"
    assert around(small_hole({3}, half=5), radius_px=3)[3]["state"] != "tracking"
    # Nothing missing: the answers of the tracker it is built on.
    assert around(moving_views(set())) == followed(moving_views(set()), 0, depth_rule="nearest_cluster")
    for wrong in ({"radius_px": 0}, {"radius_px": True}, {"gap_m": 0.0}):
        with pytest.raises(ValueError, match="radius_px"):
            AroundTracker(SETTINGS, RepairConfig(), **wrong)
