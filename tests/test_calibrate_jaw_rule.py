"""The jaw rule's calibration: the covers, the right and wrong places, the bound and the choice."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source/isaaclab_pruning"))
pytest.importorskip("cv2")

from isaaclab_pruning.perception.visual_servo import VisualServoConfig, VisualServoTracker  # noqa: E402


@pytest.fixture(scope="module")
def tool():
    sys.path.insert(0, str(ROOT / "tools"))
    spec = importlib.util.spec_from_file_location("calibrate_jaw_rule", ROOT / "tools/calibrate_jaw_rule.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_cover_is_an_edge_or_a_slit_with_exactly_that_many_elements(tool):
    for level in tool.LEVELS:
        for angle in (0.0, 0.7, 2.0):
            assert tool.cover(level, angle, False).sum() == tool.cover(level, angle, True).sum() == level
    edge, slit = tool.cover(65, 0.0, False), tool.cover(65, 0.0, True)
    assert edge[:, :5].all() and not edge[:, 5:].any()
    assert slit[:, 4:9].all() and not slit[:, :4].any() and not slit[:, 9:].any()


def test_the_match_is_the_trackers_own(tool):
    import cv2

    rng = np.random.default_rng(3)
    old = cv2.GaussianBlur(rng.uniform(0, 255, (60, 60)).astype(np.float32), (0, 0), 1.5)
    new = 0.7 * np.roll(old, 2, axis=1) + rng.normal(0, 3, old.shape).astype(np.float32)
    tracker = VisualServoTracker(VisualServoConfig())
    tracker._previous_gray, tracker._pixel = old, np.array([30.25, 28.5])
    after = tracker._pixel + [2.0, 0.0]
    mask = np.zeros(old.shape, bool)
    mask[:, :30] = True
    for one in (np.zeros_like(mask), mask):
        tracker._mask_previous = tracker._mask_current = one
        theirs, info = tracker._masked_appearance(new, after)
        covered = cv2.getRectSubPix(one.astype(np.float32), (13, 13), tuple(tracker._pixel)) > 0
        covered |= cv2.getRectSubPix(one.astype(np.float32), (13, 13), tuple(after)) > 0
        assert info["jaw_mask_patch_unmasked"] == (~covered).sum()
        ours = tool.match(tool.patch(old, tracker._pixel), tool.patch(new, after), ~covered)
        assert ours == pytest.approx(theirs, abs=1e-6)
    assert tool.match(np.full((13, 13), 9.0), tool.patch(new, after), np.ones((13, 13), bool)) == 0.0


def test_a_wrong_place_is_a_surface_at_least_a_centimetre_away(tool):
    camera, pose = np.array([[400.0, 0, 120], [0, 400.0, 80], [0, 0, 1]]), np.eye(4)
    depth = np.full((160, 240), 0.30)
    depth[:, 120:] = 9.0  # nothing there within reach
    truth = tool.backproject([[100, 80]], [0.30], camera, pose)[0]
    places = tool.wrong_places(depth, (100.0, 80.0), camera, pose, truth, np.random.default_rng(0))
    assert len(places) == tool.WRONG_PLACES
    for place, z in places:
        assert z == 0.30 and np.hypot(*(place - [100, 80])) * 0.30 / 400 > 0.009
    depth[:] = np.nan
    assert tool.wrong_places(depth, (100.0, 80.0), camera, pose, truth, np.random.default_rng(0)) == []


def test_only_frames_followed_rightly_twice_in_a_row_count(tool):
    truth = np.zeros(3)
    seen = [("tracking", 0.0), ("tracking", 0.004), ("tracking", 0.012), ("tracking", 0.001), ("invalid_depth", 0.0)]
    states = [{"state": state, "target_position_world_m": [error, 0, 0]} for state, error in seen]
    views = [{"hidden": False} for _ in seen]
    assert tool.pairs({"views": views, "truth": truth}, states) == [1]
    views[0]["hidden"] = True
    assert tool.pairs({"views": views, "truth": truth}, states) == []


def made_up(tool, wrong, right=0.99, spurs=30):
    """``spurs`` spurs with one frame each. ``wrong(s)`` gives the matches at spur s's wrong places."""
    out = []
    for s in range(spurs):
        covered = [[level, right, list(wrong(s))] for level in tool.LEVELS]
        row = {"frame": 0, "nearer": [True], "whole": [right, list(wrong(s))], "covered": covered}
        out.append({"run": f"r{s}", "spur": f"s{s}", "rows": [row], "really_hidden": None})
    return out


def test_the_choice_is_the_lowest_limit_whose_bound_holds(tool):
    # Of ten wrong places a spur, one matches at 0.80 and the others at 0.40.
    limit, table = tool.choose(made_up(tool, lambda s: [0.80] + [0.40] * 9))
    assert limit == 0.81
    rows = {row["limit"]: row for row in table}
    assert rows[0.80]["wrong_accepted"] == pytest.approx(0.1) and rows[0.81]["wrong_accepted"] == 0
    assert rows[0.81]["bound"] == pytest.approx(1 / 31) and rows[0.80]["bound"] == pytest.approx((3 + 1) / 31)
    # A spur counts once, whatever its number of frames; and too few spurs can never give the bound.
    assert tool.choose(made_up(tool, lambda s: [0.4], spurs=18))[0] is None
    assert tool.choose(made_up(tool, lambda s: [0.4], spurs=19))[0] == 0.41


def test_a_bound_of_five_percent_is_kept_on_new_spurs(tool):
    """The guarantee itself: over many draws of spurs, a new spur's share is at most ALPHA on average."""
    rng, seen = np.random.default_rng(1), []
    for _ in range(100):
        centres = rng.uniform(0.2, 0.9, 31)
        matches = [np.clip(rng.normal(centre, 0.1, 12), -1, 1).tolist() for centre in centres]
        samples = made_up(tool, lambda s, matches=matches: matches[s], spurs=31)
        limit, _ = tool.choose(samples[:30])
        seen.append(tool.shares(samples[30:], 1.1 if limit is None else limit)["s30"][0])
    assert np.mean(seen) <= tool.ALPHA


def test_the_verdict_needs_the_bound_and_the_right_places(tool):
    good = tool.verdict(made_up(tool, lambda s: [0.5]), 0.9)
    assert good["error_bound_holds"] and good["keeps_enough"] and good["right_kept"] == 1.0
    assert good["whole_patch_at_the_default_limit"] == {"limit": 0.35, "wrong_accepted": 1.0, "right_kept": 1.0}
    assert not tool.verdict(made_up(tool, lambda s: [0.95]), 0.9)["error_bound_holds"]
    assert not tool.verdict(made_up(tool, lambda s: [0.5], right=0.85), 0.9)["keeps_enough"]


def test_whole_runs_are_compared_with_the_count_rule(tool):
    def seen(refused, wrong=0):
        at = {"frame": 9, "hidden": False} if refused else None
        return {"refused": at, "wrong": wrong, "hidden": 0, "largest_error_m": 0.002, "survived": not refused}

    def rows(ours, count):
        trackers = {"combined": ours, "prior_dense_depth_count": count, "prior_dense_depth": seen(False)}
        return [{"run": "a", "spur": "s", "masked": True, "trackers": trackers}, {"run": "b", "masked": False}]

    assert tool.whole_runs(rows(seen(False), seen(True)))["no_worse"]
    assert tool.whole_runs(rows(seen(True), seen(True)))["no_worse"]
    assert not tool.whole_runs(rows(seen(True), seen(False)))["no_worse"]
    assert not tool.whole_runs(rows(seen(False, wrong=3), seen(True)))["no_worse"]
