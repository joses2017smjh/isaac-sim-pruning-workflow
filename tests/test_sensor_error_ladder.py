"""The camera's errors, and what the ladder counts. Following a tracker over recordings needs the recordings."""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source/isaaclab_pruning"))
pytest.importorskip("cv2")

from isaaclab_pruning.perception import camera_errors as errors  # noqa: E402

FOCAL = 320.0


@pytest.fixture(scope="module")
def tool():
    sys.path.insert(0, str(ROOT / "tools"))
    spec = importlib.util.spec_from_file_location("sensor_error_ladder", ROOT / "tools/sensor_error_ladder.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rng(seed=0):
    return np.random.default_rng(seed)


def test_the_noise_grows_with_the_square_of_the_distance_and_has_the_stated_size():
    # Intel's example for the D435: 0.08 px, 50 mm between the imagers. At 0.4 m and 320 px that is 0.8 mm.
    assert errors.depth_sigma_m(0.4, FOCAL, 0.08) == pytest.approx(0.0008)
    for distance in (0.2, 0.4):
        flat = np.full((200, 300), distance, np.float32)
        out = errors.noisy_depth(flat, FOCAL, errors.DepthErrors(0.08), rng())
        assert out.dtype == np.float32 and out.shape == flat.shape and (out > 0).all()
        assert (out - flat).std() == pytest.approx(errors.depth_sigma_m(distance, FOCAL, 0.08), rel=0.1)
        assert abs((out - flat).mean()) < 0.2 * errors.depth_sigma_m(distance, FOCAL, 0.08)
    # Neighbours are alike and pixels far apart are not.
    noise = errors.smooth_noise((300, 300), rng())
    assert np.corrcoef(noise[:, :-1].ravel(), noise[:, 1:].ravel())[0, 1] > 0.8
    assert abs(np.corrcoef(noise[:, :-20].ravel(), noise[:, 20:].ravel())[0, 1]) < 0.05


def test_the_second_imager_misses_a_strip_beside_a_near_thing_as_wide_as_the_geometry_says():
    depth = np.full((4, 200), 1.6)
    depth[:, 100:110] = 0.4  # 40 px of disparity in front of 10 px
    hidden = errors.occluded(depth, FOCAL)
    # f b (1/0.4 - 1/1.6) = 30 px: the near thing, 10 wide, covers the 10 pixels of the wall that are 30 to its left.
    assert hidden[0].sum() == 10 and np.flatnonzero(hidden[0]).tolist() == list(range(70, 80))
    wide = np.full((4, 300), 1.6)
    wide[:, 150:] = 0.4
    assert np.flatnonzero(errors.occluded(wide, FOCAL)[0]).tolist() == list(range(120, 150))
    assert not errors.occluded(np.full((4, 200), 0.4), FOCAL).any()
    sky = np.full((4, 200), np.inf)
    sky[:, 100:110] = 0.4
    assert not errors.occluded(sky, FOCAL)[:, 100:110].any()


def test_holes_are_on_near_things_and_the_rest_is_untouched():
    depth = np.full((200, 300, 1), 0.4, np.float32)
    depth[:, 150:] = 1.5
    before = depth.copy()
    out = errors.noisy_depth(depth, FOCAL, errors.DepthErrors(0.0, False, 0.10), rng())
    np.testing.assert_array_equal(depth, before)
    assert out.shape == depth.shape
    near, far = out[:, :150], out[:, 150:]
    assert (near == errors.NO_DEPTH).mean() == pytest.approx(0.10, abs=0.02) and (far == 1.5).all()
    assert set(np.unique(near)) == {np.float32(0.0), np.float32(0.4)}
    empty = np.full((20, 20), np.nan)
    assert np.isnan(errors.noisy_depth(empty, FOCAL, errors.DepthErrors(0.3, True, 0.0), rng())).all()


def test_the_calibration_is_off_by_the_stated_amount_in_a_drawn_direction():
    camera = np.array([[FOCAL, 0, 240.0], [0, FOCAL, 160.0], [0, 0, 1]])
    level = errors.CALIBRATION_LEVELS[2]
    seen = []
    for seed in range(20):
        believed, transform = errors.wrong_calibration(camera, level, rng(seed))
        turn = transform[:3, :3]
        np.testing.assert_allclose(turn @ turn.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(turn) == pytest.approx(1)
        assert math.degrees(math.acos((np.trace(turn) - 1) / 2)) == pytest.approx(level.turn_deg)
        assert np.linalg.norm(transform[:3, 3]) == pytest.approx(level.shift_m)
        assert abs(believed[0, 0] / FOCAL - 1) == pytest.approx(level.focal_share)
        assert np.linalg.norm(believed[:2, 2] - camera[:2, 2]) == pytest.approx(level.centre_px)
        seen.append(transform[:3, 3])
    assert np.linalg.norm(np.mean(seen, 0)) < 0.5 * level.shift_m
    assert camera[0, 0] == FOCAL


def test_the_numbers_of_a_draw_depend_on_the_run_the_rung_and_the_seed_alone(tool):
    first = tool.generator("a/run_00", "noise_1", 0).random(3)
    np.testing.assert_array_equal(first, tool.generator("a/run_00", "noise_1", 0).random(3))
    for other in (("a/run_01", "noise_1", 0), ("a/run_00", "noise_2", 0), ("a/run_00", "noise_1", 1)):
        assert not np.array_equal(first, tool.generator(*other).random(3))


def tape():
    """Three views of a still point by a camera that moves on along its axis, without a jaw."""
    camera = np.array([[FOCAL, 0, 60.0], [0, FOCAL, 40.0], [0, 0, 1]])
    truth = np.array([0.01, 0.0, 0.4])
    views = []
    for ahead in (0.0, 0.1, 0.2):
        transform = np.eye(4)
        transform[2, 3] = ahead
        z = truth[2] - ahead
        views.append(
            {
                "rgb": None,
                "depth": np.full((80, 120), z),
                "transform": transform,
                "mask": None,
                "true_pixel": np.array([60 + FOCAL * truth[0] / z, 40.0]),
                "true_z": z,
                "hidden": False,
            }
        )
    report = {
        "initial_live_vision": {"closing_axis_tool": [1.0, 0.0, 0.0]},
        "blender_scene": {"target": {"radius_m": 0.004}},
    }
    poses = np.tile([0.0, 0, 0, 1, 0, 0, 0], (3, 1))
    return {
        "camera": camera,
        "views": views,
        "truth": truth,
        "report": report,
        "tool_poses": poses,
        "seed": (68.0, 40.0),
        "closing_axis_w": np.array([1.0, 0.0, 0.0]),
    }


def test_with_a_perfect_camera_a_perfect_tracker_names_the_true_point(tool):
    one = tape()
    for rung in ("clean", "noise_3", "holes_3"):
        _, views = tool.disturbed(one, rung, rng())
        assert all(np.allclose(view["named"], one["truth"]) for view in views)
        assert tool.bias(one, views)["bias_m"] == pytest.approx(0, abs=1e-12)
    camera, views = tool.disturbed(one, "calibration_2", rng(3))
    assert not np.allclose(camera, one["camera"])
    # 2 mm, half a degree and one pixel at 0.4 m: a few millimetres, and less when the camera is nearer.
    assert 0.0005 < tool.bias(one, views)["bias_m"] < 0.009
    assert all(view["depth"] is clean["depth"] for view, clean in zip(views, one["views"]))


def test_the_tracker_is_started_on_an_image_with_depth_at_its_pixel(tool):
    for seed in range(12):
        _, views = tool.disturbed(tape(), "holes_3", rng(seed))
        assert tool.depth_around(views[0]["depth"], (68.0, 40.0))
    assert not tool.depth_around(np.zeros((80, 120)), (68.0, 40.0))


def row(spur, good, ends="jaw_closing", bias=0.001):
    def draw(good):
        one = {"good": good, "wrong": 0, "stopped": None if good else {"why": "no_depth", "hidden": False}}
        return {"bias_m": bias, "bias_across_the_jaw_m": bias, "today": one, "confirmed": one, "bridged": one}

    rungs = {}
    return {
        "run": f"{spur}/{good}/{ends}",
        "spur": spur,
        "ends": ends,
        "room_beside_the_branch_m": 0.009,
        "rungs": rungs,
        "nearest_range_m": 0.08,
        "range_stops": {str(k): {"each": 0.5 * good[0], "all": 0.0, "each_twice": 0.0} for k in (1, 2, 3)},
        "draw": draw,
        "wanted": good,
    }


def finished(tool, spur, shares, **options):
    """A recording whose draws are good in the given share, for every rung but the clean one, which is good."""
    one = row(spur, tuple(shares), **options)
    draw = one.pop("draw")
    one.pop("wanted")
    one["rungs"] = {rung: [draw(True)] if rung == "clean" else [draw(g) for g in shares] for rung in tool.RUNGS}
    return one


def test_a_spur_counts_once_and_the_change_is_paired(tool):
    rows = [
        finished(tool, "a", (True, True, True)),
        finished(tool, "a", (False, False, False)),
        finished(tool, "b", (True, False, False), ends="recorded_stop", bias=0.02),
        {"run": "c", "skipped": "hidden"},
    ]
    found = tool.summary(rows)
    assert (found["recordings"], found["spurs"]) == (3, 2)
    one = found["rungs"]["noise_2"]
    assert one["today"]["good_spurs"] == pytest.approx(1 / 2 + 1 / 3)
    assert one["today"]["change_from_clean"]["mean"] == pytest.approx((-1 / 2 - 2 / 3) / 2)
    assert one["today"]["false_stops"] == {"no_depth": 5}
    assert one["bridged_minus_confirmed"] == {"mean": 0.0, "low": 0.0, "high": 0.0}
    # Only recordings that reach the closure say where the branch would be in the jaw.
    assert one["bias_at_the_end_m"] == [pytest.approx(0.001)] * 3
    assert one["branch_would_be_outside_the_jaw_share"] == 0
    assert found["rungs"]["clean"]["today"]["good_spurs"] == 2
    assert found["ranges"]["recordings_that_reach_the_closure"] == 2
    assert found["ranges"]["stopped_share"]["1"]["each"]["mean"] == pytest.approx(0.25)


def test_the_verdict_follows_the_numbers(tool):
    def entry(today, confirmed, bridged, gain=(0.1, 0.1), wrong=(0.02, 0.02)):
        return {
            "today": {"good_spurs": today, "wrong_share": 0.0},
            "confirmed": {"good_spurs": confirmed, "wrong_share": wrong[0]},
            "bridged": {"good_spurs": bridged, "wrong_share": wrong[1]},
            "confirmed_minus_today": {"low": gain[0]},
            "bridged_minus_confirmed": {"low": gain[1]},
            "branch_would_be_outside_the_jaw_share": 0.0,
        }

    def case(**changes):
        rungs = {rung: entry(20, 30, 30) for rung in tool.RUNGS}
        rungs["holes_2"] = entry(8, 12, 25)
        rungs.update(changes)
        return tool.verdict({"rungs": rungs, "ranges": {"stopped_share": {"1": {"each": {"mean": 0.01}}}}})

    good = case()
    assert all(value for key, value in good.items() if key != "share_lost")
    assert good["share_lost"]["today"]["holes_2"] == pytest.approx(0.6)
    for changes, broken in (
        ({"noise_2": entry(20, 28, 30)}, {"S1_noise_costs_little"}),
        ({"noise_2": entry(20, 30, 30, gain=(0.0, 0.1))}, {"S4_the_confirmed_tracker_stays_ahead"}),
        ({"holes_2": entry(11, 12, 25)}, {"S2_holes_cost_the_most"}),
        ({"calibration_2": entry(20, 30, 26)}, {"S3_calibration_costs_the_trackers_little"}),
        (
            {"holes_2": entry(8, 12, 25, gain=(0.1, 0.0))},
            {"bridge_gains", "bridge_may_go_into_a_set_for_live_runs"},
        ),
        (
            {"all_1": entry(20, 30, 30, wrong=(0.02, 0.03))},
            {"bridge_is_wrong_no_more_often", "bridge_may_go_into_a_set_for_live_runs"},
        ),
    ):
        found = case(**changes)
        assert {key for key, value in found.items() if value is False} == broken


def test_noisy_ranges_stop_a_run_that_comes_near_and_not_one_that_stays_away(tool):
    away = np.full((70, 16), 0.300)
    away[:, 3] = np.nan
    assert tool.range_stops(away, rng()) == {k: {"each": 0.0, "all": 0.0, "each_twice": 0.0} for k in "123"}
    near = away.copy()
    near[-10:, 0] = 0.070  # one zone, ten cycles, 10 mm from the limit: 2.25 sigma on level 1
    found = tool.range_stops(near, rng(), draws=2000)
    # Ten tries at 2.25 sigma: 1 - (1 - 0.0122)^10 = 0.116. One error for all: 0.0122.
    assert found["1"]["each"] == pytest.approx(0.116, abs=0.025) and found["1"]["all"] == pytest.approx(0.012, abs=0.01)
    assert found["1"]["each_twice"] < 0.01 < found["1"]["each"] < found["2"]["each"] < found["3"]["each"]


def test_the_evidence_file_keeps_a_letter_for_every_draw(tool):
    def found(wrong=0, hidden=0, good=False):
        return {"wrong": wrong, "hidden": hidden, "good": good}

    def draw(one, bias_m):
        return {"bias_m": bias_m, **{name: one for name in tool.TRACKERS}}

    draws = [
        draw(found(good=True), 0.0012345),
        draw(found(wrong=2, hidden=1), 0.0),
        draw(found(hidden=1), 0.0),
        draw(found(), 0.0),
    ]
    row = tool.short({"run": "a", "spur": "b", "rungs": {"noise_1": draws}})
    assert row["rungs"]["noise_1"]["today"] == "GWHS" and row["rungs"]["noise_1"]["bias_mm"][0] == 1.23
    assert tool.short({"run": "a", "skipped": "why"}) == {"run": "a", "skipped": "why"}
