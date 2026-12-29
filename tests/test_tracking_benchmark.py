"""The tracker repairs and the ground-truth benchmark, on small made-up scenes with a known answer."""

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source/isaaclab_pruning"))
pytest.importorskip("cv2")

from isaaclab_pruning.perception.depth_appearance import backproject, project  # noqa: E402
from isaaclab_pruning.perception.tracker_repairs import RepairConfig, RepairedTracker  # noqa: E402
from isaaclab_pruning.perception.visual_servo import VisualServoConfig, VisualServoTracker  # noqa: E402

CAMERA = np.array([[400.0, 0.0, 120.0], [0.0, 400.0, 80.0], [0.0, 0.0, 1.0]])
SHAPE = (160, 240)
SETTINGS = VisualServoConfig(depth_radius_px=1, feature_quality_level=0.005, replenish_features=True)


@pytest.fixture(scope="module")
def tools():
    sys.path.insert(0, str(ROOT / "tools"))
    found = {}
    for name in ("tracking_benchmark", "score_tracking_benchmark"):
        spec = importlib.util.spec_from_file_location(name, ROOT / f"tools/{name}.py")
        found[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(found[name])
    return found


def wall(shift, z=0.30, seed=1):
    """A camera moved ``shift`` metres to the right in front of a flat, speckled wall."""
    import cv2

    texture = np.random.default_rng(seed).uniform(0, 255, (60, 90)).astype(np.float32)
    texture = cv2.GaussianBlur(cv2.resize(texture, (900, 600), interpolation=cv2.INTER_CUBIC), (0, 0), 2)
    move = 400.0 * shift / z
    grid = np.float32([[1, 0, 200 + move], [0, 1, 200]])
    size = (SHAPE[1], SHAPE[0])
    gray = cv2.warpAffine(texture, grid, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    transform = np.eye(4)
    transform[0, 3] = shift
    return np.repeat(np.clip(gray, 0, 255).astype(np.uint8)[..., None], 3, axis=2), np.full(SHAPE, z), transform


def run(tracker, shifts, seed_pixel=(120.0, 80.0)):
    first = wall(0.0)
    tracker.initialize(first[0], seed_pixel, first[1])
    return [tracker.update(rgb, depth, CAMERA, transform) for rgb, depth, transform in map(wall, [0.0, *shifts])]


def test_without_a_repair_the_answers_are_the_default_trackers():
    shifts = [0.002 * k for k in range(1, 8)]
    ours = run(RepairedTracker(SETTINGS), shifts)
    assert ours == run(VisualServoTracker(SETTINGS), shifts)
    assert all(seen["state"] == "tracking" for seen in ours)


def test_the_cameras_own_motion_carries_the_tracker_over_a_jump():
    jump = [0.060]  # 80 pixels between two frames
    plain, helped = (run(RepairedTracker(SETTINGS, RepairConfig(motion_prior=on)), jump)[-1] for on in (False, True))
    truth = backproject([[120, 80]], [0.30], CAMERA, np.eye(4))[0]
    assert helped["state"] == "tracking" and helped["prior_motion_px"] == pytest.approx(80, abs=0.1)
    assert np.linalg.norm(np.asarray(helped["target_position_world_m"]) - truth) < 0.002
    wrong = plain["state"] != "tracking" or np.linalg.norm(np.asarray(plain["target_position_world_m"]) - truth) > 0.01
    assert wrong


def test_the_prior_does_not_vouch_for_a_picture_that_changed():
    tracker = RepairedTracker(SETTINGS, RepairConfig(motion_prior=True))
    first = wall(0.0)
    tracker.initialize(first[0], (120.0, 80.0), first[1])
    tracker.update(first[0], first[1], CAMERA, first[2])
    other = wall(0.002, seed=9)
    assert tracker.update(other[0], other[1], CAMERA, other[2])["state"] == "tracking_lost"


def test_more_points_let_a_plain_surface_start():
    first = wall(0.0)
    flat = np.full_like(first[0], 90)
    flat[70:90, 110:130] = first[0][70:90, 110:130]
    settings = VisualServoConfig(depth_radius_px=1, feature_quality_level=0.9)
    assert RepairedTracker(settings).initialize(flat, (120.0, 80.0), first[1])["state"] == "initialization_failed"
    dense = RepairedTracker(settings, RepairConfig(dense_points=True))
    started = dense.initialize(flat, (120.0, 80.0), first[1])
    assert started["state"] == "initialized" and started["feature_count"] > 20


def checkerboard(eye, square=0.010, z=0.30, inside=5):
    """A tilted camera's picture of a checkerboard at height ``z``, each pixel the mean of the rays through its area."""
    tilt = np.radians(20.0)
    camera = np.array([[300.0, 0, 120.0], [0, 300.0, 80.0], [0, 0, 1]])
    pose = np.eye(4)
    pose[:3, :3] = [[np.cos(tilt), 0, np.sin(tilt)], [0, 1, 0], [-np.sin(tilt), 0, np.cos(tilt)]]
    pose[:3, 3] = eye
    # Pixel u covers u to u + 1, so its centre is at u + 0.5: the renderer's convention.
    fine = (np.arange(240 * inside) + 0.5) / inside, (np.arange(160 * inside) + 0.5) / inside
    u, v = np.meshgrid(*fine)
    rays = np.stack([(u - 120.0) / 300.0, (v - 80.0) / 300.0, np.ones_like(u)], axis=-1) @ pose[:3, :3].T
    depth = (z - pose[2, 3]) / rays[..., 2]
    points = pose[:3, 3] + rays * depth[..., None]
    dark = (np.floor(points[..., 0] / square) + np.floor(points[..., 1] / square)) % 2 == 0
    grey = np.where(dark, 60.0, 190.0).reshape(160, inside, 240, inside).mean(axis=(1, 3))
    middle = depth.reshape(160, inside, 240, inside)[:, inside // 2, :, inside // 2]
    return np.repeat(grey[..., None], 3, axis=2).astype(np.uint8), middle.astype(np.float32), camera, pose


@pytest.mark.parametrize("motion_prior", [False, True])
def test_a_checkerboards_corner_is_found_where_it_is(motion_prior):
    import cv2

    corner = np.array([0.100, 0.0, 0.30])
    views = [checkerboard((0.0, 0.004 + step, 0.0)) for step in (0.0, 0.003, 0.006)]
    first = views[0]
    guess = project(corner, first[2], first[3])[0].astype(np.float32).reshape(1, 1, 2)
    grey = cv2.cvtColor(first[0], cv2.COLOR_RGB2GRAY)
    stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-4)
    # OpenCV finds the corner in the picture, so the picture says where the corner is and not our own projection.
    found = cv2.cornerSubPix(grey, guess + 1.0, (3, 3), (-1, -1), stop).reshape(2)
    # The finder is good to about a tenth of a pixel here. The other convention would be 0.7 away.
    assert np.linalg.norm(found - guess.reshape(2)) < 0.15
    off = {}
    for centre in (0.0, 0.5):
        wide = dataclasses.replace(SETTINGS, roi_half_size_px=(30, 30))
        tracker = RepairedTracker(wide, RepairConfig(motion_prior=motion_prior, pixel_centre=centre))
        assert tracker.initialize(first[0], found, first[1])["state"] == "initialized"
        seen = [tracker.update(*view) for view in views]
        assert [one["state"] for one in seen] == ["tracking"] * 3
        off[centre] = [1e3 * np.linalg.norm(np.asarray(one["target_position_world_m"]) - corner) for one in seen]
    # Half a pixel at this distance and focal length is 0.5 mm per axis, 0.7 mm in all.
    assert max(off[0.5]) < 0.2 and min(off[0.0]) > 0.5


def sample(depth, pixel=(10, 10), **changes):
    tracker = RepairedTracker(SETTINGS, RepairConfig(depth_rule="nearest_cluster", **changes))
    tracker._previous_gray = np.zeros(depth.shape, np.uint8)
    return tracker._depth_sample(depth, pixel)


def test_a_thin_branch_is_read_at_its_edge_and_not_behind_it():
    depth = np.full((21, 21), 2.0)
    depth[:, 8:11] = 0.300  # a branch three pixels wide
    z, details = sample(depth)  # its last column: the window also sees the background
    assert z == pytest.approx(0.300) and details["depth_cluster_px"] == 15
    assert VisualServoTracker(SETTINGS)._depth_sample.__func__ is not RepairedTracker._depth_sample
    assert sample(depth, (11, 10))[1]["depth_reason"] == "pixel_not_on_nearest_surface"
    depth[10, :] = 0.060  # a wire in front, one pixel wide, across the window
    assert sample(depth, (9, 11))[1]["depth_reason"] == "pixel_not_on_nearest_surface"


def test_a_slanted_branch_is_one_surface_and_a_gap_is_two():
    slope = np.tile(0.30 + 0.004 * np.arange(21), (21, 1))
    assert sample(slope)[0] == pytest.approx(0.34)
    assert sample(slope, cluster_gap_m=0.003)[1]["depth_reason"] == "pixel_not_on_nearest_surface"


@pytest.mark.parametrize(
    "kept_rows,rule,same,state",
    [
        (9, "count", 1, "jaw_mask_occluded"),
        (9, "count_and_match", 1, "tracking"),
        (9, "count_and_match", 0, "jaw_mask_occluded"),
        (4, "count_and_match", 1, "jaw_mask_occluded"),
    ],
)
def test_fewer_visible_elements_need_a_match(kept_rows, rule, same, state):
    first, second = wall(0.0), wall(0.0005)
    tracker = RepairedTracker(SETTINGS, RepairConfig(jaw_rule=rule, jaw_match_min_correlation=0.9 if same else 0.99999))
    mask = np.zeros(SHAPE, bool)
    mask[74 + kept_rows :, :] = True  # the patch is 13 rows from row 74
    tracker.initialize(first[0], (120.0, 80.0), first[1], exclusion_mask=mask)
    assert tracker.update(second[0], second[1], CAMERA, second[2], exclusion_mask=mask)["state"] == state


def covered_views(jaw_depth=0.27):
    """The wall twice. In the second view the robot's jaw has come up from below, as far as the tracked pixel."""
    first, second = wall(0.0), wall(0.0005)
    masks = [np.zeros(SHAPE, bool), np.zeros(SHAPE, bool)]
    masks[1][80:, :] = True  # the tracked pixel is in row 80 or 81, so 6 of the patch's 13 rows are left
    near = second[1].copy()
    near[masks[1]] = jaw_depth
    return first, (second[0], near, second[2]), masks


@pytest.mark.parametrize("excluded", [False, True])
def test_a_point_under_the_robots_own_jaw_is_covered_and_not_at_the_jaws_depth(excluded):
    first, second, masks = covered_views()
    repairs = RepairConfig(
        motion_prior=True,
        dense_points=True,
        depth_rule="nearest_cluster",
        jaw_rule="count_and_match",
        jaw_match_min_elements=30,
        jaw_match_min_correlation=0.86,
        exclude_jaw_pixels=excluded,
    )
    tracker = RepairedTracker(SETTINGS, repairs)
    assert tracker.initialize(first[0], (120.0, 80.0), first[1], exclusion_mask=masks[0])["state"] == "initialized"
    assert tracker.update(first[0], first[1], CAMERA, first[2], exclusion_mask=masks[0])["state"] == "tracking"
    seen = tracker.update(second[0], second[1], CAMERA, second[2], exclusion_mask=masks[1])
    assert seen["jaw_mask_patch_unmasked_measured"] >= 30
    if excluded:
        assert seen["state"] == "jaw_mask_occluded" and seen["target_position_world_m"] is None
    else:  # what the switch is for: a good track, at the jaw's distance
        assert seen["state"] == "tracking" and seen["depth_m"] == pytest.approx(0.27)


def test_the_jaws_pixels_are_no_depth_and_change_nothing_where_there_are_none():
    depth = np.full((21, 21), 0.300)
    depth[12:, :] = 0.270  # the jaw, two pixels below the point
    for excluded, reason in ((False, "pixel_not_on_nearest_surface"), (True, None)):
        repairs = RepairConfig(depth_rule="nearest_cluster", exclude_jaw_pixels=excluded)
        tracker = RepairedTracker(SETTINGS, repairs)
        tracker._previous_gray, tracker._mask_previous = np.zeros(depth.shape, np.uint8), depth < 0.29
        z, details = tracker._depth_sample(depth, (10, 10))
        assert details["depth_reason"] == reason and (z is None or z == pytest.approx(0.300))
    assert np.isfinite(depth).all()  # the caller's picture is left alone
    views, answers = [wall(0.0), wall(0.0005)], []
    for excluded in (False, True):
        tracker = RepairedTracker(SETTINGS, RepairConfig(depth_rule="nearest_cluster", exclude_jaw_pixels=excluded))
        empty = np.zeros(SHAPE, bool)
        tracker.initialize(views[0][0], (120.0, 80.0), views[0][1], exclusion_mask=empty)
        answers.append([tracker.update(a, b, CAMERA, c, exclusion_mask=empty) for a, b, c in views])
    assert answers[0] == answers[1]


# ------------------------------------------------------------------------------------------------ the benchmark
def frame(index, state="tracking", closing=0.0, phase="align", **seen):
    measured = {"state": state, "reason": None if state == "tracking" else "x", **seen}
    return {
        "index": index,
        "visual_jaw_closure_progress": closing,
        "live_vision": {"measurement": measured, "cut": {"phase": phase}},
    }


def test_a_run_counts_until_it_stopped_or_the_jaw_closed(tools):
    bench, score = tools["tracking_benchmark"], tools["score_tracking_benchmark"]
    frames = [frame(0), frame(1), frame(2, closing=0.2)]
    assert bench.horizon_of(frames) == (1, "jaw_closing")
    assert bench.horizon_of([frame(0), frame(1, phase="stopped"), frame(2)]) == (1, "recorded_stop")
    assert bench.horizon_of(frames[:2]) == (1, "end")
    lost = [frame(0), frame(1, "tracking_lost", flow_reason="incoherent_motion", phase="stopped")]
    assert score.recorded_class(lost) == "incoherent_motion" and score.recorded_class(frames) == "kept"


def test_something_in_front_hides_the_true_point(tools):
    depth = np.full((20, 20), 0.30)
    is_hidden = tools["tracking_benchmark"].hidden
    assert is_hidden(depth, (10, 10), 0.30) is False and is_hidden(depth, (0, 10), 0.30) is None
    depth[9:12, 10:12] = 0.05
    assert is_hidden(depth, (10, 10), 0.30) is True
    assert is_hidden(np.full((20, 20), 0.9), (10, 10), 0.30) is False  # past the branch, not in front of it


def test_the_split_is_by_spur_and_even_within_each_class(tools):
    score = tools["score_tracking_benchmark"]
    classes = {f"s{k}": ("kept", "lost")[k % 2] for k in range(20)} | {score.TRIED[0]: "kept"}
    halves = score.split_spurs(classes)
    assert halves == score.split_spurs(dict(reversed(classes.items()))) and halves[score.TRIED[0]] == "development"
    for kind in ("kept", "lost"):
        assert sum(halves[f"s{k}"] == "held_out" for k in range(20) if classes[f"s{k}"] == kind) == 5


def rows_with(**trackers):
    """One spur per position: . fine, x a false stop, h refused while hidden, w wrong, o accepted while hidden."""
    rows = []
    for index in range(len(trackers["reference"])):
        row = {"run": f"b/r{index}", "spur": f"s{index}", "trackers": {}}
        for name, marks in trackers.items():
            mark = marks[index]
            row["trackers"][name] = {
                "refused": {"hidden": mark == "h"} if mark in "xh" else None,
                "wrong": int(mark == "w"),
                "hidden": int(mark == "o"),
                "largest_error_m": 0.002,
            }
        rows.append(row)
    return rows


def test_the_rule_wants_fewer_stops_and_nothing_new_lost_or_wrong(tools, monkeypatch):
    score = tools["score_tracking_benchmark"]
    monkeypatch.setitem(score.PARTS, "points", ("a", "b", "c", "d", "e"))
    rows = rows_with(reference="xxxh.", a="..xhx", b=".xxh.", c="...o.", d="..wh.", e="..xh.")
    found = score.choose(rows, "points")
    assert [row["qualifies"] for row in found["table"]] == [False, True, False, False, True]
    assert found["chosen"] == "e" and found["table"][4]["recovered"] == ["s0", "s1"]
    assert score.choose(rows_with(reference="..", a="..", b="..", c="..", d="..", e=".."), "points")["chosen"] is None


def test_round_2_counts_a_run_as_good_only_if_the_tracker_was_right(tools):
    score = tools["score_tracking_benchmark"]
    #      stop, wrong, stop when hidden, accepted hidden, fine
    rows = rows_with(reference="xwho.", a=".....", b="..hh.", c="ww...", d="xwhoo")
    a, b, c, d = (score.compare_good(rows, name) for name in "abcd")
    assert (a["good_reference"], a["good"]) == (2, 5) and a["better"] == ["s0", "s1", "s3"] and a["worse"] == []
    assert a["sign_test_p"] == 1 / 8 and a["qualifies"] and not a["confirmed"]
    assert b["qualifies"] and c["more_wrong"] == ["s0"] and not c["qualifies"]
    assert d["good"] == 1 and d["worse"] == ["s4"] and not d["qualifies"]
    assert score.choose_good(rows, ("b", "c", "d"))["chosen"] == "b"
    six = score.compare_good(rows_with(reference="xxxxxx.", a="......x"), "a")
    assert six["sign_test_p"] == pytest.approx(8 / 128) and not six["confirmed"]
    assert score.compare_good(rows_with(reference="xxxxx..", a="......."), "a")["confirmed"]
    same = score.compare_good(rows_with(reference="..", a=".."), "a")
    assert same["sign_test_p"] == 1 and not same["qualifies"]


def test_repeats_of_a_spur_count_once(tools):
    score = tools["score_tracking_benchmark"]
    rows = rows_with(reference="xx.", a="x..")
    rows[1]["spur"] = "s0"
    assert score.by_spur(rows, "a")["s0"]["false_stop"] == 0.5
    assert score.compare(rows, "a")["false_stop"] == 0.5 and score.compare(rows, "a")["spurs"] == 2


def test_a_missing_or_doubled_run_is_refused(tools, tmp_path):
    score = tools["score_tracking_benchmark"]
    path = tmp_path / "part.json"
    path.write_text(json.dumps({"source_sha256": {}, "rows": [{"run": "b/r0"}]}))
    assert score.read_rows([path], ["b/r0"])[1] == []
    with pytest.raises(ValueError, match="missing"):
        score.read_rows([path], ["b/r0", "b/r1"])
    with pytest.raises(ValueError, match="twice"):
        score.read_rows([path, path], ["b/r0"])


def test_the_truth_is_the_seeds_point_seen_from_every_camera():
    moved = np.eye(4)
    moved[:3, 3] = [0.02, 0.0, 0.05]
    point = backproject([[130, 70]], [0.30], CAMERA, np.eye(4))
    pixel, z = project(point, CAMERA, moved)
    assert backproject(pixel, z, CAMERA, moved)[0] == pytest.approx(point[0])
