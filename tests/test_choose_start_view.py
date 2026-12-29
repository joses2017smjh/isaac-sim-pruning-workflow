"""The turn around a target, and what the summary of the start-view study counts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "source/isaaclab_pruning"), str(ROOT / "tools")]
pytest.importorskip("cv2")

import choose_start_view as view  # noqa: E402


def test_the_least_turn_is_tried_first_and_the_home_pose_before_all():
    order = view.candidates()
    assert order[0] == (0, 0, 0.0) and order[1] == (0, 0, 0.08)
    turns = [np.hypot(turn, tilt) for turn, tilt, _ in order]
    assert turns == sorted(turns) and len(set(order)) == len(order) == 126


@pytest.mark.parametrize("turn, tilt, back", [(30, 0, 0.0), (-45, 15, 0.08), (0, -30, 0.0)])
def test_after_a_turn_the_target_is_at_the_same_place_in_front_of_the_tool(turn, tilt, back):
    target = np.array([0.25, 0.63, 0.82])
    rotation = view.about([0.2, 0.5, 0.1] / np.linalg.norm([0.2, 0.5, 0.1]), 40)
    position = np.array([0.45, 0.36, 0.75])
    moved, facing = view.turned((position, rotation), target, turn, tilt, back)
    assert np.linalg.norm(moved - target) == pytest.approx(np.linalg.norm(position - target) + back)
    before, after = rotation.T @ (target - position), facing.T @ (target - moved)
    np.testing.assert_allclose(after / np.linalg.norm(after), before / np.linalg.norm(before), atol=1e-12)
    np.testing.assert_allclose(facing.T @ facing, np.eye(3), atol=1e-12)


def test_a_tilt_goes_up_and_down_and_a_turn_stays_level():
    tool, target = (np.array([0.0, -0.4, 0.8]), np.eye(3)), np.array([0.0, 0.0, 0.8])
    assert view.turned(tool, target, 30, 0)[0][2] == pytest.approx(0.8)
    heights = [view.turned(tool, target, 0, tilt)[0][2] for tilt in (-30, 30)]
    assert sorted(heights) == pytest.approx([0.6, 1.0])


def draws(good, bad, room_mm=40.0, on="branch"):
    fine = {"room_mm": room_mm, "on": "right", "angle_deg": 3.0, "radius_error_mm": 0.0, "along_mm": 1.0}
    return [fine] * good + [{"room_mm": room_mm, "on": on}] * bad


def spur(name, shoot, home, chosen=None, home_room_mm=40.0, hidden=False):
    row = {"target": name, "shoot": shoot, "home_room_mm": home_room_mm, "home": home, "october": {"hidden": hidden}}
    if chosen:
        row.update(chosen=chosen, start={"turn_deg": 15, "tilt_deg": 0, "back_m": 0.0})
    return row


def test_a_spur_without_a_start_counts_as_not_good_and_every_shoot_counts_once():
    rows = [
        spur("a1", "a", draws(8, 0), draws(8, 0)),
        spur("a2", "a", draws(8, 0), None),
        spur("b1", "b", draws(0, 8), draws(8, 0), hidden=True),
    ]
    found = json.loads(json.dumps(view.summary(rows)))
    assert found["good_where_chosen"]["mean"] == pytest.approx(0.75)
    assert found["good_at_home"]["mean"] == pytest.approx(0.5)
    assert found["has_a_start"]["mean"] == pytest.approx(0.75)
    assert found["of_those_with_a_start"]["good_seed"]["mean"] == 1.0
    assert found["clear_at_home_but_hidden"]["spurs"] == 1
    assert found["clear_at_home_but_hidden"]["good_where_chosen"]["mean"] == 1.0
    assert found["turned_deg"] == {"0": 0, "15": 2, "30": 2, "45": 2, "75": 2}


def test_a_good_seed_from_an_arm_in_the_tree_is_not_a_good_start():
    inside = draws(8, 0, room_mm=-3.0)
    assert not any(view.good(row) for row in inside)
    found = view.summary([spur("a1", "a", inside, draws(6, 2), home_room_mm=-3.0)])
    assert found["good_at_home"]["mean"] == 0.0 and found["clear_at_home_but_hidden"]["spurs"] == 0
    assert found["of_those_with_a_start"]["wrong_wood"]["mean"] == pytest.approx(0.25)
    assert not found["statements"]["S4 wrong wood in at most 5%"]


def test_the_recorded_result_repeats_from_its_own_rows():
    path = ROOT / "docs/evidence/start_view_2026-12-28.json"
    if not path.is_file():
        pytest.skip("not run yet")
    document = json.loads(path.read_text())
    assert view.summary(document["rows"]) == document["summary"]
