"""Pieces of a shoot, joined by their ends, and what counting whole shoots does to a verdict."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tool():
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        yield importlib.import_module("audit_spur_pieces")
    finally:
        sys.path.remove(str(ROOT / "tools"))


def cylinder(start, end, radius=0.003):
    """The two rings of a cylinder, as the orchard's mesh has them."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    axis = (end - start) / np.linalg.norm(end - start)
    side = np.cross(axis, [0.3, 0.5, 0.8])
    side /= np.linalg.norm(side)
    turns = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    ring = radius * (np.cos(turns)[:, None] * side + np.sin(turns)[:, None] * np.cross(axis, side))
    return np.r_[start + ring, end + ring]


@pytest.fixture
def pieces(tool):
    return {
        ("tree0", 60): tool.piece(cylinder([0.05, 0, 0], [0.10, 0, 0])),
        ("tree0", 0): tool.piece(cylinder([0, 0, 0], [0.05, 0, 0])),
        ("tree0", 120): tool.piece(cylinder([0.10, 0, 0], [0.13, 0.04, 0])),
        ("tree0", 180): tool.piece(cylinder([0, 0.5, 0], [0.05, 0.5, 0])),
        ("tree0", 240): tool.piece(cylinder([0.06, 0.5, 0], [0.11, 0.5, 0])),
    }


def test_pieces_that_touch_are_one_shoot_and_a_gap_of_10_mm_is_not(tool, pieces):
    assert pieces[("tree0", 0)]["length_m"] == pytest.approx(0.05)
    shoot = tool.shoots(pieces)
    assert {name[1]: head[1] for name, head in shoot.items()} == {0: 0, 60: 0, 120: 0, 180: 180, 240: 240}
    gaps = tool.gaps_m(pieces)
    assert gaps[("tree0", 60)] == pytest.approx([0.0, 0.0], abs=1e-9)
    assert gaps[("tree0", 180)][0] == pytest.approx(0.01)


def test_a_wrong_map_point_finds_the_wrong_piece_of_the_right_shoot(tool, pieces):
    near, *_, far = tool.map_error([(pieces, tool.shoots(pieces))])
    assert near["right_piece"] > 0.99 and near["right_shoot"] == pytest.approx(1.0)
    assert far["right_piece"] < far["right_shoot"]
    # 180 and 240 are shoots of one piece: there the two shares are the same, whatever the names look like.
    alone = {name: pieces[name] for name in (("tree0", 180), ("tree0", 240))}
    for row in tool.map_error([(alone, tool.shoots(alone))]):
        assert row["right_piece"] == row["right_shoot"]


def result(good):
    return {"wrong": 0 if good else 3, "hidden": 0, "refused": None, "largest_error_m": 0.002 if good else 0.02}


def test_two_targets_on_one_shoot_count_once_and_seen_shoots_can_be_left_out(tool):
    def name(number):
        return f"tree0_SPUR_component_{number}"

    rows = [
        {"run": f"r{n}", "spur": name(n), "trackers": {"mine": result(True), "reference": result(n == 180)}}
        for n in (0, 60, 180, 240)
    ]
    split = {
        "runs": {"held_out": [row["run"] for row in rows]},
        "spurs": {**{name(n): {"half": "held_out"} for n in (0, 60, 180, 240)}, name(300): {"half": "development"}},
    }
    shoot_of = {"tree0_0": "tree0_0", "tree0_60": "tree0_0", "tree0_180": "tree0_180", "tree0_240": "tree0_240",
                "tree0_300": "tree0_240"}  # fmt: skip
    document = {"sets": {"held_out": {"tracker": "mine"}}, "rows": rows}
    found = tool.tracking_again(document, split, shoot_of)
    assert [found[k]["spurs"] for k in found] == [4, 3, 2]
    assert [found[k]["better"] for k in found] == [3, 2, 1]
    shares = {name(n): {"wrong_accepted": n / 1000, "right_kept": 1.0} for n in (0, 60, 180, 240)}
    again = tool.jaw_rule_again({"by_spur": shares}, split, shoot_of)
    assert again["whole_shoots"]["wrong_accepted"] == pytest.approx((0.03 + 0.18 + 0.24) / 3)
    assert again["whole_shoots_without_a_development_target"]["shoots"] == 2
