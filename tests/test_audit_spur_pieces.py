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


def tube(nodes, radius, sides=12):
    """Cylinders end to end, meshed as in the orchard: points on the end rings only, and rings shared at the joints."""
    nodes = np.asarray(nodes, float)
    angle = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    vertices = np.concatenate([node + radius * np.c_[np.cos(angle), np.sin(angle), 0 * angle] for node in nodes])
    triangles = []
    for k in range(len(nodes) - 1):
        for i in range(sides):
            a, b = k * sides + i, k * sides + (i + 1) % sides
            triangles += [(a, b, a + sides), (b, a + sides, b + sides)]
    return vertices, np.array(triangles)


def test_a_bent_piece_is_as_thick_as_its_cylinders_and_not_as_its_bend(tool):
    straight = tool.shape(*tube([(0, 0, 0), (0, 0, 0.05)], 0.004))
    assert straight == {
        "cylinders": 1,
        "exported_radius_mm": 4.0,
        "thickest_cylinder_mm": 4.0,
        "most_turned_cylinder_deg": 0.0,
    }
    bent = tool.shape(*tube([(0, 0, 0), (0, 0, 0.05), (0.025, 0, 0.093)], 0.004))
    assert bent["cylinders"] == 2
    assert bent["thickest_cylinder_mm"] == 4.0
    assert bent["exported_radius_mm"] > 7
    assert 10 < bent["most_turned_cylinder_deg"] < 20


def test_components_are_renumbered(tool):
    one, two = tube([(0, 0, 0), (0, 0, 0.05)], 0.004), tube([(1, 0, 0), (1, 0, 0.05)], 0.006)
    vertices = np.concatenate([one[0], two[0]])
    triangles = np.concatenate([one[1], two[1] + len(one[0])])
    parts = tool.components(vertices, triangles, np.repeat([5, 2], len(one[0])))
    assert sorted(parts) == [0, len(one[0])]
    assert tool.shape(*parts[len(one[0])])["thickest_cylinder_mm"] == 6.0


def test_the_shape_audit_counts_runs_on_bent_targets(tool):
    row = {"cylinders": 1, "exported_radius_mm": 5.0, "thickest_cylinder_mm": 5.0}
    bent = {"cylinders": 2, "exported_radius_mm": 13.0, "thickest_cylinder_mm": 6.0}
    found = tool.shapes_audit({"a": row, "b": bent, "c": bent}, {"a": 4, "b": 3})
    assert (found["exported_as_too_thick_for_the_jaw"], found["of_those_thin_enough"]) == (2, 2)
    assert (found["recorded_targets_bent"], found["runs_on_bent_targets"]) == (1, 3)
    assert found["radius_too_large_by_mm_median_max"] == [7.0, 7.0]
