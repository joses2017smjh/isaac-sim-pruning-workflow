"""The distance to a jaw, and what the summary counts, on made-up numbers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "source/isaaclab_pruning"), str(ROOT / "tools")]

import measure_jaw_clearance as jaws  # noqa: E402


def test_the_distance_to_a_box_is_exact_outside_and_negative_inside():
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    box = (np.array([1.0, 2.0, 3.0]), turn, np.array([0.003, 0.0125, 0.015]))
    inside, beside, corner = [0.0, 0.0, 0.0], [0.008, 0.0, 0.0], [0.006, 0.0165, 0.015]
    points = np.array([inside, beside, corner]) @ turn.T + box[0]
    np.testing.assert_allclose(jaws.gap_to_box(points, box), [-0.003, 0.005, 0.005], atol=1e-12)


def test_what_stands_there_is_told_from_the_mesh_and_the_shoot():
    pieces = {"tree1_10": ("tree1_7",), "tree1_20": ("tree1_9",)}
    assert jaws.kind("tree1_SPUR(non-target)", 10, "tree1_7", pieces) == jaws.SAME
    assert jaws.kind("tree1_SPUR(non-target)", 20, "tree1_7", pieces) == "another shoot"
    assert jaws.kind("tree1_BRANCH", 0, "tree1_7", pieces) == "branch or trunk"
    assert jaws.kind("Wire_3", 0, "tree1_7", pieces) == "wire or post"


def test_the_points_lie_on_the_other_meshes_and_only_nearby():
    class Orchard:
        nt_map = [1]
        square = np.array([[0.0, 0, 0], [0.1, 0, 0], [0.1, 0.1, 0], [0, 0.1, 0], [5, 5, 5], [5.1, 5, 5], [5, 5.1, 5]])
        faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6]])
        meshes = [None, ("tree0_BRANCH", square, faces, np.array([0, 0, 0, 0, 1, 1, 1]))]

    wood = jaws.Wood(Orchard(), np.zeros(3), "s", {})
    assert len(wood.points) == pytest.approx(0.1 * 0.1 / jaws.SAMPLE_M**2, rel=0.02)
    assert np.abs(wood.points[:, 2]).max() == 0 and set(wood.kinds) == {"branch or trunk"}
    box = (np.array([0.05, 0.05, 0.02]), np.eye(3), np.array([0.003, 0.0125, 0.015]))
    assert wood.clearance([box])["branch or trunk"] == pytest.approx(0.005, abs=1e-6)


def test_overlap_with_the_own_shoot_counts_but_not_against_a_larger_jaw():
    run = {"spur": "a", "way_in": {jaws.SAME: 5.0, "another shoot": 12.0}, "closing": {jaws.SAME: -2.0}}
    clear = {"spur": "b", "way_in": {"wire or post": -0.5}, "closing": {}}
    spurs = [
        {"shoot": "s1", "poses": [{jaws.SAME: -4.0, "another shoot": 6.0}, {"another shoot": 22.0}]},
        {"shoot": "s2", "poses": [{"branch or trunk": -3.0}]},
    ]
    found = json.loads(json.dumps(jaws.summary([run, clear], spurs)))
    assert found["runs_with_overlap"] == 1 and found["spurs_in_runs"]["a"]["overlapped"] == [jaws.SAME]
    assert found["spurs_in_runs"]["a"]["least_to_other_wood_mm"] == 12.0
    larger = found["planned"]["clear_of_other_wood_if_the_jaws_were_larger_by_mm"]
    assert larger["first_pose"] == {"0": 1, "5": 1, "10": 0, "20": 0, "30": 0}
    assert larger["best_of_the_poses"] == {"0": 1, "5": 1, "10": 1, "20": 1, "30": 0}
    assert found["planned"]["in_the_way_at_the_first_pose"] == {"branch or trunk": 1, jaws.SAME: 1}


def test_the_recorded_result_repeats_from_its_own_rows():
    path = ROOT / "docs/evidence/jaw_clearance_2026-12-28.json"
    if not path.is_file():
        pytest.skip("not measured yet")
    document = json.loads(path.read_text())
    assert json.loads(json.dumps(jaws.summary(document["runs"], document["spurs"]))) == document["summary"]


def test_on_8175_the_jaw_reading_takes_another_shoot_for_the_spur():
    """The page says so, because an earlier version of it said that the gap was free there."""
    rows = json.loads((ROOT / "docs/evidence/jaw_clearance_8175_beams_2026-12-29.json").read_text())["rows"]
    assert len({row["run"] for row in rows}) == 2 and all(row["accepted"] for row in rows)
    for row in rows:
        other = [beam for beam in row["beams"] if beam["on"] not in ("the spur", row["own_shoot"])]
        assert [beam["read_as"] for beam in other] == ["spur"]
        assert row["closure"] == 0 or jaws.overlapped(row["jaws_mm"]) == ["another shoot"]
