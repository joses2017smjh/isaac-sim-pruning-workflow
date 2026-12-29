"""The script that remembers its range points and lays a line through them."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source/isaaclab_pruning"))

from isaaclab_pruning.baselines.range_memory import corrected, nearest_line  # noqa: E402

TRUE = np.array([0.4, 0.5, 1.2])
WAY = np.array([0.1, 0.9, 0.4]) / np.linalg.norm([0.1, 0.9, 0.4])


def seen(draw, count=80, place=TRUE, way=WAY, noise_m=0.003):
    return place + way * draw.uniform(-0.05, 0.05, (count, 1)) + draw.normal(0.0, noise_m, (count, 3))


def aside(place):
    return np.linalg.norm(np.cross(place - TRUE, WAY))


@pytest.mark.parametrize("seed", range(5))
def test_the_told_place_is_moved_onto_the_branch_and_not_along_it(seed):
    draw = np.random.default_rng(seed)
    told = TRUE + draw.normal(0.0, 0.012, 3)
    place = corrected(seen(draw), told)
    assert aside(place) < 0.004
    assert (place - told) @ WAY == pytest.approx(0.0, abs=0.003)


def test_a_thicker_branch_further_off_does_not_win():
    draw = np.random.default_rng(1)
    other = seen(draw, 160, TRUE + np.array([0.045, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    assert aside(corrected(np.concatenate([other, seen(draw)]), TRUE + np.array([0.0, 0.004, -0.006]))) < 0.005


def test_with_nothing_seen_the_map_is_all_there_is():
    told = TRUE + 0.01
    np.testing.assert_array_equal(corrected(np.zeros((0, 3)), told), told)
    np.testing.assert_array_equal(corrected(seen(np.random.default_rng(0)) + 0.5, told), told)
    np.testing.assert_array_equal(corrected(np.repeat(TRUE[None], 30, axis=0), told), told)  # one spot has no direction


def test_the_same_points_give_the_same_line():
    points = seen(np.random.default_rng(3))
    assert all(np.array_equal(a, b) for a, b in zip(nearest_line(points, TRUE), nearest_line(points, TRUE)))
