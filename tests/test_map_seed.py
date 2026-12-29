"""Seed, axis and radius from a map point and one depth picture, on drawn cylinders."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "source/isaaclab_pruning")]

from isaaclab_pruning.perception.map_seed import MapSeedConfig, seed_from_map  # noqa: E402

CAMERA = np.array([[320.0, 0, 160], [0, 320.0, 120], [0, 0, 1]])
SHAPE = (240, 320)


def draw(*cylinders):
    """A depth picture of cylinders, each ``(point, axis, radius, half_length)``."""
    v, u = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]
    ray = np.stack([(u - 160) / 320.0, (v - 120) / 320.0, np.ones(SHAPE)], -1)
    depth = np.full(SHAPE, np.inf)
    for point, axis, radius, half in cylinders:
        point, axis = np.asarray(point, float), np.asarray(axis, float) / np.linalg.norm(axis)
        across = ray - (ray @ axis)[..., None] * axis
        offset = -point + (point @ axis) * axis
        a, b, c = (across**2).sum(-1), (across @ offset), offset @ offset - radius**2
        inside = b * b - a * c
        z = np.where(inside >= 0, (-b - np.sqrt(np.maximum(inside, 0))) / a, np.inf)
        along = np.where(np.isfinite(z), (np.where(np.isfinite(z), z, 0)[..., None] * ray - point) @ axis, np.inf)
        depth = np.minimum(depth, np.where(np.abs(along) <= half, z, np.inf))
    return np.where(np.isfinite(depth), depth, 0.0)


def degrees(a, b):
    return np.degrees(np.arccos(min(1.0, abs(float(np.dot(a, b)) / np.linalg.norm(a) / np.linalg.norm(b)))))


def test_a_shoot_gives_its_pixel_direction_and_radius():
    axis = np.array([0.3, 1.0, 0.2])
    found = seed_from_map(draw(((0, 0, 0.4), axis, 0.005, 0.10)), CAMERA, (0.012, 0.0, 0.41))
    assert degrees(found["axis"], axis) < 4
    assert found["radius_m"] == pytest.approx(0.005, abs=0.001)
    x, y = found["pixel_xy"]
    assert found["point"][:2] == pytest.approx(
        [(x - 160) * found["point"][2] / 320, (y - 120) * found["point"][2] / 320]
    )
    assert found["passed_over"] == 0


def test_a_thick_branch_nearer_to_the_map_point_is_passed_over():
    trunk = ((-0.05, 0, 0.40), (0, 1, 0), 0.025, 0.2)
    shoot = ((0.03, 0, 0.40), (0, 1, 0), 0.004, 0.1)
    picture = draw(trunk, shoot)
    point = (-0.005, 0, 0.385)
    plain = seed_from_map(picture, CAMERA, point, MapSeedConfig(max_radius_m=np.inf, max_roundness=np.inf, tries=1))
    assert plain["point"][0] < 0
    found = seed_from_map(picture, CAMERA, point)
    assert found["point"][0] > 0.02
    assert found["passed_over"] >= 1


@pytest.mark.parametrize(
    "picture, point, why",
    [
        (np.zeros(SHAPE), (0, 0, 0.4), "no surface"),
        (draw(((0, 0, 0.4), (0, 1, 0), 0.005, 0.1)), (0.2, 0, 0.4), "no surface"),
        (draw(((0, 0, 0.4), (0, 1, 0), 0.030, 0.3)), (0, 0, 0.37), "too thick"),
    ],
)
def test_it_says_why_it_refuses(picture, point, why):
    assert why in seed_from_map(picture, CAMERA, point)["refused"]


def test_missing_pixels_are_not_surface():
    picture = draw(((0, 0, 0.4), (0, 1, 0), 0.005, 0.1))
    picture[110:130] = np.nan
    found = seed_from_map(picture, CAMERA, (0, 0, 0.4))
    assert not 110 <= found["pixel_xy"][1] < 130
    assert np.isfinite(found["point"]).all()


def test_the_given_picture_is_not_changed():
    picture = draw(((0, 0, 0.4), (0, 1, 0), 0.005, 0.1))
    before = picture.copy()
    seed_from_map(picture, CAMERA, (0, 0, 0.4))
    assert (picture == before).all()
