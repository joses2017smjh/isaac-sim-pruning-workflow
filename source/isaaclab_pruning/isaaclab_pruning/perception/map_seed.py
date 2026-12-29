"""The pixel to follow, the direction of the wood there and its radius: from a map point and one depth picture.

The closed loop takes three things from the simulator's truth: the pixel to follow, the branch axis and the branch
radius. A robot in an orchard has a map instead, made from an earlier scan, and that map is off by some millimetres.
This turns such a point into the three. It is plain geometry with nothing learned:

1. take the measured surface point nearest to the map point;
2. take the surface around it that hangs together in the picture, up to ``reach_m`` away;
3. the line through those points is the axis, and half of their width across the view is the radius;
4. wood too thick for the jaw is not what the map meant: leave it out and take the next nearest surface.

It does not decide where to cut. The pixel lies on the wood nearest to the map point, so an error of the map along the
shoot stays in it. The radius comes from the visible half of the surface and is a little too small.

Everything is in the camera's optical frame (x right, y down, z forward), in metres. The orchard's shoots are known to
the scorer only.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class MapSeedConfig:
    reach_m: float = 0.035
    #: No surface this close to the map point: refuse.
    max_gap_m: float = 0.060
    #: The jaw takes up to 12 mm (``max_branch_radius_m``). The measured radius comes out too small, so 3 mm less.
    max_radius_m: float = 0.009
    min_points: int = 12
    #: Width over length of the piece of surface. Rounder than this has no direction to speak of.
    max_roundness: float = 0.7
    tries: int = 6


def surface_points(depth_m, camera_matrix):
    """The point under every pixel, with NaN where there is no depth."""
    depth = np.asarray(depth_m, float)
    depth = depth.reshape(depth.shape[:2])
    k = np.asarray(camera_matrix, float)
    v, u = np.mgrid[0 : depth.shape[0], 0 : depth.shape[1]]
    z = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan)
    return np.stack([(u - k[0, 2]) * z / k[0, 0], (v - k[1, 2]) * z / k[1, 1], z], -1)


def patch_around(points, pixel_xy, reach_m):
    """The pixels within ``reach_m`` of the point under ``pixel_xy`` that hang together with it in the picture."""
    x, y = pixel_xy
    with np.errstate(invalid="ignore"):
        near = np.linalg.norm(points - points[y, x], axis=-1) <= reach_m
    _, parts = cv2.connectedComponents(near.astype(np.uint8), connectivity=8)
    return parts == parts[y, x]


def line_through(patch_points):
    """``(axis, radius, roundness)`` of a piece of surface: its longest direction and half its width across the view."""
    centre = patch_points.mean(0)
    _, size, directions = np.linalg.svd(patch_points - centre, full_matrices=False)
    axis = directions[0]
    side = np.cross(axis, centre / np.linalg.norm(centre))
    length = np.linalg.norm(side)
    if length < 1e-6:  # seen exactly end-on
        return axis, float("nan"), 1.0
    low, high = np.percentile((patch_points - centre) @ (side / length), [2, 98])
    return axis, float(high - low) / 2, float(size[1] / size[0])


def seed_from_map(depth_m, camera_matrix, map_point, config=None):
    """``{"pixel_xy", "point", "axis", "radius_m", "gap_m", "passed_over"}``, or ``{"refused": why}``."""
    cfg = config or MapSeedConfig()
    points = surface_points(depth_m, camera_matrix)
    gaps = np.linalg.norm(points - np.asarray(map_point, float), axis=-1)
    gaps[~np.isfinite(gaps)] = np.inf
    why = "no surface near the map point"
    for passed_over in range(cfg.tries):
        y, x = np.unravel_index(int(np.argmin(gaps)), gaps.shape)
        gap = float(gaps[y, x])
        if not gap <= cfg.max_gap_m:
            break
        patch = patch_around(points, (x, y), cfg.reach_m)
        gaps[patch] = np.inf
        if patch.sum() < cfg.min_points:
            why = "too few points on the surface near the map point"
            continue
        axis, radius, roundness = line_through(points[patch])
        if not radius <= cfg.max_radius_m:
            why = "the wood near the map point is too thick for the jaw"
            continue
        if roundness > cfg.max_roundness:
            why = "the surface near the map point has no clear direction"
            continue
        return {
            "pixel_xy": (int(x), int(y)),
            "point": points[y, x],
            "axis": axis,
            "radius_m": radius,
            "roundness": roundness,
            "gap_m": gap,
            "passed_over": passed_over,
        }
    return {"refused": why}
