"""What a real wrist camera gets wrong and the simulator does not: depth noise, missing depth, calibration.

The simulator gives exact depth in every pixel and the exact camera pose. Three named levels take that away.

depth noise        The usual model of a stereo camera: the error of a disparity is constant, so the error of a depth z
                   is z^2 * s / (f * b). ``s`` is the subpixel error, ``b`` the distance between the two imagers. For
                   the D435 Intel's tuning guide names b = 50 mm, s = 0.08 in its example and less than 0.1 for a camera
                   that is calibrated well. The noise is smooth over a few pixels, because a stereo matcher compares
                   windows.
occlusion          A pixel that the second imager cannot see has no depth. That follows from the geometry: a strip
                   beside every near object, f * b * (1/z_near - 1/z_far) wide.
missing on wood    Stereo loses thin things. No data sheet gives a number, so the shares here are assumptions: square
                   blocks on everything nearer than ``NEAR_M`` go missing, new ones in every image.
calibration        The camera sits a little beside and turned from where the robot believes, the same through a run. The
                   published hand-eye errors found are 0.4 to 0.9 mm and 0.27 degrees, about level 1. Focal length and
                   principal point are off as well.

Level 1 is what a well set up camera should give. Levels 2 and 3 are worse on purpose. None of this was measured on this
robot's camera (that is milestone P5.1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

BASELINE_M = 0.050
SMOOTH_PX = 2.0
BLOCK_PX = 4
#: The wood in front of the camera. The next surface behind it is the ground or another tree, farther away.
NEAR_M = 0.8
#: A pixel without depth, as the drivers of such cameras give it.
NO_DEPTH = 0.0


@dataclass(frozen=True)
class DepthErrors:
    """``occlusion`` is what the second imager cannot see; ``missing_share`` of the near blocks goes missing besides."""

    subpixel_px: float = 0.0
    occlusion: bool = False
    missing_share: float = 0.0


@dataclass(frozen=True)
class CalibrationErrors:
    shift_m: float
    turn_deg: float
    focal_share: float
    centre_px: float


NOISE_LEVELS = {1: DepthErrors(0.08), 2: DepthErrors(0.16), 3: DepthErrors(0.32)}
HOLE_LEVELS = {1: DepthErrors(0.0, True), 2: DepthErrors(0.0, True, 0.02), 3: DepthErrors(0.0, True, 0.10)}
CALIBRATION_LEVELS = {
    1: CalibrationErrors(0.001, 0.25, 0.002, 0.5),
    2: CalibrationErrors(0.002, 0.50, 0.005, 1.0),
    3: CalibrationErrors(0.005, 1.00, 0.010, 2.0),
}


def depth_sigma_m(depth_m, focal_px, subpixel_px, baseline_m=BASELINE_M):
    """The standard deviation of a stereo depth."""
    return np.square(depth_m) * subpixel_px / (focal_px * baseline_m)


def occluded(depth_m, focal_px, baseline_m=BASELINE_M):
    """The pixels of the first imager that the second one cannot see, because something nearer is in the way."""
    depth = np.asarray(depth_m, float)
    disparity = np.where(np.isfinite(depth) & (depth > 0), focal_px * baseline_m / np.where(depth > 0, depth, 1.0), 0.0)
    rows, columns = np.indices(depth.shape)
    lands_on = np.rint(columns - disparity).astype(int)
    inside = lands_on >= 0
    # What the second imager sees in each of its pixels is the nearest thing that lands there.
    nearest = np.zeros(depth.shape)
    np.maximum.at(nearest, (rows[inside], lands_on[inside]), disparity[inside])
    out = np.zeros(depth.shape, bool)
    out[inside] = nearest[rows[inside], lands_on[inside]] > disparity[inside] + 1.0
    return out


def smooth_noise(shape, rng, smooth_px=SMOOTH_PX):
    """Normal noise with a standard deviation of 1, alike over a few pixels."""
    kernel = cv2.getGaussianKernel(int(6 * smooth_px) | 1, smooth_px)
    noise = cv2.sepFilter2D(rng.standard_normal(shape), cv2.CV_64F, kernel, kernel, borderType=cv2.BORDER_REFLECT)
    return noise / float(np.sum(np.square(kernel)))


def noisy_depth(depth_m, focal_px, errors, rng):
    """The depth image such a camera would give. The input is not changed, and its shape and type are kept."""
    given = np.asarray(depth_m)
    depth = given.reshape(given.shape[:2]).astype(float)
    known = np.isfinite(depth) & (depth > 0)
    sigma = depth_sigma_m(np.where(known, depth, 0.0), focal_px, errors.subpixel_px)
    out = np.where(known, depth + sigma * smooth_noise(depth.shape, rng), depth)
    lost = known & occluded(depth, focal_px) if errors.occlusion else np.zeros_like(known)
    if errors.missing_share:
        blocks = rng.random([math.ceil(side / BLOCK_PX) for side in depth.shape]) < errors.missing_share
        blocks = blocks.repeat(BLOCK_PX, 0).repeat(BLOCK_PX, 1)[: depth.shape[0], : depth.shape[1]]
        lost |= known & blocks & (depth < NEAR_M)
    out[lost] = NO_DEPTH
    return out.astype(given.dtype).reshape(given.shape)


def turned(axis, angle_rad):
    """The rotation about a unit axis (Rodrigues)."""
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle_rad) * cross + (1 - math.cos(angle_rad)) * cross @ cross


def wrong_calibration(camera_matrix, errors, rng):
    """(camera matrix, transform) the robot believes. The sizes are those of the level, the directions are drawn.

    The believed pose of the camera is ``true pose @ transform``."""

    def direction(size):
        while True:
            vector = rng.standard_normal(size)
            length = np.linalg.norm(vector)
            if length > 1e-6:
                return vector / length

    believed = np.array(camera_matrix, float)
    believed[[0, 1], [0, 1]] *= 1 + errors.focal_share * rng.choice([-1.0, 1.0])
    believed[:2, 2] += errors.centre_px * direction(2)
    transform = np.eye(4)
    transform[:3, :3] = turned(direction(3), math.radians(errors.turn_deg))
    transform[:3, 3] = errors.shift_m * direction(3)
    return believed, transform
