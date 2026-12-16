"""A learned seed: find the cut point in one wrist image instead of projecting the known target point.

The scripted demo is told once where the target is: the recorder projects the known target point into the wrist
camera and hands that pixel to the tracker (hpc/inner/render_pruning_workflow.py, "Known selected component
projected once"). This module holds what a learned replacement needs: a small network that reads the wrist RGB-D
image and returns a heatmap whose peak is the seed pixel, the label and decoding around it, two baselines that
learn nothing, and the test of whether a seed lands on the target.

It is tested offline only (docs/EVAL_PROTOCOL_BRANCH_FINDER_2026-12-16.md). Nothing in the recorder or the
controller uses it. The robot is still placed with the known map, so the target is near the same part of the image
in every recording: the network replaces the projection, not the map.

Everything except ``build_model`` is numpy. ``build_model`` imports torch when it is called.
"""

from __future__ import annotations

import numpy as np

#: Width and height of the wrist image the recordings use.
IMAGE_WH = (480, 320)
#: Standard deviation of the label's Gaussian, in pixels. A recorded spur is about 10 px wide in the first view.
LABEL_SIGMA_PX = 2.5
#: A seed counts as on the target when the surface under it is this close to the surface under the oracle seed:
#: 8 mm, the size of the gate's mouth tolerance.
HIT_TOLERANCE_M = 0.008
#: Depth beyond this is clipped before it reaches the network, in metres.
DEPTH_CLIP_M = 2.0


def project_point(camera_matrix, camera_position_w, world_from_optical, point_w):
    """Pixel ``(x, y)`` and optical depth of a world point, as the recorder projects its seed."""
    optical = np.asarray(world_from_optical, float).T @ (
        np.asarray(point_w, float) - np.asarray(camera_position_w, float)
    )
    projected = np.asarray(camera_matrix, float) @ optical
    if not np.isfinite(projected).all() or projected[2] <= 0.0:
        return None, float(optical[2])
    return projected[:2] / projected[2], float(optical[2])


def depth_at(depth, pixel_xy):
    """Depth under a pixel, read the way the recorder's seed check reads it: the rounded pixel, no window."""
    array = np.asarray(depth)
    pixel = np.asarray(pixel_xy, float)
    if array.ndim != 2 or pixel.shape != (2,) or not np.isfinite(pixel).all():
        return None
    x, y = np.rint(pixel).astype(int)
    if not (0 <= x < array.shape[1] and 0 <= y < array.shape[0]):
        return None
    z = float(array[y, x])
    return z if np.isfinite(z) and z > 0.0 else None


def back_project(camera_matrix, pixel_xy, z):
    """The optical-frame point at depth ``z`` under a pixel."""
    k = np.asarray(camera_matrix, float)
    x, y = (float(v) for v in pixel_xy)
    return np.array([(x - k[0, 2]) * z / k[0, 0], (y - k[1, 2]) * z / k[1, 1], z])


def seed_hit(depth, camera_matrix, predicted_xy, oracle_xy, tolerance_m=HIT_TOLERANCE_M):
    """Whether a predicted seed lands where the oracle seed does, measured on the surface, not in the image.

    Both pixels are lifted to 3-D with the recorded depth. A seed that is a few pixels off but on the same spur is
    a hit; a seed one pixel off the spur's edge lands on the background and is a miss, as it would be for the
    tracker. ``reason`` says why a seed could not be judged."""
    out = {"hit": False, "error_px": None, "error_m": None, "reason": None}
    if predicted_xy is None or not np.isfinite(np.asarray(predicted_xy, float)).all():
        return {**out, "reason": "no_prediction"}
    out["error_px"] = float(np.linalg.norm(np.asarray(predicted_xy, float) - np.asarray(oracle_xy, float)))
    oracle_z = depth_at(depth, oracle_xy)
    if oracle_z is None:
        return {**out, "reason": "no_depth_under_the_oracle_seed"}
    predicted_z = depth_at(depth, predicted_xy)
    if predicted_z is None:
        return {**out, "reason": "no_depth_under_the_predicted_seed"}
    error = float(
        np.linalg.norm(
            back_project(camera_matrix, predicted_xy, predicted_z) - back_project(camera_matrix, oracle_xy, oracle_z)
        )
    )
    return {**out, "hit": bool(error <= tolerance_m), "error_m": error}


def heatmap_label(pixel_xy, image_wh=IMAGE_WH, sigma_px=LABEL_SIGMA_PX):
    """A ``(height, width)`` Gaussian with peak 1 at the label pixel."""
    width, height = image_wh
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    x, y = (float(v) for v in pixel_xy)
    return np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2.0 * sigma_px**2)).astype(np.float32)


def decode_heatmap(heatmap):
    """``(pixel_xy, peak)``: the arg-max of a heatmap, refined to the centroid of the 3 by 3 patch around it."""
    array = np.asarray(heatmap, float)
    if array.ndim != 2 or not np.isfinite(array).any():
        return None, 0.0
    y, x = np.unravel_index(int(np.nanargmax(array)), array.shape)
    y0, y1, x0, x1 = max(y - 1, 0), min(y + 2, array.shape[0]), max(x - 1, 0), min(x + 2, array.shape[1])
    patch = np.clip(np.nan_to_num(array[y0:y1, x0:x1]), 0.0, None)
    total = float(patch.sum())
    if total <= 0.0:
        return np.array([float(x), float(y)]), float(array[y, x])
    ys, xs = np.mgrid[y0:y1, x0:x1]
    return np.array([float((xs * patch).sum() / total), float((ys * patch).sum() / total)]), float(array[y, x])


def network_input(rgb, depth):
    """``(4, height, width)`` float32: RGB in [0, 1] and depth clipped to DEPTH_CLIP_M and scaled to [0, 1].

    A pixel with no usable depth is given the clip value, the same as anything far away."""
    colour = np.asarray(rgb, np.float32)[..., :3] / 255.0
    z = np.asarray(depth, np.float32)
    z = np.where(np.isfinite(z) & (z > 0.0), np.minimum(z, DEPTH_CLIP_M), DEPTH_CLIP_M) / DEPTH_CLIP_M
    return np.concatenate([colour.transpose(2, 0, 1), z[None]], axis=0).astype(np.float32)


def constant_pixel(training_pixels):
    """Baseline that looks at nothing: the mean seed pixel of the training recordings."""
    pixels = np.asarray(training_pixels, float)
    if pixels.ndim != 2 or pixels.shape[1] != 2 or len(pixels) == 0:
        raise ValueError("training_pixels must be a non-empty list of (x, y)")
    return pixels.mean(axis=0)


def nearest_depth_pixel(depth, centre_xy, half_window_xy):
    """Baseline that learns only a window: the nearest surface inside a box around the expected pixel.

    Returns the pixel of the smallest usable depth in the box, or None when the box holds none. Ties go to the
    pixel closest to the centre."""
    array = np.asarray(depth, float)
    cx, cy = (float(v) for v in centre_xy)
    hx, hy = (float(v) for v in half_window_xy)
    x0, x1 = int(max(np.floor(cx - hx), 0)), int(min(np.ceil(cx + hx) + 1, array.shape[1]))
    y0, y1 = int(max(np.floor(cy - hy), 0)), int(min(np.ceil(cy + hy) + 1, array.shape[0]))
    if x0 >= x1 or y0 >= y1:
        return None
    box = array[y0:y1, x0:x1]
    usable = np.isfinite(box) & (box > 0.0)
    if not usable.any():
        return None
    ys, xs = np.mgrid[y0:y1, x0:x1]
    nearest = np.where(usable, box, np.inf)
    candidates = nearest <= nearest.min() + 1.0e-6
    distance = np.where(candidates, (xs - cx) ** 2 + (ys - cy) ** 2, np.inf)
    index = np.unravel_index(int(np.argmin(distance)), distance.shape)
    return np.array([float(xs[index]), float(ys[index])])


def build_model(base_channels=24):
    """A small U-Net: four input channels (RGB-D), one output channel of heatmap logits at full resolution.

    Three down-samplings, so the input height and width must be multiples of 8 (320 by 480 is). About 1.1 million
    weights at the default width. Trained from scratch: no pretrained weights are used."""
    import torch
    from torch import nn

    def block(inputs, outputs):
        return nn.Sequential(
            nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
            nn.GroupNorm(4, outputs),
            nn.ReLU(inplace=True),
            nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
            nn.GroupNorm(4, outputs),
            nn.ReLU(inplace=True),
        )

    class BranchFinder(nn.Module):
        def __init__(self):
            super().__init__()
            c = base_channels
            self.down1, self.down2, self.down3, self.bottom = (
                block(4, c),
                block(c, 2 * c),
                block(2 * c, 4 * c),
                block(4 * c, 8 * c),
            )
            self.up3, self.up2, self.up1 = block(12 * c, 4 * c), block(6 * c, 2 * c), block(3 * c, c)
            self.pool = nn.MaxPool2d(2)
            self.head = nn.Conv2d(c, 1, 1)
            # Start from "no target anywhere", as focal-loss detectors do, so the first steps are not all negatives.
            nn.init.constant_(self.head.bias, -4.6)

        def forward(self, x):
            d1 = self.down1(x)
            d2 = self.down2(self.pool(d1))
            d3 = self.down3(self.pool(d2))
            bottom = self.bottom(self.pool(d3))

            def up(low, skip, layer):
                low = nn.functional.interpolate(low, size=skip.shape[-2:], mode="bilinear", align_corners=False)
                return layer(torch.cat([low, skip], dim=1))

            return self.head(up(up(up(bottom, d3, self.up3), d2, self.up2), d1, self.up1))

    return BranchFinder()
