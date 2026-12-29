"""Repairs to the point tracker, each behind its own switch and all off by default.

``VisualServoTracker`` is unchanged and stays the default. ``RepairedTracker`` with a default ``RepairConfig`` gives
exactly its answers. Each switch replaces one step:

  motion_prior     the optical flow starts from where the camera's own motion says each point has gone, and the
                   tracked pixel moves by that prediction plus the median correction the flow measures. The camera pose
                   comes from the robot's joints, so a real robot has it too.
  lk_window_px     the side of the flow's matching window (15 in the default tracker)
  dense_points     points on a regular grid over the branch's own surface, where the default takes corners only
  depth_rule       "nearest_cluster": the depth is read from the nearest surface in a wider window, and the tracked
                   pixel has to lie on it. The default takes the whole 3 x 3 window and refuses a mixed one, which a
                   thin branch gives at its edge.
  pixel_centre     0.5: a pixel's ray goes through its centre, as in the renderer, the jaw's mask and the depth check.
                   The default tracker sends it through the pixel's corner, 0.26 to 0.59 mm per axis to the side.
  jaw_rule         "count_and_match": fewer visible patch elements are enough when those that are visible still match
  exclude_jaw_pixels  the robot's own jaw is never read as the branch's depth, and a tracked pixel that lies under it is
                   covered by the jaw, however much of the patch around it is visible. Without it the point can follow
                   the closing jaw and take the jaw's distance for the branch's.

Every other check of the default tracker stays: forward-backward error, coherent motion, appearance, the jump of the
target in the world, and confidence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .depth_appearance import backproject, project
from .visual_servo import VisualServoTracker, _points_in_mask


@dataclass(frozen=True)
class RepairConfig:
    motion_prior: bool = False
    lk_window_px: int = 15
    dense_points: bool = False
    dense_spacing_px: int = 4
    depth_rule: str = "window"
    cluster_radius_px: int = 2
    cluster_gap_m: float = 0.010
    pixel_centre: float = 0.0
    jaw_rule: str = "count"
    jaw_match_min_elements: int = 90
    jaw_match_min_correlation: float = 0.90
    exclude_jaw_pixels: bool = False

    def __post_init__(self):
        if self.depth_rule not in ("window", "nearest_cluster") or self.jaw_rule not in ("count", "count_and_match"):
            raise ValueError("unknown depth_rule or jaw_rule")
        if self.pixel_centre not in (0.0, 0.5):
            raise ValueError("pixel_centre is 0.0 (the default tracker's) or 0.5 (the renderer's)")
        if self.lk_window_px < 5 or self.lk_window_px % 2 == 0:
            raise ValueError("lk_window_px must be odd and at least 5")
        if self.cluster_radius_px < 1 or self.cluster_gap_m <= 0 or self.dense_spacing_px < 2:
            raise ValueError("cluster_radius_px, cluster_gap_m and dense_spacing_px must be positive")


class RepairedTracker(VisualServoTracker):
    def __init__(self, config=None, repairs: RepairConfig | None = None):
        super().__init__(config)
        self.repairs = repairs or RepairConfig()
        # The frame held in _previous_gray: its depth and camera, and the camera of the frame being measured.
        self._depth_previous = self._camera_previous = self._camera_current = None

    # ------------------------------------------------------------------------------------------------- frames
    def initialize(self, rgb, pixel_xy, depth=None, exclusion_mask=None):
        self._depth_previous = self._camera_previous = None
        result = super().initialize(rgb, pixel_xy, depth, exclusion_mask)
        few_corners = result["reason"] == "insufficient_texture"
        if self.repairs.dense_points and depth is not None and (result["state"] == "initialized" or few_corners):
            corners = np.empty((0, 1, 2), np.float32) if self._points is None else self._points
            self._points = self._with_grid(depth, self._pixel, corners, self.config.max_features)
            self._initial_count = len(self._points)
            self._lost = self._initial_count < self.config.min_features
            if not self._lost:
                result = self._result("initialized", "awaiting_rgb_depth_measurement")
        return result

    def update(self, rgb, depth, camera_matrix, world_from_optical, exclusion_mask=None):
        self._camera_current = (np.asarray(camera_matrix, float), np.asarray(world_from_optical, float))
        if self.repairs.pixel_centre:
            # The same ray as half a pixel further right and down. Only the target's own point is made with this matrix.
            camera_matrix = self._camera_current[0].copy()
            camera_matrix[:2, 2] -= self.repairs.pixel_centre
        result = super().update(rgb, depth, camera_matrix, world_from_optical, exclusion_mask)
        if not self._lost:
            self._depth_previous = np.asarray(depth, float).reshape(self._previous_gray.shape)
            self._camera_previous = self._camera_current
        return result

    # ------------------------------------------------------------------------------------------------- points
    def _with_grid(self, depth, pixel, points, most):
        """``points`` and, up to ``most`` in all, grid points on the branch's own surface, nearest the pixel first."""
        values = np.asarray(depth, float).reshape(self._previous_gray.shape)
        half_x, half_y = self.config.roi_half_size_px
        pixel = np.asarray(pixel, float)
        x, y = np.rint(pixel).astype(int)
        height, width = values.shape
        step = self.repairs.dense_spacing_px
        xs = np.arange(max(0, x - half_x), min(width, x + half_x + 1), step)
        ys = np.arange(max(0, y - half_y), min(height, y + half_y + 1), step)
        grid = np.array([(u, v) for v in ys for u in xs], dtype=int).reshape(-1, 2)
        z = values[grid[:, 1], grid[:, 0]]
        keep = np.isfinite(z) & (np.abs(z - values[y, x]) <= self.config.max_depth_spread_m)
        if self._mask_previous is not None:
            keep &= ~self._mask_previous[grid[:, 1], grid[:, 0]]
        if len(points):
            apart = np.linalg.norm(grid[:, None] - points.reshape(1, -1, 2), axis=2).min(axis=1)
            keep &= apart >= step / 2
        chosen = grid[keep]
        order = np.argsort(np.linalg.norm(chosen - pixel, axis=1), kind="stable")[: max(0, most - len(points))]
        return np.concatenate((points, chosen[order].astype(np.float32).reshape(-1, 1, 2)))

    def _replenish_for_next_frame(self, depth, depth_m):
        added = super()._replenish_for_next_frame(depth, depth_m)
        if self.repairs.dense_points:
            before = len(self._points)
            # As in the default: at least half of the next set are points that were just matched.
            most = min(self._initial_count, 2 * (before - len(added)))
            self._points = self._with_grid(depth, self._pixel, self._points, most)
            added = added + self._points[before:].reshape(-1, 2).astype(float).tolist()
        return added

    def _predicted(self, points):
        """Where a still scene puts these points of the previous frame in this one; NaN where that has no depth."""
        points = np.asarray(points, float).reshape(-1, 2)
        out = np.full(points.shape, np.nan)
        if self._depth_previous is None or self._camera_previous is None:
            return out
        height, width = self._depth_previous.shape
        index = np.rint(points).astype(int)
        inside = (index[:, 0] >= 0) & (index[:, 0] < width) & (index[:, 1] >= 0) & (index[:, 1] < height)
        z = np.full(len(points), np.nan)
        z[inside] = self._depth_previous[index[inside, 1], index[inside, 0]]
        good = np.isfinite(z) & (z >= self.config.min_depth_m) & (z <= self.config.max_depth_m)
        if good.any():
            world = backproject(points[good], z[good], *self._camera_previous)
            out[good] = project(world, *self._camera_current)[0]
        return out

    def _track_points(self, gray):
        if not self.repairs.motion_prior and self.repairs.lk_window_px == 15:
            return super()._track_points(gray)
        import cv2

        size, cfg = (self.repairs.lk_window_px,) * 2, self.config
        options = {
            "winSize": size,
            "maxLevel": 3,
            "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        }
        old = self._points.reshape(-1, 2)
        expected, of_pixel = old.astype(float), np.zeros(2)
        if self.repairs.motion_prior:
            predicted, pixel = self._predicted(old), self._predicted(self._pixel)[0]
            if np.isfinite(pixel).all():
                of_pixel = pixel - self._pixel
            # A point without a depth of its own is expected to move as the tracked pixel does.
            lost = ~np.isfinite(predicted).all(axis=1)
            predicted[lost] = old[lost] + of_pixel
            expected = predicted
        start = expected.astype(np.float32).reshape(-1, 1, 2)
        forward, status, errors = cv2.calcOpticalFlowPyrLK(
            self._previous_gray, gray, self._points, start.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **options
        )
        if forward is None or status is None or errors is None:
            return None, None, {"flow_reason": "forward_lk_failed"}
        backward, back_status, _ = cv2.calcOpticalFlowPyrLK(
            gray, self._previous_gray, forward, self._points.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **options
        )
        if backward is None or back_status is None:
            return None, None, {"flow_reason": "backward_lk_failed"}
        new = forward.reshape(-1, 2)
        roundtrip = np.linalg.norm(old - backward.reshape(-1, 2), axis=1)
        height, width = gray.shape
        valid = (
            status.reshape(-1).astype(bool)
            & back_status.reshape(-1).astype(bool)
            & np.isfinite(new).all(axis=1)
            & np.isfinite(roundtrip)
            & (roundtrip <= cfg.max_roundtrip_error_px)
            & np.isfinite(errors.reshape(-1))
            & (errors.reshape(-1) <= cfg.max_lk_error)
            & (new[:, 0] >= 0)
            & (new[:, 0] < width)
            & (new[:, 1] >= 0)
            & (new[:, 1] < height)
        )
        if self._mask_current is not None:
            valid &= ~(_points_in_mask(self._mask_current, new) | _points_in_mask(self._mask_previous, old))
        if np.count_nonzero(valid) < cfg.min_features:
            return None, None, {"flow_reason": "too_few_roundtrip_inliers", "roundtrip_inlier_count": int(valid.sum())}
        # What the images say beyond the camera's own motion. Without a prior this is the plain flow.
        correction = new - expected
        middle = np.median(correction[valid], axis=0)
        valid &= np.linalg.norm(correction - middle, axis=1) <= cfg.max_flow_residual_px
        details = {"roundtrip_inlier_count": int(valid.sum())}
        if np.count_nonzero(valid) < cfg.min_features:
            return None, None, {**details, "flow_reason": "incoherent_motion"}
        middle = np.median(correction[valid], axis=0)
        details["median_roundtrip_error_px"] = float(np.median(roundtrip[valid]))
        if self.repairs.motion_prior:
            details["prior_motion_px"] = float(np.linalg.norm(of_pixel))
            details["flow_correction_px"] = float(np.linalg.norm(middle))
        self._accepted_pairs = (old[valid], new[valid])
        return new[valid].reshape(-1, 1, 2), (of_pixel + middle).astype(np.float32), details

    # -------------------------------------------------------------------------------------------------- depth
    def _depth_sample(self, depth, pixel):
        # At this point _mask_previous is the mask of the frame being measured.
        if self.repairs.exclude_jaw_pixels and self._mask_previous is not None and depth is not None:
            values = np.asarray(depth)
            if values.size == self._mask_previous.size:
                depth = np.where(self._mask_previous, np.nan, values.reshape(self._mask_previous.shape))
        if self.repairs.depth_rule == "window":
            return super()._depth_sample(depth, pixel)
        depth = np.asarray(depth)
        depth = depth[:, :, 0] if depth.ndim == 3 and depth.shape[2] == 1 else depth
        if depth.shape != self._previous_gray.shape:
            return None, {"depth_reason": "shape_mismatch", "depth_valid_fraction": 0.0}
        x, y = np.rint(pixel).astype(int)
        radius, cfg = self.repairs.cluster_radius_px, self.config
        if x - radius < 0 or y - radius < 0 or x + radius >= depth.shape[1] or y + radius >= depth.shape[0]:
            return None, {"depth_reason": "window_outside_image", "depth_valid_fraction": 0.0}
        values = depth[y - radius : y + radius + 1, x - radius : x + radius + 1].astype(float)
        valid = np.isfinite(values) & (values >= cfg.min_depth_m) & (values <= cfg.max_depth_m)
        fraction, center = float(np.mean(valid)), float(values[radius, radius])
        details = {"depth_valid_fraction": fraction, "depth_window_size_px": int(values.size)}
        if not valid[radius, radius]:
            return None, {**details, "depth_reason": "invalid_or_inconsistent_center"}
        ordered = np.sort(values[valid])
        breaks = np.flatnonzero(np.diff(ordered) > self.repairs.cluster_gap_m)
        far_end = ordered[breaks[0]] if len(breaks) else ordered[-1]
        on_it = valid & (values <= far_end)
        details.update(depth_cluster_px=int(on_it.sum()), depth_spread_m=float(far_end - ordered[0]))
        if not on_it[radius, radius]:
            return None, {**details, "depth_reason": "pixel_not_on_nearest_surface"}
        # Sky and far ground beside a thin branch are not missing data, so they do not lower the confidence.
        details["depth_valid_fraction"] = 1.0
        inner = slice(radius - 1, radius + 2)
        near = values[inner, inner][on_it[inner, inner]]
        z = float(np.median(near)) if len(near) >= 3 else center
        return z, {**details, "depth_reason": None, "depth_m": z}

    # ---------------------------------------------------------------------------------------------------- jaw
    def _masked_appearance(self, gray, next_pixel):
        correlation, info = super()._masked_appearance(gray, next_pixel)
        kept, rules = info["jaw_mask_patch_unmasked"], self.repairs
        covered = self._mask_pixel_flags(next_pixel, self._mask_current)["jaw_mask_pixel_in_mask"]
        if rules.exclude_jaw_pixels and covered:
            # The default rule then stops with its own state for "the jaw covers it".
            info.update(jaw_mask_patch_unmasked_measured=kept, jaw_mask_patch_unmasked=0)
            return correlation, info
        if rules.jaw_rule == "count_and_match" and kept < self.config.min_unmasked_patch_elements:
            info["jaw_mask_patch_unmasked_measured"] = kept
            info["jaw_mask_match_correlation"] = correlation
            enough = correlation is not None and correlation >= rules.jaw_match_min_correlation
            if kept >= rules.jaw_match_min_elements and enough:
                # The default rule reads this count. The measured one is beside it.
                info["jaw_mask_patch_unmasked"] = self.config.min_unmasked_patch_elements
        return correlation, info
