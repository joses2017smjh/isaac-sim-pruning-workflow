"""A tracker that gets over short gaps in the depth. A study, not one of the named repairs, and no run can ask for it.

Real depth cameras lose single pixels on thin wood. The other trackers refuse an image whose tracked pixel has no
depth, and one refusal ends a run. This one takes, for ``frames`` images in a row at most, the depth that the last
accepted point has in the camera now. The image still has to match in every one of them. It assumes that the branch
stands still.

Two images are 0.2 s, within the 0.25 s the gate allows an image to be old. If the study is in favour
(docs/EVAL_PROTOCOL_SENSOR_ERRORS_2026-12-28.md), it becomes a setting of ``RepairConfig`` and of the C++ tracker.
"""

from __future__ import annotations

import numpy as np

from .depth_appearance import project
from .tracker_repairs import RepairedTracker

MOST_FRAMES = 2


class BridgingTracker(RepairedTracker):
    def __init__(self, config=None, repairs=None, frames=MOST_FRAMES):
        if isinstance(frames, bool) or frames not in range(MOST_FRAMES + 1):
            raise ValueError(f"frames is a number of images, 0 to {MOST_FRAMES}")
        super().__init__(config, repairs)
        self.frames, self._bridged = frames, 0

    def initialize(self, rgb, pixel_xy, depth=None, exclusion_mask=None):
        self._bridged = 0
        return super().initialize(rgb, pixel_xy, depth, exclusion_mask)

    def update(self, rgb, depth, camera_matrix, world_from_optical, exclusion_mask=None):
        result = super().update(rgb, depth, camera_matrix, world_from_optical, exclusion_mask)
        if result["state"] == "tracking" and self._no_depth_at(self._depth_previous, self._pixel):
            # The next image starts from where the camera's own motion puts this pixel, and that needs its depth too.
            # Without it the pixel stood still while the picture moved on (found on December 29, 2026).
            self._depth_previous = self._with_depth_at_the_pixel(self._depth_previous, result["depth_m"])
        return result

    def _with_depth_at_the_pixel(self, depth, depth_m):
        depth = np.array(depth, float).reshape(self._previous_gray.shape)
        x, y = np.rint(self._pixel).astype(int)
        depth[y, x] = depth_m
        return depth

    def _depth_sample(self, depth, pixel):
        z, details = super()._depth_sample(depth, pixel)
        if z is not None:
            self._bridged = 0
            return z, details
        if self._bridged >= self.frames or self._last_world is None or not self._no_depth_at(depth, pixel):
            return z, details
        expected = float(project(np.asarray(self._last_world, float), *self._camera_current)[1][0])
        if not self.config.min_depth_m <= expected <= self.config.max_depth_m:
            return z, details
        self._bridged += 1
        details = {**details, "depth_valid_fraction_measured": details["depth_valid_fraction"]}
        details.update(
            depth_valid_fraction=1.0, depth_reason=None, depth_m=expected, depth_bridged_frames=self._bridged
        )
        return expected, details

    def _no_depth_at(self, depth, pixel):
        """Whether the pixel itself has none. One that has, and was refused for what it says, is not a gap."""
        values = np.asarray(depth, float).reshape(self._previous_gray.shape)
        x, y = np.rint(pixel).astype(int)
        if not (0 <= y < values.shape[0] and 0 <= x < values.shape[1]):
            return False
        return not (np.isfinite(values[y, x]) and values[y, x] >= self.config.min_depth_m)

    def _replenish_for_next_frame(self, depth, depth_m):
        if self._bridged:
            # New points are taken from the surface at the tracked pixel, so it needs the depth it was given.
            depth = self._with_depth_at_the_pixel(depth, depth_m)
        return super()._replenish_for_next_frame(depth, depth_m)
