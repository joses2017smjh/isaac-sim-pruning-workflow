"""A tracker that reads the depth beside its pixel when the pixel itself has none. A study: no run can ask for it.

A stereo camera has no depth in a strip along one side of every near edge, and loses single pixels on thin wood. The
confirmed tracker stops there, because it wants a depth at the one pixel it follows. This one looks at the pixels around
it and keeps those that lie where the last accepted point should be now, within ``gap_m``: the branch stands still, so
wood further off is other wood or the background. The depth is measured, unlike that of ``depth_bridge.py``, so there is
no limit on how long this may go on.
"""

from __future__ import annotations

import numpy as np

from .depth_appearance import project
from .depth_bridge import BridgingTracker

#: The nearest of the pixels that agree, and how many of them are needed.
NEAREST, FEWEST = 5, 3


class AroundTracker(BridgingTracker):
    def __init__(self, config=None, repairs=None, radius_px=4, gap_m=0.010, frames=0):
        if isinstance(radius_px, bool) or radius_px not in range(1, 13) or not 0 < gap_m <= 0.05:
            raise ValueError("radius_px is 1 to 12 pixels and gap_m at most 0.05 m")
        super().__init__(config, repairs, frames)
        self.radius_px, self.gap_m, self._filled = radius_px, gap_m, False

    def initialize(self, rgb, pixel_xy, depth=None, exclusion_mask=None):
        self._filled = False
        return super().initialize(rgb, pixel_xy, depth, exclusion_mask)

    def _depth_sample(self, depth, pixel):
        self._filled = False
        if self._last_world is None or depth is None or not self._no_depth_at(depth, pixel):
            return super()._depth_sample(depth, pixel)
        values = np.array(depth, float).reshape(self._previous_gray.shape)
        if self.repairs.exclude_jaw_pixels and self._mask_previous is not None:
            values[self._mask_previous] = np.nan
        expected = float(project(np.asarray(self._last_world, float), *self._camera_current)[1][0])
        x, y = np.rint(pixel).astype(int)
        r = self.radius_px
        height, width = values.shape
        rows, columns = np.mgrid[max(0, y - r) : min(height, y + r + 1), max(0, x - r) : min(width, x + r + 1)]
        rows, columns = rows.ravel(), columns.ravel()
        found = values[rows, columns]
        away = np.hypot(rows - pixel[1], columns - pixel[0])
        with np.errstate(invalid="ignore"):
            on_it = (np.abs(found - expected) <= self.gap_m) & (away <= r) & (found >= self.config.min_depth_m)
        if on_it.sum() < FEWEST:
            return super()._depth_sample(depth, pixel)
        nearest = np.flatnonzero(on_it)[np.argsort(away[on_it], kind="stable")[:NEAREST]]
        z = float(np.median(found[nearest]))
        self._filled, self._bridged = True, 0
        details = {"depth_valid_fraction": 1.0, "depth_reason": None, "depth_m": z}
        return z, {**details, "depth_from_pixels_around": int(on_it.sum())}

    def _replenish_for_next_frame(self, depth, depth_m):
        if self._filled:
            depth = self._with_depth_at_the_pixel(depth, depth_m)
        return super()._replenish_for_next_frame(depth, depth_m)
