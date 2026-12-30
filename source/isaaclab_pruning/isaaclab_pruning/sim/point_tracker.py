"""A tracker that never loses its point, for runs of the recorder's controller without a camera.

``VisionPruningDemo`` moves the arm, checks the cut and stops on what its tracker measures. In the simulator's physics
on a CPU there is no picture to track in. With this in the tracker's place the rest of the controller is the one that
records: the approach law, the cut check, its limits and its clock. So such a run says what the arm does, and nothing
about how well a branch is followed.
"""

from __future__ import annotations

import math


class PointTracker:
    def __init__(self, point_w_m, config):
        """``config`` is that of the tracker it replaces; the controller writes it into its report."""
        self.point = [float(value) for value in point_w_m]
        if len(self.point) != 3 or not all(math.isfinite(value) for value in self.point):
            raise ValueError("the point must have three finite coordinates")
        self.config = config

    def update(self, *_pictures, **_masks):
        return {"state": "tracking", "reason": None, "target_position_world_m": list(self.point)}


def follow_a_point(demo, point_w_m):
    """Give the controller ``demo`` this tracker instead of its own."""
    demo.tracker = PointTracker(point_w_m, demo.tracker.config)
    return demo
