"""What a policy is told about its target, and what it is not told.

A robot knows its target from a map, and the map is a little off. So the policy is told the true place plus an error
that is drawn once per episode and copy and stays the same until the episode ends. The rest of the way it has to find
with its sensors. What the policy is not told may go to the critic, which exists only in training.

Positions are given from the copy's own origin. Copies of the environment stand metres apart, and their places in the
world would tell a network which copy it is in.
"""

from __future__ import annotations

import torch


class EpisodeGoal:
    """One map error per copy. ``error_per_axis_m`` is its standard deviation along x, y and z; 0 tells the truth."""

    def __init__(self, copies, error_per_axis_m, device, generator=None):
        if not 0.0 <= float(error_per_axis_m) < float("inf"):
            raise ValueError("the map error must be a length of zero or more")
        self.error_per_axis_m = float(error_per_axis_m)
        self.offset = torch.zeros((int(copies), 3), device=device)
        self._generator = generator
        self.redraw(slice(None))

    def redraw(self, copies):
        """A new error for the copies whose episode begins. The others keep theirs."""
        some = self.offset[copies]
        noise = torch.randn(some.shape, device=some.device, dtype=some.dtype, generator=self._generator)
        self.offset[copies] = self.error_per_axis_m * noise

    def told(self, true_position_w, origins_w):
        """Where the policy is told the target is, from its copy's origin."""
        return true_position_w + self.offset - origins_w

    def hidden(self):
        """The true target seen from the told one. For the critic only."""
        return -self.offset
