"""When may the jaws close? The rule of the recorded runs, for many copies at once.

``task/simulated_cut.py`` decides it for one run: the branch's centre is close to the tool point, the jaws close across
it, nothing dangerous is touched, and all of this holds for some steps in a row while the tool hardly moves. This is the
same rule with the same numbers, in tensors, and a test compares the two.

The environment's first success test (``task/success.py``) used two boxes from an older cutter model instead. Its
"failure" box covers the tool point, so it called the very pose the recorded runs cut at a failure.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from isaaclab_pruning.task.simulated_cut import CutConfig

LIMITS = CutConfig(selected_target_id="any")


@dataclass(frozen=True)
class CutReadiness:
    """Per copy. ``success`` says the jaws would start to close at this step."""

    success: torch.Tensor
    near: torch.Tensor
    perpendicular: torch.Tensor
    collision_free: torch.Tensor
    slow: torch.Tensor
    distance_m: torch.Tensor
    perpendicularity_error_deg: torch.Tensor


class CutReady:
    """Counts the steps in a row for each copy. ``update`` is called once per control step."""

    def __init__(self, copies, control_dt_s, device, limits=LIMITS):
        self.limits, self.control_dt_s = limits, float(control_dt_s)
        self.count = torch.zeros(int(copies), dtype=torch.long, device=device)
        self._before = torch.full((int(copies), 3), torch.nan, device=device)

    def restart(self, copies):
        """These copies begin an episode: nothing is counted, and no earlier place gives a speed."""
        self.count[copies] = 0
        self._before[copies] = torch.nan

    def update(self, mouth_w, closing_axis_w, target_w, branch_axis_w, contact):
        distance = torch.linalg.vector_norm(target_w - mouth_w, dim=-1)
        across = torch.sum(
            torch.nn.functional.normalize(branch_axis_w, dim=-1)
            * torch.nn.functional.normalize(closing_axis_w, dim=-1),
            dim=-1,
        )
        error_deg = torch.rad2deg(torch.asin(across.abs().clamp(max=1.0)))
        speed = torch.linalg.vector_norm(mouth_w - self._before, dim=-1) / self.control_dt_s
        slow = ~(speed > self.limits.max_stable_speed_m_s)  # the first step has no speed and counts, as in the rule
        near = distance <= self.limits.mouth_position_tolerance_m
        perpendicular = error_deg <= self.limits.alignment_tolerance_deg
        free = ~contact.to(dtype=torch.bool)
        ready = near & perpendicular & free
        self.count = torch.where(ready & slow, self.count + 1, torch.zeros_like(self.count))
        self._before = mouth_w.clone()
        return CutReadiness(
            success=self.count >= self.limits.stable_frames,
            near=near,
            perpendicular=perpendicular,
            collision_free=free,
            slow=slow,
            distance_m=distance,
            perpendicularity_error_deg=error_deg,
        )
