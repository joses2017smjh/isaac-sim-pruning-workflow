"""A fast cut-approach task for reward experiments: a tool point, one branch in the way, no renderer.

This is not the Isaac scene. It keeps three things from it and drops the rest:

  the success test   the tool point must stop within the gate's 8 mm mouth tolerance of the cut point;
  the hazard stop    touching wood ends the episode as a failure, as ``hazard_contact`` does in the recorder;
  the command        a Cartesian step per control cycle, limited per axis, as the scripted controller sends.

There is no arm, no camera, no jaw and no cut. Positions are exact. It exists so that a few thousand episodes
take seconds on a CPU, which the rendered scene cannot do, and so that the reward is the only thing that differs
between two training runs (docs/EVAL_PROTOCOL_JERK_REWARD_2026-12-16.md).

Every scene puts the cut point at the origin. The tool starts 0.22 to 0.30 m away, and a branch (a capsule) lies
across the straight line between them, so the straight path usually ends in contact and the policy has to go
round. All tensors are batched over scenes; torch is the only dependency.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

OBSERVATION_SIZE = 13
ACTION_SIZE = 3
#: Where the previous command sits in the observation: after the three 3-vectors, before the time left.
PREVIOUS_COMMAND_START = 9
OUTCOMES = ("success", "hazard_contact", "timeout")


@dataclass(frozen=True)
class EnvConfig:
    #: Control cycles per episode.
    horizon: int = 60
    #: Largest commanded step per axis in one cycle, in metres.
    max_step_m: float = 0.010
    #: The gate's mouth tolerance: how close to the cut point counts as there.
    mouth_tolerance_m: float = 0.008
    #: The tool must also be this slow (step length) to count as stopped at the cut point.
    settle_step_m: float = 0.004
    start_distance_m: tuple[float, float] = (0.22, 0.30)
    #: Radius of the branch in the way, and of the tool body that must not touch it.
    branch_radius_m: float = 0.015
    tool_radius_m: float = 0.020
    branch_half_length_m: float = 0.12
    #: The branch crosses the straight path this far along it (fraction) and this far to the side.
    branch_along: tuple[float, float] = (0.35, 0.65)
    branch_offset_m: float = 0.03
    #: Lengths are divided by these in the observation: the way to the cut point, and the way to the branch.
    observation_scale_m: float = 0.30
    branch_scale_m: float = 0.10
    #: The scripted demonstrator starts to turn away at this many contact distances, and turns fully at this many.
    avoid_from: float = 3.0
    avoid_fully_at: float = 1.6

    @property
    def contact_distance_m(self) -> float:
        return self.branch_radius_m + self.tool_radius_m


def _unit(vector: torch.Tensor) -> torch.Tensor:
    return vector / torch.linalg.vector_norm(vector, dim=-1, keepdim=True).clamp_min(1.0e-9)


def sample_scenes(count: int, generator: torch.Generator, config: EnvConfig | None = None) -> dict:
    """``count`` scenes: where the tool starts and where the branch lies. The cut point is the origin."""
    cfg = config or EnvConfig()

    def uniform(low, high, shape=(count, 1)):
        return low + (high - low) * torch.rand(shape, generator=generator, dtype=torch.float64)

    direction = _unit(torch.randn((count, 3), generator=generator, dtype=torch.float64))
    start = direction * uniform(*cfg.start_distance_m)
    # Two directions perpendicular to the straight path: one offsets the branch, the other is its axis.
    side = _unit(
        torch.linalg.cross(direction, _unit(torch.randn((count, 3), generator=generator, dtype=torch.float64)))
    )
    other = torch.linalg.cross(direction, side)
    angle = uniform(0.0, 2.0 * torch.pi)
    offset_direction = torch.cos(angle) * side + torch.sin(angle) * other
    centre = start * (1.0 - uniform(*cfg.branch_along)) + offset_direction * uniform(
        -cfg.branch_offset_m, cfg.branch_offset_m
    )
    tilt = uniform(-0.5, 0.5)
    axis = _unit(torch.linalg.cross(direction, offset_direction) + tilt * direction)
    return {"start": start, "branch_centre": centre, "branch_axis": axis}


def repeat_scenes(scenes: dict, times: int) -> dict:
    """Each scene ``times`` times in a row, for a group of rollouts from the same start."""
    return {key: value.repeat_interleave(times, dim=0) for key, value in scenes.items()}


def closest_on_branch(position: torch.Tensor, scenes: dict, config: EnvConfig) -> torch.Tensor:
    """The point of the branch's axis segment nearest to each tool point."""
    along = ((position - scenes["branch_centre"]) * scenes["branch_axis"]).sum(dim=-1, keepdim=True)
    along = along.clamp(-config.branch_half_length_m, config.branch_half_length_m)
    return scenes["branch_centre"] + along * scenes["branch_axis"]


class CutApproachEnv:
    """Batched episodes. ``reset`` takes the scenes; ``step`` takes actions in [-1, 1] per axis."""

    def __init__(self, config: EnvConfig | None = None):
        self.config = config or EnvConfig()

    def reset(self, scenes: dict) -> torch.Tensor:
        self.scenes = scenes
        count = scenes["start"].shape[0]
        self.position = scenes["start"].clone()
        self.previous_action = torch.zeros((count, ACTION_SIZE), dtype=torch.float64)
        self.time = 0
        self.done = torch.zeros(count, dtype=torch.bool)
        self.outcome = torch.full((count,), OUTCOMES.index("timeout"), dtype=torch.long)
        self.steps = torch.zeros(count, dtype=torch.long)
        return self.observe()

    def observe(self) -> torch.Tensor:
        cfg = self.config
        to_branch = closest_on_branch(self.position, self.scenes, cfg) - self.position
        remaining = torch.full((self.position.shape[0], 1), 1.0 - self.time / cfg.horizon, dtype=torch.float64)
        return torch.cat(
            [
                -self.position / cfg.observation_scale_m,
                to_branch / cfg.branch_scale_m,
                self.scenes["branch_axis"],
                self.previous_action,
                remaining,
            ],
            dim=-1,
        )

    def step(self, action: torch.Tensor):
        """Advance every episode that has not ended. Returns ``(observation, done)``."""
        cfg = self.config
        action = action.to(torch.float64).clamp(-1.0, 1.0)
        active = ~self.done
        step = torch.where(active[:, None], action * cfg.max_step_m, torch.zeros_like(action))
        self.position = self.position + step
        self.previous_action = torch.where(active[:, None], action, self.previous_action)
        self.time += 1
        self.steps += active.long()
        clearance = torch.linalg.vector_norm(closest_on_branch(self.position, self.scenes, cfg) - self.position, dim=-1)
        contact = active & (clearance < cfg.contact_distance_m)
        arrived = (
            active
            & ~contact
            & (torch.linalg.vector_norm(self.position, dim=-1) <= cfg.mouth_tolerance_m)
            & (torch.linalg.vector_norm(step, dim=-1) <= cfg.settle_step_m)
        )
        self.outcome = torch.where(
            contact, torch.full_like(self.outcome, OUTCOMES.index("hazard_contact")), self.outcome
        )
        self.outcome = torch.where(arrived, torch.full_like(self.outcome, OUTCOMES.index("success")), self.outcome)
        self.done = self.done | contact | arrived | (self.time >= cfg.horizon)
        return self.observe(), self.done.clone()


def scripted_action(observation: torch.Tensor, config: EnvConfig | None = None) -> torch.Tensor:
    """The scripted demonstrator: head for the cut point, and slide round the branch when it is near.

    It reads the same observation a policy does. It is a potential field, not a planner, and it does not always
    succeed."""
    cfg = config or EnvConfig()
    to_target = observation[:, 0:3] * cfg.observation_scale_m
    to_branch = observation[:, 3:6] * cfg.branch_scale_m
    axis = observation[:, 6:9]
    distance = torch.linalg.vector_norm(to_target, dim=-1, keepdim=True)
    clearance = torch.linalg.vector_norm(to_branch, dim=-1, keepdim=True)
    heading = _unit(to_target)
    away = -_unit(to_branch)
    # Slide across the branch, on the side the target is on, rather than straight back from it.
    across = heading - (heading * axis).sum(dim=-1, keepdim=True) * axis
    across = _unit(across - (across * away).sum(dim=-1, keepdim=True) * away)
    start, full = cfg.avoid_from * cfg.contact_distance_m, cfg.avoid_fully_at * cfg.contact_distance_m
    weight = ((start - clearance) / (start - full)).clamp(0.0, 1.0)
    direction = _unit((1.0 - weight) * heading + weight * (0.7 * away + 0.7 * across))
    # Full speed far away, then proportional, so it arrives slowly enough to count as stopped.
    speed = (distance / (4.0 * cfg.max_step_m)).clamp(max=1.0)
    return direction * speed


def trajectory_measures(actions: torch.Tensor, valid: torch.Tensor, config: EnvConfig | None = None) -> dict:
    """Smoothness of each episode from its commands. ``actions`` is [time, batch, 3]; ``valid`` marks live steps.

    Positions are the running sum of the steps, so the third difference of position (jerk, per cycle cubed) is the
    second difference of the commanded step. Both measures are means over the episode's live steps, in units of
    the largest step.
      jerk         mean length of the second difference of the command
      action_rate  mean length of the first difference of the command
      saturated    share of live steps whose command is at the limit on some axis
    An episode too short to have a difference scores 0 for it. ``actions`` are the commands as executed, after
    the limit: a policy that asks for more than the largest step gets the largest step, and its noise is cut off
    with it."""
    del config
    live = valid.to(actions.dtype)
    first = actions[1:] - actions[:-1]
    second = actions[2:] - 2.0 * actions[1:-1] + actions[:-2]
    first_live, second_live = live[1:] * live[:-1], live[2:] * live[1:-1] * live[:-2]
    rate = (torch.linalg.vector_norm(first, dim=-1) * first_live).sum(dim=0) / first_live.sum(dim=0).clamp_min(1.0)
    jerk = (torch.linalg.vector_norm(second, dim=-1) * second_live).sum(dim=0) / second_live.sum(dim=0).clamp_min(1.0)
    at_limit = (actions.abs() >= 1.0 - 1.0e-9).any(dim=-1).to(actions.dtype)
    saturated = (at_limit * live).sum(dim=0) / live.sum(dim=0).clamp_min(1.0)
    return {"jerk": jerk, "action_rate": rate, "saturated": saturated}
