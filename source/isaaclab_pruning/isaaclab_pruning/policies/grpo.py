"""Group-relative policy optimisation on the fast cut-approach task, and the three rewards it is run with.

The training signal follows the structure SmoothVLA describes (arXiv 2603.13925): start from a policy that
already imitates demonstrations, then fine-tune it with reinforcement learning on a sparse success reward that a
smoothness term scales down. This is not that system: there is no vision-language-action model, no language and no
image. An MLP of about 5,000 weights stands in for the policy and ``cut_approach_env`` for the task, so that the
one thing compared is the reward.

  group-relative   every scene is rolled out several times from the same start. A rollout's advantage is its
                   return relative to the other rollouts of the same scene (mean and spread of the group). There
                   is no value network.
  update           the clipped policy-gradient step of PPO with that one advantage for every step of the rollout,
                   plus a penalty on moving away from the policy that collected the data.

Rewards (``episode_return``), for one finished episode:
  sparse        1 on success, else 0
  jerk          success x (1 - weight x jerk term)         the smoothness-scaled success
  action_rate   success x (1 - weight x action-rate term)  the usual smoothness penalty, for comparison
  jerk_requested  success x (1 - weight x jerk term), the jerk measured on the command as requested, before the
                  limit (the December 16 follow-up; a policy cannot satisfy it by asking for more than the limit)
  jerk_mean       success x (1 - weight x jerk term), the jerk measured on the policy's mean command at the states
                  the rollout visited: before its noise is added and before the limit (the December 26 study; the
                  term then pays nothing for filtering the policy's own noise out of the command)
Every term is the episode's mean measure over a fixed reference, capped at 1. ``jerk`` and ``action_rate`` are
measured on the command as executed, after the limit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from . import cut_approach_env as task

ARMS = ("sparse", "jerk", "action_rate")
#: Arms of the follow-up study (docs/EVAL_PROTOCOL_JERK_BEFORE_LIMIT_2026-12-16.md).
BEFORE_LIMIT_ARMS = ("sparse", "jerk", "jerk_requested")
#: Arms of the mean-action study (docs/EVAL_PROTOCOL_JERK_MEAN_ACTION_2026-12-26.md).
MEAN_ACTION_ARMS = ("sparse", "jerk_requested", "jerk_mean")


@dataclass(frozen=True)
class TrainConfig:
    hidden: int = 64
    #: Demonstrations for the starting policy: scenes, noise added to the executed command, and fitting steps.
    clone_scenes: int = 2048
    clone_noise: float = 0.3
    clone_steps: int = 4000
    clone_learning_rate: float = 1.0e-3
    #: Standard deviation of the starting policy's commands, in units of the largest step.
    initial_std: float = 0.3
    std_range: tuple[float, float] = (0.02, 0.6)
    #: Fine-tuning: scenes per iteration, rollouts per scene (the group), iterations.
    scenes: int = 64
    group: int = 8
    iterations: int = 300
    learning_rate: float = 3.0e-4
    update_epochs: int = 4
    clip: float = 0.2
    kl_weight: float = 0.05
    #: The smoothness-scaled rewards: weight, and the measure that counts as fully rough.
    smooth_weight: float = 0.5
    jerk_reference: float = 1.5
    action_rate_reference: float = 1.0


class GaussianPolicy(torch.nn.Module):
    """Mean from a small MLP; one learned standard deviation per axis, the same in every state."""

    def __init__(self, hidden: int = 64, initial_std: float = 0.3, std_range: tuple[float, float] = (0.02, 0.6)):
        super().__init__()
        self.body = torch.nn.Sequential(
            torch.nn.Linear(task.OBSERVATION_SIZE, hidden),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden, hidden),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden, task.ACTION_SIZE),
        )
        self.log_std = torch.nn.Parameter(torch.full((task.ACTION_SIZE,), math.log(initial_std)))
        self.log_std_range = (math.log(std_range[0]), math.log(std_range[1]))
        self.double()

    def std(self) -> torch.Tensor:
        return self.log_std.clamp(*self.log_std_range).exp()

    def mean(self, observation: torch.Tensor) -> torch.Tensor:
        return self.body(observation)

    def log_prob(self, observation: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return torch.distributions.Normal(self.mean(observation), self.std()).log_prob(action).sum(dim=-1)


def rollout(policy, scenes: dict, generator: torch.Generator, env_config=None, *, deterministic: bool = False) -> dict:
    """Run every scene to its end. Returns tensors stacked over time: [time, batch, ...]."""
    env = task.CutApproachEnv(env_config)
    observation = env.reset(scenes)
    observations, actions, means, log_probs, valid = [], [], [], [], []
    with torch.no_grad():
        for _ in range(env.config.horizon):
            mean = policy.mean(observation)
            means.append(mean)
            if deterministic:
                action = mean
            else:
                noise = torch.randn(mean.shape, generator=generator, dtype=mean.dtype)
                action = mean + policy.std() * noise
            observations.append(observation)
            actions.append(action)
            log_probs.append(policy.log_prob(observation, action))
            valid.append(~env.done)
            observation, _ = env.step(action)
    actions = torch.stack(actions)
    valid = torch.stack(valid)
    measures = task.trajectory_measures(actions.clamp(-1.0, 1.0), valid)
    # The same measures on the command as requested, before the limit cuts it (and its noise) off.
    requested = task.trajectory_measures(actions, valid)
    # And on the policy's mean at the states this rollout visited: no noise of its own, and no limit.
    mean_command = task.trajectory_measures(torch.stack(means), valid)
    live = valid.to(actions.dtype)
    excess = (actions.abs() - 1.0).clamp_min(0.0).amax(dim=-1)
    return {
        "observations": torch.stack(observations),
        "actions": actions,
        "log_probs": torch.stack(log_probs),
        "valid": valid,
        "outcome": env.outcome.clone(),
        "steps": env.steps.clone(),
        "success": env.outcome == task.OUTCOMES.index("success"),
        **measures,
        "jerk_requested": requested["jerk"],
        "action_rate_requested": requested["action_rate"],
        "jerk_mean": mean_command["jerk"],
        "overshoot": (excess * live).sum(dim=0) / live.sum(dim=0).clamp_min(1.0),
    }


def episode_return(arm: str, batch: dict, config: TrainConfig) -> torch.Tensor:
    """The return of each finished episode under one of the rewards (ARMS and the two follow-ups' arms)."""
    success = batch["success"].to(torch.float64)
    if arm == "sparse":
        return success
    if arm == "jerk":
        term = (batch["jerk"] / config.jerk_reference).clamp(max=1.0)
    elif arm == "action_rate":
        term = (batch["action_rate"] / config.action_rate_reference).clamp(max=1.0)
    elif arm == "jerk_requested":
        term = (batch["jerk_requested"] / config.jerk_reference).clamp(max=1.0)
    elif arm == "jerk_mean":
        term = (batch["jerk_mean"] / config.jerk_reference).clamp(max=1.0)
    else:
        raise ValueError(f"unknown reward arm {arm!r}")
    return success * (1.0 - config.smooth_weight * term)


def group_advantage(returns: torch.Tensor, group: int) -> torch.Tensor:
    """Each rollout's return relative to the other rollouts of its scene. A group with no spread teaches nothing."""
    grouped = returns.reshape(-1, group)
    centred = grouped - grouped.mean(dim=1, keepdim=True)
    spread = grouped.std(dim=1, keepdim=True)
    return torch.where(spread > 1.0e-8, centred / spread.clamp_min(1.0e-8), torch.zeros_like(centred)).reshape(-1)


def behaviour_clone(policy, generator: torch.Generator, config: TrainConfig, env_config=None) -> float:
    """Fit the policy's mean to the scripted demonstrator. Returns the final mean squared error.

    The demonstrator's command is executed with noise so that the data covers states off its own path, and the
    label is the command without the noise."""
    env = task.CutApproachEnv(env_config)
    observation = env.reset(task.sample_scenes(config.clone_scenes, generator, env.config))
    inputs, labels = [], []
    for _ in range(env.config.horizon):
        label = task.scripted_action(observation, env.config)
        live = ~env.done
        inputs.append(observation[live])
        labels.append(label[live])
        noise = config.clone_noise * torch.randn(label.shape, generator=generator, dtype=label.dtype)
        observation, _ = env.step(label + noise)
    inputs, labels = torch.cat(inputs), torch.cat(labels)
    optimizer = torch.optim.Adam(policy.body.parameters(), lr=config.clone_learning_rate)
    loss = torch.zeros(())
    for _ in range(config.clone_steps):
        rows = torch.randint(0, inputs.shape[0], (1024,), generator=generator)
        loss = (policy.mean(inputs[rows]) - labels[rows]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return float(loss.detach())


def grpo_update(policy, optimizer, batch: dict, advantage: torch.Tensor, config: TrainConfig) -> dict:
    """A few clipped policy-gradient steps on one batch of rollouts."""
    observations, actions = batch["observations"], batch["actions"]
    old_log_probs, weight = batch["log_probs"], batch["valid"].to(torch.float64)
    advantage = advantage[None, :].expand_as(old_log_probs)
    count = weight.sum().clamp_min(1.0)
    stats = {}
    for _ in range(config.update_epochs):
        log_probs = policy.log_prob(observations, actions)
        ratio = (log_probs - old_log_probs).exp()
        clipped = ratio.clamp(1.0 - config.clip, 1.0 + config.clip)
        surrogate = (torch.minimum(ratio * advantage, clipped * advantage) * weight).sum() / count
        drift = ((old_log_probs - log_probs) * weight).sum() / count
        loss = -surrogate + config.kl_weight * drift
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()
        stats = {"surrogate": float(surrogate.detach()), "drift": float(drift.detach())}
    return stats


def fine_tune(policy, arm: str, generator: torch.Generator, config: TrainConfig, env_config=None, log=None) -> list:
    """Fine-tune in place with one reward. Returns one row per iteration."""
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate)
    history = []
    for iteration in range(config.iterations):
        scenes = task.repeat_scenes(task.sample_scenes(config.scenes, generator, env_config), config.group)
        batch = rollout(policy, scenes, generator, env_config)
        returns = episode_return(arm, batch, config)
        stats = grpo_update(policy, optimizer, batch, group_advantage(returns, config.group), config)
        row = {
            "iteration": iteration + 1,
            "return": round(float(returns.mean()), 4),
            "success": round(float(batch["success"].double().mean()), 4),
            "jerk": round(float(batch["jerk"].mean()), 4),
            "jerk_requested": round(float(batch["jerk_requested"].mean()), 4),
            "jerk_mean": round(float(batch["jerk_mean"].mean()), 4),
            "std": round(float(policy.std().mean().detach()), 4),
            **{key: round(value, 5) for key, value in stats.items()},
        }
        history.append(row)
        if log is not None and (iteration + 1) % 25 == 0:
            log(row)
    return history


def previous_command_gain(policy, batch: dict, step: float = 0.05) -> float:
    """How much of its previous command the policy's mean repeats, measured on the states a rollout visited.

    The mean, over live steps and axes, of the change in the mean on one axis per unit change of the previous
    command on that axis. 0 means the previous command is ignored. 1 means it is repeated, which turns
    independent noise into a random walk: the command then changes less from cycle to cycle and wanders more."""
    # One row per visited state: a policy's mean is defined on [states, observation].
    observations = batch["observations"].reshape(-1, task.OBSERVATION_SIZE)
    live = batch["valid"].reshape(-1).to(torch.float64)
    with torch.no_grad():
        base = policy.mean(observations)
        gains = []
        for axis in range(task.ACTION_SIZE):
            moved = observations.clone()
            moved[:, task.PREVIOUS_COMMAND_START + axis] += step
            gains.append((policy.mean(moved)[:, axis] - base[:, axis]) / step)
        gain = torch.stack(gains, dim=-1).mean(dim=-1)
    return float((gain * live).sum() / live.sum().clamp_min(1.0))


def evaluate(policy, scenes: dict, generator: torch.Generator, env_config=None, *, deterministic: bool = False) -> dict:
    """Outcome shares and smoothness on a fixed set of scenes."""
    batch = rollout(policy, scenes, generator, env_config, deterministic=deterministic)
    success = batch["success"]
    count = success.shape[0]

    def mean(values, mask=None):
        values = values.double() if mask is None else values.double()[mask]
        return round(float(values.mean()), 5) if values.numel() else None

    return {
        "episodes": count,
        "success": round(float(success.double().mean()), 5),
        **{
            name: round(float((batch["outcome"] == index).double().mean()), 5)
            for index, name in enumerate(task.OUTCOMES)
            if name != "success"
        },
        "jerk": mean(batch["jerk"]),
        "jerk_on_successes": mean(batch["jerk"], success),
        "action_rate": mean(batch["action_rate"]),
        "saturated_steps": mean(batch["saturated"]),
        "jerk_requested": mean(batch["jerk_requested"]),
        "action_rate_requested": mean(batch["action_rate_requested"]),
        "jerk_mean": mean(batch["jerk_mean"]),
        "overshoot": mean(batch["overshoot"]),
        "previous_command_gain": round(previous_command_gain(policy, batch), 5),
        "steps_on_successes": mean(batch["steps"], success),
    }
