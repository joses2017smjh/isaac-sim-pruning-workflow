"""Wire the pruning environment to rsl_rl's PPO. A runner, not a trained policy.

The repository's PPO numbers were written for skrl (``config/agents/skrl_ppo_cfg.yaml``). The simulator's Python
has rsl_rl 5.0.1 and no skrl, so this module carries the same numbers to rsl_rl. Three pieces, each small enough
to check on a CPU:

  ppo_config      the skrl file's numbers as the configuration dictionary rsl_rl's ``OnPolicyRunner`` takes, with
                  an account of every setting in the file: carried, required to keep its value, or not carried.
  StepActions     what a policy's output means. The environment's own action is an absolute tool pose with a
                  unit quaternion, which a Gaussian policy cannot emit. The policy gives a Cartesian step
                  instead, bounded to the scripted approach's speed, and the orientation is held.
  PruningVecEnv   rsl_rl's vectorised-environment interface over the environment.

``build_runner`` puts them together. ``hold_check`` and ``timed_iterations`` are the two measurements a
simulator run makes with them. Importing this module trains nothing and needs neither rsl_rl nor Isaac.
The roadmap's gate stands: no learned policy is reported without the scripted and the oracle baseline
(``policies.protocol.assert_ready_for_policy_claim``), and ``tools/train.py`` still refuses to start.
"""

from __future__ import annotations

import math
import statistics
import time
from dataclasses import dataclass
from importlib import resources

import torch
import yaml

#: The policy's output: a step along x, y and z of the robot's base frame.
ACTION_SIZE = 3
#: The scripted approach moves the tool 4 mm per 0.1 s frame.
SCRIPTED_APPROACH_SPEED_M_S = 0.04
#: The observation group the environment publishes, used for both the actor and the critic.
OBSERVATION_GROUP = "policy"
#: ``hold_check`` is inside its bounds when no copy's tool moved or turned further than this from its start.
#: Chosen before the first simulator run. They are loose on purpose: they are there to catch a wrong quaternion
#: order or a command in the wrong frame, not to grade how well a zero step holds.
HOLD_POSITION_BOUND_M = 0.02
HOLD_ANGLE_BOUND_DEG = 5.0
#: Settings of the skrl file whose numbers are carried over, and where each goes.
CARRIED = {
    "agent.rollouts": "num_steps_per_env",
    "agent.learning_epochs": "algorithm.num_learning_epochs",
    "agent.mini_batches": "algorithm.num_mini_batches",
    "agent.discount_factor": "algorithm.gamma",
    "agent.lambda": "algorithm.lam",
    "agent.learning_rate": "algorithm.learning_rate",
    "agent.learning_rate_scheduler_kwargs.kl_threshold": "algorithm.desired_kl",
    "agent.grad_norm_clip": "algorithm.max_grad_norm",
    "agent.ratio_clip": "algorithm.clip_param",
    "agent.entropy_loss_scale": "algorithm.entropy_coef",
    "agent.value_loss_scale": "algorithm.value_loss_coef",
    "models.policy.initial_log_std": "actor.distribution_cfg.init_std, as its exponential",
    "models.policy.network.0.layers": "actor.hidden_dims",
    "models.value.network.0.layers": "critic.hidden_dims",
}
#: Settings that must keep this value, because it is the one at which rsl_rl 5.0.x does the same thing.
REQUIRED = {
    "agent.class": ("PPO", "algorithm.class_name"),
    "agent.learning_rate_scheduler": ("KLAdaptiveLR", "algorithm.schedule is adaptive"),
    "agent.state_preprocessor": ("RunningStandardScaler", "obs_normalization on both networks"),
    "agent.state_preprocessor_kwargs": (None, "the scaler's defaults"),
    "agent.clip_predicted_values": (True, "algorithm.use_clipped_value_loss"),
    "agent.random_timesteps": (0, "rsl_rl has no random warm-up"),
    "agent.learning_starts": (0, "rsl_rl learns from the first rollout"),
    "agent.kl_threshold": (0.0, "skrl's early stop on KL is off, and rsl_rl has none"),
    "agent.rewards_shaper_scale": (1.0, "rewards are not rescaled"),
    "agent.time_limit_bootstrap": (True, "PruningVecEnv passes time_outs on, and rsl_rl bootstraps on them"),
    "models.policy.class": ("GaussianMixin", "GaussianDistribution"),
    "models.policy.clip_actions": (False, "the policy does not clip; StepActions bounds the step afterwards"),
    "models.policy.network.0.name": ("net", "one network"),
    "models.policy.network.0.input": ("OBSERVATIONS", "the observation group"),
    "models.policy.network.0.activations": ("elu", "actor.activation"),
    "models.policy.output": ("ACTIONS", "one output per action"),
    "models.value.class": ("DeterministicMixin", "a critic without a distribution"),
    "models.value.clip_actions": (False, "a value is not an action"),
    "models.value.network.0.name": ("net", "one network"),
    "models.value.network.0.input": ("OBSERVATIONS", "the observation group"),
    "models.value.network.0.activations": ("elu", "critic.activation"),
    "models.value.output": ("ONE", "one value"),
    "memory.class": ("RandomMemory", "rsl_rl's rollout storage also draws shuffled mini-batches"),
    "memory.memory_size": (-1, "one rollout"),
}
#: ``agent.value_clip`` has no setting of its own in rsl_rl, which clips the value loss with ``clip_param``.
VALUE_CLIP = "agent.value_clip"
_NO_LOGGING = "logging and checkpoints are the caller's; without a log directory none exist"
#: Settings with no counterpart here. Each is a difference from what the skrl file describes.
NOT_CARRIED = {
    "seed": "the runner sets no seed; a caller that wants one sets it",
    "models.separate": "skrl shares one network between policy and value; rsl_rl builds two and clips each "
    "one's gradient on its own",
    "models.policy.clip_log_std": "rsl_rl does not bound the log standard deviation",
    "models.policy.min_log_std": "rsl_rl does not bound the log standard deviation",
    "models.policy.max_log_std": "rsl_rl does not bound the log standard deviation",
    "agent.value_preprocessor": "skrl standardises the value targets; rsl_rl does not",
    "agent.value_preprocessor_kwargs": "skrl standardises the value targets; rsl_rl does not",
    "agent.experiment.directory": _NO_LOGGING,
    "agent.experiment.experiment_name": _NO_LOGGING,
    "agent.experiment.write_interval": _NO_LOGGING,
    "agent.experiment.checkpoint_interval": _NO_LOGGING,
    "trainer.class": "the number of iterations is given to the runner's learn()",
    "trainer.timesteps": "the number of iterations is given to the runner's learn()",
    "trainer.environment_info": "the number of iterations is given to the runner's learn()",
}
#: Differences the skrl file does not show, read from rsl_rl 5.0.1's source. skrl is not installed, so its side
#: of each was not read.
NOT_IN_THE_FILE = (
    "the adaptive schedule: rsl_rl changes the learning rate by a factor of 1.5 when the KL divergence is more "
    "than twice or less than half the threshold, and keeps it between 1e-5 and 1e-2; skrl's scheduler has its "
    "own factors and bounds, which the file does not set",
)


def _leaves(node, prefix=""):
    """Every setting of a nested configuration as ``dotted.path -> value``. A list of numbers is one setting."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _leaves(value, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(node, list) and node and all(isinstance(item, dict) for item in node):
        for index, item in enumerate(node):
            yield from _leaves(item, f"{prefix}.{index}")
    else:
        yield prefix, node


def _skrl_ppo():
    text = resources.files("isaaclab_pruning.config.agents").joinpath("skrl_ppo_cfg.yaml").read_text(encoding="utf-8")
    return yaml.safe_load(text)


def ppo_config(save_interval=50):
    """The skrl PPO file as rsl_rl 5.0.x's ``OnPolicyRunner`` configuration dictionary.

    Every setting in the file is either carried over, required to keep the value at which the two libraries do
    the same thing, or listed as not carried. A setting that is none of the three is refused, so a new line in
    the file cannot be dropped without a decision.
    """
    source = _skrl_ppo()
    settings = dict(_leaves(source))
    known = set(CARRIED) | set(REQUIRED) | set(NOT_CARRIED) | {VALUE_CLIP}
    unknown = sorted(set(settings) - known)
    if unknown:
        raise ValueError(f"the skrl file has settings this translation has never looked at: {unknown}")
    missing = sorted((set(CARRIED) | set(REQUIRED) | {VALUE_CLIP}) - set(settings))
    if missing:
        raise ValueError(f"the skrl file no longer has settings this translation reads: {missing}")
    for path, (value, _) in REQUIRED.items():
        if settings[path] != value or (value is None) != (settings[path] is None):
            raise ValueError(f"{path} is {settings[path]!r}; this translation holds only for {value!r}")
    if float(settings[VALUE_CLIP]) != float(settings["agent.ratio_clip"]):
        raise ValueError("rsl_rl clips values with clip_param: the skrl value_clip must equal ratio_clip")
    agent, policy, value = source["agent"], source["models"]["policy"], source["models"]["value"]

    def network(model):
        return [int(width) for width in model["network"][0]["layers"]]

    return {
        "num_steps_per_env": int(agent["rollouts"]),
        "save_interval": int(save_interval),
        "check_for_nan": True,
        "obs_groups": {"actor": [OBSERVATION_GROUP], "critic": [OBSERVATION_GROUP]},
        "algorithm": {
            "class_name": "PPO",
            "num_learning_epochs": int(agent["learning_epochs"]),
            "num_mini_batches": int(agent["mini_batches"]),
            "clip_param": float(agent["ratio_clip"]),
            "gamma": float(agent["discount_factor"]),
            "lam": float(agent["lambda"]),
            "value_loss_coef": float(agent["value_loss_scale"]),
            "entropy_coef": float(agent["entropy_loss_scale"]),
            "learning_rate": float(agent["learning_rate"]),
            "max_grad_norm": float(agent["grad_norm_clip"]),
            "use_clipped_value_loss": True,
            "schedule": "adaptive",
            "desired_kl": float(agent["learning_rate_scheduler_kwargs"]["kl_threshold"]),
            "rnd_cfg": None,
            "symmetry_cfg": None,
        },
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": network(policy),
            "activation": "elu",
            "obs_normalization": True,
            "distribution_cfg": {
                "class_name": "GaussianDistribution",
                "init_std": math.exp(float(policy["initial_log_std"])),
                "std_type": "log",
            },
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": network(value),
            "activation": "elu",
            "obs_normalization": True,
        },
    }


@dataclass(frozen=True)
class StepActions:
    """A policy output as a bounded step of the tool, with the orientation held.

    The output is clipped to [-1, 1] per axis and scaled so that one control step moves the tool no faster than
    the scripted approach does. The step is added to the tool's measured position, not to the last command, so
    a command can never run away from the tool.
    """

    control_dt_s: float
    max_speed_m_s: float = SCRIPTED_APPROACH_SPEED_M_S

    @property
    def max_step_m(self) -> float:
        return self.max_speed_m_s * self.control_dt_s

    def command(self, policy_output, tool_pose_b_wxyz, held_quaternion_wxyz):
        """The environment's action: position ``measured + step`` and the held orientation, as xyz + wxyz."""
        if policy_output.shape[-1] != ACTION_SIZE:
            raise ValueError(f"expected {ACTION_SIZE} policy outputs per copy, got {policy_output.shape[-1]}")
        step = torch.clamp(policy_output, -1.0, 1.0) * self.max_step_m
        return torch.cat((tool_pose_b_wxyz[:, :3] + step, held_quaternion_wxyz), dim=-1)


class PruningVecEnv:
    """rsl_rl's ``VecEnv`` interface over the pruning environment.

    It follows Isaac Lab's own wrapper (``isaaclab_rl.rsl_rl.RslRlVecEnvWrapper``) for a direct environment:
    observations come from ``_get_observations``, an episode is done when it terminated or ran out of time, and
    running out of time is passed on as ``time_outs`` so the value is bootstrapped there. The one addition is
    ``StepActions`` between the policy and the environment. Like that wrapper it resets the environment once,
    because the runner never does.
    """

    def __init__(self, env, actions=None):
        self.env = env
        self.num_envs = int(env.num_envs)
        self.num_actions = ACTION_SIZE
        self.device = env.device
        self.max_episode_length = env.max_episode_length
        self.cfg = env.cfg
        self.actions = actions or StepActions(control_dt_s=float(env.step_dt))
        self.env.reset()
        self._held_quaternion = self.env._control_tool_pose_b()[:, 3:7].clone()

    @property
    def episode_length_buf(self):
        return self.env.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        self.env.episode_length_buf = value

    def _observations(self, observations):
        from tensordict import TensorDict

        return TensorDict(observations, batch_size=[self.num_envs])

    def get_observations(self):
        return self._observations(self.env._get_observations())

    def step(self, actions):
        command = self.actions.command(actions, self.env._control_tool_pose_b(), self._held_quaternion)
        observations, rewards, terminated, truncated, extras = self.env.step(command)
        extras = dict(extras)
        extras["time_outs"] = truncated
        return self._observations(observations), rewards, (terminated | truncated).to(dtype=torch.long), extras

    def close(self):
        return self.env.close()


def build_runner(env, log_dir=None):
    """rsl_rl's ``OnPolicyRunner`` on the environment. With no ``log_dir`` it writes nothing and saves nothing."""
    return build_runner_on(PruningVecEnv(env), log_dir=log_dir)


def build_runner_on(vector_env, log_dir=None):
    """The same on a ``PruningVecEnv`` that already exists, for a caller that steps it before the runner does."""
    from rsl_rl.runners import OnPolicyRunner

    return OnPolicyRunner(vector_env, ppo_config(), log_dir=log_dir, device=str(vector_env.device))


def time_iterations(runner, iterations):
    """Run ``iterations`` of collect-then-update and return each one's two times, as the runner measured them.

    This is PPO running, so the policy's weights change. It is a timing of the loop, never a result about the
    policy: nothing is evaluated and, without a log directory, nothing is kept.
    """
    times = []
    log = runner.logger.log

    def capture(**fields):
        times.append({"collect_s": float(fields["collect_time"]), "learn_s": float(fields["learn_time"])})
        return log(**fields)

    runner.logger.log = capture
    try:
        runner.learn(num_learning_iterations=int(iterations))
    finally:
        runner.logger.log = log
    return times


def hold_check(vector_env, steps, sample_every=10):
    """Step with a zero policy output and measure how far the tool moves and turns from where it started.

    A zero step commands the tool's measured position and the held orientation, so the tool should stay where
    it is. This is the check that the action step and the environment agree on the frame and on the quaternion
    order; it goes through ``PruningVecEnv.step``, the path the runner uses. Each figure is the largest over
    the copies.
    """
    env = vector_env.env
    start = env._control_tool_pose_b().clone()
    held = vector_env._held_quaternion
    zero = torch.zeros((vector_env.num_envs, vector_env.num_actions), device=vector_env.device)
    ended = torch.zeros((), device=vector_env.device, dtype=torch.long)
    largest_m = torch.zeros((), device=vector_env.device)
    largest_deg = torch.zeros((), device=vector_env.device)
    samples = []
    started = time.perf_counter()
    for index in range(1, int(steps) + 1):
        _, rewards, dones, _ = vector_env.step(zero)
        ended += dones.sum()
        pose = env._control_tool_pose_b()
        moved_m = torch.linalg.vector_norm(pose[:, :3] - start[:, :3], dim=-1).max()
        alignment = (pose[:, 3:7] * held).sum(dim=-1).abs().clamp(max=1.0)
        turned_deg = torch.rad2deg(2.0 * torch.acos(alignment)).max()
        largest_m = torch.maximum(largest_m, moved_m)
        largest_deg = torch.maximum(largest_deg, turned_deg)
        if index % sample_every == 0 or index == steps:
            samples.append({"step": index, "moved_m": float(moved_m), "turned_deg": float(turned_deg)})
    moved, turned = float(largest_m), float(largest_deg)
    return {
        "what": "largest over the copies, of the tool's distance and turn from its pose after the reset",
        "steps": int(steps),
        "wall_s": time.perf_counter() - started,
        "largest_moved_m": moved,
        "largest_turned_deg": turned,
        "position_bound_m": HOLD_POSITION_BOUND_M,
        "angle_bound_deg": HOLD_ANGLE_BOUND_DEG,
        # A figure that is not a number is outside the bounds.
        "within_bounds": bool(moved <= HOLD_POSITION_BOUND_M and turned <= HOLD_ANGLE_BOUND_DEG),
        "episodes_ended": int(ended.item()),
        "reward_finite": bool(torch.isfinite(rewards).all().item()),
        "start_pose_b_wxyz_copy_0": [float(value) for value in start[0]],
        "samples": samples,
    }


def timed_iterations(vector_env, iterations, synchronize=None):
    """Build the runner on ``vector_env``, run ``iterations`` of it, and report what they cost.

    ``synchronize`` waits for queued GPU work; it is called before the clock starts and before it stops. PPO
    updates run, so the weights change. Nothing is evaluated and nothing is saved.
    """
    synchronize = synchronize or (lambda: None)
    steps_per_iteration = int(ppo_config()["num_steps_per_env"])
    runner = build_runner_on(vector_env)
    before = [parameter.detach().clone() for parameter in runner.alg.actor.parameters()]
    counted = {"steps": 0, "ended": torch.zeros((), device=vector_env.device, dtype=torch.long)}
    plain_step = vector_env.step

    def counting_step(actions):
        result = plain_step(actions)
        counted["steps"] += 1
        counted["ended"] += result[2].sum()
        return result

    vector_env.step = counting_step
    try:
        synchronize()
        clock_start = time.perf_counter()
        times = time_iterations(runner, iterations)
        synchronize()
        wall_s = time.perf_counter() - clock_start
    finally:
        del vector_env.step  # the instance's wrapper goes; the class's method is back
    after = list(runner.alg.actor.parameters())
    copies = int(vector_env.num_envs)
    environment_steps = copies * steps_per_iteration * len(times)
    later = [item["collect_s"] + item["learn_s"] for item in times[1:]]
    median_later = statistics.median(later) if later else None
    return {
        "count": len(times),
        "steps_per_copy_per_iteration": steps_per_iteration,
        "control_steps": counted["steps"],
        "environment_steps": environment_steps,
        "wall_s": wall_s,
        "environment_steps_per_s": environment_steps / wall_s,
        "control_steps_per_s": counted["steps"] / wall_s,
        "per_iteration_s": times,
        "per_iteration_note": "the runner's own clock, read without waiting for the GPU: the two parts of one "
        "iteration can trade time, so their sum is what to read",
        "median_later_iteration_s": median_later,
        "environment_steps_per_s_later_iterations": (
            copies * steps_per_iteration / median_later if median_later else None
        ),
        "episodes_ended": int(counted["ended"].item()),
        "actor_parameters": int(sum(parameter.numel() for parameter in after)),
        "actor_changed": bool(any(not torch.equal(a, b) for a, b in zip(before, after, strict=True))),
        "parameters_finite": bool(all(torch.isfinite(parameter).all().item() for parameter in after)),
        "learning_rate_after": float(runner.alg.learning_rate),
        "checkpoint_written": runner.logger.writer is not None,
    }
