"""Wire the pruning environment to rsl_rl's PPO. A runner, not a trained policy.

The repository's PPO numbers were written for skrl (``config/agents/skrl_ppo_cfg.yaml``). The simulator's Python
has rsl_rl 5.0.1 and no skrl, so this module carries the same numbers to rsl_rl. Three pieces, each small enough
to check on a CPU:

  ppo_config      the skrl file's numbers as the configuration dictionary rsl_rl's ``OnPolicyRunner`` takes, with
                  an account of every setting in the file: carried, required to keep its value, or not carried.
  StepActions     what a policy's output means. The environment's own action is an absolute tool pose with a
                  unit quaternion, which a Gaussian policy cannot emit. The policy gives a Cartesian step
                  instead, bounded to the scripted approach's speed, and the orientation is held.
  HeldSteps       the same policy output, added to the last target instead of the measured position, so the tool
                  can reach the commanded speed and a zero output holds it. The training protocol names it;
                  ``PruningVecEnv`` on its own still starts with ``StepActions``.
  PruningVecEnv   rsl_rl's vectorised-environment interface over the environment.

``build_runner`` puts them together as the training protocol says, and only on the protocol's robot.
``hold_check``, ``step_response`` and ``timed_iterations`` are the measurements a simulator run makes with them.
Importing this module trains nothing and needs neither rsl_rl nor Isaac.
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
#: The group a step version adds when it keeps something between steps: ``HeldSteps``'s target, seen from the tool.
STEP_TARGET_GROUP = "step_target"
#: What the environment gives for the critic only: the true target, seen from the told one (task/goal.py).
PRIVILEGED_GROUP = "privileged"
#: ``hold_check`` is inside its bounds when no copy's tool moved or turned further than this from its start.
#: Chosen before the first simulator run. They are loose on purpose: they are there to catch a wrong quaternion
#: order or a command in the wrong frame, not to grade how well a zero step holds.
HOLD_POSITION_BOUND_M = 0.02
HOLD_ANGLE_BOUND_DEG = 5.0
#: What ``step_response`` commands: a policy output per copy, dealt out in this order. Both signs of each axis,
#: one copy in eight left alone, and one at half the output. Copies side by side get different commands, so a
#: command that reached the wrong copy, or one copy's command sent to all, shows as motion along the wrong line.
STEP_PATTERNS = (
    ("+x", (1.0, 0.0, 0.0)),
    ("-x", (-1.0, 0.0, 0.0)),
    ("+y", (0.0, 1.0, 0.0)),
    ("-y", (0.0, -1.0, 0.0)),
    ("+z", (0.0, 0.0, 1.0)),
    ("-z", (0.0, 0.0, -1.0)),
    ("zero", (0.0, 0.0, 0.0)),
    ("+x_half", (0.5, 0.0, 0.0)),
)
#: The two bounds of ``step_response``, fixed on December 27, 2026, before the tool's response to a step sent
#: through the runner had been recorded in the simulator. A commanded copy counts as following its own command
#: when its net motion is within about 26 degrees of the commanded line and along it. A copy that was commanded
#: nothing counts as left alone when it stayed within a millimetre. The millimetre was chosen knowing the hold
#: of job 22526655 (19 micrometres in 60 steps). How much of a commanded step the tool covers has no bound: it
#: is the measurement.
STEP_DIRECTION_COSINE_BOUND = 0.9
STEP_ZERO_COPY_BOUND_M = 0.001
#: Before each round ``step_response`` commands nothing until no copy moves more than this in a control step. In
#: job 22542736 it did not wait, and at one copy each pattern began while the tool still coasted from the last.
SETTLED_M_PER_STEP = 2.0e-6
#: A copy counts as stopped, after its command goes to zero, once it moves less than this share of the step limit in
#: a control step and never more again within the leg: 2 mm/s at a limit of 40 mm/s.
STOPPED_SHARE_OF_LIMIT = 0.05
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


def ppo_config(save_interval=50, groups=(OBSERVATION_GROUP,), critic_only=()):
    """The skrl PPO file as rsl_rl 5.0.x's ``OnPolicyRunner`` configuration dictionary.

    ``groups`` are the observation groups the actor and the critic both read, one after the other. ``critic_only`` are
    the critic's alone: what is known in training and not on a robot.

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
        "obs_groups": {"actor": list(groups), "critic": [*groups, *critic_only]},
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


def _within(vector, length):
    """``vector`` scaled down, per copy, to at most ``length``."""
    size = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    return vector * (length / size.clamp(min=1e-12)).clamp(max=1.0)


class HeldSteps:
    """A policy output as a step of a target the tool is held to, with the orientation held.

    ``StepActions`` aims one step ahead of the measured position, every step. The joint drives then never have more
    than one step of error to push with: at one copy the tool settled at a fifth to a quarter of each step, and a zero
    output let it coast (job 22542736). Here the step is added to the last target. The pose sent is

        measured + within(reach, target - measured + brake_s * (commanded speed - measured speed))

    and the target itself is kept within ``reach_m`` of the tool, so a tool that is stopped by something is never
    commanded further ahead than that. The second term is there because the arm is lightly damped: a held target
    alone made a model of it swing past the stopping point. ``brake_s`` is the drives' own damping over their
    stiffness (40 / 800 s), which adds that damping once more, against the commanded speed. The model, and what it says
    about other values, is tools/model_step_response.py.

    It is for an arm that lags its target. A tool that jumped straight to every command would be thrown about by the
    second term, inside the reach.

    The target is kept between steps, so the policy is shown it (``observation``): the same output at the same pose
    gives a different command when the target stands elsewhere. The first two commands of an episode are
    ``StepActions``'s, because the pose read right after a reset may still be the old episode's.
    """

    def __init__(self, control_dt_s, max_speed_m_s=SCRIPTED_APPROACH_SPEED_M_S, reach_m=0.005, brake_s=0.05):
        self.control_dt_s, self.max_speed_m_s = float(control_dt_s), float(max_speed_m_s)
        self.reach_m, self.brake_s = float(reach_m), float(brake_s)
        if self.reach_m < self.max_step_m:
            raise ValueError("the reach must be at least one step")
        self.target = self.previous = self.age = None

    @property
    def max_step_m(self) -> float:
        return self.max_speed_m_s * self.control_dt_s

    def restart(self, ended):
        """Forget the target of every copy whose episode ended."""
        if self.age is not None:
            self.age = torch.where(ended, torch.zeros_like(self.age), self.age)

    def observation(self, tool_pose_b_wxyz):
        """Where the target stands from the tool along x, y and z, as a share of the reach. One row per copy.

        This and the tool's speed are all that the next command takes from earlier steps. It is zero while the next
        command will not use the target. Shares, not metres, because rsl_rl divides an observation by its spread
        plus 0.01: a spread of 2 mm written in metres would reach the network at a sixth of its size.
        """
        measured = tool_pose_b_wxyz[:, :3]
        if self.age is None:
            return torch.zeros_like(measured)
        unused = (self.age < 2).unsqueeze(-1)
        return torch.where(unused, torch.zeros_like(measured), (self.target - measured) / self.reach_m)

    def command(self, policy_output, tool_pose_b_wxyz, held_quaternion_wxyz):
        """The environment's action: the held target's pose and the held orientation, as xyz + wxyz."""
        if policy_output.shape[-1] != ACTION_SIZE:
            raise ValueError(f"expected {ACTION_SIZE} policy outputs per copy, got {policy_output.shape[-1]}")
        measured = tool_pose_b_wxyz[:, :3]
        step = torch.clamp(policy_output, -1.0, 1.0) * self.max_step_m
        if self.age is None:
            self.age = torch.zeros(len(measured), dtype=torch.long, device=measured.device)
            self.target, self.previous = measured.clone(), measured.clone()
        new = (self.age < 2).unsqueeze(-1)
        ahead = _within(torch.where(new, step, self.target - measured + step), self.reach_m)
        speed = torch.where(new, step, measured - self.previous) / self.control_dt_s
        lead = _within(ahead + self.brake_s * (step / self.control_dt_s - speed), self.reach_m)
        self.target, self.previous, self.age = measured + ahead, measured.clone(), self.age + 1
        return torch.cat((measured + lead, held_quaternion_wxyz), dim=-1)


class PruningVecEnv:
    """rsl_rl's ``VecEnv`` interface over the pruning environment.

    It follows Isaac Lab's own wrapper (``isaaclab_rl.rsl_rl.RslRlVecEnvWrapper``) for a direct environment:
    observations come from ``_get_observations``, an episode is done when it terminated or ran out of time, and
    running out of time is passed on as ``time_outs`` so the value is bootstrapped there. The one addition is
    ``StepActions`` between the policy and the environment. Like that wrapper it resets the environment once,
    because the runner never does.

    A step version that keeps something between steps has an ``observation``. It is published as a group of its own,
    ``STEP_TARGET_GROUP``, beside the environment's, which keeps its width.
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

    @property
    def observation_groups(self):
        """The groups the actor and the critic read with the step version in use."""
        return (OBSERVATION_GROUP, STEP_TARGET_GROUP) if hasattr(self.actions, "observation") else (OBSERVATION_GROUP,)

    @property
    def critic_only_groups(self):
        """What the environment gives beside that, for the critic only."""
        told = float(getattr(self.cfg, "goal_error_per_axis_m", 0.0))
        return (PRIVILEGED_GROUP,) if told > 0.0 else ()

    def _with_step_target(self, observations):
        if STEP_TARGET_GROUP not in self.observation_groups:
            return observations
        return {**observations, STEP_TARGET_GROUP: self.actions.observation(self.env._control_tool_pose_b())}

    def _observations(self, observations):
        from tensordict import TensorDict

        return TensorDict(observations, batch_size=[self.num_envs])

    def get_observations(self):
        return self._observations(self._with_step_target(self.env._get_observations()))

    def step(self, actions):
        command = self.actions.command(actions, self.env._control_tool_pose_b(), self._held_quaternion)
        observations, rewards, terminated, truncated, extras = self.env.step(command)
        restart = getattr(self.actions, "restart", None)
        if restart is not None:
            restart(terminated | truncated)
        extras = dict(extras)
        extras["time_outs"] = truncated
        # After the restart: a copy whose episode ended is not shown the old episode's target.
        observations = self._observations(self._with_step_target(observations))
        return observations, rewards, (terminated | truncated).to(dtype=torch.long), extras

    def close(self):
        return self.env.close()


#: What ``step_version`` in config/agents/protocol.yaml may say.
STEP_VERSIONS = {"StepActions": StepActions, "HeldSteps": HeldSteps}


def build_runner(env, log_dir=None):
    """The runner training uses: rsl_rl's ``OnPolicyRunner`` with the protocol's step version, on its robot only.

    With no ``log_dir`` it writes nothing and saves nothing.
    """
    from isaaclab_pruning.policies.protocol import assert_training_robot, assert_training_task, load_training_protocol

    protocol = load_training_protocol()
    assert_training_robot(protocol.robot)
    assert_training_task(env.cfg)
    actions = STEP_VERSIONS[protocol.step_version](control_dt_s=float(env.step_dt))
    return build_runner_on(PruningVecEnv(env, actions=actions), log_dir=log_dir)


def build_runner_on(vector_env, log_dir=None):
    """The same on a ``PruningVecEnv`` that already exists, for a caller that steps it before the runner does."""
    from rsl_rl.runners import OnPolicyRunner

    config = ppo_config(groups=vector_env.observation_groups, critic_only=vector_env.critic_only_groups)
    return OnPolicyRunner(vector_env, config, log_dir=log_dir, device=str(vector_env.device))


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


def _turned_deg(quaternion, held):
    """The angle between each copy's orientation and the held one, in degrees."""
    alignment = (quaternion * held).sum(dim=-1).abs().clamp(max=1.0)
    return torch.rad2deg(2.0 * torch.acos(alignment))


def _spread(values):
    """Median, smallest and largest of a tensor of figures, or ``None`` for an empty one."""
    if values.numel() == 0:
        return None
    return {
        "n": int(values.numel()),
        "median": float(values.median()),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def step_response(vector_env, leg_steps=30, settle_steps=240, stop_steps=0):
    """Command known steps, a different one per copy, out and back, and record how the tool follows.

    Each copy is dealt one of ``STEP_PATTERNS`` and given it for ``leg_steps`` control steps, then its negative
    for as many. It goes through ``PruningVecEnv.step``, the path the runner uses. With fewer copies than
    patterns the deal is repeated in rounds until every pattern has been commanded. Before each round nothing is
    commanded until every copy is at rest (``SETTLED_M_PER_STEP``), for at most ``settle_steps`` steps: a zero
    output sets no target to stop at, so a moving tool coasts. ``settling`` says how that went for each round.

    With ``stop_steps`` each round ends with that many zero outputs, sent while the tool still moves from the back
    leg. What a step means is the interface's own (``vector_env.actions``), and the report names it. What is
    reported, per pattern, over the copies that were dealt it:

      ratio_net_out     distance covered along the commanded line in the out leg, over the distance commanded
      ratio_first       the same for the first step alone
      ratio_steady_out  the same over the last third of the out leg
      ratio_net_back    the same for the back leg, along the reversed command
      off_axis_out_m    net motion across the commanded line at the end of the out leg
      direction_cosine  between the net motion of the out leg and the commanded line
      return_error_m    distance from the start after the back leg
      turned_deg        largest turn from the held orientation at any step
      moved_m           for a copy that was commanded nothing: its largest distance from where it started
      after_zero_m      largest distance from where the tool was when its command went to zero, in the stop leg
      swing_back_m      the furthest it then came back from the furthest point it had reached
      steps_to_stop     steps of the stop leg after which it stayed below ``STOPPED_SHARE_OF_LIMIT`` of the limit;
                        one more than the leg has when it never did

    ``applied_in_every_copy`` is true when every commanded copy moved along its own command (cosine at least
    ``STEP_DIRECTION_COSINE_BOUND``) and every uncommanded copy stayed within ``STEP_ZERO_COPY_BOUND_M``. A
    copy whose episode ended during its round is counted and left out of every figure.

    The robot's base is not rotated against the world in this environment, so this cannot tell a step applied
    in the base frame from one applied along the world's axes. It does tell positions apart: the copies stand
    at different places, and a command read as a world position would send all but the first far off.
    """
    env = vector_env.env
    copies, device = int(vector_env.num_envs), vector_env.device
    leg_steps = int(leg_steps)
    if leg_steps < 3:
        raise ValueError("a leg needs at least three steps")
    names = [name for name, _ in STEP_PATTERNS]
    outputs = torch.tensor([output for _, output in STEP_PATTERNS], device=device, dtype=torch.float32)
    rounds = -(-len(STEP_PATTERNS) // copies)
    held = vector_env._held_quaternion
    max_step = float(vector_env.actions.max_step_m)
    index = torch.arange(copies, device=device)
    tail = max(1, leg_steps // 3)
    kept = {key: [] for key in ("pattern", "size", "along", "first", "steady", "back", "off", "cosine")}
    kept.update({key: [] for key in ("returned", "far", "turned", "ended", "after_zero", "swing", "stop")})
    stop_steps, stopped_m = int(stop_steps), STOPPED_SHARE_OF_LIMIT * max_step
    series, reward_finite, settling = {}, True, []
    nothing = torch.zeros((copies, vector_env.num_actions), device=device)
    started = time.perf_counter()
    for round_index in range(rounds):
        settling.append({"steps": 0, "largest_last_step_m": None})
        while settling[-1]["steps"] < int(settle_steps):
            before = env._control_tool_pose_b()[:, :3].clone()
            vector_env.step(nothing)
            moved = torch.linalg.vector_norm(env._control_tool_pose_b()[:, :3] - before, dim=-1).max()
            settling[-1] = {"steps": settling[-1]["steps"] + 1, "largest_last_step_m": float(moved)}
            if settling[-1]["largest_last_step_m"] <= SETTLED_M_PER_STEP:
                break
        which = (index + round_index * copies) % len(STEP_PATTERNS)
        output = outputs[which]
        commanded = torch.clamp(output, -1.0, 1.0) * max_step
        size = torch.linalg.vector_norm(commanded, dim=-1)
        line = commanded / size.clamp(min=1e-12).unsqueeze(-1)
        start = env._control_tool_pose_b().clone()
        previous = start[:, :3].clone()
        ended = torch.zeros(copies, dtype=torch.bool, device=device)
        far = torch.zeros(copies, device=device)
        turned = torch.zeros(copies, device=device)
        along = []
        out_end = previous
        for sign in (1.0, -1.0):
            for _ in range(leg_steps):
                _, rewards, dones, _ = vector_env.step(sign * output)
                reward_finite = reward_finite and bool(torch.isfinite(rewards).all().item())
                ended |= dones.to(dtype=torch.bool)
                pose = env._control_tool_pose_b()
                # Along the line commanded in this leg: positive is following the command.
                along.append(((pose[:, :3] - previous) * line).sum(dim=-1) * sign)
                previous = pose[:, :3].clone()
                far = torch.maximum(far, torch.linalg.vector_norm(pose[:, :3] - start[:, :3], dim=-1))
                turned = torch.maximum(turned, _turned_deg(pose[:, 3:7], held))
            if sign > 0:
                out_end = previous.clone()
        back_end = previous.clone()
        after_zero, last_fast = torch.zeros(copies, device=device), torch.zeros(copies, device=device)
        furthest, swing = torch.zeros(copies, device=device), torch.zeros(copies, device=device)
        for step_index in range(1, stop_steps + 1):
            _, rewards, dones, _ = vector_env.step(nothing)
            reward_finite = reward_finite and bool(torch.isfinite(rewards).all().item())
            ended |= dones.to(dtype=torch.bool)
            pose = env._control_tool_pose_b()
            # Along the back leg's direction: positive is still going the way it went before the zero.
            along.append(-((pose[:, :3] - previous) * line).sum(dim=-1))
            moved = torch.linalg.vector_norm(pose[:, :3] - previous, dim=-1)
            last_fast = torch.where(moved > stopped_m, torch.full_like(last_fast, step_index), last_fast)
            previous = pose[:, :3].clone()
            carried = -((previous - back_end) * line).sum(dim=-1)
            furthest = torch.maximum(furthest, carried)
            swing = torch.maximum(swing, furthest - carried)
            after_zero = torch.maximum(after_zero, torch.linalg.vector_norm(previous - back_end, dim=-1))
            far = torch.maximum(far, torch.linalg.vector_norm(previous - start[:, :3], dim=-1))
            turned = torch.maximum(turned, _turned_deg(pose[:, 3:7], held))
        along = torch.stack(along)  # (2 * leg_steps + stop_steps, copies)
        net = out_end - start[:, :3]
        net_along = (net * line).sum(dim=-1)
        kept["pattern"].append(which)
        kept["size"].append(size)
        kept["along"].append(net_along)
        kept["first"].append(along[0])
        kept["steady"].append(along[leg_steps - tail : leg_steps].mean(dim=0))
        kept["back"].append(along[leg_steps : 2 * leg_steps].sum(dim=0))
        kept["off"].append(torch.linalg.vector_norm(net - net_along.unsqueeze(-1) * line, dim=-1))
        kept["cosine"].append(net_along / torch.linalg.vector_norm(net, dim=-1).clamp(min=1e-12))
        kept["returned"].append(torch.linalg.vector_norm(back_end - start[:, :3], dim=-1))
        kept["after_zero"].append(after_zero)
        kept["swing"].append(swing)
        kept["stop"].append(last_fast + 1.0)
        kept["far"].append(far)
        kept["turned"].append(turned)
        kept["ended"].append(ended)
        for number, name in enumerate(names):
            members = (which == number) & ~ended
            if name not in series and bool(members.any()) and float(size[members][0]) > 0.0:
                # Each step's distance along the command over the commanded step: the median copy of the pattern.
                ratios = along[:, members] / size[members].unsqueeze(0)
                series[name] = [float(value) for value in ratios.median(dim=1).values]
    data = {key: torch.cat(values) for key, values in kept.items()}
    alive = ~data["ended"]
    moving = alive & (data["size"] > 0)
    still = alive & (data["size"] == 0)
    scale = (data["size"] * leg_steps).clamp(min=1e-12)
    by_pattern = {}
    for number, name in enumerate(names):
        members = alive & (data["pattern"] == number)
        entry = {"policy_output": list(STEP_PATTERNS[number][1]), "copies": int(members.sum())}
        entry["turned_deg"] = _spread(data["turned"][members])
        if float(outputs[number].abs().sum()) == 0.0:
            entry["moved_m"] = _spread(data["far"][members])
        else:
            entry["commanded_step_m"] = float(outputs[number].abs().max()) * max_step
            entry["ratio_net_out"] = _spread((data["along"] / scale)[members])
            entry["ratio_first"] = _spread((data["first"] / data["size"].clamp(min=1e-12))[members])
            entry["ratio_steady_out"] = _spread((data["steady"] / data["size"].clamp(min=1e-12))[members])
            entry["ratio_net_back"] = _spread((data["back"] / scale)[members])
            entry["off_axis_out_m"] = _spread(data["off"][members])
            entry["direction_cosine"] = _spread(data["cosine"][members])
            entry["return_error_m"] = _spread(data["returned"][members])
            entry["ratio_per_step_median_copy"] = series.get(name)
            if stop_steps:
                entry["after_zero_m"] = _spread(data["after_zero"][members])
                entry["swing_back_m"] = _spread(data["swing"][members])
                entry["steps_to_stop"] = _spread(data["stop"][members])
        by_pattern[name] = entry
    # A figure that is not a number fails its bound.
    followed = moving & (data["along"] > 0) & (data["cosine"] >= STEP_DIRECTION_COSINE_BOUND)
    left_alone = still & (data["far"] <= STEP_ZERO_COPY_BOUND_M)
    held_ok = alive & (data["turned"] <= HOLD_ANGLE_BOUND_DEG)
    commanded_n, uncommanded_n = int(moving.sum()), int(still.sum())
    return {
        "what": "known steps commanded through the runner's interface, a different one per copy, out and back",
        "actions": type(vector_env.actions).__name__,
        "leg_steps": leg_steps,
        "stop_steps": stop_steps,
        "rounds": rounds,
        "settling": settling,
        "at_rest_before_every_round": all(
            item["largest_last_step_m"] is not None and item["largest_last_step_m"] <= SETTLED_M_PER_STEP
            for item in settling
        ),
        "copies": copies,
        "step_limit_m": max_step,
        "wall_s": time.perf_counter() - started,
        "direction_cosine_bound": STEP_DIRECTION_COSINE_BOUND,
        "zero_copy_bound_m": STEP_ZERO_COPY_BOUND_M,
        "angle_bound_deg": HOLD_ANGLE_BOUND_DEG,
        "commanded": commanded_n,
        "commanded_and_followed_their_own_command": int(followed.sum()),
        "uncommanded": uncommanded_n,
        "uncommanded_and_left_alone": int(left_alone.sum()),
        "applied_in_every_copy": bool(
            commanded_n > 0 and int(followed.sum()) == commanded_n and int(left_alone.sum()) == uncommanded_n
        ),
        "orientation_held": bool(int(alive.sum()) > 0 and int(held_ok.sum()) == int(alive.sum())),
        "smallest_direction_cosine": float(data["cosine"][moving].min()) if commanded_n else None,
        "largest_turned_deg": float(data["turned"][alive].max()) if int(alive.sum()) else None,
        "ratio_net_out_all_commanded": _spread((data["along"] / scale)[moving]),
        "episodes_ended_during_a_round": int(data["ended"].sum()),
        "reward_finite": reward_finite,
        "patterns": by_pattern,
    }


class MotionRecorder:
    """What the tool does while the runner collects: commanded step against distance moved, every control step.

    ``before`` is called with the policy's output just before a step and ``after`` with the step's ``dones``.
    A copy whose episode ended in a step is left out of that step, because its tool was put back at the start.
    It is left out of the step after as well, in case the pose read right after a reset is not yet the new
    episode's. What that next step looked like is kept apart, in ``first_step_after_reset``: a jump there
    would say the runner built its command on a pose from before the reset.

    Reading the pose twice a step costs time, so a timing made with this on is labelled as such.
    """

    def __init__(self, vector_env, steps_per_iteration):
        self.vector_env, self.env = vector_env, vector_env.env
        self.steps_per_iteration = int(steps_per_iteration)
        device, copies = vector_env.device, int(vector_env.num_envs)
        self.origin = self.env._control_tool_pose_b()[:, :3].clone()
        self.path = torch.zeros(copies, device=device)
        self.far = torch.zeros(copies, device=device)
        self.settling = torch.zeros(copies, device=device, dtype=torch.bool)
        self.largest_far = torch.zeros((), device=device)
        self.largest_turn = torch.zeros((), device=device)
        self.resets = torch.zeros((), device=device, dtype=torch.long)
        self.after_reset = {key: torch.zeros((), device=device) for key in ("count", "moved", "largest")}
        self.rows, self.steps = [], 0
        self._clear()

    def _clear(self):
        device = self.vector_env.device
        self.sums = {key: torch.zeros((), device=device) for key in ("commanded", "moved", "along", "count")}
        self.row_resets = torch.zeros((), device=device, dtype=torch.long)

    def before(self, policy_output):
        self.position = self.env._control_tool_pose_b()[:, :3].clone()
        self.commanded = torch.clamp(policy_output.detach(), -1.0, 1.0) * float(self.vector_env.actions.max_step_m)

    def after(self, dones):
        pose = self.env._control_tool_pose_b()
        ended = dones.to(dtype=torch.bool)
        counted = ~ended & ~self.settling
        nothing = torch.zeros_like(self.path)
        moved = pose[:, :3] - self.position
        size = torch.linalg.vector_norm(self.commanded, dim=-1)
        along = (moved * self.commanded).sum(dim=-1) / size.clamp(min=1e-12)
        distance = torch.linalg.vector_norm(moved, dim=-1)
        self.sums["commanded"] += torch.where(counted, size, nothing).sum()
        self.sums["moved"] += torch.where(counted, distance, nothing).sum()
        self.sums["along"] += torch.where(counted, along, nothing).sum()
        self.sums["count"] += counted.sum()
        self.path += torch.where(counted, distance, nothing)
        # The first step of a copy after its reset: counted nowhere above, and kept here.
        first = self.settling & ~ended
        self.after_reset["count"] += first.sum()
        self.after_reset["moved"] += torch.where(first, distance, nothing).sum()
        self.after_reset["largest"] = torch.maximum(
            self.after_reset["largest"], torch.where(first, distance, nothing).max()
        )
        # A copy that was reset starts again from where it is once that first step is over.
        restart = ended | self.settling
        self.origin = torch.where(restart.unsqueeze(-1), pose[:, :3], self.origin)
        self.resets += ended.sum()
        self.row_resets += ended.sum()
        self.far = torch.linalg.vector_norm(pose[:, :3] - self.origin, dim=-1)
        self.largest_far = torch.maximum(self.largest_far, self.far.max())
        turned = _turned_deg(pose[:, 3:7], self.vector_env._held_quaternion)
        self.largest_turn = torch.maximum(self.largest_turn, torch.where(counted, turned, nothing).max())
        self.settling = ended
        self.steps += 1
        if self.steps % self.steps_per_iteration == 0:
            self.rows.append(self._row())
            self._clear()

    def _row(self):
        count = max(float(self.sums["count"]), 1.0)
        commanded = float(self.sums["commanded"])
        return {
            "copy_steps_counted": int(self.sums["count"]),
            "copies_reset": int(self.row_resets),
            "commanded_step_mean_m": commanded / count,
            "moved_per_step_mean_m": float(self.sums["moved"]) / count,
            "along_ratio": float(self.sums["along"]) / commanded if commanded > 0 else None,
            "distance_from_start_median_m": float(self.far.median()),
            "distance_from_start_largest_m": float(self.far.max()),
        }

    def report(self):
        ratios = [row["along_ratio"] for row in self.rows if row["along_ratio"] is not None]
        first = float(self.after_reset["count"])
        return {
            "what": "the tool's motion while the runner collected: per iteration, means over copies and steps",
            "steps": self.steps,
            "per_iteration": self.rows,
            "along_ratio_median_iteration": statistics.median(ratios) if ratios else None,
            "path_length_per_copy_mean_m": float(self.path.mean()),
            "largest_distance_from_start_m": float(self.largest_far),
            "largest_turned_deg": float(self.largest_turn),
            "copies_reset": int(self.resets),
            "first_step_after_reset": {
                "copy_steps": int(first),
                "moved_mean_m": float(self.after_reset["moved"]) / first if first else None,
                "moved_largest_m": float(self.after_reset["largest"]) if first else None,
                "note": "left out of every other figure; a step is at most the limit on each axis, so at most 1.73 "
                "times the limit in all, and a much larger figure says the pose read right after a reset was not "
                "yet the new episode's",
            },
            "along_ratio_note": "distance moved along each step's commanded direction over the commanded distance; "
            "the policy's output is noise around its mean, so each step points a new way",
        }


def timed_iterations(vector_env, iterations, synchronize=None, motion=False):
    """Build the runner on ``vector_env``, run ``iterations`` of it, and report what they cost.

    ``synchronize`` waits for queued GPU work; it is called before the clock starts and before it stops. PPO
    updates run, so the weights change. Nothing is evaluated and nothing is saved. With ``motion`` the tool's
    position is read before and after every control step (``MotionRecorder``).
    """
    synchronize = synchronize or (lambda: None)
    steps_per_iteration = int(ppo_config()["num_steps_per_env"])
    runner = build_runner_on(vector_env)
    before = [parameter.detach().clone() for parameter in runner.alg.actor.parameters()]
    counted = {"steps": 0, "ended": torch.zeros((), device=vector_env.device, dtype=torch.long)}
    plain_step = vector_env.step
    recording = {"recorder": MotionRecorder(vector_env, steps_per_iteration) if motion else None, "error": None}

    def record(method, argument):
        """The recording must not cost the iterations: its first error ends it and is kept."""
        if recording["recorder"] is None or recording["error"] is not None:
            return
        try:
            getattr(recording["recorder"], method)(argument)
        except Exception as error:  # noqa: BLE001 - the timing is worth more than the recording
            recording["error"] = repr(error)

    def counting_step(actions):
        record("before", actions)
        result = plain_step(actions)
        counted["steps"] += 1
        counted["ended"] += result[2].sum()
        record("after", result[2])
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
    motion_report = {}
    if recording["recorder"] is not None:
        try:
            motion_report = {"motion": recording["recorder"].report()}
        except Exception as error:  # noqa: BLE001
            recording["error"] = recording["error"] or repr(error)
        if recording["error"] is not None:
            motion_report["motion_error"] = recording["error"]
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
        "observation_widths": {name: int(value.shape[-1]) for name, value in vector_env.get_observations().items()},
        "actor_reads": list(vector_env.observation_groups),
        "actor_first_layer_inputs": int(next(p for p in after if p.ndim == 2).shape[1]),
        "actor_parameters": int(sum(parameter.numel() for parameter in after)),
        "actor_changed": bool(any(not torch.equal(a, b) for a, b in zip(before, after, strict=True))),
        "parameters_finite": bool(all(torch.isfinite(parameter).all().item() for parameter in after)),
        "learning_rate_after": float(runner.alg.learning_rate),
        "checkpoint_written": runner.logger.writer is not None,
        "motion_recorded": recording["recorder"] is not None,
        **motion_report,
    }
