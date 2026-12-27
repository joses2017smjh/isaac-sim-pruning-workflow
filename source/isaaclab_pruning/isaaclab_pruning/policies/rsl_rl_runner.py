"""Wire the pruning environment to rsl_rl's PPO. A runner, not a trained policy.

The repository's PPO numbers were written for skrl (``config/agents/skrl_ppo_cfg.yaml``). The simulator's Python
has rsl_rl 5.0.1 and no skrl, so this module carries the same numbers to rsl_rl. Three pieces, each small enough
to check on a CPU:

  ppo_config      the skrl file's numbers as the configuration dictionary rsl_rl's ``OnPolicyRunner`` takes, and
                  a list of what has no counterpart there.
  StepActions     what a policy's output means. The environment's own action is an absolute tool pose with a
                  unit quaternion, which a Gaussian policy cannot emit. The policy gives a Cartesian step
                  instead, bounded to the scripted approach's speed, and the orientation is held.
  PruningVecEnv   rsl_rl's vectorised-environment interface over the environment.

``build_runner`` puts them together. Importing this module trains nothing and needs neither rsl_rl nor Isaac.
The roadmap's gate stands: no learned policy is reported without the scripted and the oracle baseline
(``policies.protocol.assert_ready_for_policy_claim``), and ``tools/train.py`` still refuses to start.
"""

from __future__ import annotations

import math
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
#: Parts of the skrl file that rsl_rl 5.0.x has no setting for. They are named, not silently dropped.
NOT_TRANSLATED = (
    "value_preprocessor: skrl standardises the value targets; rsl_rl does not",
    "models.separate=false: skrl shares one network between policy and value; rsl_rl builds two",
    "value_clip: rsl_rl clips the value loss with the policy's own clip_param, so the two must be equal",
)


def _skrl_ppo():
    text = resources.files("isaaclab_pruning.config.agents").joinpath("skrl_ppo_cfg.yaml").read_text(encoding="utf-8")
    return yaml.safe_load(text)


def ppo_config(save_interval=50):
    """The skrl PPO file as rsl_rl 5.0.x's ``OnPolicyRunner`` configuration dictionary."""
    source = _skrl_ppo()
    agent, policy, value = source["agent"], source["models"]["policy"], source["models"]["value"]
    if agent["class"] != "PPO" or agent["learning_rate_scheduler"] != "KLAdaptiveLR":
        raise ValueError("the skrl file is no longer PPO with the KL-adaptive learning rate; translate it again")
    if float(agent["value_clip"]) != float(agent["ratio_clip"]) or not agent["clip_predicted_values"]:
        raise ValueError("rsl_rl clips values with clip_param: the skrl value_clip must equal ratio_clip")
    if agent["state_preprocessor"] != "RunningStandardScaler":
        raise ValueError("the skrl file no longer standardises observations; translate it again")

    def network(model):
        (layers,) = model["network"]
        if layers["activations"] != "elu":
            raise ValueError("the skrl networks are no longer elu; translate them again")
        return [int(width) for width in layers["layers"]]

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
    from rsl_rl.runners import OnPolicyRunner

    vector_env = PruningVecEnv(env)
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
