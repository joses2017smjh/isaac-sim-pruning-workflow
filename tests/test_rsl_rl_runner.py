"""The rsl_rl runner: the skrl numbers carried over, what a policy output means, and the environment interface."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source/isaaclab_pruning"))

from isaaclab_pruning.policies import rsl_rl_runner as runner  # noqa: E402


@pytest.fixture
def check():
    spec = importlib.util.spec_from_file_location("check_rsl_rl_runner", ROOT / "tools/check_rsl_rl_runner.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_skrl_numbers_arrive_in_the_rsl_rl_configuration_unchanged():
    config = runner.ppo_config()
    assert config["num_steps_per_env"] == 32
    algorithm = config["algorithm"]
    assert (algorithm["num_learning_epochs"], algorithm["num_mini_batches"]) == (8, 8)
    assert (algorithm["gamma"], algorithm["lam"], algorithm["learning_rate"]) == (0.99, 0.95, 3.0e-4)
    assert (algorithm["clip_param"], algorithm["max_grad_norm"]) == (0.2, 1.0)
    assert (algorithm["value_loss_coef"], algorithm["entropy_coef"]) == (2.0, 0.0)
    assert (algorithm["schedule"], algorithm["desired_kl"]) == ("adaptive", 0.008)
    # The runner reads these two keys on every iteration; they must be present even when unused.
    assert algorithm["rnd_cfg"] is None and algorithm["symmetry_cfg"] is None
    for model in (config["actor"], config["critic"]):
        assert model["hidden_dims"] == [256, 128, 64] and model["activation"] == "elu"
        assert model["obs_normalization"] is True
    assert config["actor"]["distribution_cfg"] == {
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "log",
    }
    assert "distribution_cfg" not in config["critic"]
    assert config["obs_groups"] == {"actor": ["policy"], "critic": ["policy"]}
    # Two calls give two dictionaries: the runner pops keys out of the one it is handed.
    assert runner.ppo_config() == config and runner.ppo_config()["actor"] is not config["actor"]


def test_every_setting_in_the_skrl_file_is_accounted_for_exactly_once():
    settings = dict(runner._leaves(runner._skrl_ppo()))
    groups = [set(runner.CARRIED), set(runner.REQUIRED), set(runner.NOT_CARRIED), {runner.VALUE_CLIP}]
    assert sum(len(group) for group in groups) == len(set().union(*groups))  # no setting is in two groups
    assert set().union(*groups) == set(settings)
    assert len(settings) == 53
    # The ones a reader would most expect to be silently lost.
    assert "models.policy.max_log_std" in runner.NOT_CARRIED and "seed" in runner.NOT_CARRIED
    assert runner.REQUIRED["agent.time_limit_bootstrap"][0] is True
    assert any("1e-5 and 1e-2" in line for line in runner.NOT_IN_THE_FILE)


@pytest.mark.parametrize(
    "change,message",
    [
        (lambda source: source["agent"].update(value_clip=0.3), "value_clip must equal ratio_clip"),
        (lambda source: source["agent"].update(learning_rate_scheduler="StepLR"), "holds only for 'KLAdaptiveLR'"),
        (lambda source: source["agent"].update(state_preprocessor=None), "holds only for 'RunningStandardScaler'"),
        (lambda source: source["models"]["policy"]["network"][0].update(activations="relu"), "holds only for 'elu'"),
        (lambda source: source["agent"].update(time_limit_bootstrap=False), "time_limit_bootstrap is False"),
        (lambda source: source["agent"].update(rewards_shaper_scale=0.1), "rewards_shaper_scale is 0.1"),
        (lambda source: source["agent"].update(state_preprocessor_kwargs={}), "state_preprocessor_kwargs"),
        # A setting nobody has looked at is refused, not dropped.
        (lambda source: source["agent"].update(mixed_precision=True), "never looked at: .'agent.mixed_precision'."),
        (lambda source: source["agent"].pop("lambda"), "no longer has settings this translation reads"),
    ],
)
def test_a_skrl_file_that_no_longer_translates_is_refused(monkeypatch, change, message):
    source = runner._skrl_ppo()
    change(source)
    monkeypatch.setattr(runner, "_skrl_ppo", lambda: source)
    with pytest.raises(ValueError, match=message):
        runner.ppo_config()


def test_a_policy_output_is_a_bounded_step_from_the_measured_position_with_the_orientation_held():
    actions = runner.StepActions(control_dt_s=1.0 / 60.0)
    # The scripted approach's 4 mm per 0.1 s frame, at 60 control steps a second.
    assert actions.max_step_m == pytest.approx(0.04 / 60.0)
    pose = torch.tensor([[0.10, 0.20, 0.30, 0.0, 1.0, 0.0, 0.0], [0.50, 0.60, 0.70, 0.0, 0.0, 1.0, 0.0]])
    held = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    output = torch.tensor([[9.0, -9.0, 0.5], [0.0, float("inf"), -1.0]])
    command = actions.command(output, pose, held)
    step = actions.max_step_m
    expected = torch.tensor([[0.10 + step, 0.20 - step, 0.30 + 0.5 * step], [0.50, 0.60 + step, 0.70 - step]])
    torch.testing.assert_close(command[:, :3], expected)
    # The orientation commanded is the held one, never the measured one and never the policy's.
    assert torch.equal(command[:, 3:], held)
    with pytest.raises(ValueError, match="3 policy outputs"):
        actions.command(torch.zeros((2, 7)), pose, held)


def test_the_environment_interface_steps_resets_once_and_passes_time_outs_on(monkeypatch, check):
    monkeypatch.setattr(runner.PruningVecEnv, "_observations", lambda self, observations: observations)
    env = check.StandInEnv(4, max_episode_length=3)
    resets = []
    reset = env.reset
    monkeypatch.setattr(env, "reset", lambda: resets.append(1) or reset())
    vector = runner.PruningVecEnv(env)
    assert resets == [1]  # the runner never resets, so the interface does, once
    env.target = torch.tensor([10.0, 10.0, 10.0])  # out of reach now, so an episode can only run out of time
    assert (vector.num_envs, vector.num_actions, vector.max_episode_length) == (4, 3, 3)
    assert vector.get_observations()["policy"].shape == (4, check.OBSERVATION_WIDTH)
    before = env.position.clone()
    observations, rewards, dones, extras = vector.step(torch.full((4, 3), 5.0))
    assert observations["policy"].shape == (4, check.OBSERVATION_WIDTH) and rewards.shape == (4,)
    assert dones.dtype == torch.long and "time_outs" in extras
    moved = (env.commands[-1][:, :3] - before).abs().amax()
    assert float(moved) <= vector.actions.max_step_m + check.STEP_TOLERANCE_M
    for _ in range(2):
        _, _, dones, extras = vector.step(torch.zeros((4, 3)))
    # The third step is the episode's last: done, and a time-out, so the value is bootstrapped there.
    assert bool(dones.all()) and bool(extras["time_outs"].all())
    vector.episode_length_buf = torch.ones(4, dtype=torch.long)
    assert bool((env.episode_length_buf == 1).all())


def test_importing_the_runner_needs_neither_the_trainer_nor_the_simulator():
    source = (ROOT / "source/isaaclab_pruning/isaaclab_pruning/policies/rsl_rl_runner.py").read_text()
    top_level = set()
    for node in ast.parse(source).body:
        if isinstance(node, ast.Import):
            top_level |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            top_level.add((node.module or "").split(".")[0])
    assert top_level == {"__future__", "math", "statistics", "time", "dataclasses", "importlib", "torch", "yaml"}
    # Nothing in it saves a policy, and the entry point still refuses to train.
    assert "torch.save" not in source and ".save(" not in source
    assert "PPO runner is not implemented" in (ROOT / "tools/train.py").read_text()


def _plain_interface(monkeypatch, env):
    monkeypatch.setattr(runner.PruningVecEnv, "_observations", lambda self, observations: observations)
    return runner.PruningVecEnv(env)


def test_a_zero_step_that_holds_is_inside_the_bounds(monkeypatch, check):
    env = check.StandInEnv(4, max_episode_length=1000)
    report = runner.hold_check(_plain_interface(monkeypatch, env), 25)
    assert report["largest_moved_m"] == 0.0 and report["largest_turned_deg"] == 0.0
    assert report["within_bounds"] and report["episodes_ended"] == 0 and report["reward_finite"]
    assert [sample["step"] for sample in report["samples"]] == [10, 20, 25]
    assert (report["position_bound_m"], report["angle_bound_deg"]) == (0.02, 5.0)


def test_the_hold_check_sees_a_tool_that_drifts_and_one_that_turns(monkeypatch, check):
    class Drifting(check.StandInEnv):
        def step(self, command):
            result = super().step(command)
            self.position[:, 2] -= 0.001  # sags a millimetre after every step, whatever was commanded
            return result

    report = runner.hold_check(_plain_interface(monkeypatch, Drifting(3, max_episode_length=1000)), 30)
    assert report["largest_moved_m"] == pytest.approx(0.030, abs=1e-5) and not report["within_bounds"]
    assert report["samples"][0]["moved_m"] == pytest.approx(0.010, abs=1e-5)

    class Turning(check.StandInEnv):
        """Reports its orientation in the other quaternion order once it has been stepped."""

        stepped = False

        def step(self, command):
            self.stepped = True
            return super().step(command)

        def _control_tool_pose_b(self):
            pose = super()._control_tool_pose_b().clone()
            if self.stepped:
                pose[:, 3:] = torch.tensor([0.0, 0.0, 0.0, 1.0])
            return pose

    report = runner.hold_check(_plain_interface(monkeypatch, Turning(2, max_episode_length=1000)), 5)
    assert report["largest_turned_deg"] == pytest.approx(180.0) and report["largest_moved_m"] == 0.0
    assert not report["within_bounds"]

    class Broken(check.StandInEnv):
        def _control_tool_pose_b(self):
            return super()._control_tool_pose_b() * float("nan")

    # A figure that is not a number is outside the bounds, never inside them.
    assert not runner.hold_check(_plain_interface(monkeypatch, Broken(2, max_episode_length=1000)), 3)["within_bounds"]


def test_the_loop_runs_on_the_installed_trainer(check):
    pytest.importorskip("rsl_rl")
    report = check.check(num_envs=8, iterations=2, hold_steps=10)
    measured = report["iterations"]
    assert measured["count"] == 2 and measured["control_steps"] == 64 and measured["environment_steps"] == 512
    assert report["steps_seen_by_the_stand_in"] == report["steps_expected"] == 74
    assert measured["actor_changed"] and measured["parameters_finite"] and not measured["checkpoint_written"]
    assert report["hold"]["within_bounds"] and report["hold"]["largest_moved_m"] == 0.0
