"""The rsl_rl runner: the skrl numbers carried over, what a policy output means, and the environment interface."""

from __future__ import annotations

import ast
import importlib.util
import re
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


def _still(check, copies, **kwargs):
    """A stand-in in which no episode ends: its tool goes exactly where it is told."""
    return check.StandInEnv(copies, max_episode_length=10**9, reach_m=0.0, **kwargs)


def test_a_tool_that_goes_where_it_is_told_covers_every_step_along_its_own_command(monkeypatch, check):
    report = runner.step_response(_plain_interface(monkeypatch, _still(check, 16)), leg_steps=12)
    assert report["rounds"] == 1 and report["copies"] == 16 and report["leg_steps"] == 12
    assert (report["commanded"], report["uncommanded"]) == (14, 2)
    assert report["commanded_and_followed_their_own_command"] == 14 and report["uncommanded_and_left_alone"] == 2
    assert report["applied_in_every_copy"] and report["orientation_held"] and report["reward_finite"]
    assert report["episodes_ended_during_a_round"] == 0
    assert list(report["patterns"]) == ["+x", "-x", "+y", "-y", "+z", "-z", "zero", "+x_half"]
    for name, entry in report["patterns"].items():
        assert entry["copies"] == 2
        if name == "zero":
            assert entry["moved_m"]["max"] == 0.0 and "ratio_net_out" not in entry
            continue
        for figure in ("ratio_net_out", "ratio_first", "ratio_steady_out", "ratio_net_back"):
            assert entry[figure]["min"] == pytest.approx(1.0, abs=2e-3) == entry[figure]["max"], (name, figure)
        assert entry["direction_cosine"]["min"] == pytest.approx(1.0, abs=1e-4)
        assert entry["off_axis_out_m"]["max"] < 1e-6 and entry["return_error_m"]["max"] < 1e-6
        assert len(entry["ratio_per_step_median_copy"]) == 24
        assert entry["ratio_per_step_median_copy"][0] == pytest.approx(1.0, abs=2e-3)
    # Half the output is half the step.
    assert report["patterns"]["+x_half"]["commanded_step_m"] == pytest.approx(report["step_limit_m"] / 2)
    assert report["patterns"]["+x"]["commanded_step_m"] == pytest.approx(runner.SCRIPTED_APPROACH_SPEED_M_S / 60.0)
    assert (report["direction_cosine_bound"], report["zero_copy_bound_m"]) == (0.9, 0.001)


@pytest.mark.parametrize("copies, rounds", [(1, 8), (3, 3), (4, 2), (8, 1), (9, 1)])
def test_with_fewer_copies_than_patterns_the_deal_is_repeated_until_each_was_commanded(
    monkeypatch, check, copies, rounds
):
    env = _still(check, copies)
    report = runner.step_response(_plain_interface(monkeypatch, env), leg_steps=3)
    # One step to see that the tool is at rest, three out and three back, in each round.
    assert report["rounds"] == rounds and len(env.commands) == rounds * 7
    assert report["settling"] == [{"steps": 1, "largest_last_step_m": 0.0}] * rounds
    assert report["at_rest_before_every_round"]
    assert all(entry["copies"] >= 1 for entry in report["patterns"].values())
    assert sum(entry["copies"] for entry in report["patterns"].values()) == rounds * copies
    assert report["applied_in_every_copy"]
    with pytest.raises(ValueError, match="three steps"):
        runner.step_response(_plain_interface(monkeypatch, _still(check, 2)), leg_steps=2)


def test_the_step_response_reports_a_tool_that_covers_half_of_each_step(monkeypatch, check):
    class Lagging(check.StandInEnv):
        def step(self, command):
            halfway = command.clone()
            halfway[:, :3] = self.position + 0.5 * (command[:, :3] - self.position)
            return super().step(halfway)

    report = runner.step_response(_plain_interface(monkeypatch, Lagging(8, max_episode_length=10**9, reach_m=0.0)), 9)
    assert report["applied_in_every_copy"]  # slow, but along its own line
    assert report["ratio_net_out_all_commanded"]["median"] == pytest.approx(0.5, abs=2e-3)
    assert report["patterns"]["-y"]["ratio_steady_out"]["median"] == pytest.approx(0.5, abs=2e-3)
    assert report["patterns"]["-y"]["return_error_m"]["max"] < 1e-6


def test_one_copys_command_sent_to_every_copy_is_seen(monkeypatch, check):
    class Broadcast(check.StandInEnv):
        """Moves every copy by the first copy's step."""

        def step(self, command):
            same = command.clone()
            same[:, :3] = self.position + (command[0, :3] - self.position[0])
            return super().step(same)

    report = runner.step_response(
        _plain_interface(monkeypatch, Broadcast(16, max_episode_length=10**9, reach_m=0.0)), 6
    )
    assert not report["applied_in_every_copy"]
    # The two +x copies and the +x half copies moved along +x; nobody else followed, and nobody was left alone.
    assert report["commanded_and_followed_their_own_command"] == 4 and report["uncommanded_and_left_alone"] == 0
    assert report["smallest_direction_cosine"] == pytest.approx(-1.0, abs=1e-4)
    assert report["patterns"]["zero"]["moved_m"]["max"] == pytest.approx(6 * report["step_limit_m"], rel=1e-3)


def test_a_step_applied_along_the_wrong_axis_or_a_turning_tool_is_seen(monkeypatch, check):
    class Swapped(check.StandInEnv):
        def step(self, command):
            wrong = command.clone()
            step = command[:, :3] - self.position
            wrong[:, :3] = self.position + step[:, [1, 0, 2]]
            return super().step(wrong)

    report = runner.step_response(_plain_interface(monkeypatch, Swapped(8, max_episode_length=10**9, reach_m=0.0)), 6)
    assert not report["applied_in_every_copy"]
    assert report["commanded_and_followed_their_own_command"] == 2  # the two z copies
    assert report["patterns"]["+x"]["direction_cosine"]["max"] == pytest.approx(0.0, abs=1e-3)
    assert report["patterns"]["+x"]["off_axis_out_m"]["median"] == pytest.approx(6 * report["step_limit_m"], rel=1e-3)

    class Turning(check.StandInEnv):
        stepped = False

        def step(self, command):
            self.stepped = True
            return super().step(command)

        def _control_tool_pose_b(self):
            pose = super()._control_tool_pose_b().clone()
            if self.stepped:
                pose[:, 3:] = torch.tensor([0.0, 0.0, 0.0, 1.0])
            return pose

    report = runner.step_response(_plain_interface(monkeypatch, Turning(8, max_episode_length=10**9, reach_m=0.0)), 3)
    assert report["applied_in_every_copy"] and not report["orientation_held"]
    assert report["largest_turned_deg"] == pytest.approx(180.0)

    class Broken(check.StandInEnv):
        def _control_tool_pose_b(self):
            return super()._control_tool_pose_b() * float("nan")

    # A figure that is not a number fails its bound.
    report = runner.step_response(_plain_interface(monkeypatch, Broken(8, max_episode_length=10**9, reach_m=0.0)), 3)
    assert not report["applied_in_every_copy"] and not report["orientation_held"]


def test_a_copy_whose_episode_ended_in_its_round_is_counted_and_left_out(monkeypatch, check):
    env = check.StandInEnv(8, max_episode_length=5, reach_m=0.0)  # every copy times out on the fifth step
    report = runner.step_response(_plain_interface(monkeypatch, env), leg_steps=4)
    assert report["episodes_ended_during_a_round"] == 8 and report["commanded"] == 0
    assert not report["applied_in_every_copy"] and report["ratio_net_out_all_commanded"] is None
    assert report["patterns"]["+x"]["copies"] == 0 and report["patterns"]["+x"]["ratio_net_out"] is None


def test_the_motion_recorder_sets_distance_moved_against_the_step_commanded(monkeypatch, check):
    class Lagging(check.StandInEnv):
        def step(self, command):
            halfway = command.clone()
            halfway[:, :3] = self.position + 0.5 * (command[:, :3] - self.position)
            return super().step(halfway)

    env = Lagging(4, max_episode_length=7, reach_m=0.0)
    vector = _plain_interface(monkeypatch, env)
    recorder = runner.MotionRecorder(vector, steps_per_iteration=5)
    output = torch.tensor([[1.0, 0.0, 0.0], [0.0, -3.0, 0.0], [0.0, 0.0, 0.5], [0.0, 0.0, 0.0]])
    limit = vector.actions.max_step_m
    for _ in range(10):
        recorder.before(output)
        _, _, dones, _ = vector.step(output)
        recorder.after(dones)
    report = recorder.report()
    assert report["steps"] == 10 and len(report["per_iteration"]) == 2
    first, second = report["per_iteration"]
    # Commanded: one full step, one clipped to a full step, one half step, one zero. Half of each is covered.
    assert first["commanded_step_mean_m"] == pytest.approx(2.5 * limit / 4, rel=1e-3)
    assert first["moved_per_step_mean_m"] == pytest.approx(1.25 * limit / 4, rel=1e-3)
    assert first["along_ratio"] == pytest.approx(0.5, abs=2e-3)
    assert first["distance_from_start_largest_m"] == pytest.approx(5 * 0.5 * limit, rel=1e-3)
    assert (first["copy_steps_counted"], first["copies_reset"]) == (20, 0)
    # Every copy timed out once, on the seventh step. That step is left out, and so is the one after it.
    assert report["copies_reset"] == 4 and (second["copy_steps_counted"], second["copies_reset"]) == (12, 4)
    assert second["along_ratio"] == pytest.approx(0.5, abs=2e-3)
    assert report["path_length_per_copy_mean_m"] == pytest.approx(8 * 1.25 * limit / 4, rel=1e-3)
    assert report["largest_distance_from_start_m"] == pytest.approx(6 * 0.5 * limit, rel=1e-3)
    # The copy starts again where it is after that next step: two more steps from there.
    assert second["distance_from_start_largest_m"] == pytest.approx(2 * 0.5 * limit, rel=1e-3)
    after = report["first_step_after_reset"]
    assert after["copy_steps"] == 4 and after["moved_mean_m"] == pytest.approx(1.25 * limit / 4, rel=1e-3)
    assert after["moved_largest_m"] == pytest.approx(0.5 * limit, rel=1e-3)
    assert report["largest_turned_deg"] == 0.0 and report["along_ratio_median_iteration"] == pytest.approx(
        0.5, abs=2e-3
    )


def test_a_pose_that_is_stale_right_after_a_reset_shows_only_in_the_step_kept_apart(monkeypatch, check):
    class Stale(check.StandInEnv):
        """After a reset the pose read is still the old episode's, until the next step.

        The tool has a top speed, as a real one does: it covers at most one step limit towards its command.
        """

        stale = None

        def step(self, command):
            self.stale = None
            before = self.position.clone()
            reachable = command.clone()
            wanted = command[:, :3] - self.position
            length = torch.linalg.vector_norm(wanted, dim=-1, keepdim=True).clamp(min=1e-12)
            reachable[:, :3] = self.position + wanted * (runner.StepActions(self.step_dt).max_step_m / length).clamp(
                max=1.0
            )
            result = super().step(reachable)
            ended = result[2] | result[3]
            if bool(ended.any()):
                self.stale = torch.where(ended.unsqueeze(-1), before, self.position)
            return result

        def _control_tool_pose_b(self):
            pose = super()._control_tool_pose_b().clone()
            if self.stale is not None:
                pose[:, :3] = self.stale
            return pose

    env = Stale(4, max_episode_length=4, reach_m=0.0)
    vector = _plain_interface(monkeypatch, env)
    recorder = runner.MotionRecorder(vector, steps_per_iteration=3)
    limit = vector.actions.max_step_m
    for _ in range(6):
        output = torch.zeros((4, 3))
        recorder.before(output)
        _, _, dones, _ = vector.step(output)
        recorder.after(dones)
    report = recorder.report()
    # The tool was commanded nothing and moved nothing in every counted step, whatever the reset did to it.
    assert all(row["moved_per_step_mean_m"] == 0.0 for row in report["per_iteration"])
    assert report["path_length_per_copy_mean_m"] == 0.0 and report["largest_distance_from_start_m"] == 0.0
    # The jump is in the step kept apart, and it is larger than any step could be.
    assert report["first_step_after_reset"]["copy_steps"] == 4
    assert report["first_step_after_reset"]["moved_largest_m"] > limit


def test_a_recorder_that_raises_costs_the_recording_and_not_the_iterations(monkeypatch, check):
    pytest.importorskip("rsl_rl")

    def broken(self, dones):
        raise RuntimeError("no pose")

    monkeypatch.setattr(runner.MotionRecorder, "after", broken)
    torch.manual_seed(0)
    measured = runner.timed_iterations(runner.PruningVecEnv(check.StandInEnv(8)), 2, motion=True)
    assert measured["count"] == 2 and measured["control_steps"] == 64 and measured["actor_changed"]
    assert measured["motion_recorded"] and measured["motion_error"] == "RuntimeError('no pose')"
    assert measured["motion"]["steps"] == 0


def test_the_loop_records_the_tools_motion_when_asked(check):
    pytest.importorskip("rsl_rl")
    report = check.check(num_envs=8, iterations=2, hold_steps=10, leg_steps=5)
    measured = report["iterations"]
    motion = measured["motion"]
    assert measured["motion_recorded"] and "motion_error" not in measured
    assert motion["steps"] == 64 and len(motion["per_iteration"]) == 2
    assert motion["along_ratio_median_iteration"] == pytest.approx(1.0, abs=1e-2)
    assert report["step_response"]["applied_in_every_copy"]
    # Every figure the simulator script reads from the iterations is there.
    script = (ROOT / "hpc/inner/measure_step_response.py").read_text()
    read = set(re.findall(r'measured\.get\("([a-z_]+)"', script))
    assert read >= {"control_steps", "wall_s", "environment_steps_per_s", "count", "parameters_finite"}
    assert read <= set(measured), read - set(measured)


def test_each_round_starts_from_rest_even_when_a_zero_output_lets_the_tool_coast(monkeypatch, check):
    class Coasting(check.StandInEnv):
        """A tool with momentum: it keeps most of its last motion and adds a share of the step commanded."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.speed = torch.zeros_like(self.position)

        def step(self, command):
            self.speed = 0.9 * self.speed + 0.03 * (command[:, :3] - self.position)
            moved = command.clone()
            moved[:, :3] = self.position + self.speed
            return super().step(moved)

    def respond(settle_steps):
        env = Coasting(1, max_episode_length=10**9, reach_m=0.0)
        return runner.step_response(_plain_interface(monkeypatch, env), leg_steps=30, settle_steps=settle_steps)

    # Without the wait this is job 22542736: at one copy the "zero" round coasts from the round before it.
    hurried = respond(0)
    assert not hurried["at_rest_before_every_round"] and not hurried["applied_in_every_copy"]
    assert hurried["patterns"]["zero"]["moved_m"]["max"] > hurried["zero_copy_bound_m"]
    rested = respond(240)
    assert rested["at_rest_before_every_round"] and rested["applied_in_every_copy"]
    assert rested["patterns"]["zero"]["moved_m"]["max"] < 1e-4
    assert rested["settling"][0]["steps"] == 1 and 20 < rested["settling"][1]["steps"] < 240
    # The first step covers little and the last ones more: the response has a lag, and the series shows it.
    series = rested["patterns"]["+x"]["ratio_per_step_median_copy"]
    assert series[0] < 0.1 < series[29]


def _held(copies, **settings):
    actions = runner.HeldSteps(control_dt_s=1.0 / 60.0, **settings)
    return actions, torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(copies, 4)


def _pose(position):
    return torch.cat((position, torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(len(position), 4)), dim=-1)


def test_a_held_step_is_added_to_the_last_target_and_a_zero_output_holds_it():
    actions, held = _held(1, brake_s=0.0)
    still = torch.zeros((1, 3))
    out = torch.tensor([[1.0, 0.0, 0.0]])
    ahead = [float(actions.command(out, _pose(still), held)[0, 0]) for _ in range(12)]
    step = actions.max_step_m
    # Two steps from the measured position, then the target moves on although the tool does not.
    assert ahead[:4] == pytest.approx([step, step, 2 * step, 3 * step])
    # It never gets further ahead than the reach, however long the tool is held up.
    assert ahead[-1] == pytest.approx(0.005) and max(ahead) <= 0.005 + 1e-9
    # A zero output keeps the target where it is, so a tool that is short of it is still pulled there.
    after = actions.command(torch.zeros((1, 3)), _pose(still + torch.tensor([[0.002, 0.0, 0.0]])), held)
    assert float(after[0, 0]) == pytest.approx(0.005)
    assert torch.equal(after[:, 3:], held)
    with pytest.raises(ValueError, match="3 policy outputs"):
        actions.command(torch.zeros((1, 7)), _pose(still), held)
    with pytest.raises(ValueError, match="at least one step"):
        runner.HeldSteps(control_dt_s=1.0 / 60.0, reach_m=0.0001)


def test_the_brake_pulls_back_on_a_tool_that_is_faster_than_commanded_and_stays_inside_the_reach():
    actions, held = _held(1)
    zero = torch.zeros((1, 3))
    for index in range(3):  # the tool moves 0.5 mm a step, 30 mm/s, and nothing is commanded
        command = actions.command(zero, _pose(torch.tensor([[0.0005 * index, 0.0, 0.0]])), held)
    # Target where the second command found the tool, 0.5 mm back; braking 0.05 s * 30 mm/s = 1.5 mm more.
    assert float(command[0, 0]) - 0.001 == pytest.approx(-0.0005 - 0.0015, abs=1e-7)
    fast = actions.command(zero, _pose(torch.tensor([[0.5, 0.0, 0.0]])), held)
    assert float((fast[0, :3] - torch.tensor([0.5, 0.0, 0.0])).norm()) == pytest.approx(0.005, abs=1e-6)


def test_a_copy_whose_episode_ended_forgets_its_target_even_if_the_first_pose_read_is_the_old_one(monkeypatch, check):
    class Stale(check.StandInEnv):
        """The first pose read after a reset is the old episode's, as it could be in a simulator."""

        old = None

        def _control_tool_pose_b(self):
            pose = super()._control_tool_pose_b()
            if self.old is not None:
                pose = torch.where(self.old[0].unsqueeze(-1), self.old[1], pose)
            return pose

        def step(self, command):
            before = super()._control_tool_pose_b()
            result = super().step(command)
            ended = result[2] | result[3]
            self.old = (ended, before) if bool(ended.any()) else None
            return result

    env = Stale(3, max_episode_length=6, reach_m=0.0)
    vector = _plain_interface(monkeypatch, env)
    vector.actions = runner.HeldSteps(control_dt_s=env.step_dt, brake_s=0.0)
    for _ in range(6):
        vector.step(torch.ones((3, 3)))
    assert vector.actions.age.tolist() == [0, 0, 0]  # every copy ran out of time and was put back
    vector.step(torch.ones((3, 3)))  # built on the old pose, whatever the version
    fresh = env.position.clone()
    vector.step(torch.ones((3, 3)))
    # From the second command on the target is the new episode's: one step from the tool, none of the old one left.
    torch.testing.assert_close(env.commands[-1][:, :3], fresh + vector.actions.max_step_m)
    # Only the copies that ended forget theirs.
    vector.actions.restart(torch.tensor([True, False, False]))
    assert vector.actions.age.tolist() == [0, 2, 2]


def test_the_target_is_shown_as_a_share_of_the_reach_and_only_once_it_is_used():
    actions, held = _held(1, brake_s=0.0)
    still, out = torch.zeros((1, 3)), torch.tensor([[1.0, 0.0, -0.5]])
    assert torch.equal(actions.observation(_pose(still)), torch.zeros((1, 3)))  # before the first command
    actions.command(out, _pose(still), held)
    assert torch.equal(actions.observation(_pose(still)), torch.zeros((1, 3)))  # the second will not use it either
    actions.command(out, _pose(still), held)
    share = actions.max_step_m / actions.reach_m
    torch.testing.assert_close(actions.observation(_pose(still)), torch.tensor([[share, 0.0, -0.5 * share]]))
    # The tool moves toward the target and less of it is left. Nothing is clipped.
    moved = torch.tensor([[actions.max_step_m, 0.0, 0.0]])
    torch.testing.assert_close(
        actions.observation(_pose(moved)), torch.tensor([[0.0, 0.0, -0.5 * share]]), atol=1e-6, rtol=0
    )
    actions.restart(torch.tensor([True]))
    assert torch.equal(actions.observation(_pose(moved)), torch.zeros((1, 3)))


def test_the_next_command_follows_from_what_the_policy_is_shown_and_the_tools_speed():
    """Nothing else is hidden: the pose, the speed and the shown target give the command exactly."""
    actions, held = _held(64)
    draw = torch.Generator().manual_seed(3)
    position, before = torch.zeros((64, 3)), torch.zeros((64, 3))
    for _ in range(20):
        shown = actions.observation(_pose(position))
        output = torch.randn((64, 3), generator=draw)
        used, speed = actions.age is not None and bool((actions.age >= 2).all()), (position - before) * 60.0
        command = actions.command(output, _pose(position), held)[:, :3]
        if used:
            step = output.clamp(-1.0, 1.0) * actions.max_step_m
            ahead = runner._within(shown * actions.reach_m + step, actions.reach_m)
            lead = runner._within(ahead + actions.brake_s * (step * 60.0 - speed), actions.reach_m)
            torch.testing.assert_close(command, position + lead, atol=1e-7, rtol=0)
        before, position = position, position + 0.3 * (command - position)
    assert used and float(shown.abs().max()) > 0.2  # the target did stand off the tool


def test_the_environments_own_observation_keeps_its_width_and_the_target_is_a_group_beside_it(monkeypatch, check):
    env = _still(check, 4)
    vector = _plain_interface(monkeypatch, env)
    assert vector.observation_groups == ("policy",) and set(vector.get_observations()) == {"policy"}
    vector.actions = runner.HeldSteps(control_dt_s=env.step_dt)
    assert vector.observation_groups == ("policy", "step_target")
    for _ in range(3):
        observations = vector.step(torch.ones((4, 3)))[0]
    assert observations["policy"].shape == (4, check.OBSERVATION_WIDTH)
    torch.testing.assert_close(observations["step_target"], vector.actions.observation(env._control_tool_pose_b()))
    config = runner.ppo_config(groups=vector.observation_groups)
    assert config["obs_groups"] == {"actor": ["policy", "step_target"], "critic": ["policy", "step_target"]}


def test_a_copy_that_starts_again_is_not_shown_the_old_episodes_target(monkeypatch, check):
    env = check.StandInEnv(2, max_episode_length=5, reach_m=0.0)
    vector = _plain_interface(monkeypatch, env)
    vector.actions = runner.HeldSteps(control_dt_s=env.step_dt)
    env.episode_length_buf[1] = -100  # this copy's episode goes on
    # The tool lags, so a target stands off it.
    plain = env.step
    monkeypatch.setattr(
        env, "step", lambda c: plain(torch.cat((env.position + 0.2 * (c[:, :3] - env.position), c[:, 3:]), -1))
    )
    for _ in range(5):
        observations, _, dones, _ = vector.step(torch.ones((2, 3)))
    assert dones.tolist() == [1, 0]
    assert torch.equal(observations["step_target"][0], torch.zeros(3)) and bool(
        (observations["step_target"][1] > 0.1).all()
    )


def test_training_uses_the_protocols_step_version_and_refuses_another_arm(monkeypatch, check):
    from isaaclab_pruning.policies.protocol import load_training_protocol
    from isaaclab_pruning.robot import robot_environment

    built = []
    monkeypatch.setattr(runner, "build_runner_on", lambda vector, log_dir=None: built.append(vector) or vector)
    for name in robot_environment("light_frames_v1"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="light_frames_v1.*the default robot"):
        runner.build_runner(_still(check, 2))
    assert built == []
    for name, value in robot_environment("light_frames_v1").items():
        monkeypatch.setenv(name, value)
    env = _still(check, 2)
    for split in ("", "held_out"):
        env.cfg.training_split = split
        with pytest.raises(RuntimeError, match="real targets within reach"):
            runner.build_runner(env)
    env.cfg.training_split = "train"
    with pytest.raises(RuntimeError, match="0.012 m off per axis.*set to 0.0"):
        runner.build_runner(env)
    assert built == []
    env.cfg.goal_error_per_axis_m = 0.012
    vector = runner.build_runner(env)
    assert type(vector.actions) is runner.HeldSteps and vector.observation_groups == ("policy", "step_target")
    assert load_training_protocol().step_version in runner.STEP_VERSIONS


def test_only_the_critic_reads_what_a_robot_would_not_know(monkeypatch, check):
    env = _still(check, 4)
    vector = _plain_interface(monkeypatch, env)
    assert vector.critic_only_groups == ()
    env.cfg.goal_error_per_axis_m = 0.012
    assert vector.critic_only_groups == ("privileged",) and "privileged" not in vector.observation_groups
    config = runner.ppo_config(groups=vector.observation_groups, critic_only=vector.critic_only_groups)
    assert config["obs_groups"] == {"actor": ["policy"], "critic": ["policy", "privileged"]}


def test_the_default_step_version_is_the_old_one(monkeypatch, check):
    assert type(_plain_interface(monkeypatch, _still(check, 2)).actions) is runner.StepActions


def test_the_stop_leg_says_how_far_the_tool_goes_after_its_command_is_zero(monkeypatch, check):
    class Coasting(check.StandInEnv):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.speed = torch.zeros_like(self.position)

        def step(self, command):
            self.speed = 0.9 * self.speed + 0.03 * (command[:, :3] - self.position)
            moved = command.clone()
            moved[:, :3] = self.position + self.speed
            return super().step(moved)

    env = Coasting(8, max_episode_length=10**9, reach_m=0.0)
    report = runner.step_response(_plain_interface(monkeypatch, env), leg_steps=60, stop_steps=80)
    assert (report["actions"], report["stop_steps"]) == ("StepActions", 80)
    entry = report["patterns"]["+x"]
    series = entry["ratio_per_step_median_copy"]
    assert len(series) == 200
    # The speed left at the end of the back leg, 0.9 of it kept each step, is run out after the zero.
    speed_m = series[119] * runner.StepActions(env.step_dt).max_step_m
    assert entry["after_zero_m"]["median"] == pytest.approx(speed_m * 0.9 / 0.1, rel=0.01)
    assert entry["swing_back_m"]["max"] < 1e-6
    # 0.3 of the limit falls below 0.05 of it after 17 steps at 0.9 a step.
    assert 15 <= entry["steps_to_stop"]["median"] <= 19
    # The two legs are read as before: the stop leg is in none of their figures.
    plain = runner.step_response(
        _plain_interface(monkeypatch, Coasting(8, max_episode_length=10**9, reach_m=0.0)), leg_steps=60
    )
    for key in ("ratio_net_out", "ratio_net_back", "return_error_m"):
        assert plain["patterns"]["+x"][key]["median"] == pytest.approx(entry[key]["median"], abs=1e-5)
    assert "after_zero_m" not in plain["patterns"]["+x"]
