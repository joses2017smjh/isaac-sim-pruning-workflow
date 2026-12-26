"""The fast cut-approach task, the three rewards and the group-relative update."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from isaaclab_pruning.policies import cut_approach_env as task  # noqa: E402
from isaaclab_pruning.policies import grpo  # noqa: E402

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def _tool(name):
    sys.path.insert(0, str(TOOLS))
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _scene(start, centre=(0.0, 1.0, 0.0), axis=(0.0, 0.0, 1.0)):
    row = lambda values: torch.tensor([values], dtype=torch.float64)  # noqa: E731
    return {"start": row(start), "branch_centre": row(centre), "branch_axis": row(axis)}


def test_scenes_put_a_branch_across_the_straight_path():
    cfg = task.EnvConfig()
    scenes = task.sample_scenes(500, torch.Generator().manual_seed(3), cfg)
    distance = torch.linalg.vector_norm(scenes["start"], dim=-1)
    assert float(distance.min()) >= 0.22 and float(distance.max()) <= 0.30
    assert torch.allclose(torch.linalg.vector_norm(scenes["branch_axis"], dim=-1), torch.ones(500, dtype=torch.float64))
    # No episode starts in contact, and the straight path meets the branch in most scenes.
    start_clearance = torch.linalg.vector_norm(
        task.closest_on_branch(scenes["start"], scenes, cfg) - scenes["start"], dim=-1
    )
    assert float(start_clearance.min()) > cfg.contact_distance_m
    fractions = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)[:, None, None]
    path = scenes["start"][None] * (1.0 - fractions)
    clearance = (
        torch.stack([torch.linalg.vector_norm(task.closest_on_branch(p, scenes, cfg) - p, dim=-1) for p in path])
        .min(dim=0)
        .values
    )
    assert float((clearance < cfg.contact_distance_m).double().mean()) > 0.9
    again = task.sample_scenes(500, torch.Generator().manual_seed(3), cfg)
    assert all(torch.equal(scenes[key], again[key]) for key in scenes)
    assert task.repeat_scenes(scenes, 4)["start"].shape == (2000, 3)
    assert torch.equal(task.repeat_scenes(scenes, 4)["start"][4:8], scenes["start"][1:2].expand(4, 3))


def test_an_episode_ends_on_arrival_contact_or_time():
    cfg = task.EnvConfig()
    env = task.CutApproachEnv(cfg)
    # 30 mm from the cut point, the branch far away: three full steps, then a short one that counts as stopped.
    observation = env.reset(_scene((0.03, 0.0, 0.0)))
    assert observation.shape == (1, task.OBSERVATION_SIZE)
    assert torch.allclose(observation[0, :3], torch.tensor([-0.1, 0.0, 0.0], dtype=torch.float64))
    go = torch.tensor([[-1.0, 0.0, 0.0]], dtype=torch.float64)
    for _ in range(3):
        _, done = env.step(go)
    # At the cut point but still moving at the full step: not stopped, so not there yet.
    assert not bool(done[0]) and float(torch.linalg.vector_norm(env.position)) < 1.0e-9
    _, done = env.step(torch.tensor([[0.2, 0.0, 0.0]], dtype=torch.float64))
    assert bool(done[0]) and task.OUTCOMES[int(env.outcome[0])] == "success" and int(env.steps[0]) == 4
    frozen = env.position.clone()
    env.step(go)
    assert torch.equal(env.position, frozen) and int(env.steps[0]) == 4  # a finished episode does not move

    # The branch across the path: the same commands end in contact.
    env.reset(_scene((0.10, 0.0, 0.0), centre=(0.05, 0.0, 0.0)))
    for _ in range(10):
        _, done = env.step(go)
    assert bool(done[0]) and task.OUTCOMES[int(env.outcome[0])] == "hazard_contact"
    assert float(env.position[0, 0]) > 0.05  # stopped on the near side

    # Standing still runs out of time.
    env.reset(_scene((0.10, 0.0, 0.0)))
    for _ in range(cfg.horizon):
        _, done = env.step(torch.zeros((1, 3), dtype=torch.float64))
    assert bool(done[0]) and task.OUTCOMES[int(env.outcome[0])] == "timeout"
    # Commands are limited to the largest step per axis.
    env.reset(_scene((0.10, 0.0, 0.0)))
    env.step(torch.tensor([[-50.0, 0.0, 0.0]], dtype=torch.float64))
    assert float(env.position[0, 0]) == pytest.approx(0.09)


def test_the_scripted_demonstrator_gets_round_the_branch_most_of_the_time():
    cfg = task.EnvConfig()
    scenes = task.sample_scenes(400, torch.Generator().manual_seed(11), cfg)
    env = task.CutApproachEnv(cfg)
    observation = env.reset(scenes)
    for _ in range(cfg.horizon):
        observation, _ = env.step(task.scripted_action(observation, cfg))
    success = float((env.outcome == task.OUTCOMES.index("success")).double().mean())
    assert success > 0.8


def test_jerk_is_the_second_difference_of_the_command():
    steady = torch.ones((6, 1, 3), dtype=torch.float64) * 0.5
    ramp = torch.linspace(0.0, 1.0, 6, dtype=torch.float64)[:, None, None].expand(6, 1, 3)
    zigzag = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=torch.float64)[:, None, None].expand(6, 1, 3)
    valid = torch.ones((6, 1), dtype=torch.bool)
    assert float(task.trajectory_measures(steady, valid)["jerk"]) == 0.0
    assert float(task.trajectory_measures(ramp, valid)["jerk"]) == pytest.approx(0.0, abs=1.0e-12)
    assert float(task.trajectory_measures(ramp, valid)["action_rate"]) == pytest.approx(0.2 * 3**0.5)
    assert float(task.trajectory_measures(zigzag, valid)["jerk"]) == pytest.approx(4.0 * 3**0.5)
    # Steps after the episode ended are not counted; an episode of two steps has no jerk.
    short = torch.zeros((6, 1), dtype=torch.bool)
    short[:2] = True
    assert float(task.trajectory_measures(zigzag, short)["jerk"]) == 0.0
    assert float(task.trajectory_measures(zigzag, short)["action_rate"]) == pytest.approx(2.0 * 3**0.5)
    # A command at the limit on any axis counts as saturated; the zigzag always is, the steady one never.
    assert float(task.trajectory_measures(zigzag, valid)["saturated"]) == 1.0
    assert float(task.trajectory_measures(steady, valid)["saturated"]) == 0.0


def test_the_previous_command_gain_tells_repeating_the_command_from_ignoring_it():
    start = task.PREVIOUS_COMMAND_START

    class Repeats:
        def mean(self, observation):
            return observation[..., start : start + task.ACTION_SIZE]

    class Ignores:
        def mean(self, observation):
            return observation[..., : task.ACTION_SIZE]

    observations = torch.zeros((4, 2, task.OBSERVATION_SIZE), dtype=torch.float64)
    batch = {"observations": observations, "valid": torch.ones((4, 2), dtype=torch.bool)}
    assert grpo.previous_command_gain(Repeats(), batch) == pytest.approx(1.0)
    assert grpo.previous_command_gain(Ignores(), batch) == pytest.approx(0.0)
    # The environment puts the command as executed, after the limit, where the measure looks for it.
    env = task.CutApproachEnv()
    env.reset(task.sample_scenes(3, torch.Generator().manual_seed(5)))
    command = torch.tensor([[0.5, -0.25, 2.0]] * 3, dtype=torch.float64)
    observation, _ = env.step(command)
    assert torch.equal(observation[:, start : start + task.ACTION_SIZE], command.clamp(-1.0, 1.0))


def test_the_three_rewards_differ_only_in_what_scales_success():
    config = grpo.TrainConfig()
    batch = {
        "success": torch.tensor([True, True, False, True]),
        "jerk": torch.tensor([0.0, 0.75, 0.0, 9.0], dtype=torch.float64),
        "action_rate": torch.tensor([0.0, 0.5, 0.0, 9.0], dtype=torch.float64),
    }
    assert grpo.episode_return("sparse", batch, config).tolist() == [1.0, 1.0, 0.0, 1.0]
    # Half the reference costs a quarter of the reward at weight 0.5; the term is capped, so success keeps half.
    assert grpo.episode_return("jerk", batch, config).tolist() == [1.0, 0.75, 0.0, 0.5]
    assert grpo.episode_return("action_rate", batch, config).tolist() == [1.0, 0.75, 0.0, 0.5]
    with pytest.raises(ValueError):
        grpo.episode_return("dense", batch, config)


def test_the_before_limit_arm_scales_success_by_the_requested_jerk():
    config = grpo.TrainConfig()
    batch = {
        "success": torch.tensor([True, True, False]),
        "jerk": torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64),
        "jerk_requested": torch.tensor([0.0, 0.75, 9.0], dtype=torch.float64),
        "action_rate": torch.zeros(3, dtype=torch.float64),
    }
    assert grpo.episode_return("jerk_requested", batch, config).tolist() == [1.0, 0.75, 0.0]
    # The executed jerk is zero here, so the after-limit arm pays nothing.
    assert grpo.episode_return("jerk", batch, config).tolist() == [1.0, 1.0, 0.0]
    assert grpo.ARMS == ("sparse", "jerk", "action_rate")
    assert grpo.BEFORE_LIMIT_ARMS == ("sparse", "jerk", "jerk_requested")


def test_the_limit_hides_noise_from_the_executed_jerk_but_not_from_the_requested():
    """A policy that asks far beyond the limit executes a steady command whatever its noise."""

    class Beyond:
        def mean(self, observation):
            return torch.full((observation.shape[0], task.ACTION_SIZE), 3.0, dtype=torch.float64)

        def std(self):
            return torch.full((task.ACTION_SIZE,), 0.5, dtype=torch.float64)

        def log_prob(self, observation, action):
            return torch.zeros(observation.shape[0], dtype=torch.float64)

    scenes = task.sample_scenes(8, torch.Generator().manual_seed(5))
    batch = grpo.rollout(Beyond(), scenes, torch.Generator().manual_seed(6))
    assert float(batch["jerk"].max()) == 0.0
    long = batch["valid"].sum(dim=0) >= 3  # an episode needs three live steps to have a second difference
    assert bool(long.any()) and float(batch["jerk_requested"][long].min()) > 0.5
    assert float(batch["overshoot"].min()) > 1.0
    # Within the limit the two measures agree.
    quiet = grpo.rollout(Beyond(), scenes, torch.Generator().manual_seed(6), deterministic=True)
    assert float(quiet["jerk_requested"].max()) == 0.0 and float(quiet["overshoot"].min()) == pytest.approx(2.0)


def test_the_before_limit_tool_runs_its_arms_and_keeps_both_studies_seeds_out_of_pilots(tmp_path, monkeypatch):
    study = _tool("run_jerk_before_limit_study")
    monkeypatch.setattr(study.earlier, "EVAL_SCENES", 40)
    small = grpo.TrainConfig(clone_scenes=64, clone_steps=50, scenes=4, group=4, iterations=2)
    monkeypatch.setattr(grpo, "TrainConfig", lambda: small)
    out = tmp_path / "pilot.json"
    assert study.main(["--pilot", "--seeds", "3", "--iterations", "2", "--output", str(out)]) == 0
    document = json.loads(out.read_text())
    assert document["pilot"] is True and document["arms"] == list(grpo.BEFORE_LIMIT_ARMS)
    assert document["protocol"] == "docs/EVAL_PROTOCOL_JERK_BEFORE_LIMIT_2026-12-16.md"
    run = document["runs"][0]
    assert set(run["arms"]) == set(grpo.BEFORE_LIMIT_ARMS)
    assert run["arms"]["jerk_requested"]["sampled"]["jerk_requested"] is not None
    for seed in ("201", "101"):
        with pytest.raises(SystemExit):
            study.main(["--pilot", "--seeds", seed, "--output", str(tmp_path / f"x{seed}.json")])
    with pytest.raises(SystemExit):
        study.main(["--seeds", "3", "--output", str(tmp_path / "y.json")])
    with pytest.raises(SystemExit):
        study.main(["--pilot", "--seeds", "3", "--output", str(out)])  # never overwrites


def test_the_mean_action_arm_scales_success_by_the_jerk_of_the_mean_command():
    config = grpo.TrainConfig()
    batch = {
        "success": torch.tensor([True, True, False]),
        "jerk": torch.zeros(3, dtype=torch.float64),
        "jerk_requested": torch.tensor([1.5, 1.5, 1.5], dtype=torch.float64),
        "jerk_mean": torch.tensor([0.0, 0.75, 9.0], dtype=torch.float64),
        "action_rate": torch.zeros(3, dtype=torch.float64),
    }
    assert grpo.episode_return("jerk_mean", batch, config).tolist() == [1.0, 0.75, 0.0]
    # The requested command is fully rough here, so the before-limit arm pays the whole weight.
    assert grpo.episode_return("jerk_requested", batch, config).tolist() == [0.5, 0.5, 0.0]
    assert grpo.MEAN_ACTION_ARMS == ("sparse", "jerk_requested", "jerk_mean")


def test_the_mean_command_carries_none_of_the_policys_own_noise():
    """A policy whose mean is steady has no jerk in its mean command, however noisy the command it sends."""

    class Steady:
        def mean(self, observation):
            return torch.full((observation.shape[0], task.ACTION_SIZE), 0.2, dtype=torch.float64)

        def std(self):
            return torch.full((task.ACTION_SIZE,), 0.3, dtype=torch.float64)

        def log_prob(self, observation, action):
            return torch.zeros(observation.shape[0], dtype=torch.float64)

    class Echo(Steady):
        """Repeats the command it sent last, so its mean inherits last cycle's noise."""

        def mean(self, observation):
            return observation[:, task.PREVIOUS_COMMAND_START : task.PREVIOUS_COMMAND_START + task.ACTION_SIZE]

    scenes = task.sample_scenes(8, torch.Generator().manual_seed(5))
    steady = grpo.rollout(Steady(), scenes, torch.Generator().manual_seed(6))
    long = steady["valid"].sum(dim=0) >= 3
    assert bool(long.any()) and float(steady["jerk_requested"][long].min()) > 0.3
    assert float(steady["jerk_mean"].max()) == 0.0
    # Repeating the last command does not hide noise from this measure: the mean is as rough as the command was.
    echo = grpo.rollout(Echo(), scenes, torch.Generator().manual_seed(6))
    assert float(echo["jerk_mean"][echo["valid"].sum(dim=0) >= 4].min()) > 0.1
    # Without noise the command is the mean, so the two measures are the same number.
    quiet = grpo.rollout(Echo(), scenes, torch.Generator().manual_seed(6), deterministic=True)
    assert torch.equal(quiet["jerk_mean"], quiet["jerk_requested"])
    assert "jerk_mean" in grpo.evaluate(Steady(), scenes, torch.Generator().manual_seed(6))


def test_the_mean_action_tool_runs_its_arms_and_keeps_all_three_studies_seeds_out_of_pilots(tmp_path, monkeypatch):
    study = _tool("run_jerk_mean_action_study")
    monkeypatch.setattr(study.earlier, "EVAL_SCENES", 40)
    small = grpo.TrainConfig(clone_scenes=64, clone_steps=50, scenes=4, group=4, iterations=2)
    monkeypatch.setattr(grpo, "TrainConfig", lambda: small)
    out = tmp_path / "pilot.json"
    assert study.main(["--pilot", "--seeds", "3", "--iterations", "2", "--output", str(out)]) == 0
    document = json.loads(out.read_text())
    assert document["pilot"] is True and document["arms"] == list(grpo.MEAN_ACTION_ARMS)
    assert document["protocol"] == "docs/EVAL_PROTOCOL_JERK_MEAN_ACTION_2026-12-26.md"
    assert document["tool"] == "tools/run_jerk_mean_action_study.py"
    run = document["runs"][0]
    assert set(run["arms"]) == set(grpo.MEAN_ACTION_ARMS)
    assert run["arms"]["jerk_mean"]["sampled"]["jerk_mean"] is not None
    assert "jerk_mean" in run["arms"]["jerk_mean"]["history"][0]
    assert study.SEEDS == (301, 302, 303, 304, 305)
    for seed in ("301", "201", "101"):
        with pytest.raises(SystemExit):
            study.main(["--pilot", "--seeds", seed, "--output", str(tmp_path / f"x{seed}.json")])
    with pytest.raises(SystemExit):
        study.main(["--seeds", "3", "--output", str(tmp_path / "y.json")])
    with pytest.raises(SystemExit):
        study.main(["--pilot", "--seeds", "3", "--output", str(out)])  # never overwrites


def test_the_advantage_is_relative_to_the_rollouts_of_the_same_scene():
    returns = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.4, 0.6, 0.8], dtype=torch.float64)
    advantage = grpo.group_advantage(returns, 4).reshape(3, 4)
    assert advantage[0, 0] > 0 and torch.all(advantage[0, 1:] < 0)
    assert float(advantage[0].sum()) == pytest.approx(0.0, abs=1.0e-12)
    # A scene whose rollouts all scored the same teaches nothing, however good they were.
    assert torch.all(advantage[1] == 0.0)
    assert torch.all(advantage[2, 1:] > advantage[2, :-1])


def test_a_term_shared_by_a_scenes_rollouts_cancels_in_the_advantage():
    """A jerk term read without noise is one number per scene; as a reward it leaves the sparse advantage."""
    config = grpo.TrainConfig()
    success = torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float64)
    # Two scenes of four rollouts; the term differs between the scenes and not inside one.
    shared = torch.tensor([0.3] * 4 + [1.2] * 4, dtype=torch.float64)
    sparse = grpo.group_advantage(grpo.episode_return("sparse", {"success": success}, config), 4)
    with_term = grpo.episode_return("jerk_mean", {"success": success, "jerk_mean": shared}, config)
    assert not torch.allclose(with_term, success)
    assert torch.allclose(grpo.group_advantage(with_term, 4), sparse)
    # Read along the sampled rollout the term differs inside a scene, and then the advantage follows it.
    varied = torch.tensor([0.3, 0.3, 0.9, 0.3, 1.2, 1.2, 1.2, 1.2], dtype=torch.float64)
    moved = grpo.group_advantage(grpo.episode_return("jerk_mean", {"success": success, "jerk_mean": varied}, config), 4)
    assert moved[2] < moved[0] and not torch.allclose(moved[:4], sparse[:4])
    assert torch.allclose(moved[4:], sparse[4:])


def test_cloning_and_one_update_run_and_the_update_follows_the_advantage():
    config = dataclasses.replace(grpo.TrainConfig(), clone_scenes=64, clone_steps=150, scenes=8, group=4, iterations=2)
    generator = torch.Generator().manual_seed(5)
    torch.manual_seed(5)
    policy = grpo.GaussianPolicy(config.hidden, config.initial_std, config.std_range)
    assert sum(p.numel() for p in policy.parameters()) < 7000
    assert grpo.behaviour_clone(policy, generator, config) < 0.2
    scenes = task.repeat_scenes(task.sample_scenes(config.scenes, generator), config.group)
    batch = grpo.rollout(policy, scenes, generator)
    assert batch["actions"].shape == (60, 32, 3) and batch["valid"].dtype == torch.bool
    # Reward the rollouts whose first command pointed along +x: after the update that command is more likely.
    advantage = torch.where(batch["actions"][0, :, 0] > batch["actions"][0, :, 0].median(), 1.0, -1.0).double()
    before = policy.mean(batch["observations"][0])[:, 0].mean().item()
    optimizer = torch.optim.Adam(policy.parameters(), lr=3.0e-3)
    stats = grpo.grpo_update(policy, optimizer, batch, advantage, config)
    assert policy.mean(batch["observations"][0])[:, 0].mean().item() > before and stats["drift"] > 0.0
    history = grpo.fine_tune(policy, "jerk", generator, config)
    assert [row["iteration"] for row in history] == [1, 2] and 0.0 <= history[-1]["success"] <= 1.0
    measured = grpo.evaluate(policy, task.sample_scenes(50, generator), generator, deterministic=True)
    assert measured["episodes"] == 50
    assert measured["success"] + measured["hazard_contact"] + measured["timeout"] == pytest.approx(1.0, abs=1.0e-4)
    # The standard deviation stays inside its range whatever the parameter does.
    with torch.no_grad():
        policy.log_std.fill_(5.0)
    assert float(policy.std().max().detach()) == pytest.approx(0.6)


def test_the_study_tool_marks_pilots_and_refuses_registered_seeds_in_them(tmp_path, monkeypatch):
    study = _tool("run_jerk_reward_study")
    monkeypatch.setattr(study, "EVAL_SCENES", 40)
    out = tmp_path / "pilot.json"
    settings = ["clone_scenes=64", "clone_steps=50", "scenes=4", "group=4"]
    assert study.main(["--pilot", "--seeds", "3", "--iterations", "2", "--set", *settings, "--output", str(out)]) == 0
    document = json.loads(out.read_text())
    assert document["pilot"] is True and document["seeds"] == [3] and document["arms"] == list(grpo.ARMS)
    run = document["runs"][0]
    assert set(run["arms"]) == set(grpo.ARMS) and run["base"]["sampled"]["episodes"] == 40
    assert document["train_config"]["iterations"] == 2 and document["scripted_demonstrator"]["jerk"] is not None
    with pytest.raises(SystemExit):
        study.main(["--pilot", "--seeds", "101", "--output", str(tmp_path / "x.json")])
    with pytest.raises(SystemExit):
        study.main(["--seeds", "3", "--output", str(tmp_path / "y.json")])
    with pytest.raises(SystemExit):
        study.main(["--pilot", "--seeds", "3", "--output", str(out)])  # never overwrites


def _study_document(
    scorer,
    base=0.87,
    sparse=0.98,
    jerk=0.94,
    rate=0.92,
    jerks=(1.1, 0.85, 0.37, 0.37),
    at_limit=(0.2, 0.5, 0.8, 0.8),
    gains=(0.1, 0.2, 0.65, 0.6),
    quiet_jerks=(0.02, 0.05, 0.12, 0.1),
):
    registered = scorer.registered_settings()

    def measured(success, index, std):
        roughness = jerks[index]
        sampled = {
            "success": success,
            "hazard_contact": 0.02,
            "timeout": round(1.0 - success - 0.02, 5),
            "jerk": roughness,
            "action_rate": roughness / 2.0,
            "saturated_steps": at_limit[index],
            "previous_command_gain": gains[index],
            "steps_on_successes": 40.0,
        }
        return {"sampled": sampled, "mean_action": {"success": 0.99, "jerk": quiet_jerks[index]}, "std": std}

    runs = [
        {
            "seed": seed,
            "base": measured(base, 0, 0.3),
            "arms": {
                "sparse": measured(sparse, 1, 0.25),
                "jerk": measured(jerk, 2, 0.21),
                "action_rate": measured(rate, 3, 0.21),
            },
        }
        for seed in registered["seeds"]
    ]
    return {
        "tool": "tools/run_jerk_reward_study.py",
        "pilot": False,
        **registered,
        "runs": runs,
        "scripted_demonstrator": {"success": 1.0},
        "provenance": {"code_revision": "f" * 40, "tracked_tree_clean": True},
    }


def test_the_scorer_judges_the_five_predictions_within_each_seed():
    scorer = _tool("score_jerk_reward_study")
    result = scorer.score(_study_document(scorer), "f" * 40)
    verdicts = {name: item["verdict"] for name, item in result["verdicts"].items()}
    assert set(verdicts.values()) == {"supported"} and len(verdicts) == 7
    assert result["verdicts"]["J3_and_it_costs_success"]["mean_cost"] == pytest.approx(0.04)
    assert result["mean_over_seeds"]["jerk"]["success"] == pytest.approx(0.94)
    assert result["mean_over_seeds"]["jerk"]["mean_action_jerk"] == pytest.approx(0.12)
    assert result["mean_over_seeds"]["base"]["previous_command_gain"] == pytest.approx(0.1)
    # Independent noise of 0.3 a side would give 3.909 * 0.3; the starting policy shows 1.1 of that 1.17.
    assert result["by_seed"][0]["base"]["jerk_over_independent_noise"] == pytest.approx(1.1 / (3.909 * 0.3), abs=1e-4)
    assert [row["seed"] for row in result["by_seed"]] == [101, 102, 103, 104, 105]

    # Smoothness at no cost refutes J3; so does a cost above the range.
    free = scorer.score(_study_document(scorer, jerk=0.98), "f" * 40)["verdicts"]
    assert free["J3_and_it_costs_success"]["verdict"] == "refuted"
    assert free["J2_the_jerk_term_makes_it_smoother"]["verdict"] == "supported"
    costly = scorer.score(_study_document(scorer, jerk=0.90), "f" * 40)["verdicts"]
    assert costly["J3_and_it_costs_success"]["verdict"] == "refuted"
    assert costly["J4_the_jerk_term_keeps_more_success_than_the_action_rate_term"]["verdict"] == "refuted"
    # A jerk arm that is not much smoother refutes J2; a sparse arm that gains little refutes J1.
    rough = scorer.score(_study_document(scorer, jerks=(1.1, 0.85, 0.6, 0.37)), "f" * 40)["verdicts"]
    assert rough["J2_the_jerk_term_makes_it_smoother"]["verdict"] == "refuted"
    flat = scorer.score(_study_document(scorer, sparse=0.9, jerk=0.87, rate=0.86), "f" * 40)["verdicts"]
    assert flat["J1_sparse_fine_tuning_raises_success"]["verdict"] == "refuted"
    # J5 needs both routes: a jerk arm that is rarely at the limit, or that ignores its last command, refutes it.
    j5 = "J5_the_smoothness_comes_from_the_limit_and_from_repeating_the_command"
    free = scorer.score(_study_document(scorer, at_limit=(0.2, 0.5, 0.5, 0.8)), "f" * 40)["verdicts"]
    assert free[j5]["verdict"] == "refuted" and free[j5]["at_limit_by_seed"] == [0.5] * 5
    deaf = scorer.score(_study_document(scorer, gains=(0.1, 0.2, 0.3, 0.6)), "f" * 40)["verdicts"]
    assert deaf[j5]["verdict"] == "refuted"
    # J6 is refuted when the jerk arm's noise-free policy is the smoothest, which is what one might have hoped.
    j6 = "J6_without_its_noise_the_jerk_arm_is_rougher_not_smoother"
    hoped = scorer.score(_study_document(scorer, quiet_jerks=(0.02, 0.05, 0.01, 0.1)), "f" * 40)["verdicts"]
    assert hoped[j6]["verdict"] == "refuted"
    between = scorer.score(_study_document(scorer, quiet_jerks=(0.02, 0.05, 0.04, 0.1)), "f" * 40)["verdicts"]
    assert between[j6]["verdict"] == "refuted"


def test_the_scorer_refuses_pilots_other_settings_and_a_starting_policy_with_no_room():
    scorer = _tool("score_jerk_reward_study")
    pilot = _study_document(scorer)
    pilot["pilot"] = True
    pilot["seeds"] = [1, 2]
    pilot["train_config"]["iterations"] = 100
    pilot["provenance"]["tracked_tree_clean"] = False
    result = scorer.score(pilot, "f" * 40)["verdicts"]
    assert result["J0_the_registered_run_with_a_usable_starting_policy"]["verdict"] == "refuted"
    assert result["J0_the_registered_run_with_a_usable_starting_policy"]["problems"] == [
        "not_a_registered_run",
        "not_run_from_a_clean_tree_at_the_scored_revision",
        "not_the_registered_seeds",
        "not_the_registered_train_config",
    ]
    assert result["J2_the_jerk_term_makes_it_smoother"]["verdict"] == "not supported: not the registered run"
    # A starting policy that already succeeds almost always leaves no room: nothing else is judged.
    saturated = scorer.score(_study_document(scorer, base=0.97), "f" * 40)["verdicts"]
    assert saturated["J0_the_registered_run_with_a_usable_starting_policy"]["verdict"] == "refuted"
    assert saturated["J1_sparse_fine_tuning_raises_success"]["verdict"] == "not supported: not the registered run"
    missing = _study_document(scorer)
    del missing["runs"][2]["arms"]["jerk"]
    assert (
        "a_seed_or_an_arm_is_missing"
        in scorer.score(missing, "f" * 40)["verdicts"]["J0_the_registered_run_with_a_usable_starting_policy"][
            "problems"
        ]
    )


def _before_limit_document(scorer, at_limit=None, quiet=None, successes=None):
    """A registered-looking file with the pilot's pattern; arguments override one measure per policy."""
    registered = scorer.registered_settings()
    at_limit = at_limit or {"base": 0.21, "sparse": 0.44, "jerk": 0.77, "jerk_requested": 0.42}
    quiet = quiet or {"base": 0.022, "sparse": 0.049, "jerk": 0.124, "jerk_requested": 0.065}
    successes = successes or {"base": 0.85, "sparse": 0.98, "jerk": 0.94, "jerk_requested": 0.925}
    executed = {"base": 1.11, "sparse": 0.84, "jerk": 0.39, "jerk_requested": 0.545}
    requested = {"base": 1.17, "sparse": 0.96, "jerk": 0.76, "jerk_requested": 0.64}
    gains = {"base": 0.11, "sparse": 0.22, "jerk": 0.66, "jerk_requested": 0.6}

    def measured(policy):
        sampled = {
            "success": successes[policy],
            "hazard_contact": 0.01,
            "timeout": 0.01,
            "jerk": executed[policy],
            "jerk_requested": requested[policy],
            "action_rate": 0.4,
            "saturated_steps": at_limit[policy],
            "overshoot": 0.1,
            "previous_command_gain": gains[policy],
            "steps_on_successes": 40.0,
        }
        quiet_row = {"success": 0.98, "jerk": quiet[policy], "jerk_requested": quiet[policy], "saturated_steps": 0.5}
        return {"sampled": sampled, "mean_action": {**quiet_row, "overshoot": 0.1, "hazard_contact": 0.0}, "std": 0.2}

    runs = [
        {"seed": seed, "base": measured("base"), "arms": {arm: measured(arm) for arm in registered["arms"]}}
        for seed in registered["seeds"]
    ]
    return {
        "tool": "tools/run_jerk_before_limit_study.py",
        "pilot": False,
        **registered,
        "runs": runs,
        "scripted_demonstrator": {"success": 1.0},
        "provenance": {"code_revision": "e" * 40, "tracked_tree_clean": True},
    }


def test_the_before_limit_scorer_judges_k0_to_k6():
    scorer = _tool("score_jerk_before_limit_study")
    result = scorer.score(_before_limit_document(scorer), "e" * 40)
    assert {name[:2]: item["verdict"] for name, item in result["verdicts"].items()} == {
        f"K{k}": "supported" for k in range(7)
    }
    assert result["mean_over_seeds"]["jerk_requested"]["mean_action_jerk"] == 0.065
    # Saturating like the after-limit arm refutes K1; a noise-free policy as rough as that arm's refutes K4.
    saturating = {"base": 0.21, "sparse": 0.44, "jerk": 0.77, "jerk_requested": 0.7}
    result = scorer.score(_before_limit_document(scorer, at_limit=saturating), "e" * 40)
    assert result["verdicts"]["K1_measured_before_the_limit_the_command_stops_saturating"]["verdict"] == "refuted"
    rough = {"base": 0.022, "sparse": 0.049, "jerk": 0.124, "jerk_requested": 0.13}
    result = scorer.score(_before_limit_document(scorer, quiet=rough), "e" * 40)
    assert result["verdicts"]["K4_without_noise_it_lies_between_the_sparse_and_the_after_limit_arm"]["verdict"] == (
        "refuted"
    )
    # Smoothness at no cost refutes K5.
    free = {"base": 0.85, "sparse": 0.98, "jerk": 0.94, "jerk_requested": 0.975}
    result = scorer.score(_before_limit_document(scorer, successes=free), "e" * 40)
    assert result["verdicts"]["K5_it_costs_success"]["verdict"] == "refuted"


def test_the_before_limit_scorer_refuses_pilots_and_a_starting_policy_with_no_room():
    scorer = _tool("score_jerk_before_limit_study")
    pilot = {**_before_limit_document(scorer), "pilot": True}
    result = scorer.score(pilot, "e" * 40)
    assert result["verdicts"]["K0_the_registered_run_with_a_usable_starting_policy"]["verdict"] == "refuted"
    assert result["verdicts"]["K1_measured_before_the_limit_the_command_stops_saturating"]["verdict"].startswith(
        "not supported"
    )
    assert scorer.score(_before_limit_document(scorer), "d" * 40)["verdicts"]["K2_the_requested_command_gets_smoother"][
        "verdict"
    ].startswith("not supported")
    no_room = _before_limit_document(
        scorer, successes={"base": 0.97, "sparse": 0.99, "jerk": 0.95, "jerk_requested": 0.94}
    )
    result = scorer.score(no_room, "e" * 40)
    assert result["verdicts"]["K0_the_registered_run_with_a_usable_starting_policy"]["verdict"] == "refuted"
    assert result["verdicts"]["K3_it_still_repeats_its_previous_command"]["verdict"].startswith("not supported")


def _mean_action_document(scorer, at_limit=None, quiet=None, successes=None, mean_jerk=None, gains=None):
    """A registered-looking file with the pilot's pattern; arguments override one measure per policy."""
    registered = scorer.registered_settings()
    at_limit = at_limit or {"base": 0.21, "sparse": 0.44, "jerk_requested": 0.42, "jerk_mean": 0.77}
    quiet = quiet or {"base": 0.022, "sparse": 0.049, "jerk_requested": 0.065, "jerk_mean": 0.114}
    successes = successes or {"base": 0.85, "sparse": 0.98, "jerk_requested": 0.925, "jerk_mean": 0.88}
    mean_jerk = mean_jerk or {"base": 0.19, "sparse": 0.21, "jerk_requested": 0.30, "jerk_mean": 0.25}
    gains = gains or {"base": 0.11, "sparse": 0.22, "jerk_requested": 0.6, "jerk_mean": 0.67}
    executed = {"base": 1.11, "sparse": 0.84, "jerk_requested": 0.545, "jerk_mean": 0.39}
    requested = {"base": 1.17, "sparse": 0.96, "jerk_requested": 0.64, "jerk_mean": 0.78}

    def measured(policy):
        sampled = {
            "success": successes[policy],
            "hazard_contact": 0.01,
            "timeout": 0.01,
            "jerk": executed[policy],
            "jerk_requested": requested[policy],
            "jerk_mean": mean_jerk[policy],
            "action_rate": 0.4,
            "saturated_steps": at_limit[policy],
            "overshoot": 0.1,
            "previous_command_gain": gains[policy],
            "steps_on_successes": 40.0,
        }
        quiet_row = {"success": 0.98, "jerk": quiet[policy], "jerk_mean": quiet[policy], "saturated_steps": 0.5}
        return {"sampled": sampled, "mean_action": {**quiet_row, "overshoot": 0.1, "hazard_contact": 0.0}, "std": 0.2}

    runs = [
        {"seed": seed, "base": measured("base"), "arms": {arm: measured(arm) for arm in registered["arms"]}}
        for seed in registered["seeds"]
    ]
    return {
        "tool": "tools/run_jerk_mean_action_study.py",
        "pilot": False,
        **registered,
        "runs": runs,
        "scripted_demonstrator": {"success": 1.0},
        "provenance": {"code_revision": "e" * 40, "tracked_tree_clean": True},
    }


def test_the_mean_action_scorer_judges_m0_to_m6():
    scorer = _tool("score_jerk_mean_action_study")
    result = scorer.score(_mean_action_document(scorer), "e" * 40)
    assert {name[:2]: item["verdict"] for name, item in result["verdicts"].items()} == {
        f"M{k}": "supported" for k in range(7)
    }
    assert result["registered"]["seeds"] == [301, 302, 303, 304, 305]
    assert result["mean_over_seeds"]["jerk_mean"]["mean_action_jerk"] == 0.114
    assert result["verdicts"]["M4_it_costs_success"]["mean_cost"] == pytest.approx(0.10)
    m5 = result["verdicts"]["M5_it_costs_more_success_than_measuring_before_the_limit"]
    assert m5["before_limit_arm_mean_cost"] == pytest.approx(0.055)

    def verdict(prefix, **changes):
        scored = scorer.score(_mean_action_document(scorer, **changes), "e" * 40)["verdicts"]
        return next(item["verdict"] for name, item in scored.items() if name.startswith(prefix))

    # At the limit no more often than the before-limit arm, or than the sparse arm, refutes M1.
    assert verdict("M1", at_limit={"base": 0.21, "sparse": 0.44, "jerk_requested": 0.42, "jerk_mean": 0.5}) == (
        "refuted"
    )
    assert verdict("M1", at_limit={"base": 0.21, "sparse": 0.7, "jerk_requested": 0.42, "jerk_mean": 0.77}) == (
        "refuted"
    )
    # A mean that ignores its previous command refutes M2.
    assert verdict("M2", gains={"base": 0.11, "sparse": 0.22, "jerk_requested": 0.6, "jerk_mean": 0.2}) == "refuted"
    # A noise-free policy smoother than either other arm refutes M3: that is what the term was meant to buy.
    assert verdict("M3", quiet={"base": 0.022, "sparse": 0.049, "jerk_requested": 0.065, "jerk_mean": 0.06}) == (
        "refuted"
    )
    assert verdict("M3", quiet={"base": 0.022, "sparse": 0.049, "jerk_requested": 0.065, "jerk_mean": 0.03}) == (
        "refuted"
    )
    # Smoothness almost for free refutes M4, and so does a cost above the range; M5 only asks which arm costs more.
    cheap = {"base": 0.85, "sparse": 0.98, "jerk_requested": 0.925, "jerk_mean": 0.95}
    assert verdict("M4", successes=cheap) == "refuted" and verdict("M5", successes=cheap) == "refuted"
    dear = {"base": 0.85, "sparse": 0.98, "jerk_requested": 0.925, "jerk_mean": 0.80}
    assert verdict("M4", successes=dear) == "refuted" and verdict("M5", successes=dear) == "supported"
    # A term that does fall below the starting policy's refutes M6.
    assert verdict("M6", mean_jerk={"base": 0.19, "sparse": 0.21, "jerk_requested": 0.30, "jerk_mean": 0.12}) == (
        "refuted"
    )


def test_the_mean_action_scorer_refuses_pilots_and_a_starting_policy_with_no_room():
    scorer = _tool("score_jerk_mean_action_study")
    pilot = {**_mean_action_document(scorer), "pilot": True}
    result = scorer.score(pilot, "e" * 40)["verdicts"]
    assert result["M0_the_registered_run_with_a_usable_starting_policy"]["verdict"] == "refuted"
    assert result["M0_the_registered_run_with_a_usable_starting_policy"]["problems"] == ["not_a_registered_run"]
    assert result["M1_measured_on_the_mean_the_command_saturates_again"]["verdict"].startswith("not supported")
    # Scored at another revision than the one the study ran from.
    other = scorer.score(_mean_action_document(scorer), "d" * 40)["verdicts"]
    assert other["M3_without_noise_it_is_rougher_than_both"]["verdict"].startswith("not supported")
    # The earlier study's file is not this study's.
    earlier = {**_mean_action_document(scorer), "tool": "tools/run_jerk_before_limit_study.py"}
    assert scorer.score(earlier, "e" * 40)["verdicts"]["M0_the_registered_run_with_a_usable_starting_policy"][
        "problems"
    ] == ["not_a_registered_run"]
    no_room = _mean_action_document(
        scorer, successes={"base": 0.97, "sparse": 0.99, "jerk_requested": 0.94, "jerk_mean": 0.9}
    )
    result = scorer.score(no_room, "e" * 40)["verdicts"]
    assert result["M0_the_registered_run_with_a_usable_starting_policy"]["verdict"] == "refuted"
    assert result["M2_it_still_repeats_its_previous_command"]["verdict"].startswith("not supported")
    missing = _mean_action_document(scorer)
    del missing["runs"][1]["arms"]["jerk_mean"]
    assert (
        "a_seed_or_an_arm_is_missing"
        in (
            scorer.score(missing, "e" * 40)["verdicts"]["M0_the_registered_run_with_a_usable_starting_policy"][
                "problems"
            ]
        )
    )
