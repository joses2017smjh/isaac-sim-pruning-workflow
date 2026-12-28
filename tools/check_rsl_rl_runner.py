#!/usr/bin/env python3
"""Run the rsl_rl runner for a few iterations against a stand-in environment. CPU only; nothing is kept.

The pruning environment needs the simulator, so this cannot show that the runner trains the task. It shows the
part that can be shown without a GPU: that the configuration dictionary, the action step and the environment
interface in ``isaaclab_pruning.policies.rsl_rl_runner`` are accepted by the installed rsl_rl, and that its
collect-and-update loop runs on them. Run it with a Python that has rsl_rl (the simulator's), not the test
environment's. Prints one JSON report.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source/isaaclab_pruning"))

from isaaclab_pruning.policies.rsl_rl_runner import (  # noqa: E402
    ACTION_SIZE,
    NOT_CARRIED,
    NOT_IN_THE_FILE,
    HeldSteps,
    PruningVecEnv,
    hold_check,
    ppo_config,
    step_response,
    timed_iterations,
)

#: The B_tof observation width (docs/ROADMAP.md, job 21208215).
OBSERVATION_WIDTH = 278
#: Positions are 32-bit floats near 0.5 m, where one step of the number line is 0.06 micrometres.
STEP_TOLERANCE_M = 1.0e-6


class StandInEnv:
    """The few members of the pruning environment the runner touches, with a point for a tool. No physics.

    The tool goes where it is commanded. The reward is minus the distance to a fixed point, an episode ends when
    the tool is within ``reach_m`` of it or after ``max_episode_length`` steps, and the observation is noise with
    the tool's position in its first three entries. It is not the task.
    """

    def __init__(self, num_envs, device="cpu", max_episode_length=40, control_dt_s=1.0 / 60.0, reach_m=0.002):
        self.num_envs, self.device, self.reach_m = num_envs, device, reach_m
        self.max_episode_length, self.step_dt = max_episode_length, control_dt_s
        self.cfg = SimpleNamespace(name="stand-in for the pruning environment")
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.generator = torch.Generator(device=device).manual_seed(0)
        self.target = torch.tensor([0.40, 0.10, 0.50], device=device)
        self.position = torch.zeros((num_envs, 3), device=device)
        self.commands, self.largest_steps = [], []
        self.reset()

    def _start(self, count):
        return self.target + (torch.rand((count, 3), device=self.device, generator=self.generator) - 0.5) * 0.02

    def reset(self):
        self.position = self._start(self.num_envs)
        self.episode_length_buf.zero_()
        return self._get_observations(), {}

    def _get_observations(self):
        noise = torch.randn((self.num_envs, OBSERVATION_WIDTH), device=self.device, generator=self.generator)
        noise[:, :3] = self.position
        return {"policy": noise}

    def _control_tool_pose_b(self):
        quaternion = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device).expand(self.num_envs, 4)
        return torch.cat((self.position, quaternion), dim=-1)

    def step(self, command):
        self.commands.append(command.detach().clone())
        moved = (command[:, :3] - self.position).abs().amax(dim=-1)
        self.largest_steps.append(float(moved.max()))
        self.position = command[:, :3].detach().clone()
        self.episode_length_buf += 1
        distance = torch.linalg.vector_norm(self.position - self.target, dim=-1)
        terminated = distance < self.reach_m
        truncated = self.episode_length_buf >= self.max_episode_length
        done = terminated | truncated
        if bool(done.any()):
            self.position[done] = self._start(int(done.sum()))
            self.episode_length_buf[done] = 0
        return self._get_observations(), -distance, terminated, truncated, {"largest_step_m": moved.max()}

    def close(self):
        return None


def check(num_envs=16, iterations=3, hold_steps=20, leg_steps=10):
    from importlib import metadata

    torch.manual_seed(0)
    env = StandInEnv(num_envs)
    vector = PruningVecEnv(env)
    hold = hold_check(vector, hold_steps)
    measured = timed_iterations(vector, iterations, motion=True)
    commands = torch.stack(env.commands)
    # Known steps, on a stand-in of its own in which no episode ends: its tool goes exactly where it is told,
    # so every figure of the step response has a known answer.
    response = step_response(PruningVecEnv(StandInEnv(num_envs, max_episode_length=10**9, reach_m=0.0)), leg_steps)
    # The other step version keeps a target between steps, so it is run inside the trainer's own loop too, with
    # episodes that end. Whether it follows well is not asked here: the stand-in has no lag.
    held_env = StandInEnv(num_envs)
    held_vector = PruningVecEnv(held_env)
    held_vector.actions = HeldSteps(control_dt_s=held_env.step_dt)
    held = timed_iterations(held_vector, iterations, motion=True)
    return {
        "label": "The rsl_rl runner on a stand-in environment, CPU. Not the task and not a trained policy.",
        "rsl_rl": metadata.version("rsl-rl-lib"),
        "torch": torch.__version__,
        "copies": num_envs,
        "hold": hold,
        "iterations": measured,
        "step_response": response,
        "iterations_held": held,
        "held_reach_m": held_vector.actions.reach_m,
        "held_largest_command_ahead_m": max(held_env.largest_steps),
        "steps_seen_by_the_stand_in": int(commands.shape[0]),
        "steps_expected": hold_steps + iterations * ppo_config()["num_steps_per_env"],
        "policy_outputs_per_copy": ACTION_SIZE,
        "command_width": int(commands.shape[-1]),
        "largest_commanded_step_m": float(env_largest_step(env)),
        "step_limit_m": vector.actions.max_step_m,
        "orientation_held": bool((commands[..., 3:] == commands[0, :, 3:]).all().item()),
        "not_carried_from_skrl": dict(NOT_CARRIED),
        "differences_the_skrl_file_does_not_show": list(NOT_IN_THE_FILE),
    }


def env_largest_step(env):
    """The largest per-axis distance between a command and the tool's position just before it, over the run."""
    return max(env.largest_steps)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--copies", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--output", type=Path, help="Also write the report here; never overwritten")
    args = parser.parse_args(argv)
    if args.output is not None and args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    report = check(args.copies, args.iterations)
    hold, measured, response = report["hold"], report["iterations"], report["step_response"]
    motion = measured["motion"]
    ok = (
        measured["count"] == args.iterations
        and report["steps_seen_by_the_stand_in"] == report["steps_expected"]
        and report["command_width"] == 7
        and report["orientation_held"]
        and report["largest_commanded_step_m"] <= report["step_limit_m"] + STEP_TOLERANCE_M
        # The stand-in's tool goes where it is told, so a zero step must leave it exactly where it was.
        and hold["within_bounds"]
        and hold["largest_moved_m"] == 0.0
        and hold["episodes_ended"] == 0
        and measured["actor_changed"]
        and measured["parameters_finite"]
        and not measured["checkpoint_written"]
        # The stand-in follows every command exactly: all of each step is covered, along its own line.
        and response["applied_in_every_copy"]
        and response["orientation_held"]
        and response["episodes_ended_during_a_round"] == 0
        and abs(response["ratio_net_out_all_commanded"]["median"] - 1.0) < 1.0e-2
        and motion["steps"] == args.iterations * ppo_config()["num_steps_per_env"]
        and abs(motion["along_ratio_median_iteration"] - 1.0) < 1.0e-2
        and report["iterations_held"]["count"] == args.iterations
        and report["iterations_held"]["parameters_finite"]
        and "motion" in report["iterations_held"]
        # The step version that keeps a target shows it to the policy: three more inputs. The other has none to show.
        and measured["actor_first_layer_inputs"] == OBSERVATION_WIDTH
        and report["iterations_held"]["actor_first_layer_inputs"] == OBSERVATION_WIDTH + ACTION_SIZE
        and report["held_largest_command_ahead_m"] <= report["held_reach_m"] + STEP_TOLERANCE_M
    )
    report["ok"] = bool(ok)
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if args.output is not None:
        args.output.write_text(text + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
