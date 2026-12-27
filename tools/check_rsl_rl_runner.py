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
    NOT_TRANSLATED,
    build_runner,
    ppo_config,
    time_iterations,
)

#: The B_tof observation width (docs/ROADMAP.md, job 21208215).
OBSERVATION_WIDTH = 278
#: Positions are 32-bit floats near 0.5 m, where one step of the number line is 0.06 micrometres.
STEP_TOLERANCE_M = 1.0e-6


class StandInEnv:
    """The few members of the pruning environment the runner touches, with a point for a tool. No physics.

    The tool goes where it is commanded. The reward is minus the distance to a fixed point, an episode ends when
    the tool is within 8 mm of it or after ``max_episode_length`` steps, and the observation is noise with the
    tool's position in its first three entries. It is not the task.
    """

    def __init__(self, num_envs, device="cpu", max_episode_length=40, control_dt_s=1.0 / 60.0):
        self.num_envs, self.device = num_envs, device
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
        terminated = distance < 0.008
        truncated = self.episode_length_buf >= self.max_episode_length
        done = terminated | truncated
        if bool(done.any()):
            self.position[done] = self._start(int(done.sum()))
            self.episode_length_buf[done] = 0
        return self._get_observations(), -distance, terminated, truncated, {"largest_step_m": moved.max()}

    def close(self):
        return None


def check(num_envs=16, iterations=3):
    from importlib import metadata

    torch.manual_seed(0)
    env = StandInEnv(num_envs)
    runner = build_runner(env)
    before = [parameter.detach().clone() for parameter in runner.alg.actor.parameters()]
    times = time_iterations(runner, iterations)
    after = list(runner.alg.actor.parameters())
    config = ppo_config()
    steps = iterations * config["num_steps_per_env"]
    commands = torch.stack(env.commands)
    limit = runner.env.actions.max_step_m
    return {
        "label": "The rsl_rl runner on a stand-in environment, CPU. Not the task and not a trained policy.",
        "rsl_rl": metadata.version("rsl-rl-lib"),
        "torch": torch.__version__,
        "copies": num_envs,
        "iterations": len(times),
        "steps_per_iteration": config["num_steps_per_env"],
        "environment_steps": int(commands.shape[0]),
        "environment_steps_expected": steps,
        "policy_outputs_per_copy": ACTION_SIZE,
        "command_width": int(commands.shape[-1]),
        "largest_commanded_step_m": float(env_largest_step(env)),
        "step_limit_m": limit,
        "orientation_held": bool((commands[..., 3:] == commands[0, :, 3:]).all().item()),
        "actor_parameters": int(sum(parameter.numel() for parameter in after)),
        "actor_changed": bool(any(not torch.equal(a, b) for a, b in zip(before, after, strict=True))),
        "parameters_finite": bool(all(torch.isfinite(parameter).all().item() for parameter in after)),
        "times_s": times,
        "checkpoint_written": runner.logger.writer is not None,
        "not_translated_from_skrl": list(NOT_TRANSLATED),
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
    ok = (
        report["iterations"] == args.iterations
        and report["environment_steps"] == report["environment_steps_expected"]
        and report["command_width"] == 7
        and report["orientation_held"]
        and report["largest_commanded_step_m"] <= report["step_limit_m"] + STEP_TOLERANCE_M
        and report["actor_changed"]
        and report["parameters_finite"]
        and not report["checkpoint_written"]
    )
    report["ok"] = bool(ok)
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if args.output is not None:
        args.output.write_text(text + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
