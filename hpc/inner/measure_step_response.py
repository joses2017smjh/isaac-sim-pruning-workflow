"""Command known steps through the runner's interface and record how the tool follows. Nothing is kept.

One process, one number of copies, the task's tree scene. Each part is written to the report as it ends:

  construct      Building the copies. With PRUNING_SPEED_PROFILE_BUILD=1 a second thread samples the main
                 thread's stack while it runs (sim.build_profile), and the samples say where the seconds
                 went. Off by default: in job 22542736 an earlier profiler crashed the build it was watching.
  step_response  policies.rsl_rl_runner.step_response: a different known step per copy, out, back, and then
                 nothing, through the interface the runner uses (PruningVecEnv). StepActions, the default: each
                 step is added to the measured position.
  step_response_held   the same with HeldSteps: each step is added to the last target.
  iterations     PRUNING_SPEED_ITERATIONS iterations of rsl_rl's PPO with the tool's position read before and
                 after every control step (MotionRecorder), with StepActions. The timing here includes that
                 reading, so it is not set beside the timing of job 22526655.
  iterations_held      the same with HeldSteps, and a new, untrained policy.
  body_mass      The mass the simulator gives each link of the first copy, read after everything else is written.

A part that raises is written down with its traceback, under ``errors``, and the next part still runs. The
job is not repeated, and one part's fault should not cost the others. ``ok`` says the process got to its end;
``soft_failures`` names the parts that did not.

It is a measurement. The policy's weights change during the iterations, but nothing is evaluated, no
checkpoint is written, and nothing here says the task can be learned: the cut target is one world point shared
by every copy. tools/run_env_speed_ladder.py starts one of these per rung.

  PRUNING_SPEED_COPIES       how many copies of the environment
  PRUNING_SPEED_LEG_STEPS    control steps of each leg of the step response
  PRUNING_SPEED_STOP_STEPS   control steps with a zero output after the two legs
  PRUNING_SPEED_ITERATIONS   PPO iterations
  PRUNING_SPEED_PROFILE_BUILD  1 to sample the build's stack; build_stacks.jsonl is written beside the report
  BENCH_OUT                  where the JSON report goes
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

#: As the environment smoke: at floor level the zero pose puts the pruner mesh in the ground (job 21201622).
BASE_HEIGHT_M = 0.70
#: How often the stack is sampled while the copies are built.
STACK_INTERVAL_S = 0.25

copies = int(os.environ["PRUNING_SPEED_COPIES"])
leg_steps = int(os.environ["PRUNING_SPEED_LEG_STEPS"])
stop_steps = int(os.environ["PRUNING_SPEED_STOP_STEPS"])
iterations = int(os.environ["PRUNING_SPEED_ITERATIONS"])
profile_build = os.environ.get("PRUNING_SPEED_PROFILE_BUILD") == "1"
if copies < 1 or leg_steps < 3 or stop_steps < 1 or iterations < 1:
    raise SystemExit("PRUNING_SPEED_LEG_STEPS must be >= 3; COPIES, STOP_STEPS and ITERATIONS must be >= 1")

report: dict = {
    "ok": False,
    "label": (
        "Known steps commanded through the runner's interface, and the tool's motion during PPO iterations. "
        "Nothing is kept, evaluated or reported about the policy."
    ),
    "copies": copies,
    "scene": "tree",
    "observation_variant": "B_tof",
    "leg_steps": leg_steps,
    "stop_steps": stop_steps,
    "iterations_requested": iterations,
    "robot_base_height_m": BASE_HEIGHT_M,
    "job_id": os.environ.get("SLURM_JOB_ID"),
    "node": os.environ.get("SLURMD_NODENAME") or os.uname().nodename,
    "phase": "import",
    "soft_failures": [],
    "errors": {},
}


def _writable(value):
    """The report with every figure that is not a number spelled out, so a bad figure cannot lose the report."""
    if isinstance(value, dict):
        return {key: _writable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_writable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    return value


def _text() -> str:
    return json.dumps(_writable(report), indent=2, default=str, allow_nan=False)


def _flush() -> None:
    out = Path(os.environ["BENCH_OUT"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_text() + "\n", encoding="utf-8")


def _soft(part, error) -> None:
    """A part that raised: its error is kept beside whatever the part had measured, and the next part runs."""
    report["errors"][part] = {"error": repr(error), "traceback": traceback.format_exc()}
    if part not in report["soft_failures"]:
        report["soft_failures"].append(part)


_flush()
launch_started = time.time()

from isaaclab.app import AppLauncher  # noqa: E402

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app
report["app_launch_s"] = time.time() - launch_started

try:
    pruning_root = Path(os.environ["PRUNING_ROOT"])
    sys.path.insert(0, str(pruning_root / "source" / "isaaclab_pruning"))

    from importlib import metadata

    import torch

    from isaaclab_pruning.policies.rsl_rl_runner import (
        HeldSteps,
        PruningVecEnv,
        StepActions,
        step_response,
        timed_iterations,
    )
    from isaaclab_pruning.sim import build_profile
    from isaaclab_pruning.sim.lab3_compat import apply as apply_lab3
    from isaaclab_pruning.sim.lab3_compat import as_torch
    from isaaclab_pruning.sim.pruning_env import make_pruning_env_cls
    from isaaclab_pruning.sim.pruning_env_cfg import PruningEnvCfg

    def _synchronize() -> None:
        """Wait for queued GPU work, so the clock is read after the work it is meant to time."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    report["rsl_rl"] = metadata.version("rsl-rl-lib")
    report["lab3_compat"] = apply_lab3()
    cfg = PruningEnvCfg(observation_variant="B_tof")
    cfg.num_envs = copies
    cfg.scene.num_envs = copies
    cfg.robot_cfg.init_state.pos = (0.0, 0.0, BASE_HEIGHT_M)
    report["tof_noise_enabled"] = bool(cfg.tof_noise_enabled)

    # ---- construct, with its stack sampled when asked
    Env = make_pruning_env_cls()
    report["phase"] = "construct"
    _flush()
    stacks_path = Path(os.environ["BENCH_OUT"]).with_name("build_stacks.jsonl")
    started = time.time()
    with build_profile.watch(stacks_path, STACK_INTERVAL_S, enabled=profile_build) as watching:
        env = Env(cfg=cfg)
    report["construct_s"] = time.time() - started
    report["build_profiled"] = profile_build
    if profile_build:
        try:
            if not watching["watching"]:
                raise RuntimeError(f"the sampler did not start: {watching.get('error')}")
            report["build_profile"] = build_profile.summarize(
                watching["samples"], root_file="direct_rl_env.py", own_file="pruning_env.py"
            )
            report["build_profile"]["stacks_file"] = stacks_path.name
        except Exception as error:  # noqa: BLE001 - the profile is a rider
            _soft("build_profile", error)

    report["phase"] = "interface"
    _flush()
    started = time.time()
    vector = PruningVecEnv(env)  # resets the environment once
    report["reset_s"] = time.time() - started
    assert vector.num_envs == copies, (vector.num_envs, copies)
    observations = vector.get_observations()
    report["num_envs"] = int(vector.num_envs)
    report["device"] = str(vector.device)
    report["control_dt_s"] = float(env.step_dt)
    report["observation_shape"] = list(observations["policy"].shape)
    report["policy_outputs_per_copy"] = int(vector.num_actions)
    report["step_limit_m"] = float(vector.actions.max_step_m)
    report["max_episode_length_steps"] = int(vector.max_episode_length)
    with contextlib.suppress(Exception):
        root = as_torch(env.robot.data.root_pose_w)
        # Where the copies stand, and whether any base is turned against the world: what the check can tell apart.
        report["robot_bases"] = {
            "first_xyz_m": [float(value) for value in root[0, :3]],
            "last_xyz_m": [float(value) for value in root[-1, :3]],
            "largest_distance_between_bases_m": float(torch.cdist(root[:, :3], root[:, :3]).max()),
            "quaternions_all_equal": bool((root[:, 3:7] - root[0, 3:7]).abs().max() < 1e-6),
            "first_quaternion_xyzw": [float(value) for value in root[0, 3:7]],
        }

    # The version the runner has now, then the new one. Every part starts with a version that remembers nothing.
    versions = (("", StepActions), ("_held", HeldSteps))

    # ---- step response: known steps, and what the tool did with each
    for suffix, version in versions:
        part = "step_response" + suffix
        report["phase"] = part
        _flush()
        try:
            vector.actions = version(control_dt_s=float(env.step_dt))
            report[part] = step_response(vector, leg_steps, stop_steps=stop_steps)
            _synchronize()
        except Exception as error:  # noqa: BLE001 - written down; the parts after it still run
            _soft(part, error)
        _flush()

    # ---- iterations: rsl_rl's own loop, with the tool's motion recorded
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for suffix, version in versions:
        part = "iterations" + suffix
        report["phase"] = part
        _flush()
        try:
            vector.actions = version(control_dt_s=float(env.step_dt))
            measured = report[part] = timed_iterations(vector, iterations, _synchronize, motion=True)
            _flush()
            if not (
                measured.get("count") == iterations
                and measured.get("control_steps") == measured.get("steps_per_copy_per_iteration", 0) * iterations
                and measured.get("parameters_finite")
                and not measured.get("checkpoint_written")
                and "motion" in measured
            ):
                report["soft_failures"].append(part)
        except Exception as error:  # noqa: BLE001 - written down beside what the earlier parts measured
            _soft(part, error)
    if "iterations" in report:
        measured = report["iterations"]
        # The ladder's driver reads these names from every rung.
        report["timed"] = {
            "control_steps": measured.get("control_steps"),
            "wall_s": measured.get("wall_s"),
            "control_steps_per_s": measured.get("control_steps_per_s"),
            "environment_steps_per_s": measured.get("environment_steps_per_s"),
            "episodes_ended": measured.get("episodes_ended"),
            "includes": "the policy's forward pass, the PPO update, and reading the tool's pose twice a step",
        }
    if torch.cuda.is_available():
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        report["gpu"] = {
            "name": torch.cuda.get_device_name(0),
            "torch_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "device_used_bytes": int(total_bytes - free_bytes),
            "device_total_bytes": int(total_bytes),
        }
    report["phase"] = "done"
    report["ok"] = True
    # Kit's close path may end the interpreter: write the result before any cleanup, and before the last reading.
    _flush()
    with contextlib.suppress(Exception):
        masses = as_torch(env.robot.data.body_mass)
        report["body_mass"] = {
            "kg_first_copy": dict(zip(env.robot.body_names, [float(value) for value in masses[0]], strict=True)),
            "same_in_every_copy": bool((masses - masses[0]).abs().max() < 1e-6),
        }
        _flush()
    print(_text(), flush=True)
    env.close()
except Exception as error:  # noqa: BLE001 - the failure is the result; keep it beside the phase it happened in.
    report["ok"] = False
    report["error"] = repr(error)
    report["traceback"] = traceback.format_exc()
    _flush()
    print(_text(), flush=True)
    with contextlib.suppress(Exception):
        env.close()
    with contextlib.suppress(Exception):
        simulation_app.close()
    raise SystemExit(1)

simulation_app.close()
raise SystemExit(0 if report.get("ok") else 1)
