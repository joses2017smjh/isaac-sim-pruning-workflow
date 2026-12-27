"""Time rsl_rl's collect-and-update loop on the training environment. PPO updates run; nothing is kept.

One process, one number of copies, the task's tree scene. Two phases, each written to the report as it ends:

  hold        The policy output is zero for PRUNING_SPEED_HOLD_STEPS control steps, through the same interface
              the runner uses (policies.rsl_rl_runner.PruningVecEnv). A zero step should leave the tool where
              it started. How far it moved and turned is recorded before any learning step: this is the first
              time the action step and the held orientation meet the simulator.
  iterations  PRUNING_SPEED_ITERATIONS iterations of rsl_rl's PPO: collect, then update.

It is a timing. The policy's weights change, but nothing is evaluated, no checkpoint is written, and nothing
here says the task can be learned: the cut target is one world point shared by every copy, so only the first
copy is near it. tools/run_env_speed_ladder.py starts one of these per rung.

  PRUNING_SPEED_COPIES       how many copies of the environment
  PRUNING_SPEED_HOLD_STEPS   control steps of the hold phase
  PRUNING_SPEED_ITERATIONS   PPO iterations to time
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

copies = int(os.environ["PRUNING_SPEED_COPIES"])
hold_steps = int(os.environ["PRUNING_SPEED_HOLD_STEPS"])
iterations = int(os.environ["PRUNING_SPEED_ITERATIONS"])
if copies < 1 or hold_steps < 1 or iterations < 1:
    raise SystemExit("PRUNING_SPEED_COPIES, PRUNING_SPEED_HOLD_STEPS and PRUNING_SPEED_ITERATIONS must be >= 1")

report: dict = {
    "ok": False,
    "label": (
        "Timing of rsl_rl's collect-and-update loop on the training environment. PPO updates ran; nothing is "
        "kept, evaluated or reported about the policy."
    ),
    "copies": copies,
    "scene": "tree",
    "observation_variant": "B_tof",
    "hold_steps": hold_steps,
    "iterations_requested": iterations,
    "robot_base_height_m": BASE_HEIGHT_M,
    "job_id": os.environ.get("SLURM_JOB_ID"),
    "node": os.environ.get("SLURMD_NODENAME") or os.uname().nodename,
    "phase": "import",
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

    from isaaclab_pruning.policies.rsl_rl_runner import PruningVecEnv, hold_check, timed_iterations
    from isaaclab_pruning.sim.lab3_compat import apply as apply_lab3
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

    Env = make_pruning_env_cls()
    report["phase"] = "construct"
    _flush()
    started = time.time()
    env = Env(cfg=cfg)
    report["construct_s"] = time.time() - started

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

    # ---- hold: a zero policy output, through the interface the runner will use
    report["phase"] = "hold"
    _flush()
    report["hold"] = hold_check(vector, hold_steps)
    _synchronize()
    _flush()

    # ---- iterations: rsl_rl's own loop
    report["phase"] = "iterations"
    _flush()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    report["iterations"] = timed_iterations(vector, iterations, _synchronize)
    measured = report["iterations"]
    # The ladder's driver reads these names from every rung.
    report["timed"] = {
        "control_steps": measured["control_steps"],
        "wall_s": measured["wall_s"],
        "control_steps_per_s": measured["control_steps_per_s"],
        "environment_steps_per_s": measured["environment_steps_per_s"],
        "episodes_ended": measured["episodes_ended"],
        "includes": "the policy's forward pass and the PPO update",
    }
    if torch.cuda.is_available():
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        report["gpu"] = {
            "name": torch.cuda.get_device_name(0),
            "torch_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "device_used_bytes": int(total_bytes - free_bytes),
            "device_total_bytes": int(total_bytes),
        }
    with contextlib.suppress(Exception):
        report["tof_valid_fraction"] = {
            name: state["observation"]["valid_fraction"] for name, state in env.tof_state()["sensors"].items()
        }
    finished = (
        measured["count"] == iterations
        and measured["control_steps"] == measured["steps_per_copy_per_iteration"] * iterations
        and measured["parameters_finite"]
        and not measured["checkpoint_written"]
    )
    report["phase"] = "done"
    report["ok"] = bool(finished)
    # Kit's close path may end the interpreter: write the result before any cleanup.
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
