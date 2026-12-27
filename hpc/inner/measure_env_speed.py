"""Time the training environment at one number of copies. A speed measurement, not training.

One process, one number of copies, one scene. It builds the B_tof environment, holds the tool where it starts
with a small random offset every step so the IK and the joint drives have work to do, and counts control steps
over a fixed wall-clock window. There is no policy, no learning and no checkpoint.

The report is written at every phase, so a run that dies leaves the phase it reached and the traceback: a
failure above one copy is itself a finding. tools/run_env_speed_ladder.py starts one of these per rung.

  PRUNING_SPEED_COPIES     how many copies of the environment
  PRUNING_SPEED_SCENE      ``tree`` (the task's own scene, the default) or ``wall`` (the one-copy fixture of the
                           environment smoke, job 21208215: a control that is known to construct)
  PRUNING_SPEED_WINDOW_S   seconds to time, after the warm-up
  BENCH_OUT                where the JSON report goes
"""

from __future__ import annotations

import contextlib
import importlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

#: As the environment smoke: at floor level the zero pose puts the pruner mesh in the ground (job 21201622).
BASE_HEIGHT_M = 0.70
#: Largest offset from the held position, per axis, commanded each step.
OFFSET_M = 0.01
WARMUP_STEPS = 30
MIN_TIMED_STEPS = 20
MAX_TIMED_STEPS = 20000


def _library(name):
    """The version of an RL library on this interpreter, or None. Imported without starting Kit."""
    try:
        module = importlib.import_module(name)
    except ImportError:
        return None
    return str(getattr(module, "__version__", "imported"))


copies = int(os.environ["PRUNING_SPEED_COPIES"])
scene = os.environ.get("PRUNING_SPEED_SCENE", "tree")
window_s = float(os.environ.get("PRUNING_SPEED_WINDOW_S", "40"))
if copies < 1 or scene not in ("tree", "wall") or window_s <= 0:
    raise SystemExit("PRUNING_SPEED_COPIES >= 1, PRUNING_SPEED_SCENE tree|wall and PRUNING_SPEED_WINDOW_S > 0")
if scene == "wall" and copies != 1:
    raise SystemExit("the wall scene is the one-copy smoke fixture; it is validated for one copy only")

report: dict = {
    "ok": False,
    "label": "Speed measurement of the training environment. No policy, no learning, no checkpoint.",
    "copies": copies,
    "scene": scene,
    "observation_variant": "B_tof",
    "window_s": window_s,
    "warmup_steps": WARMUP_STEPS,
    "robot_base_height_m": BASE_HEIGHT_M,
    "command": f"hold the start pose, plus up to {OFFSET_M} m per axis, redrawn every step",
    "job_id": os.environ.get("SLURM_JOB_ID"),
    "node": os.environ.get("SLURMD_NODENAME") or os.uname().nodename,
    "rsl_rl": _library("rsl_rl"),
    "skrl": _library("skrl"),
    "phase": "import",
}


def _flush() -> None:
    out = Path(os.environ["BENCH_OUT"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8")


_flush()
launch_started = time.time()

from isaaclab.app import AppLauncher  # noqa: E402

app_launcher = AppLauncher(headless=True)
simulation_app = app_launcher.app
report["app_launch_s"] = time.time() - launch_started

try:
    pruning_root = Path(os.environ["PRUNING_ROOT"])
    sys.path.insert(0, str(pruning_root / "source" / "isaaclab_pruning"))

    import torch

    from isaaclab.utils.math import subtract_frame_transforms

    from isaaclab_pruning.sim.lab3_compat import apply as apply_lab3
    from isaaclab_pruning.sim.lab3_compat import as_torch
    from isaaclab_pruning.sim.pose_conventions import pose_xyzw_to_wxyz, quaternion_wxyz_to_xyzw
    from isaaclab_pruning.sim.pruning_env import make_pruning_env_cls
    from isaaclab_pruning.sim.pruning_env_cfg import PruningEnvCfg
    from isaaclab_pruning.sim.tof_smoke_geometry import TOF_SMOKE_TARGET, enable_tof_smoke_target

    def _synchronize() -> None:
        """Wait for queued GPU work, so the clock is read after the work it is meant to time."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    report["lab3_compat"] = apply_lab3()
    cfg = PruningEnvCfg(observation_variant="B_tof")
    cfg.num_envs = copies
    cfg.scene.num_envs = copies
    cfg.robot_cfg.init_state.pos = (0.0, 0.0, BASE_HEIGHT_M)
    if scene == "wall":
        # Exactly the smoke's fixture: noise off, both ray-casters on the wall, the wall raised with the base.
        cfg.tof_noise_enabled = False
        enable_tof_smoke_target(cfg)
        cfg.tof_smoke_target_position_w_m = tuple(
            value + (BASE_HEIGHT_M if index == 2 else 0.0) for index, value in enumerate(TOF_SMOKE_TARGET.position_w_m)
        )
    report["tof_noise_enabled"] = bool(cfg.tof_noise_enabled)
    report["tof_mesh_prim_paths"] = list(cfg.tof0_cfg.mesh_prim_paths)
    report["env_spacing_m"] = float(cfg.scene.env_spacing)

    Env = make_pruning_env_cls()
    report["phase"] = "construct"
    _flush()
    started = time.time()
    env = Env(cfg=cfg)
    report["construct_s"] = time.time() - started

    report["phase"] = "reset"
    _flush()
    started = time.time()
    obs, _ = env.reset(seed=0)
    report["reset_s"] = time.time() - started
    report["num_envs"] = int(env.num_envs)
    report["device"] = str(env.device)
    report["control_dt_s"] = float(env.step_dt)
    report["observation_shape"] = list(obs["policy"].shape)
    report["contact_bodies_per_copy"] = len(env.contact_sensors)
    assert env.num_envs == copies, (env.num_envs, copies)
    assert obs["policy"].shape[0] == copies, obs["policy"].shape

    # The command that holds the tool where it is: its pose in the robot's base frame, as the smoke builds it.
    tool_w = env._control_tool_pose_w().clone()
    root_w = as_torch(env.robot.data.root_pose_w)
    tool_pos_b, tool_quat_b = subtract_frame_transforms(
        root_w[:, :3], root_w[:, 3:7], tool_w[:, :3], quaternion_wxyz_to_xyzw(tool_w[:, 3:7])
    )
    hold = pose_xyzw_to_wxyz(torch.cat((tool_pos_b, tool_quat_b), dim=-1)).contiguous()
    generator = torch.Generator(device=env.device)
    generator.manual_seed(0)

    def command():
        action = hold.clone()
        action[:, :3] += (torch.rand((copies, 3), device=env.device, generator=generator) - 0.5) * (2.0 * OFFSET_M)
        return action

    report["phase"] = "warmup"
    _flush()
    started = time.time()
    for _ in range(WARMUP_STEPS):
        env.step(command())
    _synchronize()
    report["warmup_s"] = time.time() - started

    report["phase"] = "timed"
    _flush()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    ended = torch.zeros((), device=env.device, dtype=torch.long)
    steps = 0
    _synchronize()
    clock_start = time.perf_counter()
    while steps < MAX_TIMED_STEPS:
        obs, reward, terminated, truncated, _ = env.step(command())
        ended += (terminated | truncated).sum()
        steps += 1
        if steps >= MIN_TIMED_STEPS and time.perf_counter() - clock_start >= window_s:
            break
    _synchronize()
    wall_s = time.perf_counter() - clock_start

    report["timed"] = {
        "control_steps": steps,
        "wall_s": wall_s,
        "control_steps_per_s": steps / wall_s,
        "environment_steps_per_s": copies * steps / wall_s,
        "simulated_seconds_per_wall_second": copies * steps * float(env.step_dt) / wall_s,
        "episodes_ended": int(ended.item()),
        "reward_finite": bool(torch.isfinite(reward).all().item()),
        "observation_finite": bool(torch.isfinite(obs["policy"]).all().item()),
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
    report["phase"] = "done"
    report["ok"] = True
    # Kit's close path may end the interpreter: write the result before any cleanup.
    _flush()
    print(json.dumps(report, indent=2, default=str, allow_nan=False), flush=True)
    env.close()
except Exception as error:  # noqa: BLE001 - the failure is the result; keep it beside the phase it happened in.
    report["ok"] = False
    report["error"] = repr(error)
    report["traceback"] = traceback.format_exc()
    _flush()
    print(json.dumps(report, indent=2, default=str, allow_nan=False), flush=True)
    with contextlib.suppress(Exception):
        env.close()
    with contextlib.suppress(Exception):
        simulation_app.close()
    raise SystemExit(1)

simulation_app.close()
raise SystemExit(0 if report.get("ok") else 1)
