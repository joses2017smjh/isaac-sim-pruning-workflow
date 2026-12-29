"""Can the training task be done, with what a policy may do? And is the policy kept from the true target?

The simulator's physics on a CPU, one copy for every target of a split, no pictures and nothing learned
(docs/MEASUREMENT_TRAINING_ENV_2026-12-28.md). The parts, each written to the report as it ends:

  targets   where each copy's target is, against the tree in the simulator and against the arm
  told      what the policy is told, and when that changes
  walk      a script steps the tool straight to a point through the policy's own interface, until the first episode of
            every copy is over: once to the true target, once to the told one
  trainer   one iteration of the trainer, to see that its parts fit. It is no result about a policy.

Environment: PRUNING_ROOT, BENCH_OUT (the report), and the PRUNING_USD* variables of the training robot.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

WALK_S = 45.0
report = {
    "schema_version": 1,
    "kind": "training_env_check",
    "ok": False,
    "phase": "launch",
    "asset_id": os.environ.get("PRUNING_ASSET_ID"),
    "job_id": os.environ.get("SLURM_JOB_ID"),
    "node": os.environ.get("SLURMD_NODENAME"),
}


def flush(phase=None):
    report["phase"] = phase or report["phase"]
    Path(os.environ["BENCH_OUT"]).write_text(json.dumps(report, indent=1, allow_nan=False) + "\n", encoding="utf-8")


flush()

from isaaclab.app import AppLauncher  # noqa: E402

simulation_app = AppLauncher(headless=True, device="cpu").app

try:
    sys.path.insert(0, str(Path(os.environ["PRUNING_ROOT"]) / "source/isaaclab_pruning"))

    import torch

    from pxr import Usd, UsdGeom

    from isaaclab_pruning.policies.protocol import load_training_protocol
    from isaaclab_pruning.policies.rsl_rl_runner import (
        PRIVILEGED_GROUP,
        STEP_TARGET_GROUP,
        HeldSteps,
        PruningVecEnv,
        build_runner,
    )
    from isaaclab_pruning.sim.lab3_compat import apply as apply_lab3
    from isaaclab_pruning.sim.pruning_env import make_pruning_env_cls
    from isaaclab_pruning.sim.pruning_env_cfg import PruningEnvCfg
    from isaaclab_pruning.sim.training_scene import TargetTable, enable_training_scene, load_training_scene

    apply_lab3()
    scene = load_training_scene()
    copies = len(TargetTable(scene, "train", "cpu").names)

    cfg = PruningEnvCfg(observation_variant="B_tof")
    cfg.num_envs = cfg.scene.num_envs = report["copies"] = copies
    cfg.sim.device = "cpu"
    cfg.goal_error_per_axis_m = load_training_protocol().goal_error_per_axis_m
    enable_training_scene(cfg, "train")

    flush("construct")
    started = time.time()
    env = make_pruning_env_cls()(cfg=cfg)
    env.reset(seed=7)
    report["build_s"] = round(time.time() - started, 1)

    def one_target_each():
        """Every copy gets a target of its own, so that each is tried once."""
        env.reset()
        env.target_index[:] = torch.arange(copies)
        env._ensure_target()

    def millimetres(vectors):
        return [round(1e3 * float(value), 2) for value in torch.linalg.vector_norm(vectors, dim=-1)]

    flush("targets")
    one_target_each()
    origins, true, tool = env.scene.env_origins, env.target.position_w, env._control_tool_pose_w()[:, :3]
    placed, cache, stage = {}, UsdGeom.XformCache(), env.sim.stage
    for prim in Usd.PrimRange.AllPrims(stage.GetPrimAtPath("/World/envs")):
        record = prim.GetAttribute("pruning:recordId")
        if record and record.HasAuthoredValue():
            copy = int(str(prim.GetPath()).split("/env_")[1].split("/")[0])
            placed[copy, record.Get()] = cache.GetLocalToWorldTransform(prim).ExtractTranslation()
    records = [name.split(" ", 1)[1] for name in env.target_table.names]
    in_stage = torch.tensor([list(placed[copy, record]) for copy, record in enumerate(records)], dtype=true.dtype)
    report["targets"] = {
        "names": env.target_table.names,
        "off_the_spur_in_the_simulator_mm": millimetres(true - in_stage),
        "start_distance_mm": millimetres(true - tool),
        "contact_at_start": env._arm_collision().tolist(),
    }

    flush("told")
    observations = env._get_observations()
    told = observations["policy"][:, :3].clone()
    offset = told - (true - origins)
    hold = env._control_tool_pose_b()
    for _ in range(5):
        observations = env.step(hold)[0]
    stays = bool(torch.equal(observations["policy"][:, :3], told))
    env._reset_idx(torch.tensor([1], device=env.device))
    again = env._get_observations()["policy"][:, :3] - (env.target.position_w - origins)
    report["told"] = {
        "off_the_true_target_mm": millimetres(offset),
        "critic_can_undo_it": bool(torch.allclose(offset + observations[PRIVILEGED_GROUP], 0 * offset, atol=1e-6)),
        "stays_in_the_episode": stays,
        "new_only_for_the_copy_that_restarts": [bool((a - b).abs().max() > 1e-6) for a, b in zip(again, offset)],
        "same_place_seen_by_every_copy_mm": round(1e3 * float(observations["policy"][:, 15:18].std(dim=0).max()), 3),
    }

    base = torch.tensor(scene.base_position_m, dtype=true.dtype)
    for name in ("true", "told"):
        flush(f"walk_{name}")
        began = time.time()
        vector = PruningVecEnv(env, actions=HeldSteps(control_dt_s=float(env.step_dt)))
        one_target_each()
        goal = env.target.position_w - origins - base
        if name == "told":
            goal = goal + env.goal.offset
        steps = vector.actions
        rows = [None] * copies
        touched, nearest = torch.zeros(copies, dtype=torch.bool), torch.full((copies,), torch.inf)
        for step in range(int(WALK_S / env.step_dt)):
            pose = env._control_tool_pose_b()
            ahead = goal - pose[:, :3] - steps.observation(pose) * steps.reach_m
            output = ahead / steps.max_step_m
            output = output / output.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
            _, _, done, _ = vector.step(output)
            state = env._cut_success() if not done.any() else None
            running = torch.tensor([row is None for row in rows])
            if state is not None:
                nearest = torch.where(running, torch.minimum(nearest, state.distance_m), nearest)
                touched |= running & ~state.collision_free
            for copy in torch.nonzero(done.bool() & running).flatten().tolist():
                rows[copy] = {"cut": bool(step + 1 < env.max_episode_length), "seconds": round(step * env.step_dt, 2)}
            if all(rows):
                break
        report[f"walk_{name}"] = {
            "wall_s": round(time.time() - began, 1),
            "steps": step + 1,
            "copies": [
                {
                    "target": env.target_table.names[copy],
                    **(rows[copy] or {"cut": False, "seconds": None}),
                    "nearest_mm": round(1e3 * float(nearest[copy]), 2),
                    "touched_before": bool(touched[copy]),
                }
                for copy in range(copies)
            ],
            "cuts": sum(bool(row and row["cut"]) for row in rows),
        }
        flush()

    flush("trainer")
    runner = build_runner(env)
    before = [parameter.detach().clone() for parameter in runner.alg.actor.parameters()]
    runner.learn(num_learning_iterations=1)
    after = list(runner.alg.actor.parameters())

    def inputs(model):
        return int(next(p for p in model.parameters() if p.ndim == 2).shape[1])

    report["trainer"] = {
        "actor_inputs": inputs(runner.alg.actor),
        "critic_inputs": inputs(runner.alg.critic),
        "actor_groups": [
            group for group in ("policy", STEP_TARGET_GROUP) if group in runner.cfg["obs_groups"]["actor"]
        ],
        "actor_changed": any(not torch.equal(a, b) for a, b in zip(before, after)),
        "parameters_finite": all(bool(torch.isfinite(p).all()) for p in after),
    }
    report["ok"] = True
    flush("done")
except Exception as error:  # noqa: BLE001 - the failure is the result; keep it beside the phase it happened in.
    report["error"], report["traceback"] = repr(error), traceback.format_exc()
    flush()
print(f"ENV ok={report['ok']} phase={report['phase']}", flush=True)
# Closing Kit without a graphics driver can hang; everything is on disk.
sys.stdout.flush()
os._exit(0 if report["ok"] else 1)
