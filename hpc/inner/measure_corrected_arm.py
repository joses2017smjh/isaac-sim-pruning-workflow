"""One arm, one start pose, two step versions, with the simulator's physics on a CPU. Nothing is learned or kept.

One process of docs/MEASUREMENT_CORRECTED_ARM_2026-12-27.md. The robot is the default one, or the one the three
``PRUNING_USD*`` variables name. Each part is written to the report as it ends:

  rest                 where the arm comes to rest when only the joint drives hold it, as the recorder starts a run
  body_mass            the simulator's mass of every link
  gravity              the torque that holds the arm at its start pose, and the joint angles it belongs to
  step_response        known steps with StepActions, the runner's default (policies.rsl_rl_runner.step_response)
  step_response_held   the same with HeldSteps

``rest`` comes first. The environment's own control sends the torque that carries the arm's weight, and a reset does
not clear the last one sent, so measured later the arm would be held up by it. The step parts start again from the
commanded pose.

Environment:
  PRUNING_ARM_NAME   default | light_frames_v1, for the report; the robot itself comes from PRUNING_USD*
  PRUNING_ARM_POSE   zero | working
  BENCH_OUT          the report
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

#: ``zero`` is the training environment's start and the pose of job 22543978. ``working`` is the recorder's start pose
#: (hpc/inner/render_pruning_workflow.py), here with the base 3 m from the tree so that nothing is touched.
POSES = {
    "zero": {"joints_rad": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), "base_m": (0.0, 0.0, 0.70)},
    "working": {"joints_rad": (0.0, -0.65, 1.20, -0.55, -0.70, 0.0), "base_m": (0.0, -2.0, 0.70)},
}
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
LEG_STEPS, STOP_STEPS = 30, 60
#: The recorder's own number of control steps before it calls the arm settled.
REST_STEPS = 120

pose_name = os.environ["PRUNING_ARM_POSE"]
pose = POSES[pose_name]
report = {
    "schema_version": 1,
    "ok": False,
    "phase": "launch",
    "arm": os.environ["PRUNING_ARM_NAME"],
    "asset_id": os.environ.get("PRUNING_ASSET_ID"),
    "pose": pose_name,
    "joints_rad": list(pose["joints_rad"]),
    "base_m": list(pose["base_m"]),
    "leg_steps": LEG_STEPS,
    "stop_steps": STOP_STEPS,
    "job_id": os.environ.get("SLURM_JOB_ID"),
    "node": os.environ.get("SLURMD_NODENAME"),
}


def _flush():
    Path(os.environ["BENCH_OUT"]).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


_flush()

from isaaclab.app import AppLauncher  # noqa: E402

simulation_app = AppLauncher(headless=True, device="cpu").app

try:
    sys.path.insert(0, str(Path(os.environ["PRUNING_ROOT"]) / "source/isaaclab_pruning"))

    import torch

    from isaaclab_pruning.policies.rsl_rl_runner import HeldSteps, PruningVecEnv, StepActions, step_response
    from isaaclab_pruning.sim.lab3_compat import apply as apply_lab3
    from isaaclab_pruning.sim.lab3_compat import as_torch
    from isaaclab_pruning.sim.pruning_env import make_pruning_env_cls
    from isaaclab_pruning.sim.pruning_env_cfg import PruningEnvCfg

    apply_lab3()
    cfg = PruningEnvCfg(observation_variant="B_tof")
    cfg.num_envs = cfg.scene.num_envs = 1
    cfg.sim.device = "cpu"
    cfg.robot_cfg.init_state.pos = pose["base_m"]
    for joint, angle in zip(JOINTS, pose["joints_rad"], strict=True):
        names = [name for name in cfg.robot_cfg.init_state.joint_pos if name.endswith(f"{joint}_joint")]
        assert len(names) == 1, (joint, names)
        cfg.robot_cfg.init_state.joint_pos[names[0]] = angle

    class Env(make_pruning_env_cls()):
        settling = False

        def _apply_action(self):
            """While settling, the joint drives alone: the recorder's first 120 steps."""
            if self.settling:
                self.robot.set_joint_position_target(as_torch(self.robot.data.default_joint_pos))
            else:
                super()._apply_action()

    report["phase"] = "construct"
    _flush()
    env = Env(cfg=cfg)
    env.reset(seed=7)
    arm = env.robot_entity_cfg.joint_ids

    def joints():
        return [float(value) for value in as_torch(env.robot.data.joint_pos)[0, arm]]

    def contact_n():
        return float(torch.linalg.vector_norm(env._contact_forces_w(), dim=-1).max())

    report["phase"] = "rest"
    _flush()
    at_start, nothing = env._control_tool_pose_b()[0, :3].clone(), torch.zeros((1, 7), device=env.device)
    env.settling = True
    for _ in range(REST_STEPS):
        env.step(nothing)
    at_rest, tool = joints(), env._control_tool_pose_b()[0, :3].clone()
    env.step(nothing)
    report["rest"] = {
        "control_steps": REST_STEPS,
        "joints_rad": at_rest,
        "tool_drop_mm": 1e3 * float(at_start[2] - tool[2]),
        "tool_moved_in_one_more_step_mm": 1e3
        * float(torch.linalg.vector_norm(env._control_tool_pose_b()[0, :3] - tool)),
        "contact_n_at_the_end": contact_n(),
    }
    env.settling = False

    report["phase"] = "interface"
    _flush()
    vector = PruningVecEnv(env)  # resets the environment, so the arm is at its commanded pose again
    report["device"] = str(vector.device)
    masses = as_torch(env.robot.data.body_mass)[0]
    report["body_mass"] = dict(zip(env.robot.body_names, [float(value) for value in masses], strict=True))
    torque = as_torch(env.robot.data.gravity_compensation_forces)[0, arm]
    report["gravity"] = {"joints_rad": joints(), "torque_nm": [float(value) for value in torque]}

    for part, version in (("step_response", StepActions), ("step_response_held", HeldSteps)):
        report["phase"] = part
        _flush()
        started = time.time()
        vector.actions = version(control_dt_s=float(env.step_dt))
        report[part] = step_response(vector, LEG_STEPS, stop_steps=STOP_STEPS)
        report[part]["wall_s"] = time.time() - started
        report[part]["contact_n_at_the_end"] = contact_n()

    report["phase"], report["ok"] = "done", True
except Exception as error:  # noqa: BLE001 - the failure is the result; keep it beside the phase it happened in.
    report["error"], report["traceback"] = repr(error), traceback.format_exc()
_flush()
print(f"ARM {report['arm']} pose {report['pose']} ok={report['ok']} phase={report['phase']}", flush=True)
# Closing Kit without a graphics driver can hang; everything is on disk.
sys.stdout.flush()
os._exit(0 if report["ok"] else 1)
