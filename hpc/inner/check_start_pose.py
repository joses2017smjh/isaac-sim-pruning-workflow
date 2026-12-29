"""One start in front of one spur, with the simulator's physics on a CPU: does the arm wait there, and touch nothing?

The recorder's own first 120 steps (hpc/inner/render_pruning_workflow.py) without its cameras: the same orchard at the
same place, the same arm, the same limit on the contact force, and the same module for a chosen start
(isaaclab_pruning.sim.start_pose). It needs no GPU, so it says whether a start works before one is asked for.

Environment:
  PRUNING_TARGET_TREE, PRUNING_COMPONENT_VERTEX        the spur
  PRUNING_START_JOINTS_RAD, PRUNING_MAP_ERROR_M        the start; without joints the home pose, as in every recorded run
  PRUNING_START_NAME                                   what the list calls this start, for the report
  BENCH_OUT                                            the report
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

#: The recorder's own constants; a test compares them.
HOME_JOINTS_RAD = (0.0, -0.65, 1.20, -0.55, -0.70, 0.0)
TARGET_POSITION_M = (0.25123947, 0.63413405, 0.81517712)
BASE_HEIGHT_M, YAW_DEGREES, SETTLE_STEPS, CONTACT_LIMIT_N = 0.70, 150.0, 120, 5.0
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")

ROOT = Path(os.environ["PRUNING_ROOT"])
sys.path.insert(0, str(ROOT / "source/isaaclab_pruning"))
started = time.time()
report = {
    "schema_version": 1,
    "ok": False,
    "phase": "launch",
    "target": f"tree{os.environ['PRUNING_TARGET_TREE']}_{os.environ['PRUNING_COMPONENT_VERTEX']}",
    "asked_for": os.environ.get("PRUNING_START_NAME"),
    "job_id": os.environ.get("SLURM_JOB_ID"),
    "node": os.environ.get("SLURMD_NODENAME"),
}


def _flush():
    report["seconds"] = round(time.time() - started, 1)
    Path(os.environ["BENCH_OUT"]).write_text(json.dumps(report, indent=1, allow_nan=False) + "\n", encoding="utf-8")


_flush()

from isaaclab.app import AppLauncher  # noqa: E402

simulation_app = AppLauncher(headless=True, device="cpu").app

try:
    import numpy as np
    import torch

    from pxr import Gf, UsdGeom, UsdPhysics

    from isaaclab_pruning.geometry.cut_point import CutPoint
    from isaaclab_pruning.sim.blender_demo_scene import spawn_blender_demo_scene
    from isaaclab_pruning.sim.lab3_compat import apply as apply_lab3
    from isaaclab_pruning.sim.lab3_compat import as_torch
    from isaaclab_pruning.sim.pruning_env import make_pruning_env_cls
    from isaaclab_pruning.sim.pruning_env_cfg import PruningEnvCfg
    from isaaclab_pruning.sim.start_pose import ChosenStart, carry_the_weight
    from isaaclab_pruning.task.loop import episode_start_target

    apply_lab3()
    start = ChosenStart.from_environment(os.environ, preview_only=True)
    target = np.array(TARGET_POSITION_M) + np.array(start.map_error_m if start else (0.0, 0.0, 0.0))
    chosen = bool(start and start.joints_rad)
    asked = start.joints_rad if chosen else HOME_JOINTS_RAD
    report.update(start="chosen" if chosen else "home", joints_asked_rad=list(asked), target_w_m=target.tolist())

    class Env(make_pruning_env_cls()):
        def _spawn_task_geometry(self):
            stage = self.sim.stage
            UsdGeom.SetStageUpAxis(stage, "Z")
            self.orchard = spawn_blender_demo_scene(
                stage,
                ROOT / "artifacts/blender_scene/orchard_two_trees_v1",
                target_position_w=target,
                base_height=BASE_HEIGHT_M,
                yaw_degrees=YAW_DEGREES,
                component_first_vertex=int(os.environ["PRUNING_COMPONENT_VERTEX"]),
                target_tree_index=int(os.environ["PRUNING_TARGET_TREE"]),
                tree_count=2,
            )
            # The range sensors need something to look at. What they read plays no part in a start.
            self.cfg.tof0_cfg.mesh_prim_paths = [self.orchard.selected_mesh_prim_path]
            self.cfg.tof1_cfg.mesh_prim_paths = [self.orchard.selected_mesh_prim_path]
            pedestal = UsdGeom.Cylinder.Define(stage, "/World/Pedestal")
            pedestal.CreateRadiusAttr(0.14)
            pedestal.CreateHeightAttr(BASE_HEIGHT_M)
            UsdGeom.Xformable(pedestal).AddTranslateOp().Set(Gf.Vec3d(0, 0, BASE_HEIGHT_M / 2))
            UsdPhysics.CollisionAPI.Apply(pedestal.GetPrim())

        def _ensure_target(self):
            cut = CutPoint(
                record_id=self.orchard.target_id,
                part_name="target_spur",
                position_w=target,
                axis_w=self.orchard.target_axis_w,
                radius_m=self.orchard.target_radius_m,
                length_m=0.05,
                neighbor_count=1,
            )
            self.target = episode_start_target(cut, batch=self.num_envs, device=self.device)

        def _get_dones(self):
            done = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            return done, done.clone()

        def _get_rewards(self):
            return torch.zeros(self.num_envs, device=self.device)

        def _apply_action(self):
            self.robot.set_joint_position_target(as_torch(self.robot.data.default_joint_pos))
            if chosen:
                carry_the_weight(self.robot, self.robot_entity_cfg.joint_ids, as_torch)

    cfg = PruningEnvCfg(observation_variant="B_tof")
    cfg.num_envs = cfg.scene.num_envs = 1
    cfg.sim.device = "cpu"
    cfg.tof_noise_enabled = False
    cfg.robot_cfg.init_state.pos = (0.0, 0.0, BASE_HEIGHT_M)
    for joint, angle in zip(JOINTS, asked, strict=True):
        names = [name for name in cfg.robot_cfg.init_state.joint_pos if name.endswith(f"{joint}_joint")]
        assert len(names) == 1, (joint, names)
        cfg.robot_cfg.init_state.joint_pos[names[0]] = angle

    report["phase"] = "construct"
    _flush()
    env = Env(cfg=cfg)
    env.reset(seed=7)
    arm = env.robot_entity_cfg.joint_ids

    def contact_n():
        """The recorder's figure: the largest force on one body, over all contact sensors."""
        return max(
            float(np.linalg.norm(as_torch(sensor.data.net_forces_w).cpu().numpy(), axis=-1).max())
            for sensor in env.contact_sensors.values()
        )

    report["phase"] = "settle"
    _flush()
    most, nothing = 0.0, torch.zeros((1, 7), device=env.device)
    for _ in range(SETTLE_STEPS):
        env.step(nothing)
        most = max(most, contact_n())
    rest = [float(value) for value in as_torch(env.robot.data.joint_pos)[0, arm]]
    report.update(
        joints_at_rest_rad=rest,
        largest_joint_error_deg=float(np.degrees(np.abs(np.subtract(rest, asked)).max())),
        fastest_joint_deg_s=float(np.degrees(np.abs(as_torch(env.robot.data.joint_vel)[0, arm].cpu().numpy()).max())),
        tool_pose_wxyz=env._control_tool_pose_w()[0].tolist(),
        startup_contact_force_n=contact_n(),
        largest_contact_on_the_way_n=most,
    )
    report.update(refused=report["startup_contact_force_n"] > CONTACT_LIMIT_N, phase="done", ok=True)
except Exception as error:  # noqa: BLE001 - the failure is the result; keep it beside the phase it happened in.
    report["error"], report["traceback"] = repr(error), traceback.format_exc()
_flush()
print(f"START {report['target']} {report.get('start')} ok={report['ok']} refused={report.get('refused')}", flush=True)
# Closing Kit without a graphics driver can hang; everything is on disk.
sys.stdout.flush()
os._exit(0 if report["ok"] else 1)
