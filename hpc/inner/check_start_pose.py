"""One start in front of one spur, with the simulator's physics on a CPU: does the arm wait there, and touch nothing?
And, if a way is given: does it get from there to the cut and back?

The recorder's own first 120 steps (hpc/inner/render_pruning_workflow.py) without its cameras: the same orchard at the
same place, the same arm, the same limit on the contact force, and the same module for a chosen start
(isaaclab_pruning.sim.start_pose). It needs no GPU, so it says whether a start works before one is asked for.

With PRUNING_PLANNED_TOOL_QUAT the arm goes on, driven by the recorder's own controller, cut check, range sensors and
limits, one step per picture as in a recording. Only the camera is missing. The tracker is replaced by one that
always returns the point the first picture found (PRUNING_SEED_W_M), so this says nothing about the tracker.

Environment:
  PRUNING_TARGET_TREE, PRUNING_COMPONENT_VERTEX        the spur
  PRUNING_START_JOINTS_RAD, PRUNING_MAP_ERROR_M        the start; without joints the home pose, as in every recorded run
  PRUNING_START_NAME                                   what the list calls this start, for the report
  PRUNING_PLANNED_TOOL_QUAT, PRUNING_STANDOFF_M        the way, as the recorder takes it; without it the arm only waits
  PRUNING_SEED_W_M                                     x,y,z of the point to cut at, in the world
  PRUNING_FRAMES                                       pictures a run may have; 200 as in a recording
  PRUNING_RANGE_AFTER_THE_CUT                          stops (as the recorder does), or goes_on: once the arm has let
                                                       go, a range reading that is too near no longer stops it
  PRUNING_ORCHARD_YAW_DEG                              the orchard turned to another side than the recorder's 150
                                                       degrees: the same trees from elsewhere, to test a plan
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
#: Pictures a second, and how many a run has.
FPS, FRAMES = 10, 200
#: Pictures this run may have, and what a range reading that is too near does once the arm has let go of the piece.
PICTURES = int(os.environ.get("PRUNING_FRAMES", str(FRAMES)))
AFTER_THE_CUT = os.environ.get("PRUNING_RANGE_AFTER_THE_CUT", "stops")
if AFTER_THE_CUT not in ("stops", "goes_on") or not 1 <= PICTURES <= 1000:
    raise ValueError("PRUNING_RANGE_AFTER_THE_CUT is stops or goes_on, PRUNING_FRAMES at most 1000")
#: The side of the trees the arm stands on. A recording has one; a plan can be tried on another.
YAW = float(os.environ.get("PRUNING_ORCHARD_YAW_DEG", str(YAW_DEGREES)))
if not 0 <= YAW < 360:
    raise ValueError("PRUNING_ORCHARD_YAW_DEG is at least 0 and under 360")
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
    "robot": os.environ.get("PRUNING_ASSET_ID", "the default robot"),
    "orchard_yaw_deg": YAW,
    "job_id": os.environ.get("SLURM_JOB_ID"),
    "node": os.environ.get("SLURMD_NODENAME"),
}


def _flush():
    report["seconds"] = round(time.time() - started, 1)
    Path(os.environ["BENCH_OUT"]).write_text(json.dumps(report, indent=1, allow_nan=False) + "\n", encoding="utf-8")


_flush()

from isaaclab.app import AppLauncher  # noqa: E402

simulation_app = AppLauncher(headless=True, device="cpu").app


def go(env, planned, contact_n):
    """The recorder's loop without its pictures: command, one step of a tenth of a second, sensors, cut check."""
    from isaaclab.utils.math import subtract_frame_transforms

    from isaaclab_pruning.sim.point_tracker import follow_a_point
    from isaaclab_pruning.sim.vision_demo_controller import ApproachStrategy, VisionPruningDemo, closing_axis_tool_at
    from isaaclab_pruning.task.safety_gate import sensor_guard

    def xyzw(q):
        return q[:, [1, 2, 3, 0]]

    def tool_now():
        return env._control_tool_pose_w()[0].detach().cpu().numpy().astype(float)

    def pooled(names):
        return np.concatenate([getattr(env, name).detach().cpu().numpy() for name in names])

    def in_root(pose):
        root = as_torch(env.robot.data.root_pose_w)
        pose = torch.as_tensor(np.asarray(pose), dtype=root.dtype).reshape(1, 7)
        position, turn = subtract_frame_transforms(root[:, :3], root[:, 3:7], pose[:, :3], xyzw(pose[:, 3:7]))
        return torch.cat((position, turn[:, [3, 0, 1, 2]]), dim=-1).contiguous()

    quat = tuple(float(value) for value in planned.split(","))
    seed = [float(value) for value in os.environ["PRUNING_SEED_W_M"].split(",")]
    orchard, home = env.orchard, tool_now()
    closing = np.asarray(closing_axis_tool_at(quat, orchard.target_axis_w), dtype=float)
    demo = VisionPruningDemo(
        orchard.target_id,
        orchard.target_axis_w,
        orchard.target_radius_m,
        home,
        closing_axis_tool=closing,
        approach=ApproachStrategy(
            mode="planned_pose_standoff",
            standoff_m=float(os.environ["PRUNING_STANDOFF_M"]),
            planned_tool_quat_wxyz=quat,
        ),
    )
    follow_a_point(demo, seed)
    ranges, valid = ("tof0", "tof1"), ("tof0_valid", "tof1_valid")
    stopped, missing = sensor_guard(pooled(ranges), pooled(valid), 0)
    if stopped:
        demo.stop(stopped)
    demo.observe(None, None, None, None, 0.0, home)
    steps, frames, passed_over = round(1.0 / (FPS * env.step_dt)), [], []
    for index in range(PICTURES):
        command, phase, _ = demo.command(tool_now(), index / FPS)
        action, most = in_root(command), 0.0
        for _ in range(steps):
            env.step(action)
            most = max(most, contact_n())
        tool, force = tool_now(), contact_n()
        reads, good = pooled(ranges), pooled(valid)
        reason, missing = sensor_guard(reads, good, missing)
        if reason == "tof_minimum_clearance" and AFTER_THE_CUT == "goes_on" and demo.cut_step.detached:
            # The sensors look ahead, and from here on the arm only goes back the way it came.
            passed_over.append(index)
            reason = None
        if reason and not stopped:
            stopped = reason
            demo.stop(reason)
        closure = demo.cut_step.closure_progress if demo.cut_step else 0.0
        demo.observe(None, None, None, None, (index + 1) / FPS, tool, hazard_contact=force > CONTACT_LIMIT_N)
        if demo.cut_step.detach_event:
            orchard.detach()
        near = reads[good & np.isfinite(reads) & (reads > 0)]
        frames.append({
            "phase": phase,
            "joints_rad": [round(float(v), 5) for v in as_torch(env.robot.data.joint_pos)[0, arm]],
            "tool_pose_wxyz": [round(float(v), 6) for v in tool],
            "behind_mm": round(1000 * float(np.linalg.norm(tool[:3] - command[:3])), 2),
            "contact_n": round(force, 2),
            "most_contact_n": round(most, 2),
            "range_mm": round(1000 * float(near.min()), 1) if near.size else None,
            "closure": round(float(closure), 3),
            "cut": demo.cut_step.phase,
            "detached": bool(demo.cut_step.detached),
        })  # fmt: skip
        if phase in ("complete", "stopped_failure"):
            break
    return {
        "planned_tool_quat_wxyz": list(quat),
        "seed_w_m": seed,
        "closing_axis_tool": closing.tolist(),
        "target_axis_w": np.asarray(orchard.target_axis_w, dtype=float).tolist(),
        "target_radius_m": float(orchard.target_radius_m),
        "ended": frames[-1]["phase"],
        "stopped_reason": demo.external_stop_reason or demo.cut_step.stopped_reason,
        "pictures_allowed": PICTURES,
        "range_after_the_cut": AFTER_THE_CUT,
        "near_readings_passed_over_at": passed_over,
        "frames": frames,
    }


try:
    import numpy as np
    import torch

    from pxr import Gf, Usd, UsdGeom, UsdPhysics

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
    planned = os.environ.get("PRUNING_PLANNED_TOOL_QUAT")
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
                yaw_degrees=YAW,
                component_first_vertex=int(os.environ["PRUNING_COMPONENT_VERTEX"]),
                target_tree_index=int(os.environ["PRUNING_TARGET_TREE"]),
                tree_count=2,
            )
            # The range sensors need something to look at. What they read plays no part in a start; on a way they look
            # at all the wood and the ground, as in a recording.
            seen = self._all_that_is_there(stage) if planned else [self.orchard.selected_mesh_prim_path]
            self.cfg.tof0_cfg.mesh_prim_paths = seen
            self.cfg.tof1_cfg.mesh_prim_paths = seen
            pedestal = UsdGeom.Cylinder.Define(stage, "/World/Pedestal")
            pedestal.CreateRadiusAttr(0.14)
            pedestal.CreateHeightAttr(BASE_HEIGHT_M)
            UsdGeom.Xformable(pedestal).AddTranslateOp().Set(Gf.Vec3d(0, 0, BASE_HEIGHT_M / 2))
            UsdPhysics.CollisionAPI.Apply(pedestal.GetPrim())

        def _all_that_is_there(self, stage):
            from isaaclab.sensors import MultiMeshRayCasterCfg

            from isaaclab_pruning.sim.tof_targets import tof_ray_targets

            ground = [
                str(prim.GetPath())
                for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Orchard/ground"))
                if prim.IsA(UsdGeom.Mesh)
            ]
            return tof_ray_targets(
                self.orchard.evidence["collision_mesh_paths"],
                self.orchard.selected_mesh_prim_path,
                MultiMeshRayCasterCfg.RaycastTargetCfg(
                    prim_expr=str(self.orchard.body.GetPath()), merge_prim_meshes=True, track_mesh_transforms=True
                ),
                ground,
            )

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
            if not self.settling:
                super()._apply_action()
                return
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
    env.settling = True
    env.reset(seed=7)
    # What the arm weighs in the simulator, whatever it was asked to be.
    report["robot_kg"] = round(float(as_torch(env.robot.data.body_mass)[0].sum()), 3)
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
    report["refused"] = report["startup_contact_force_n"] > CONTACT_LIMIT_N
    if planned and not report["refused"]:
        report["phase"] = "way"
        _flush()
        env.settling = False
        report["way"] = go(env, planned, contact_n)
    report.update(phase="done", ok=True)
except Exception as error:  # noqa: BLE001 - the failure is the result; keep it beside the phase it happened in.
    report["error"], report["traceback"] = repr(error), traceback.format_exc()
_flush()
print(f"START {report['target']} {report.get('start')} ok={report['ok']} refused={report.get('refused')}", flush=True)
# Closing Kit without a graphics driver can hang; everything is on disk.
sys.stdout.flush()
os._exit(0 if report["ok"] else 1)
