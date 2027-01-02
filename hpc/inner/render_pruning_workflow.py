"""Record the real UR5e articulation, RTX cameras, and dual live ToF on v60.

Run through the repository's GPU wrapper, never on a login node. Default mode
records scripted inspection. PRUNING_RENDER_MODE=blender_vision instead uses
the exported orchard, causal RGB-D tracking and a discrete simulated detachment.
Neither mode is a learned policy or a claim that the task's training gates pass.
Rendered metric depth is simulator ground truth. The camera mounting is a
simulation-defined wrist camera; the two ToF offsets retain reviewed CAD poses.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import time as time_module
import traceback
from pathlib import Path

WRIST_POSITION_IN_TOOL_M = (0.0, -0.09, -0.025)
RENDER_UPDATES_PER_FRAME = 4
#: The parts of a frame that PRUNING_TIME_SECTIONS=1 times, in the order they happen.
SECTIONS = ("decide", "physics", "pose", "render", "save", "observe")
INITIAL_JOINT_POSITION_RAD = (0.0, -0.65, 1.20, -0.55, -0.70, 0.0)
TARGET_POSITION_M = (0.25123947, 0.63413405, 0.81517712)


def sensor_guard(ranges, valid, consecutive_missing, *, minimum_clearance_m=0.06):
    """Safety gate on measured live ToF; the scripted goal is still geometry-derived.

    Defined once in isaaclab_pruning.task.safety_gate, where the C++ gate's parity
    check imports it; imported lazily so nothing loads before the Isaac app.
    """
    from isaaclab_pruning.task.safety_gate import sensor_guard as guard

    return guard(ranges, valid, consecutive_missing, minimum_clearance_m=minimum_clearance_m)


def manual_capture_interval(current_step, frame_count, physics_steps_per_frame):
    """Put the automatic-render boundary beyond this bounded capture sequence."""
    values = (current_step, frame_count, physics_steps_per_frame)
    if any(type(value) is not int for value in values) or current_step < 0 or min(values[1:]) <= 0:
        raise ValueError("Expected nonnegative current step and positive integer capture sizes")
    return current_step + frame_count * physics_steps_per_frame + 1


def command_tracking_error_m(tool_position_w, command_position_b, root_position_w, root_rotation_w):
    """Measure against the issued command, including a latched stop command.

    Commands are root-relative, while measured tool positions are world-space.
    The scheduled path may continue after a stop and must not enter this metric.
    """
    import numpy as np

    tool = np.asarray(tool_position_w, dtype=float)
    command = np.asarray(command_position_b, dtype=float)
    root = np.asarray(root_position_w, dtype=float)
    rotation = np.asarray(root_rotation_w, dtype=float)
    if tool.shape != (3,) or command.shape != (3,) or root.shape != (3,) or rotation.shape != (3, 3):
        raise ValueError("Expected three-vector positions and a 3x3 root rotation.")
    if not all(np.isfinite(value).all() for value in (tool, command, root, rotation)):
        raise ValueError("Tracking poses must be finite.")
    return float(np.linalg.norm(tool - (root + rotation @ command)))


def optical_rotation_from_forward(direction):
    """Right-handed ROS optical rotation; +Z looks forward, +Y points down.

    The returned rotation is fixed in the tool frame at initialization. This
    is a target-informed simulation mount, not a calibrated hardware camera
    and not a per-frame oracle look-at camera.
    """
    import numpy as np

    forward = np.asarray(direction, dtype=float)
    if forward.shape != (3,) or not np.isfinite(forward).all() or np.linalg.norm(forward) < 1.0e-8:
        raise ValueError("Expected a finite nonzero three-vector camera direction.")
    forward = forward / np.linalg.norm(forward)
    nominal_down = np.array([0.0, 1.0, 0.0])
    right = np.cross(nominal_down, forward)
    if np.linalg.norm(right) < 1.0e-6:
        raise ValueError("Camera direction cannot be parallel to the tool's Y axis.")
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    return np.column_stack((right, down, forward))


def seed_visibility(depth, pixel_xy, expected_optical_z_m, *, tolerance_m=0.02):
    """Validate the known selection ONCE; never supply oracle positions to servoing."""
    import numpy as np

    array = np.asarray(depth)
    pixel = np.asarray(pixel_xy, dtype=float)
    result = {
        "visible": False,
        "expected_optical_z_m": float(expected_optical_z_m),
        "measured_optical_z_m": None,
        "tolerance_m": float(tolerance_m),
    }
    if array.ndim != 2 or pixel.shape != (2,) or not np.isfinite(pixel).all():
        return {**result, "reason": "invalid_seed_projection"}
    x, y = np.rint(pixel).astype(int)
    if not (0 <= x < array.shape[1] and 0 <= y < array.shape[0]):
        return {**result, "reason": "seed_outside_image"}
    z = float(array[y, x])
    if not np.isfinite(z) or z <= 0 or not np.isfinite(expected_optical_z_m) or expected_optical_z_m <= 0:
        return {**result, "reason": "invalid_seed_depth"}
    result["measured_optical_z_m"] = z
    visible = abs(z - expected_optical_z_m) <= tolerance_m
    return {
        **result,
        "visible": bool(visible),
        "reason": None if visible else "selected_branch_occluded_or_wrong_surface",
    }


def episode_command(frame: int, count: int) -> tuple[str, tuple[float, float, float]]:
    """Smooth root-frame translation relative to the measured settled tool."""
    if count < 30 or not 0 <= frame < count:
        raise ValueError("Expected at least 30 frames and an in-range frame index.")
    fraction = frame / (count - 1)
    if fraction < 0.08:
        phase, progress = "observe", 0.0
    elif fraction < 0.50:
        phase = "approach"
        progress = (fraction - 0.08) / 0.42
    elif fraction < 0.64:
        phase, progress = "align", 1.0
    elif fraction < 0.78:
        phase, progress = "inspect_at_standoff", 1.0
    else:
        phase = "retreat"
        progress = 1.0 - (fraction - 0.78) / 0.22
    progress = max(0.0, min(1.0, progress))
    blend = progress * progress * (3.0 - 2.0 * progress)
    offset = [-0.090 * blend, 0.250 * blend, 0.020 * blend]
    if phase == "align":
        offset[0] += 0.006 * math.sin(2.0 * math.pi * (fraction - 0.50) / 0.14)
    return phase, tuple(offset)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    return value


def main() -> int:  # noqa: C901 - the simulator is imported only after AppLauncher.
    from dataclasses import asdict

    from isaaclab_pruning.perception.depth_appearance import (
        ARM_LABELS,
        SIMULATOR_DEPTH_LABEL,
        registered_depth_appearance,
    )
    from isaaclab_pruning.perception.jaw_self_mask import (
        CLOSURE_HOLD_EXPLAINED_BRANCHES,
        MODEL_LABEL,
        registered_closure_hold,
        registered_jaw_self_mask,
    )
    from isaaclab_pruning.perception.repair_sets import REPAIR_SETS, registered_repairs
    from isaaclab_pruning.sim.capture_end import capture_end, final_since, last_frame_to_record
    from isaaclab_pruning.sim.late_images import ImageFault, LateImages
    from isaaclab_pruning.sim.render_quality import CaptureQuality, apply_capture_quality, settings_readback
    from isaaclab_pruning.sim.start_pose import HOME_TOOL_POSE_WXYZ, ChosenStart, carry_the_weight, first_seed
    from isaaclab_pruning.sim.vision_demo_controller import CLOSING_POINTS, ApproachStrategy, closing_axis_tool_at
    from isaaclab_pruning.task.simulated_cut import CLOSURE_HOLD_WAIVED_CHECKS

    root = Path(os.environ["PRUNING_ROOT"])
    quality = None
    blender_mode = os.environ.get("PRUNING_RENDER_MODE") == "blender_vision"
    photometric_normalization = os.environ.get("PRUNING_PHOTOMETRIC_NORMALIZATION", "raw")
    if photometric_normalization not in ("raw", "clahe"):
        raise ValueError("PRUNING_PHOTOMETRIC_NORMALIZATION must be raw or clahe")
    # Labelled approach strategy; defaults are the September 23 baseline. Gates
    # and thresholds are not reachable from the environment.
    motion_model = os.environ.get("PRUNING_MOTION_MODEL", "translation")
    mount_side_rule = os.environ.get("PRUNING_MOUNT_SIDE_RULE", "fixed")
    jaw_casts_shadow = os.environ.get("PRUNING_JAW_CASTS_SHADOW", "1")
    if jaw_casts_shadow not in ("0", "1"):
        raise ValueError("PRUNING_JAW_CASTS_SHADOW must be 0 or 1")
    # Labelled arms, default off: the tracker's jaw self-mask, and the closure hold (a cut-gate change).
    jaw_self_mask = os.environ.get("PRUNING_JAW_SELF_MASK", "0")
    if jaw_self_mask not in ("0", "1"):
        raise ValueError("PRUNING_JAW_SELF_MASK must be 0 or 1")
    closure_hold = os.environ.get("PRUNING_CLOSURE_HOLD", "0")
    if closure_hold not in ("0", "1"):
        raise ValueError("PRUNING_CLOSURE_HOLD must be 0 or 1")
    if not blender_mode and "1" in (jaw_self_mask, closure_hold):
        raise ValueError("PRUNING_JAW_SELF_MASK and PRUNING_CLOSURE_HOLD need PRUNING_RENDER_MODE=blender_vision")
    # Labelled arm, default off: the depth-aware check in front of the tracker's appearance gate (a gate-rule
    # change). "1" is D_strict + J; "agreement" is the registered agreement arm, which also changes the
    # confidence gate's input on accepted frames.
    depth_appearance = os.environ.get("PRUNING_DEPTH_APPEARANCE", "0")
    if depth_appearance not in ("0", "1", "agreement"):
        raise ValueError("PRUNING_DEPTH_APPEARANCE must be 0, 1 or agreement")
    if depth_appearance != "0" and (not blender_mode or "1" in (jaw_self_mask, closure_hold)):
        raise ValueError("PRUNING_DEPTH_APPEARANCE needs blender_vision and runs without the jaw self-mask or hold")
    depth_appearance_arm = "agreement" if depth_appearance == "agreement" else "strict"
    # Labelled arm, default off: where the mouth is when the jaw starts (vision_demo_controller.CLOSING_POINTS).
    closing_point = os.environ.get("PRUNING_CLOSING_POINT", "surface")
    if closing_point not in CLOSING_POINTS or (closing_point != "surface" and not blender_mode):
        raise ValueError(f"PRUNING_CLOSING_POINT must be one of {tuple(CLOSING_POINTS)} and needs blender_vision")
    # Test fault, default off: images that reach the controller late (isaaclab_pruning.sim.late_images). And the
    # labelled arm that takes a picture equal to the last one as that one. The ROS 2 loop has the second only.
    image_fault = ImageFault.parse(os.environ.get("PRUNING_LATE_IMAGES", "0"))
    same_picture_is_old = os.environ.get("PRUNING_SAME_PICTURE_IS_OLD", "0")
    if same_picture_is_old not in ("0", "1"):
        raise ValueError("PRUNING_SAME_PICTURE_IS_OLD must be 0 or 1")
    if not blender_mode and (image_fault or same_picture_is_old == "1"):
        raise ValueError("PRUNING_LATE_IMAGES and PRUNING_SAME_PICTURE_IS_OLD need PRUNING_RENDER_MODE=blender_vision")
    # Labelled arm, default off: a named set of tracker repairs (isaaclab_pruning.perception.repair_sets).
    tracker_repairs = os.environ.get("PRUNING_TRACKER_REPAIRS", "0")
    if tracker_repairs != "0" and tracker_repairs not in REPAIR_SETS:
        raise ValueError(f"PRUNING_TRACKER_REPAIRS must be 0 or one of {tuple(REPAIR_SETS)}")
    if tracker_repairs != "0" and (not blender_mode or jaw_self_mask != "1" or depth_appearance != "0"):
        raise ValueError("PRUNING_TRACKER_REPAIRS needs blender_vision and the jaw self-mask, without depth appearance")
    # Default off (0). N ends the capture N frames after the run's state is final: stopped, or home again after the cut.
    # Neither is ever left again, so the frames that are saved would show an arm at rest.
    end_after_final = int(os.environ.get("PRUNING_END_AFTER_FINAL_FRAMES", "0"))
    if end_after_final < 0:
        raise ValueError("PRUNING_END_AFTER_FINAL_FRAMES must be 0 or a number of frames")
    # Default off. Writes how long each part of a frame took into its record; for finding out where a run's time goes.
    time_sections = os.environ.get("PRUNING_TIME_SECTIONS", "0")
    if time_sections not in ("0", "1"):
        raise ValueError("PRUNING_TIME_SECTIONS must be 0 or 1")
    # ROS 2 live loop, default off: the controller and the C++ safety gate run as ROS 2 nodes, and the arm
    # moves only on the gated command. The first PRUNING_ROS2_DELAY_STEPS control steps of each frame still
    # apply the previous command: message delay modelled in simulated time (hpc/inner/ros2_loop_bridge.py).
    ros2_loop = os.environ.get("PRUNING_ROS2_LOOP", "0")
    if ros2_loop not in ("0", "1"):
        raise ValueError("PRUNING_ROS2_LOOP must be 0 or 1")
    ros2_delay_steps = int(os.environ.get("PRUNING_ROS2_DELAY_STEPS", "0"))
    if ros2_loop == "1" and not blender_mode:
        raise ValueError("PRUNING_ROS2_LOOP needs PRUNING_RENDER_MODE=blender_vision")
    if ros2_loop == "0" and ros2_delay_steps:
        raise ValueError("PRUNING_ROS2_DELAY_STEPS applies only with PRUNING_ROS2_LOOP=1")
    if ros2_loop == "1" and image_fault:
        raise ValueError("PRUNING_LATE_IMAGES is not built for the ROS 2 loop")
    if ros2_loop == "1" and end_after_final:
        raise ValueError("PRUNING_END_AFTER_FINAL_FRAMES has not been tried with the ROS 2 loop")
    # The simulated jaw-range sensor, default off (isaaclab_pruning.sensors.jaw_range_sensor). With the ROS 2
    # loop, every sensor bundle also carries the beam grid's reading across the jaw gap, and the C++ gate is
    # started with its jaw reading on at the stated centre limit. The limit has no default here: a run that
    # turns the reading on says which limit it ran with.
    jaw_reading = os.environ.get("PRUNING_JAW_READING", "0")
    if jaw_reading not in ("0", "1"):
        raise ValueError("PRUNING_JAW_READING must be 0 or 1")
    if jaw_reading == "1" and ros2_loop != "1":
        raise ValueError("PRUNING_JAW_READING needs PRUNING_ROS2_LOOP=1: only the ROS 2 safety gate reads it")
    jaw_centre_max_mm = os.environ.get("PRUNING_JAW_CENTRE_MAX_MM")
    if (jaw_centre_max_mm is not None) != (jaw_reading == "1"):
        raise ValueError("PRUNING_JAW_CENTRE_MAX_MM is required with PRUNING_JAW_READING=1 and refused without it")
    # The gate's per-sensor ToF rule (isaaclab_pruning.task.safety_gate): hold once either sensor has had no
    # usable zone for this many cycles in a row. Unset, the gate runs its own default; 0 is a statement and
    # switches the rule off. Only the ROS 2 gate has the rule; the in-process sensor guard pools both sensors.
    tof_sensor_missing_frames = os.environ.get("PRUNING_TOF_SENSOR_MISSING_FRAMES")
    if tof_sensor_missing_frames is not None:
        tof_sensor_missing_frames = int(tof_sensor_missing_frames)
    if tof_sensor_missing_frames is not None and tof_sensor_missing_frames < 0:
        raise ValueError("PRUNING_TOF_SENSOR_MISSING_FRAMES must be 0 (off) or a positive number of cycles")
    if tof_sensor_missing_frames is not None and ros2_loop != "1":
        raise ValueError(
            "PRUNING_TOF_SENSOR_MISSING_FRAMES needs PRUNING_ROS2_LOOP=1: only the ROS 2 gate has the rule"
        )
    # Preview only, default off: stop once the preview images, the preview depth and the seed's visibility are
    # written. No frame is recorded and the arm is never commanded (tools/run_preview_sweep.py sets it).
    preview_only = os.environ.get("PRUNING_PREVIEW_ONLY", "0")
    if preview_only not in ("0", "1"):
        raise ValueError("PRUNING_PREVIEW_ONLY must be 0 or 1")
    if preview_only == "1" and (not blender_mode or ros2_loop == "1"):
        raise ValueError(
            "PRUNING_PREVIEW_ONLY needs PRUNING_RENDER_MODE=blender_vision and runs without the ROS 2 loop"
        )
    preview_clock = {"recorder_start_unix_s": time_module.time()}
    planned_quat = os.environ.get("PRUNING_PLANNED_TOOL_QUAT")
    # Another start than the home pose (isaaclab_pruning.sim.start_pose): for a preview, or for a run with an approach
    # planned from there. Default: none.
    chosen_start = ChosenStart.from_environment(
        os.environ,
        preview_only == "1",
        planned=bool(planned_quat) and os.environ.get("PRUNING_APPROACH_MODE") == "planned_pose_standoff",
    )
    if chosen_start and ros2_loop == "1":
        raise ValueError("a chosen start runs without the ROS 2 loop")
    approach = ApproachStrategy(
        mode=os.environ.get("PRUNING_APPROACH_MODE", "straight"),
        standoff_m=float(os.environ.get("PRUNING_STANDOFF_M", "0")),
        max_step_m=float(os.environ.get("PRUNING_MAX_STEP_M", "0.004")),
        max_rotation_deg=float(os.environ.get("PRUNING_MAX_ROTATION_DEG", "1.5")),
        planned_tool_quat_wxyz=tuple(float(v) for v in planned_quat.split(",")) if planned_quat else None,
    )
    wrist_mount = (0.0, -0.14, -0.025) if blender_mode else WRIST_POSITION_IN_TOOL_M
    if os.environ.get("PRUNING_RENDER_QUALITY") == "pathtraced":
        quality = CaptureQuality(
            overview_width=int(os.environ.get("PRUNING_OVERVIEW_WIDTH", "1280")),
            total_samples=int(os.environ.get("PRUNING_RENDER_SAMPLES", "64")),
        )
    overview_resolution = quality.overview_resolution if quality else (960, 640)
    close_resolution = (640, 480)
    wrist_resolution = (480, 320)
    output = Path(os.environ["PRUNING_RENDER_DIR"])
    output.mkdir(parents=True, exist_ok=True)
    if (output / "frames.json").exists() or (output / "frames").exists():
        raise FileExistsError(f"Refusing to overwrite an earlier capture: {output}")
    frame_dir = output / "frames"
    frame_dir.mkdir()
    frame_count = int(os.environ.get("PRUNING_RENDER_FRAMES", "140"))
    if frame_count < 30:
        raise ValueError("PRUNING_RENDER_FRAMES must be at least 30.")
    fps = 10
    records = []
    report = {
        "ok": False,
        "rendering_ok": False,
        "stage": "launch",
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "node": os.environ.get("SLURMD_NODENAME") or os.uname().nodename,
        "task_outcome": "not_started",
        "frame_count": 0,
        "photometric_normalization": photometric_normalization,
        "approach_strategy": asdict(approach),
        "provenance": {
            "robot": "UR5e + reviewed BDS mock-pruner, six actuated UR joints",
            "robot_name": os.environ.get("PRUNING_ROBOT"),
            "asset_id": os.environ.get("PRUNING_ASSET_ID"),
            "usd": os.environ.get("PRUNING_USD"),
            "usd_evidence": os.environ.get("PRUNING_USD_EVIDENCE"),
            "runtime": "Isaac Sim 6.0.0.1 / Isaac Lab 3.0.0b2",
            "controller": (
                "known-geometry scripted Cartesian differential IK with physical implicit joint drives "
                "and measured ToF stop gate; no learned CV input"
            ),
            "robot_state": "measured PhysX articulation state, not teleported joint replay",
            "overview_rgb": "RTX rgb annotator",
            "wrist_rgb": (
                "RTX rgb annotator; exterior tool-mounted camera with fixed simulation-defined toe-in; "
                "not hardware calibration"
            ),
            "close_rgb": "RTX rgb annotator; static external close-up camera",
            "depth": "RTX distance_to_image_plane; simulator ground truth, not learned depth",
            "tof": "two live MultiMeshRayCasterCamera 8x8 15Hz at reviewed sensor offsets; noise disabled",
            "environment": "procedural finite-cylinder pruning fixture and tree backdrop",
            "cutting": "inspection at standoff only; no wood severing or trained policy",
            "contact": "PhysX measured forces; coverage recorded explicitly",
        },
        "artifact_inventory": {
            "overview": "frames/overview_*.png",
            "close": "frames/close_*.png",
            "wrist": "frames/wrist_*.png",
            "metric_depth": "frames/depth_*.npy",
            "telemetry": "frames.json",
            "stage": "scene.usda",
        },
    }
    if blender_mode:
        report["provenance"].update(
            controller="Causal pyramidal-LK RGB-D visual servo, bounded Cartesian IK; seed pixel supplied once",
            environment="Original Blender orchard USD meshes, UVs and image maps; see scene provenance",
            cutting="Visual jaw surrogate and gated rigid-piece detachment; no wood fracture or actuated blade CAD",
            recognition="Branch identity, axis and radius supplied by selected mesh metadata; not learned recognition",
        )
        report["jaw_self_mask"] = {
            "enabled": jaw_self_mask == "1",
            "constants": registered_jaw_self_mask(),
            "model": MODEL_LABEL,
            "radius_source": "blender_scene.target_radius_m, the radius update_tool_proxy closes the rendered gap to",
            "closure_progress_source": "the cut step before each observation, the progress update_tool_proxy rendered",
            "roll_source": "atan2 of the controller's closing_axis_tool, as set_proxy_closing_axis_tool derives it",
            "pose_and_camera_source": "the tool pose and rendering camera passed to observe for that frame",
            "pixel_convention": "pixel index (u, v) has its centre at continuous (u + 0.5, v + 0.5); corners_px use it",
            "scope": "Robot self-model, never evidence; simulator-exact, so a real jaw needs a re-measured margin",
        }
        report["depth_appearance"] = {
            "enabled": depth_appearance != "0",
            "constants": registered_depth_appearance(depth_appearance_arm),
            "label": SIMULATOR_DEPTH_LABEL
            if depth_appearance_arm == "strict"
            else f"{SIMULATOR_DEPTH_LABEL} {ARM_LABELS[depth_appearance_arm]}",
            "jaw_silhouette_source": "the jaw self-mask's model: rendered tool pose and progress, roll, scene radius",
            "scope": "Changes the 0.35 appearance gate's rule; results are never pooled with unchanged-gate runs",
        }
        report["tracker_repairs"] = {
            "enabled": tracker_repairs != "0",
            "constants": None if tracker_repairs == "0" else registered_repairs(tracker_repairs),
            "scope": "Another tracker in front of the same gates; the camera pose it uses is exact in the simulator",
        }
        report["closing_point"] = {
            "name": closing_point,
            "share_of_radius_beyond_the_tracked_point": CLOSING_POINTS[closing_point],
            "scope": "Where the approach ends; the cut check and its 8 mm around the tracked point are unchanged",
        }
        report["late_images"] = {
            "fault": None if image_fault is None else asdict(image_fault),
            "scope": "What the controller is given. The saved images are the ones on time",
        }
        report["same_picture_is_old"] = {"enabled": same_picture_is_old == "1"}
        report["closure_hold"] = {
            "enabled": closure_hold == "1",
            "label": (
                "cut-gate change: freshness and frame-reuse waived on held frames; certificate "
                "vision_source=closure_hold"
            ),
            "thresholds": registered_closure_hold(),
            "explained_branches": list(CLOSURE_HOLD_EXPLAINED_BRANCHES),
            "waived_checks": list(CLOSURE_HOLD_WAIVED_CHECKS),
            "still_binding_on_held_frames": [
                "mouth distance (held target vs live mouth)",
                "perpendicularity",
                "mouth speed",
                "hazard contact",
                "closure clock",
            ],
            "shadow_verdict": "cut_without_hold: an unchanged cut controller fed the honest observation every frame",
        }

    def flush():
        (output / "report.json").write_text(json.dumps(_json_safe(report), indent=2, allow_nan=False) + "\n")
        (output / "frames.json").write_text(
            json.dumps(_json_safe({"fps": fps, "frames": records}), allow_nan=False) + "\n"
        )

    flush()
    shadow = None
    if os.environ.get("PRUNING_SHADOW_DIR"):
        sys.path.insert(0, str(root / "tools"))
        from shadow_depth import ShadowClient

        shadow = ShadowClient(os.environ["PRUNING_SHADOW_DIR"])
        report["learned_depth_shadow"] = shadow.model
        report["learned_depth_controls_robot"] = False
    simulation_app = None
    env = None
    ros_bridge = None
    jaw_sensor = None
    jaw_read_s = []
    sim_stop_reason = None
    try:
        from isaaclab.app import AppLauncher

        launcher = AppLauncher(headless=True, enable_cameras=True, kit_args=quality.startup_kit_args if quality else "")
        simulation_app = launcher.app
        if os.environ.get("PRUNING_FAMILY_IMPORT_CHECK") == "1":
            from pxr import Usd, UsdGeom

            asset_checks = []
            for family in ("envy", "ufo"):
                path = root / f"artifacts/trees/lpy_{family}_00000.usda"
                imported = Usd.Stage.Open(str(path))
                meshes = [p for p in imported.Traverse() if p.IsA(UsdGeom.Gprim)]
                bound = (
                    UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
                    .ComputeWorldBound(imported.GetDefaultPrim())
                    .ComputeAlignedRange()
                )
                entry = {
                    "family": family,
                    "path": str(path),
                    "renderable_primitive_count": len(meshes),
                    "meters_per_unit": UsdGeom.GetStageMetersPerUnit(imported),
                    "bounds_min": list(bound.GetMin()),
                    "bounds_max": list(bound.GetMax()),
                    "scope": "Independent USD stage opened in Isaac process; not a closed-loop tree trial",
                }
                entry["ok"] = (
                    bool(meshes)
                    and entry["meters_per_unit"] == 1.0
                    and all(math.isfinite(v) for v in (*entry["bounds_min"], *entry["bounds_max"]))
                )
                asset_checks.append(entry)
            report["family_import_checks"] = asset_checks
            flush()
            if not all(item["ok"] for item in asset_checks):
                raise RuntimeError("Family USD import preflight failed")
        simulation_app = launcher.app
        root = Path(os.environ["PRUNING_ROOT"])
        sys.path.insert(0, str(root / "source" / "isaaclab_pruning"))
        import numpy as np
        import torch
        from PIL import Image

        import carb
        import omni.replicator.core as rep
        import omni.timeline
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

        from isaaclab.sim import RenderCfg
        from isaaclab.utils.math import matrix_from_quat, subtract_frame_transforms

        from isaaclab_pruning.geometry.cut_point import CutPoint
        from isaaclab_pruning.sim.lab3_compat import apply, as_torch
        from isaaclab_pruning.sim.pose_conventions import pose_xyzw_to_wxyz, quaternion_wxyz_to_xyzw
        from isaaclab_pruning.sim.pruning_env import make_pruning_env_cls
        from isaaclab_pruning.sim.pruning_env_cfg import PruningEnvCfg
        from isaaclab_pruning.task.loop import episode_start_target

        report["lab3_compat"] = apply()
        BaseEnv = make_pruning_env_cls()
        # The original zero pose puts the tool ~64 mm above ground. Raising
        # the fixed base creates a bench-mounted cell; this is not a pass of
        # the separate original-pose hold smoke test.
        base_height = 0.70
        # CPU URDF FK places this fixture 0.35 m along the reviewed tool +Z
        # from the nonsingular initial posture. Spawn before Warp mesh caches.
        target_position = np.array(TARGET_POSITION_M)
        # Where the arm is told the target is. The tree stands somewhere else if the map has an error.
        told_position = target_position.copy()
        if chosen_start:
            target_position = target_position + np.array(chosen_start.map_error_m)

        def material(stage, path, color):
            mat = UsdShade.Material.Define(stage, path)
            shader = UsdShade.Shader.Define(stage, f"{path}/Surface")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.72)
            mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            return mat

        def cylinder(stage, path, start, end, radius, mat, collision=True):
            start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
            axis = end - start
            length = float(np.linalg.norm(axis))
            prim = UsdGeom.Cylinder.Define(stage, path)
            prim.CreateRadiusAttr(float(radius))
            prim.CreateHeightAttr(length)
            prim.CreateAxisAttr("Z")
            xform = UsdGeom.Xformable(prim)
            xform.AddTranslateOp().Set(Gf.Vec3d(*((start + end) * 0.5)))
            xform.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(
                Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*(axis / length))).GetQuat()
            )
            UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(mat)
            if collision:
                UsdPhysics.CollisionAPI.Apply(prim.GetPrim())
            return prim

        class RenderEnv(BaseEnv):
            def _spawn_task_geometry(self):
                stage = self.sim.stage
                UsdGeom.SetStageUpAxis(stage, "Z")
                if blender_mode:
                    from isaaclab.sensors import MultiMeshRayCasterCfg

                    from isaaclab_pruning.sim.blender_demo_scene import spawn_blender_demo_scene
                    from isaaclab_pruning.sim.tof_targets import tof_ground_requested, tof_ray_targets

                    self.blender_scene = spawn_blender_demo_scene(
                        stage,
                        Path(
                            os.environ.get(
                                "PRUNING_BLENDER_SCENE_DIR", str(root / "artifacts/blender_scene/orchard_two_trees_v1")
                            )
                        ),
                        target_position_w=target_position,
                        base_height=base_height,
                        yaw_degrees=150.0,
                        component_first_vertex=int(os.environ.get("PRUNING_COMPONENT_VERTEX", "8235")),
                        target_tree_index=int(os.environ.get("PRUNING_TARGET_TREE", "0")),
                        tree_count=2,
                    )
                    selected = self.blender_scene.selected_mesh_prim_path
                    # On by default since December 16, 2026 (isaaclab_pruning.sim.tof_targets): PRUNING_TOF_GROUND=0
                    # leaves the ground relief out, which is the list every recording before November 25 used.
                    ground_paths = []
                    if tof_ground_requested(os.environ):
                        ground_root = stage.GetPrimAtPath("/World/Orchard/ground")
                        ground_paths = [
                            str(prim.GetPath())
                            for prim in (Usd.PrimRange(ground_root) if ground_root.IsValid() else ())
                            if prim.IsA(UsdGeom.Mesh)
                        ]
                        if not ground_paths:
                            raise RuntimeError("PRUNING_TOF_GROUND is on, but the orchard has no ground mesh")
                        self.blender_scene.evidence["tof_ground_mesh_paths"] = ground_paths
                    targets = tof_ray_targets(
                        self.blender_scene.evidence["collision_mesh_paths"],
                        selected,
                        MultiMeshRayCasterCfg.RaycastTargetCfg(
                            prim_expr=str(self.blender_scene.body.GetPath()),
                            merge_prim_meshes=True,
                            track_mesh_transforms=True,
                        ),
                        ground_paths,
                    )
                    self.cfg.tof0_cfg.mesh_prim_paths = targets
                    self.cfg.tof1_cfg.mesh_prim_paths = targets
                    # Keep the original collision plane but hide its grid, which
                    # otherwise protrudes through the exported terrain relief.
                    UsdGeom.Imageable(stage.GetPrimAtPath("/World/ground")).MakeInvisible()
                    ground_mapping = UsdShade.Shader(
                        stage.GetPrimAtPath("/World/Orchard/_materials/mat_ground_color/Mapping")
                    )
                    ground_mapping.GetInput("scale").Set(Gf.Vec2f(500, 500))
                    sun = UsdLux.DistantLight(stage.GetPrimAtPath("/World/Orchard/sun/sun_data"))
                    sun.GetIntensityAttr().Set(2000.0)
                    self.blender_scene.evidence["presentation_overrides"] = {
                        "ground_uv_scale": [500, 500],
                        "ground_texture_repeat_m": [1, 1],
                        "exported_sun_intensity": 0.25,
                        "capture_sun_intensity": 2000.0,
                        "source_export_unchanged": True,
                        "reason": "Meter-scale ground detail and visible RTX sunlight; not Blender lighting parity",
                    }
                    metal = material(stage, "/World/Looks/Pedestal", (0.11, 0.16, 0.21))
                    cylinder(stage, "/World/Pedestal", (0, 0, 0), (0, 0, base_height), 0.14, metal)
                    dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
                    dome.CreateIntensityAttr(450.0)
                    dome.CreateColorAttr(Gf.Vec3f(0.82, 0.90, 1.0))
                    from isaaclab_pruning.sim.daylight import apply_daylight

                    self.blender_scene.evidence["daylight"] = apply_daylight(
                        sun, dome, os.environ.get("PRUNING_DAYLIGHT", "source")
                    )
                    self.blender_scene.evidence["presentation_overrides"]["capture_sun_intensity"] = float(
                        sun.GetIntensityAttr().Get()
                    )
                    self.blender_scene.evidence["sky_fill"] = (
                        "Constant blue-white dome at intensity 450; not original procedural sky"
                    )
                    return
                tree_path = "/World/envs/env_0/Tree"
                UsdGeom.Xform.Define(stage, tree_path)
                bark = material(stage, "/World/Looks/Bark", (0.25, 0.12, 0.055))
                spur = material(stage, "/World/Looks/Target", (0.88, 0.29, 0.055))
                metal = material(stage, "/World/Looks/Pedestal", (0.11, 0.16, 0.21))
                floor_material = material(stage, "/World/Looks/Floor", (0.30, 0.36, 0.29))
                # The stock ground asset has a high-contrast grid. This visual
                # plane hides that grid without changing the collision ground.
                floor = UsdGeom.Mesh.Define(stage, "/World/VisualFloor")
                floor.CreatePointsAttr([(-100, -100, 0.002), (100, -100, 0.002), (100, 100, 0.002), (-100, 100, 0.002)])
                floor.CreateFaceVertexCountsAttr([4])
                floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
                floor.CreateSubdivisionSchemeAttr("none")
                UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(floor_material)
                cylinder(stage, "/World/Pedestal", (0, 0, 0), (0, 0, base_height), 0.14, metal)
                trunk_base = np.array([target_position[0] - 0.20, target_position[1] + 0.25, 0.0])
                cylinder(stage, f"{tree_path}/trunk", trunk_base, trunk_base + [0.0, 0.0, 1.50], 0.055, bark)
                cylinder(
                    stage,
                    f"{tree_path}/support_branch",
                    trunk_base + [0, 0, 1.02],
                    target_position + [0, 0.025, 0.13],
                    0.026,
                    bark,
                )
                cylinder(
                    stage,
                    f"{tree_path}/target_spur",
                    target_position + [0, 0, -0.18],
                    target_position + [0, 0, 0.18],
                    0.020,
                    spur,
                )
                for index, (offset, end) in enumerate(
                    [((0, 0, 1.18), (-0.40, 0.16, 1.52)), ((0, 0, 0.94), (0.33, 0.15, 1.21))]
                ):
                    cylinder(stage, f"{tree_path}/branch_{index}", trunk_base + offset, trunk_base + end, 0.026, bark)
                # A second unmeasured tree establishes the virtual environment
                # without polluting the target fixture's ToF mesh collection.
                backdrop = "/World/Backdrop"
                UsdGeom.Xform.Define(stage, backdrop)
                cylinder(stage, f"{backdrop}/trunk", (-0.50, 1.50, 0), (-0.50, 1.50, 1.50), 0.04, bark)
                cylinder(stage, f"{backdrop}/branch0", (-0.50, 1.50, 0.85), (-0.86, 1.48, 1.3), 0.02, bark)
                cylinder(stage, f"{backdrop}/branch1", (-0.50, 1.50, 1.10), (-0.22, 1.55, 1.5), 0.02, bark)
                dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
                dome.CreateIntensityAttr(450.0)
                dome.CreateColorAttr(Gf.Vec3f(0.82, 0.90, 1.0))
                key = UsdLux.DistantLight.Define(stage, "/World/Key")
                key.CreateIntensityAttr(1700.0)
                key.CreateAngleAttr(4.0)
                UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(-40, 10, -35))

            def _ensure_target(self):
                scene = getattr(self, "blender_scene", None)
                self.target = episode_start_target(
                    CutPoint(
                        record_id=scene.target_id if scene else "render_fixture_vertical_spur",
                        part_name="target_spur",
                        position_w=target_position,
                        axis_w=scene.target_axis_w if scene else np.array([0.0, 0.0, 1.0]),
                        radius_m=scene.target_radius_m if scene else 0.020,
                        length_m=0.05 if scene else 0.36,
                        neighbor_count=1,
                    ),
                    batch=self.num_envs,
                    device=self.device,
                )

            def _get_dones(self):
                # No target/reset teleport is permitted in this recording.
                done = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                return done, done.clone()

            def _get_rewards(self):
                return torch.zeros(self.num_envs, device=self.device)

            def _apply_action(self):
                if getattr(self, "settling", False):
                    self.robot.set_joint_position_target(as_torch(self.robot.data.default_joint_pos))
                    if chosen_start and chosen_start.joints_rad:
                        carry_the_weight(self.robot, self.robot_entity_cfg.joint_ids, as_torch)
                else:
                    super()._apply_action()

        cfg = PruningEnvCfg(observation_variant="B_tof")
        # These fields and their setting names are from the pinned v60
        # RenderCfg, not an assumed Isaac 5 renderer API. Extra render-only
        # updates below allow temporal denoising to settle without physics.
        cfg.sim.render = RenderCfg(
            rendering_mode="quality",
            antialiasing_mode=None if quality else "DLSS",
            dlss_mode=2,
            enable_dl_denoiser=True,
            enable_dlssg=False,
            enable_direct_lighting=True,
            samples_per_pixel=4,
            enable_shadows=True,
            enable_reflections=False,
            enable_global_illumination=False,
            ambient_light_intensity=0.5,
        )
        report["render_settings"] = cfg.sim.render.to_dict()
        report["render_updates_per_frame"] = RENDER_UPDATES_PER_FRAME
        cfg.robot_cfg.init_state.pos = (0.0, 0.0, base_height)
        joint_names = (
            "shoulder_pan_joint",
            "shoulder_lift_joint",
            "elbow_joint",
            "wrist_1_joint",
            "wrist_2_joint",
            "wrist_3_joint",
        )
        # Literal joint names below are derived from the promoted articulation
        # config; retain fixed-joint defaults without broad regex replacement.
        arm_joints = tuple(
            env_name
            for env_name in cfg.robot_cfg.init_state.joint_pos
            if any(env_name.endswith(name) for name in joint_names)
        )
        if len(arm_joints) != 6:
            raise RuntimeError(f"Expected six explicit UR joint defaults; found {arm_joints}.")
        start_joints = (chosen_start and chosen_start.joints_rad) or INITIAL_JOINT_POSITION_RAD
        for suffix, value in zip(joint_names, start_joints):
            name = next(name for name in arm_joints if name.endswith(suffix))
            cfg.robot_cfg.init_state.joint_pos[name] = value
        report["initial_joint_position_rad"] = dict(cfg.robot_cfg.init_state.joint_pos)
        cfg.tof_noise_enabled = False
        report["stage"] = "construct_scene"
        flush()
        env = RenderEnv(cfg=cfg)
        env.settling = True
        env.reset(seed=7)
        report["stage"] = "settle_physical_joint_drives"
        flush()
        for _ in range(120):
            env.step(torch.zeros((1, 7), device=env.device))
        env.settling = False
        if quality:
            report["capture_quality"] = apply_capture_quality(carb.settings.get_settings(), quality)
        # render_settings is the RenderCfg the scene was built with; a capture-quality profile overrides it for
        # every recorded frame, so the report names which one was in force.
        report["render_profile_in_force"] = "capture_quality" if quality else "render_settings"
        report["render_settings_scope"] = (
            "Isaac Lab RenderCfg at scene construction; superseded for recorded frames by capture_quality.actual"
            if quality
            else "Isaac Lab RenderCfg at scene construction; in force for recorded frames"
        )
        initial_tool = env._control_tool_pose_w().clone()
        root_pose = as_torch(env.robot.data.root_pose_w)
        tool_pos_b, tool_quat_b = subtract_frame_transforms(
            root_pose[:, :3],
            root_pose[:, 3:7],
            initial_tool[:, :3],
            quaternion_wxyz_to_xyzw(initial_tool[:, 3:7]),
        )
        hold = pose_xyzw_to_wxyz(torch.cat((tool_pos_b, tool_quat_b), dim=-1)).contiguous()
        root_rotation_w = matrix_from_quat(root_pose[:, 3:7])[0].detach().cpu().numpy()
        tool_rotation_w = matrix_from_quat(quaternion_wxyz_to_xyzw(initial_tool[:, 3:7]))[0].detach().cpu().numpy()
        # Reference the actual settled tool rather than the nominal zero-pose
        # CAD point: the deliberately unchanged 800/40 drives sag under load.
        # The fixture target is known geometry (not a CV-estimated goal).
        standoff_position_w = target_position - 0.10 * tool_rotation_w[:, 2]
        approach_delta_b = root_rotation_w.T @ (standoff_position_w - initial_tool[0, :3].detach().cpu().numpy())
        report["approach_delta_root_m"] = approach_delta_b.tolist()
        report["commanded_standoff_position_w_m"] = standoff_position_w.tolist()
        report["initial_tool_pose_wxyz"] = initial_tool.detach().cpu().tolist()
        # The camera and the jaws are fixed to the tool once, for the pose the tool has at the start. A chosen start
        # keeps them as they are at home.
        fixed_at = (initial_tool[0] if not chosen_start else initial_tool.new_tensor(HOME_TOOL_POSE_WXYZ)).clone()
        mount_position_w = fixed_at[:3].detach().cpu().numpy()
        mount_rotation_w = matrix_from_quat(quaternion_wxyz_to_xyzw(fixed_at[None, 3:7]))[0].detach().cpu().numpy()
        if chosen_start:
            report["chosen_start"] = {
                "joints_asked_rad": list(start_joints),
                "weight_carried": bool(chosen_start.joints_rad),
                "joints_at_rest_rad": as_torch(env.robot.data.joint_pos)[0, env.robot_entity_cfg.joint_ids].tolist(),
                "map_error_m": list(chosen_start.map_error_m),
                "told_target_w_m": told_position.tolist(),
                "camera_and_jaws_fixed_at_tool_pose_wxyz": list(HOME_TOOL_POSE_WXYZ),
            }
        demo = None
        if blender_mode:
            from isaaclab_pruning.sim.blender_demo_scene import choose_camera_mount
            from isaaclab_pruning.sim.vision_demo_controller import VisionPruningDemo

            initial_contact_n = max(
                float(np.linalg.norm(as_torch(sensor.data.net_forces_w).detach().cpu().numpy(), axis=-1).max())
                for sensor in env.contact_sensors.values()
            )
            report["startup_contact_force_n"] = initial_contact_n
            report["blender_scene"] = env.blender_scene.evidence
            if initial_contact_n > 5.0:
                raise RuntimeError(f"Orchard layout rejected: startup robot contact {initial_contact_n:.3f} N > 5 N")
            report["initial_piece_pose_wxyz"] = env.blender_scene.initialize_physics_tracking()
            proxy_closing_w = np.cross(mount_rotation_w[:, 2], np.asarray(env.blender_scene.target_axis_w))
            proxy_closing_w /= np.linalg.norm(proxy_closing_w)
            proxy_closing_tool = mount_rotation_w.T @ proxy_closing_w
            wrist_mount, mount_choice = choose_camera_mount(
                proxy_closing_tool,
                mount_position_w,
                mount_rotation_w,
                told_position,
                env.blender_scene.target_axis_w,
                rule=mount_side_rule,
            )
            if approach.mode == "planned_pose_standoff":
                # The known-map plan chooses the final tool orientation, so the jaws are set to straddle the
                # branch at that orientation. The camera mount above stays the baseline one.
                planned = approach.planned_tool_quat_wxyz or tuple(initial_tool[0, 3:7].detach().cpu().numpy().tolist())
                proxy_closing_tool = np.asarray(
                    closing_axis_tool_at(planned, env.blender_scene.target_axis_w), dtype=float
                )
                report["planned_closing_axis_tool"] = proxy_closing_tool.tolist()
            env.blender_scene.set_proxy_closing_axis_tool(proxy_closing_tool)
            env.blender_scene.set_jaw_shadow_casting(jaw_casts_shadow == "1")
            demo = VisionPruningDemo(
                env.blender_scene.target_id,
                env.blender_scene.target_axis_w,
                env.blender_scene.target_radius_m,
                initial_tool[0].detach().cpu().numpy(),
                closing_axis_tool=proxy_closing_tool,
                photometric_normalization=photometric_normalization,
                approach=approach,
                motion_model=motion_model,
                jaw_self_mask=jaw_self_mask == "1",
                closure_hold=closure_hold == "1",
                depth_appearance=depth_appearance != "0",
                depth_appearance_arm=depth_appearance_arm,
                tracker_repairs=None if tracker_repairs == "0" else tracker_repairs,
                closing_point=closing_point,
                same_picture_is_old=same_picture_is_old == "1",
            )
            report["tracker_config"] = demo.evidence()["tracker_config"]
            report["blender_scene"] = env.blender_scene.evidence
            if ros2_loop == "1":
                from ros2_loop_bridge import ANSWER_WAIT_S, RosControllerProxy, RosLoopBridge

                jaw_sensor_report = {"enabled": False}
                if jaw_reading == "1":
                    from isaaclab_pruning.sensors import jaw_beam_grid
                    from isaaclab_pruning.sensors.jaw_range_sensor import (
                        RANGE_RESOLUTION_MM,
                        JawRangeSensor,
                        read_export_meshes,
                    )
                    from isaaclab_pruning.task.jaw_reading import JawReadingConfig

                    jaw_limits = JawReadingConfig(centre_max_m=float(jaw_centre_max_mm) / 1000.0)
                    jaw_limits.validate()
                    scene = env.blender_scene.evidence
                    loading = time_module.monotonic()
                    names, vertices, triangles, ground = read_export_meshes(scene["export_dir"])
                    jaw_sensor = JawRangeSensor.from_export(
                        names,
                        vertices,
                        triangles,
                        translation_w_m=scene["translation_w_m"],
                        yaw_degrees=scene["yaw_degrees"],
                        target_tree_index=scene["target_tree_index"],
                        target_vertex_ids=scene["target"]["source_component"]["source_vertex_indices"],
                        roll_rad=float(scene["visual_proxy_roll_rad"]),
                        radius_m=float(scene["target"]["radius_m"]),
                        ground=ground,
                        target_start_pose_wxyz=report["initial_piece_pose_wxyz"],
                    )
                    jaw_sensor_report = {
                        "enabled": True,
                        "source": (
                            "isaaclab_pruning.sensors.jaw_range_sensor: the nine-beam grid cast against the exported "
                            "orchard at the measured tool pose, the drawn jaw closure and the measured pose of the "
                            "selected piece; simulator state only, never the tracker"
                        ),
                        "centre_max_m": jaw_limits.centre_max_m,
                        "thickness_slack_m": jaw_limits.thickness_slack_m,
                        "min_spur_beams": jaw_limits.min_spur_beams,
                        "beams": jaw_beam_grid.BEAM_COUNT,
                        "range_resolution_mm": RANGE_RESOLUTION_MM,
                        "static_triangles": len(jaw_sensor.static),
                        "target_triangles": len(jaw_sensor.target),
                        "ground_relief_included": ground is not None,
                        "export_meshes": len(names),
                        "load_s": time_module.monotonic() - loading,
                        "raw_topic": "/pruning/sim/jaw_ranges_raw",
                        "gate_topic": "/pruning/jaw/ranges",
                        "transport": "JSON in std_msgs/String, retyped by pruning_sil.jaw_range_relay",
                    }
                    del names, vertices, triangles, ground
                answer_wait_s = float(os.environ.get("PRUNING_ROS2_WAIT_S", str(ANSWER_WAIT_S)))
                ros_bridge = RosLoopBridge(wait_s=answer_wait_s, jaw_ranges=jaw_sensor is not None)
                ros_config = {
                    "target_id": env.blender_scene.target_id,
                    "target_axis_w": np.asarray(env.blender_scene.target_axis_w, dtype=float).tolist(),
                    "target_radius_m": float(env.blender_scene.target_radius_m),
                    "home_pose_wxyz": initial_tool[0].detach().cpu().numpy().astype(float).tolist(),
                    "closing_axis_tool": np.asarray(proxy_closing_tool, dtype=float).tolist(),
                    "mouth_offset_tool_m": [float(v) for v in demo.mouth_offset],
                    "photometric_normalization": photometric_normalization,
                    "approach": json.loads(json.dumps(asdict(approach))),
                    "motion_model": motion_model,
                    "jaw_self_mask": jaw_self_mask == "1",
                    "closure_hold": closure_hold == "1",
                    "depth_appearance": depth_appearance != "0",
                    "depth_appearance_arm": depth_appearance_arm,
                    "tracker_repairs": None if tracker_repairs == "0" else tracker_repairs,
                    "closing_point": closing_point,
                    "same_picture_is_old": same_picture_is_old == "1",
                    "fps": fps,
                    "output_dir": str(output),
                }
                if jaw_sensor is not None:
                    # The gate's limits for this run, stated in full; live_bringup starts the gate and the relay.
                    ros_config["jaw_reading"] = {
                        "enabled": True,
                        "centre_max_m": jaw_limits.centre_max_m,
                        "thickness_slack_m": jaw_limits.thickness_slack_m,
                        "min_spur_beams": jaw_limits.min_spur_beams,
                    }
                if tof_sensor_missing_frames is not None:
                    # Stated only when the run states a limit (0 is one: the rule off); live_bringup starts the
                    # gate with it. Unstated, the gate runs its own default.
                    ros_config["tof_sensor_missing_frames"] = tof_sensor_missing_frames
                ros_bridge.publish_config(ros_config)
                waited = time_module.monotonic()
                ros_bridge.wait_for_graph(
                    float(os.environ.get("PRUNING_ROS2_GRAPH_WAIT_S", "900")),
                    expect_panel=os.environ.get("PRUNING_ROS2_EXPECT_PANEL") == "1",
                )
                report["ros2_loop"] = {
                    "enabled": True,
                    "delay_steps": ros2_delay_steps,
                    "controller": "pruning_sil live_controller (VisionPruningDemo) in the SIL container",
                    "safety_gate": "pruning_sil_cpp safety_gate_node (C++17)",
                    "bridge": "Isaac Sim bundled rclpy (ROS 2 Humble), standard messages only",
                    "lockstep": "simulation waits for each gated command; transport time is not simulated time",
                    "config": ros_config,
                    "graph_connect_wait_s": time_module.monotonic() - waited,
                    "answer_wait_s": answer_wait_s,
                    "in_process_sensor_guard": "disabled; the C++ gate checks ToF",
                    "jaw_range_sensor": jaw_sensor_report,
                }
                demo = RosControllerProxy(ros_bridge, demo)
                demo.delay_ms = ros2_delay_steps * env.step_dt * 1000.0

                def ros_sensor_snapshot(tool_pose_wxyz, closure_progress):
                    """ToF grids, the largest arm contact force vector and joints, measured with this frame.

                    With the jaw-range sensor on, also its reading at this frame's measured tool pose and the jaw
                    closure drawn in it, with the selected piece where the simulation has it."""
                    sensors = getattr(env, "contact_sensors", {"legacy_contact": env.contact})
                    forces = np.concatenate(
                        [as_torch(c.data.net_forces_w).detach().cpu().numpy().reshape(-1, 3) for c in sensors.values()]
                    )
                    largest = forces[int(np.argmax(np.linalg.norm(forces, axis=1)))] if len(forces) else np.zeros(3)

                    def grid(ranges, valid):
                        return {"ranges": ranges.detach().cpu().numpy()[0], "valid": valid.detach().cpu().numpy()[0]}

                    snapshot = {
                        "tof": {"left": grid(env.tof0, env.tof0_valid), "right": grid(env.tof1, env.tof1_valid)},
                        "contact_force_w": largest.astype(float),
                        "joints": {
                            "position": as_torch(env.robot.data.joint_pos).detach().cpu().numpy()[0][:6],
                            "velocity": as_torch(env.robot.data.joint_vel).detach().cpu().numpy()[0][:6],
                        },
                    }
                    if jaw_sensor is not None:
                        reading_started = time_module.perf_counter()
                        snapshot["jaw_ranges"] = jaw_sensor.read(
                            np.asarray(tool_pose_wxyz, dtype=np.float64),
                            float(closure_progress),
                            env.blender_scene.measured_piece_pose_wxyz(),
                        ).as_dict()
                        jaw_read_s.append(time_module.perf_counter() - reading_started)
                    return snapshot

            report["camera_mount_selection"] = {
                "method": "fixed offset perpendicular to proxy closing axis; looks along jaw opening",
                "closing_axis_tool": proxy_closing_tool.tolist(),
                "position_tool_m": list(wrist_mount),
                "radial_distance_m": 0.14,
                "hardware_calibration": False,
                "dynamic_reaiming": False,
                **mount_choice,
            }
            env.blender_scene.update_tool_proxy(initial_tool[0].detach().cpu().numpy(), 0.0)
        report["target_position_m"] = target_position.tolist()
        report["bench_base_height_m"] = base_height
        report["contact_coverage"] = env.contact_state()
        if hasattr(env, "control_state"):
            report["initial_control_state"] = env.control_state()
        stage = env.sim.stage

        def camera(path, resolution):
            cam = UsdGeom.Camera.Define(stage, path)
            cam.CreateFocalLengthAttr(20.0)
            cam.CreateHorizontalApertureAttr(30.0)
            cam.CreateVerticalApertureAttr(30.0 * resolution[1] / resolution[0])
            cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 20.0))
            transform = UsdGeom.Xformable(cam).AddTransformOp()
            product = rep.create.render_product(path, resolution)
            rgb = rep.AnnotatorRegistry.get_annotator("rgb")
            rgb.attach(product)
            return transform, product, rgb

        overview_tf, overview_product, overview_rgb = camera("/World/OverviewCamera", overview_resolution)
        close_tf, close_product, close_rgb = camera("/World/CloseCamera", close_resolution)
        wrist_tf, wrist_product, wrist_rgb = camera("/World/WristCamera", wrist_resolution)
        overview_tf.Set(
            Gf.Matrix4d()
            .SetLookAt(
                Gf.Vec3d(*((4.8, -4.2, 3.2) if blender_mode else (1.75, -1.65, 1.75))),
                Gf.Vec3d(*((0.5, 1.1, 1.65) if blender_mode else (0.36, 0.47, 0.66))),
                Gf.Vec3d(0, 0, 1),
            )
            .GetInverse()
        )
        close_focus = (target_position + initial_tool[0, :3].detach().cpu().numpy()) * 0.5
        close_tf.Set(
            Gf.Matrix4d()
            .SetLookAt(Gf.Vec3d(*(close_focus + [0.55, -0.75, 0.35])), Gf.Vec3d(*close_focus), Gf.Vec3d(0, 0, 1))
            .GetInverse()
        )
        depth_ann = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
        depth_ann.attach(wrist_product)
        target_position_tool = mount_rotation_w.T @ (told_position - mount_position_w)
        if blender_mode:
            # Aim the fixed exterior camera at the midpoint of the approach
            # depth so both initial and near-mouth views remain in its FOV.
            target_position_tool[2] = 0.20
        wrist_rotation_tool = optical_rotation_from_forward(target_position_tool - np.asarray(wrist_mount))
        report["camera"] = {
            "wrist_resolution": [480, 320],
            "overview_resolution": list(overview_resolution),
            "close_resolution": [640, 480],
            "focal_length_mm": 20.0,
            "horizontal_aperture_mm": 30.0,
            "wrist_intrinsics": [[320.0, 0.0, 240.0], [0.0, 320.0, 160.0], [0.0, 0.0, 1.0]],
            "wrist_position_in_tool_m": list(wrist_mount),
            "wrist_rotation_in_tool_ros": wrist_rotation_tool.tolist(),
            "wrist_mount": (
                "simulation-defined exterior mount; fixed optical toe-in initialized using the known fixture target"
            ),
            "wrist_optical_convention": (
                "+Z forward, +X right, +Y down (ROS); fixed rotation relative to tool recorded above"
            ),
            "hardware_camera_calibrated": False,
        }

        def update_wrist():
            measured = env._control_tool_pose_w()
            rotation = matrix_from_quat(quaternion_wxyz_to_xyzw(measured[:, 3:7]))[0].detach().cpu().numpy()
            position = measured[0, :3].detach().cpu().numpy() + rotation @ np.asarray(wrist_mount)
            camera_rotation = rotation @ wrist_rotation_tool
            usd_rotation = camera_rotation @ np.diag([1.0, -1.0, -1.0])
            transform = np.eye(4)
            transform[:3, :3] = usd_rotation
            transform[:3, 3] = position
            wrist_tf.Set(Gf.Matrix4d(*transform.T.reshape(-1).tolist()))
            return position, camera_rotation

        update_wrist()
        report["stage"] = "warmup_rtx"
        preview_clock["scene_ready_unix_s"] = time_module.time()
        flush()
        # Lab owns physical stepping. Replicator's independent orchestrator
        # waited indefinitely for its own timeline schedule in job 21201586.
        # Passive render-product annotators need only Lab's Fabric sync plus
        # bounded Kit render ticks, with timeline auto-advance disabled.
        timeline = omni.timeline.get_timeline_interface()
        timeline.set_auto_update(False)
        rep.orchestrator.set_capture_on_play(False)

        def render_tick():
            env.sim.render()
            simulation_app.update()

        def capture_frozen_pose():
            if quality:
                # Flush Fabric once. Repeated pre-render flushes can reset PT
                # accumulation even though the physical pose did not change.
                env.sim.render(skip_app_pumping=True)
                for _ in range(quality.updates_per_capture):
                    simulation_app.update()
            else:
                for _ in range(RENDER_UPDATES_PER_FRAME):
                    render_tick()

        warmup_ready = False
        for tick in range(30):
            print(f"RTX_WARMUP_BEGIN {tick + 1}/30", flush=True)
            capture_frozen_pose() if quality else render_tick()
            shapes = {}
            for name, annotator in (("overview", overview_rgb), ("close", close_rgb), ("wrist", wrist_rgb)):
                data = np.asarray(annotator.get_data())
                shapes[name] = list(data.shape)
                if data.ndim == 3 and data.shape[-1] >= 3 and data.size:
                    Image.fromarray(data[..., :3].astype(np.uint8)).save(output / f"preview_{name}.png")
            depth_data = np.asarray(depth_ann.get_data())
            shapes["depth"] = list(depth_data.shape)
            warmup_ready = (
                shapes["overview"][:2] == list(reversed(overview_resolution))
                and shapes["close"][:2] == [480, 640]
                and shapes["wrist"][:2] == [320, 480]
                and list(depth_data.squeeze().shape) == [320, 480]
            )
            print(f"RTX_WARMUP_END {tick + 1}/30 shapes={shapes}", flush=True)
            report["warmup_ticks"] = tick + 1
            report["warmup_shapes"] = shapes
            flush()
            if warmup_ready and tick >= 7:
                break
        if not warmup_ready:
            raise RuntimeError("RTX annotators remained empty after 30 bounded Lab render ticks.")
        if quality:
            report["capture_quality_after_warmup"] = settings_readback(
                carb.settings.get_settings(), quality.carb_settings()
            )
        preview_depth = np.asarray(depth_ann.get_data(), dtype=np.float32).squeeze()
        np.save(output / "preview_depth.npy", preview_depth)
        camera_matrix = np.asarray(report["camera"]["wrist_intrinsics"])

        def optical_transform(position, rotation):
            transform = np.eye(4)
            transform[:3, :3], transform[:3, 3] = rotation, position
            return transform

        if demo:
            position, rotation = update_wrist()
            optical_target = rotation.T @ (target_position - position)
            projected = camera_matrix @ optical_target
            seed_pixel = projected[:2] / projected[2]
            preview_rgb = np.asarray(wrist_rgb.get_data())[..., :3].copy()
            seed_depth_m, seed_source = (
                optical_target[2],
                ("Known selected component projected once; no per-frame oracle update or automatic reseeding"),
            )
            map_seed = None
            if chosen_start and preview_only != "1":
                # A run from a chosen start does not know where the target is, only where the map said.
                map_seed = first_seed(
                    preview_depth,
                    camera_matrix,
                    rotation.T @ (told_position - position),
                    rotation.T @ np.asarray(env.blender_scene.target_axis_w),
                    report["tracker_config"],
                )
                report["map_seed"] = map_seed
                if "pixel_xy" in map_seed:
                    seed_pixel, seed_depth_m = np.asarray(map_seed["pixel_xy"], float), map_seed["point_optical_m"][2]
                seed_source = (
                    "The map's point, matched once to the wood in the first picture; the true place is not used"
                )
            visibility = seed_visibility(preview_depth, seed_pixel, seed_depth_m)
            if map_seed and "refused" in map_seed:
                visibility = {**visibility, "visible": False, "reason": "no_seed_from_the_map"}
            if not visibility["visible"]:
                demo.stop("no_seed_from_the_map" if map_seed else "initial_target_not_visible")
            report["vision_initialization"] = {
                "pixel_xy": seed_pixel.tolist(),
                "source": seed_source,
                "visibility": visibility,
                "tracker": demo.initialize(
                    preview_rgb,
                    preview_depth,
                    seed_pixel,
                    camera_matrix=camera_matrix,
                    world_from_optical=optical_transform(position, rotation),
                    tool_pose_wxyz=initial_tool[0].detach().cpu().numpy(),
                )
                if visibility["visible"]
                else {"state": "initialization_rejected", "reason": visibility["reason"]},
            }
            if ros_bridge is not None:
                # The preview: the tool at its start pose with the jaw drawn open.
                demo.next_sensors = initial_sensors = ros_sensor_snapshot(initial_tool[0].detach().cpu().numpy(), 0.0)
            late_images = None if image_fault is None else LateImages(image_fault, 1.0 / fps)

            def as_given(rgb, depth, transform, time_s, tool_pose, closure):
                """The image the controller gets: this one, or with PRUNING_LATE_IMAGES an older one."""
                if late_images is None:
                    return (rgb, depth, camera_matrix, transform), {}
                rgb, depth, transform, capture = late_images(rgb, depth, transform, time_s, tool_pose, closure)
                return (rgb, depth, camera_matrix, transform), {"capture": capture}

            initial_pose = initial_tool[0].detach().cpu().numpy()
            image, capture = as_given(
                preview_rgb, preview_depth, optical_transform(position, rotation), 0.0, initial_pose, 0.0
            )
            report["initial_live_vision"] = demo.observe(*image, 0.0, initial_pose, **capture)
            if ros_bridge is not None:
                report["vision_initialization"]["tracker"] = demo.initialization
                first = demo.last_result or {}
                # The t = 0 cycle's gated answer: the command the first frame applies.
                report["ros2_loop"]["initial_cycle"] = {
                    "gate_decision": first.get("decision"),
                    "gated_command_wxyz": first.get("command"),
                    "gated_jaw": first.get("jaw"),
                    "round_trip_s": first.get("round_trip_s"),
                }
                if jaw_sensor is not None:
                    report["ros2_loop"]["initial_cycle"]["jaw_ranges"] = initial_sensors["jaw_ranges"]
                if demo.timed_out:
                    sim_stop_reason = "ros2_loop_timeout"
        report["artifact_inventory"]["preview"] = [
            "preview_overview.png",
            "preview_close.png",
            "preview_wrist.png",
            "preview_depth.npy",
        ]
        if preview_only == "1":
            # Stop here: everything below records frames, and a preview has none. ``ok`` stays false, because
            # no capture ran; whether the preview is complete is the sweep driver's check, on the files.
            preview_clock["preview_written_unix_s"] = time_module.time()
            report["stage"] = "preview_only"
            report["task_outcome"] = "preview_only"
            report["preview_only"] = {
                "clock": preview_clock,
                "scope": "Start pose only: no frame recorded, no command sent, no cut. Not a recording.",
            }
            flush()
            return 0
        report["stage"] = "record"
        flush()
        steps_per_frame = round(1.0 / (fps * env.step_dt))
        if abs(steps_per_frame * env.step_dt - 1.0 / fps) > 1.0e-8:
            raise ValueError("Capture cadence must be an integer multiple of environment dt.")
        if not 0 <= ros2_delay_steps <= steps_per_frame:
            raise ValueError(f"PRUNING_ROS2_DELAY_STEPS must be in [0, {steps_per_frame}] (one frame)")
        report["capture_dt_s"] = steps_per_frame * env.step_dt
        if quality:
            # DirectRLEnv checks cfg.sim.render_interval at every physics step.
            # RTX annotators here are explicitly rendered at capture cadence;
            # the intervening render calls do not provide controller inputs.
            # Apply after initialization so camera timing/setup is unchanged.
            report["previous_automatic_render_interval"] = env.cfg.sim.render_interval
            env.cfg.sim.render_interval = manual_capture_interval(
                int(env._sim_step_counter),
                frame_count,
                steps_per_frame * env.cfg.decimation,
            )
            report["automatic_render_interval_during_capture"] = env.cfg.sim.render_interval
        capture_timeline_start = float(timeline.get_current_time())
        capture_physics_step_start = int(env.sim.get_physics_step_count())
        stopped_reason = None
        missing_sensor_frames = 0
        last_safe_command = hold.clone()
        previous_action = hold.clone()
        first_overview = None
        max_overview_change = 0.0
        final_frame = None
        for index in range(frame_count):
            section_clock = [time_module.monotonic()]
            phase, scheduled_offset = episode_command(index, frame_count)
            progress = scheduled_offset[1] / 0.25
            offset = approach_delta_b * progress
            # Preserve the small inspection alignment excursion while mapping
            # the nominal schedule onto a target-relative endpoint.
            offset[0] += scheduled_offset[0] + 0.09 * progress
            action = hold.clone()
            action[:, :3] += action.new_tensor(offset)
            vision_decision = None
            if demo:
                command, phase, vision_decision = demo.command(
                    env._control_tool_pose_w()[0].detach().cpu().numpy(),
                    index / fps,
                )
                command_w = hold.new_tensor(command).reshape(1, 7)
                command_p, command_q = subtract_frame_transforms(
                    root_pose[:, :3],
                    root_pose[:, 3:7],
                    command_w[:, :3],
                    quaternion_wxyz_to_xyzw(command_w[:, 3:7]),
                )
                action = pose_xyzw_to_wxyz(torch.cat((command_p, command_q), dim=-1)).contiguous()
            if stopped_reason is None and ros_bridge is None and (demo is None or index == 0):
                guard_reason, missing_sensor_frames = sensor_guard(
                    np.concatenate((env.tof0.detach().cpu().numpy(), env.tof1.detach().cpu().numpy())),
                    np.concatenate((env.tof0_valid.detach().cpu().numpy(), env.tof1_valid.detach().cpu().numpy())),
                    missing_sensor_frames,
                )
                if guard_reason is not None:
                    stopped_reason = guard_reason
                    report["sensor_stop_frame"] = index
            # In the ROS 2 loop a gate hold arrives as the gated command itself; only stops the simulator
            # detects (tracking error, a silent ROS graph) override it here.
            hold_reason = stopped_reason if ros_bridge is None else sim_stop_reason
            if hold_reason is not None:
                phase, action = "stopped_failure", last_safe_command
                if demo:
                    demo.stop(hold_reason)
                    measured_w = env._control_tool_pose_w()
                    held_p, held_q = subtract_frame_transforms(
                        root_pose[:, :3],
                        root_pose[:, 3:7],
                        measured_w[:, :3],
                        quaternion_wxyz_to_xyzw(measured_w[:, 3:7]),
                    )
                    action = pose_xyzw_to_wxyz(torch.cat((held_p, held_q), dim=-1)).contiguous()
                    vision_decision = {"state": "hold", "reason": hold_reason}
            render_generation_before_physics = env.sim.render_generation
            delayed = ros_bridge is not None and hold_reason is None and ros2_delay_steps > 0
            applied_wall_ns = time_module.time_ns()
            section_clock.append(time_module.monotonic())
            for step in range(steps_per_frame):
                env.step(previous_action if delayed and step < ros2_delay_steps else action)
            section_clock.append(time_module.monotonic())
            previous_action = action
            automatic_render_calls = env.sim.render_generation - render_generation_before_physics
            if demo:
                demo.command_applied(phase, vision_decision)
            tool = env._control_tool_pose_w().detach().cpu().numpy()[0]
            joints = as_torch(env.robot.data.joint_pos).detach().cpu().numpy()[0]
            if not np.isfinite(tool).all() or not np.isfinite(joints).all():
                raise RuntimeError("Nonfinite physical articulation state.")
            root_pose_now = as_torch(env.robot.data.root_pose_w)
            error_m = command_tracking_error_m(
                tool[:3],
                action[0, :3].detach().cpu().numpy(),
                root_pose_now[0, :3].detach().cpu().numpy(),
                matrix_from_quat(root_pose_now[:, 3:7])[0].detach().cpu().numpy(),
            )
            if error_m > 0.25 and stopped_reason is None:
                stopped_reason = f"tool_tracking_error_{error_m:.3f}m"
                sim_stop_reason = stopped_reason
                phase = "stopped_failure"
                if hasattr(env, "control_state"):
                    report["failure_control_state"] = env.control_state()
            else:
                last_safe_command = action.clone()
            camera_position, camera_rotation = update_wrist()
            proxy_closure = 0.0
            if demo:
                proxy_closure = demo.cut_step.closure_progress if demo.cut_step else 0.0
                env.blender_scene.update_tool_proxy(tool, proxy_closure)
            capture_step_before = int(env.sim.get_physics_step_count())
            capture_time_before = float(timeline.get_current_time())
            section_clock.append(time_module.monotonic())
            capture_frozen_pose()
            section_clock.append(time_module.monotonic())
            capture_step_after = int(env.sim.get_physics_step_count())
            capture_time_after = float(timeline.get_current_time())
            overview = np.asarray(overview_rgb.get_data())[..., :3]
            close = np.asarray(close_rgb.get_data())[..., :3]
            wrist = np.asarray(wrist_rgb.get_data())[..., :3]
            depth = np.asarray(depth_ann.get_data(), dtype=np.float32).squeeze()
            if (
                overview.shape != (*reversed(overview_resolution), 3)
                or close.shape != (480, 640, 3)
                or wrist.shape != (320, 480, 3)
                or depth.shape != (320, 480)
            ):
                raise RuntimeError(
                    f"Unexpected rendered shapes: {overview.shape}, {close.shape}, {wrist.shape}, {depth.shape}"
                )
            Image.fromarray(overview.astype(np.uint8)).save(frame_dir / f"overview_{index:05d}.png")
            Image.fromarray(close.astype(np.uint8)).save(frame_dir / f"close_{index:05d}.png")
            Image.fromarray(wrist.astype(np.uint8)).save(frame_dir / f"wrist_{index:05d}.png")
            np.save(frame_dir / f"depth_{index:05d}.npy", depth)
            section_clock.append(time_module.monotonic())
            if first_overview is None:
                first_overview = overview.astype(np.float32)
            max_overview_change = max(
                max_overview_change, float(np.abs(overview.astype(np.float32) - first_overview).mean())
            )
            sensor_state = env.tof_state()
            contact = env.contact_state()
            contact_sensors = getattr(env, "contact_sensors", {"legacy_contact": env.contact})
            forces = {
                name: as_torch(sensor.data.net_forces_w).detach().cpu().tolist()
                for name, sensor in contact_sensors.items()
            }
            contact_force_n = max(
                float(np.linalg.norm(np.asarray(values), axis=-1).max()) for values in forces.values()
            )
            live_vision = None
            frame_sensors = None
            detach_requested = False
            if demo:
                # Validate the freshly captured range sample before authorizing
                # closure/detachment, not on the next command frame. For live
                # mode the pre-step guard runs only on the initial sample.
                if ros_bridge is None:
                    fresh_guard_reason, missing_sensor_frames = sensor_guard(
                        np.concatenate((env.tof0.detach().cpu().numpy(), env.tof1.detach().cpu().numpy())),
                        np.concatenate((env.tof0_valid.detach().cpu().numpy(), env.tof1_valid.detach().cpu().numpy())),
                        missing_sensor_frames,
                    )
                    if fresh_guard_reason and stopped_reason is None:
                        stopped_reason = fresh_guard_reason
                        report["sensor_stop_frame"] = index
                    if stopped_reason:
                        demo.stop(stopped_reason)
                else:
                    if sim_stop_reason:
                        demo.stop(sim_stop_reason)
                    # The jaw reading belongs to this capture: the measured pose and the closure drawn in it.
                    demo.next_sensors = frame_sensors = ros_sensor_snapshot(tool, proxy_closure)
                now_s = (index + 1) / fps
                image, capture = as_given(
                    wrist.copy(),
                    depth.copy(),
                    optical_transform(camera_position, camera_rotation),
                    now_s,
                    tool,
                    proxy_closure,
                )
                live_vision = demo.observe(*image, now_s, tool, hazard_contact=contact_force_n > 5.0, **capture)
                if demo.cut_step.detach_event:
                    detach_requested = env.blender_scene.detach()
                if demo.cut_step.phase == "stopped" and stopped_reason is None:
                    stopped_reason = demo.cut_step.stopped_reason
                if ros_bridge is not None:
                    if demo.timed_out and sim_stop_reason is None:
                        sim_stop_reason = stopped_reason = stopped_reason or "ros2_loop_timeout"
                    gate = (demo.last_result or {}).get("decision") or {}
                    missing_sensor_frames = int(gate.get("tof_missing_frames", missing_sensor_frames))
                    if stopped_reason and stopped_reason.startswith(("tof_", "both_tof")):
                        report.setdefault("sensor_stop_frame", index)
            record = {
                "index": index,
                "time_s": (index + 1) * steps_per_frame * env.step_dt,
                "timeline_time_s": float(timeline.get_current_time()),
                "timeline_elapsed_s": float(timeline.get_current_time()) - capture_timeline_start,
                "physics_step_count": int(env.sim.get_physics_step_count()),
                "capture_physics_steps_advanced": capture_step_after - capture_step_before,
                "automatic_render_calls_during_physics": automatic_render_calls,
                "capture_timeline_advanced_s": capture_time_after - capture_time_before,
                "physics_elapsed_s": (int(env.sim.get_physics_step_count()) - capture_physics_step_start)
                * env.physics_dt,
                "phase": phase,
                "sensor_guard_consecutive_missing_frames": missing_sensor_frames,
                "sensor_stop_reason": stopped_reason
                if stopped_reason and stopped_reason.startswith(("tof_", "both_tof"))
                else None,
                "tool_position_m": tool[:3].tolist(),
                "tool_pose_wxyz": tool.tolist(),
                "command_pose_root_wxyz": action.detach().cpu().tolist()[0],
                "target_position_m": target_position.tolist(),
                "target_distance_m": float(np.linalg.norm(tool[:3] - target_position)),
                "joint_position_rad": joints.tolist(),
                "joint_velocity_rad_s": as_torch(env.robot.data.joint_vel).detach().cpu().tolist()[0],
                "tracking_error_m": error_m,
                "tof_left_m": env.tof0.detach().cpu().tolist()[0],
                "tof_right_m": env.tof1.detach().cpu().tolist()[0],
                "tof_left_valid": env.tof0_valid.detach().cpu().tolist()[0],
                "tof_right_valid": env.tof1_valid.detach().cpu().tolist()[0],
                "tof_state": sensor_state,
                "contact_force_n": contact_force_n,
                "contact_forces_w_n": forces,
                "contact": contact,
                "wrist_position_w_m": camera_position.tolist(),
                "wrist_rotation_w_ros": camera_rotation.tolist(),
                "rgb_std": float(overview.std()),
                "close_rgb_std": float(close.std()),
                "wrist_rgb_std": float(wrist.std()),
                "depth_finite_fraction": float((np.isfinite(depth) & (depth > 0)).mean()),
            }
            if demo:
                record.update(
                    live_vision=live_vision,
                    visual_servo_decision=vision_decision,
                    controller_source_frame_index=index - 1,
                    visual_jaw_closure_progress=proxy_closure,
                    detachment_requested_after_capture=detach_requested,
                    selected_piece_pose_wxyz=env.blender_scene.measured_piece_pose_wxyz(),
                )
            if ros_bridge is not None:
                result = demo.last_result or {}
                record["ros2_loop"] = {
                    "delay_steps": ros2_delay_steps,
                    "delayed_steps_applied": ros2_delay_steps if delayed else 0,
                    "gate_decision_next_cycle": result.get("decision"),
                    "gated_command_next_cycle_wxyz": result.get("command"),
                    "gated_jaw_next_cycle": result.get("jaw"),
                    "round_trip_s": result.get("round_trip_s"),
                    "publish_wall_ns": result.get("publish_wall_ns"),
                    "command_arrival_wall_ns": result.get("command_arrival_wall_ns"),
                    "applied_command_wall_ns": applied_wall_ns,
                    "timed_out": demo.timed_out,
                }
                if jaw_sensor is not None:
                    # What the sensor published with this frame's bundle; the gate's answer to it is
                    # gate_decision_next_cycle.
                    record["ros2_loop"]["jaw_ranges"] = frame_sensors["jaw_ranges"]
            if shadow is not None:
                tracker = (live_vision or {}).get("measurement", {})
                pixel = tracker.get("pixel_xy") if tracker.get("state") == "tracking" else None
                record["learned_depth_shadow"] = shadow.observe(index, wrist, depth, pixel)
            if time_sections == "1":
                section_clock.append(time_module.monotonic())
                record["wall_s"] = dict(
                    zip(SECTIONS, (b - a for a, b in zip(section_clock, section_clock[1:])), strict=True)
                )
            records.append(record)
            if index in (0, frame_count // 2, frame_count - 1) and hasattr(env, "control_state"):
                report.setdefault("control_snapshots", {})[str(index)] = env.control_state()
            report["frame_count"] = len(records)
            if index % 10 == 0:
                print(
                    f"CAPTURE {index + 1}/{frame_count} phase={phase} tool={tool[:3]} error={error_m:.4f}m", flush=True
                )
                flush()
            final_frame = final_since(final_frame, phase, index) if demo else None
            if end_after_final and index == last_frame_to_record(final_frame, end_after_final, frame_count):
                break
        if end_after_final:
            report["capture_end"] = capture_end(final_frame, end_after_final, frame_count, len(records), phase)
        positions = np.asarray([record["tool_position_m"] for record in records])
        displacements = np.linalg.norm(positions - positions[0], axis=1)
        distances = np.asarray([record["target_distance_m"] for record in records])
        tof_variation = {}
        for name, key in (("tof0", "tof_left_m"), ("tof1", "tof_right_m")):
            array = np.asarray([record[key] for record in records], dtype=float)
            valid = np.isfinite(array)
            medians = [float(np.median(frame[np.isfinite(frame)])) for frame in array if np.isfinite(frame).any()]
            tof_variation[name] = {
                "valid_samples": int(valid.sum()),
                "valid_fraction": float(valid.mean()),
                "median_range_span_m": max(medians) - min(medians) if medians else 0.0,
            }
        checks = {
            "frames_complete": len(records)
            == 1
            + (last_frame_to_record(final_frame, end_after_final, frame_count) if end_after_final else frame_count - 1),
            "overview_nonblank": min(record["rgb_std"] for record in records) > 3.0,
            "close_nonblank": min(record["close_rgb_std"] for record in records) > 3.0,
            "wrist_nonblank": min(record["wrist_rgb_std"] for record in records) > 3.0,
            "metric_depth_finite": max(record["depth_finite_fraction"] for record in records) > 0.05,
            "robot_physically_moved": float(displacements.max()) > 0.020,
            "overview_changed": max_overview_change > 0.10,
            "capture_did_not_advance_physics": all(
                record["capture_physics_steps_advanced"] == 0 and abs(record["capture_timeline_advanced_s"]) < 1.0e-8
                for record in records
            ),
            "both_tof_live": all(item["valid_samples"] > 32 for item in tof_variation.values()),
            "both_tof_changed": all(item["median_range_span_m"] > 0.005 for item in tof_variation.values()),
        }
        approach = bool(distances[0] - distances.min() > 0.020)
        retreat = bool(distances[-1] - distances.min() > 0.020)
        report.update(
            checks=checks,
            ok=all(checks.values()),
            rendering_ok=all(
                checks[key] for key in ("frames_complete", "overview_nonblank", "wrist_nonblank", "metric_depth_finite")
            ),
            stage="complete",
            task_outcome=(
                "approach_inspect_retreat_no_cut"
                if approach and retreat and stopped_reason is None
                else "stopped_failure"
            ),
            stopped_reason=stopped_reason,
            tof_variation=tof_variation,
            metrics={
                "max_tool_displacement_m": float(displacements.max()),
                "initial_target_distance_m": float(distances[0]),
                "minimum_target_distance_m": float(distances.min()),
                "final_target_distance_m": float(distances[-1]),
                "retreat_return_error_m": float(displacements[-1]),
                "maximum_overview_mean_absolute_change_8bit": max_overview_change,
                "approach_observed": approach,
                "retreat_observed": retreat,
            },
        )
        if demo:
            report["final_live_vision"] = demo.evidence()
            report["metrics"]["retreat_return_error_m"] = float(
                np.linalg.norm(positions[-1] - initial_tool[0, :3].detach().cpu().numpy())
            )
            report["metrics"]["return_reference"] = "Measured initial home before the first vision command"
            piece_positions = np.asarray([record["selected_piece_pose_wxyz"][:3] for record in records])
            initial_piece = np.asarray(report["initial_piece_pose_wxyz"][:3])
            drop_m = float(initial_piece[2] - piece_positions[:, 2].min())
            report["metrics"]["selected_piece_maximum_drop_m"] = drop_m
            report["metrics"]["selected_piece_drop_observed"] = bool(env.blender_scene.detached and drop_m > 0.02)
            report["task_outcome"] = (
                "vision_guided_simulated_detachment_and_retreat"
                if env.blender_scene.detached and drop_m > 0.02 and retreat and stopped_reason is None
                else "simulated_detachment_requested"
                if env.blender_scene.detached
                else "vision_stopped_failure"
                if stopped_reason
                else "vision_approach_incomplete"
            )
            report["vision_command_count"] = demo.vision_command_count
        if quality:
            report["checks"]["no_unused_intermediate_renders"] = all(
                record["automatic_render_calls_during_physics"] == 0 for record in records
            )
            report["ok"] = all(report["checks"].values())
        if hasattr(env, "control_state"):
            report["final_control_state"] = env.control_state()
        if quality:
            report["capture_quality_at_end"] = settings_readback(carb.settings.get_settings(), quality.carb_settings())
        if ros_bridge is not None:
            trips = np.asarray([c["round_trip_s"] for c in demo.cycle_log if c["round_trip_s"] is not None] or [np.nan])
            held = [c for c in demo.cycle_log if c["passed"] is False]
            report["ros2_loop"].update(
                cycles=len(demo.cycle_log),
                timed_out=demo.timed_out,
                round_trip_s={
                    "p50": float(np.nanpercentile(trips, 50)),
                    "p95": float(np.nanpercentile(trips, 95)),
                    "max": float(np.nanmax(trips)),
                },
                gate_held_cycles=len(held),
                first_gate_hold_reason=held[0]["reason"] if held else None,
                delay_s=ros2_delay_steps * env.step_dt,
            )
            if jaw_sensor is not None:
                reads = np.asarray(jaw_read_s or [np.nan])
                report["ros2_loop"]["jaw_range_sensor"].update(
                    readings=len(jaw_read_s),
                    read_ms={
                        "p50": float(np.nanpercentile(reads, 50)) * 1000.0,
                        "p95": float(np.nanpercentile(reads, 95)) * 1000.0,
                        "max": float(np.nanmax(reads)) * 1000.0,
                    },
                )
        stage.GetRootLayer().Export(str(output / "scene.usda"))
        flush()
        (output / "manifest.json").write_text(json.dumps(_json_safe(report), indent=2, allow_nan=False) + "\n")
        print(json.dumps(_json_safe(report), indent=2, allow_nan=False), flush=True)
        return 0 if report["ok"] else 1
    except Exception as error:  # noqa: BLE001 - preserve the actual failure beside any partial frames.
        report["error"] = repr(error)
        report["traceback"] = traceback.format_exc()
        report["task_outcome"] = "runtime_failure"
        flush()
        print(report["traceback"], flush=True)
        return 1
    finally:
        if ros_bridge is not None:
            # Tell the ROS 2 side the run is over, even after a failure.
            with contextlib.suppress(Exception):
                ros_bridge.end()
        if env is not None:
            with contextlib.suppress(Exception):
                env.close()
        if simulation_app is not None:
            simulation_app.close()


if __name__ == "__main__":
    sys.exit(main())
