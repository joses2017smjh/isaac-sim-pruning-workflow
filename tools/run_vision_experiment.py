#!/usr/bin/env python3
"""Execute one frozen pilot condition and preserve independent failed grades."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

from validate_vision_sequence import grade_sequence
from vision_experiment_assets import verify_assets

#: The per-sensor ToF limit a gate runs with when a row states none: the ROS 2 gate's own default
#: (``kTofSensorMissingFramesDefault`` in the C++ gate, ``TOF_SENSOR_MISSING_FRAMES_DEFAULT`` in the Python
#: reference). Kept here as a number so the runner needs nothing but the standard library; a test pins the three.
GATE_TOF_SENSOR_MISSING_FRAMES_DEFAULT = 4


def run_environment(plan, row, batch, output, inherited):
    env = {key: value for key, value in inherited.items() if not key.startswith("PRUNING_")}
    env.update(
        PRUNING_ROOT=str(batch / "code"),
        PRUNING_RENDER_DIR=str(output),
        PRUNING_RENDER_MODE="blender_vision",
        PRUNING_RENDER_QUALITY="pathtraced",
        PRUNING_RENDER_SAMPLES=str(plan["render_samples"]),
        PRUNING_OVERVIEW_WIDTH=str(plan["overview_width"]),
        PRUNING_RENDER_FRAMES=str(plan["frames"]),
        PRUNING_DAYLIGHT=row["daylight"],
        PRUNING_PHOTOMETRIC_NORMALIZATION=row["photometric_normalization"],
        PRUNING_BLENDER_SCENE_DIR=str(batch / "code/artifacts/blender_scene/orchard_two_trees_v1"),
        PRUNING_RUN_ENV_SMOKE="0",
        BENCH_OUT=str(output / "smoke.json"),
    )
    # Which robot the run uses. Only a row that names one gets the switch, so every other plan keeps the default
    # robot, the one all recorded runs before December 28, 2026 used. The launcher script looks the name up.
    if row.get("robot") is not None:
        env["PRUNING_ROBOT"] = str(row["robot"]["name"])
    # How the recording ends and what it times apply to every row of a plan, so no comparison can differ in them.
    if plan.get("end_after_final_frames"):
        env["PRUNING_END_AFTER_FINAL_FRAMES"] = str(int(plan["end_after_final_frames"]))
    if plan.get("time_sections"):
        env["PRUNING_TIME_SECTIONS"] = "1"
    # A target-sweep plan names its spur explicitly. A lighting plan omits both
    # keys and keeps the renderer's own defaults, so older frozen plans are
    # unaffected. The pair is always set together or not at all.
    if "component_first_vertex" in row:
        env.update(
            PRUNING_TARGET_TREE=str(row["target_tree_index"]),
            PRUNING_COMPONENT_VERTEX=str(row["component_first_vertex"]),
        )
    # A strategy row names its approach; a plan without one keeps the renderer's
    # baseline defaults, so the September 23 frozen plans are unaffected.
    if "strategy" in row:
        strategy = row["strategy"]
        env.update(
            PRUNING_APPROACH_MODE=str(strategy["mode"]),
            PRUNING_STANDOFF_M=repr(float(strategy["standoff_m"])),
            PRUNING_MAX_STEP_M=repr(float(strategy["max_step_m"])),
        )
        if "motion_model" in strategy:
            env["PRUNING_MOTION_MODEL"] = str(strategy["motion_model"])
        if "mount_side_rule" in strategy:
            env["PRUNING_MOUNT_SIDE_RULE"] = str(strategy["mount_side_rule"])
        if "max_rotation_deg" in strategy:
            env["PRUNING_MAX_ROTATION_DEG"] = repr(float(strategy["max_rotation_deg"]))
        if strategy.get("planned_tool_quat_wxyz") is not None:
            env["PRUNING_PLANNED_TOOL_QUAT"] = ",".join(repr(float(v)) for v in strategy["planned_tool_quat_wxyz"])
        if "jaw_casts_shadow" in strategy:
            env["PRUNING_JAW_CASTS_SHADOW"] = "1" if strategy["jaw_casts_shadow"] else "0"
        if "jaw_self_mask" in strategy:
            env["PRUNING_JAW_SELF_MASK"] = "1" if strategy["jaw_self_mask"] else "0"
        if "closure_hold" in strategy:
            env["PRUNING_CLOSURE_HOLD"] = "1" if strategy["closure_hold"] else "0"
        if strategy.get("tracker_repairs") is not None:
            env["PRUNING_TRACKER_REPAIRS"] = str(strategy["tracker_repairs"])
        if strategy.get("closing_point") is not None:
            env["PRUNING_CLOSING_POINT"] = str(strategy["closing_point"])
        if strategy.get("late_images") is not None:
            env["PRUNING_LATE_IMAGES"] = str(strategy["late_images"])
        if "same_picture_is_old" in strategy:
            env["PRUNING_SAME_PICTURE_IS_OLD"] = "1" if strategy["same_picture_is_old"] else "0"
        if "depth_appearance" in strategy:
            arm = strategy.get("depth_appearance_arm", "strict")
            if arm not in ("strict", "agreement"):
                raise ValueError(f"unknown depth_appearance_arm {arm!r}")
            # "1" selects D_strict + J, as it did before the agreement arm existed.
            env["PRUNING_DEPTH_APPEARANCE"] = (
                ("agreement" if arm == "agreement" else "1") if strategy["depth_appearance"] else "0"
            )
    # The ground relief in the ToF sensors' mesh list (isaaclab_pruning.sim.tof_targets). Every run states it,
    # because the recorder's own default changed on December 16, 2026 and is now on. A row that does not name it
    # was registered before that and recorded against the trees alone, so it still does.
    env["PRUNING_TOF_GROUND"] = "1" if row.get("strategy", {}).get("tof_ground", False) else "0"
    # A ROS 2 live-loop row: the controller and the C++ safety gate run as ROS 2 nodes beside Isaac,
    # and the arm moves only on the gated command (hpc/slurm/ros2_live_loop.sbatch starts them).
    if "ros2_loop" in row:
        env.update(
            PRUNING_ROS2_LOOP="1",
            PRUNING_ROS2_DELAY_STEPS=str(int(row["ros2_loop"]["delay_steps"])),
        )
        if row["ros2_loop"].get("operator_hold_after_cycles") is not None:
            # The operator panel must be listening before the first frame, or it would miss it.
            env["PRUNING_ROS2_EXPECT_PANEL"] = "1"
        if row["ros2_loop"].get("jaw_reading") is not None:
            # The simulated jaw-range sensor publishes with every bundle and the gate reads it, at this limit.
            env.update(
                PRUNING_JAW_READING="1",
                PRUNING_JAW_CENTRE_MAX_MM=repr(float(row["ros2_loop"]["jaw_reading"]["centre_max_mm"])),
            )
        if row["ros2_loop"].get("tof_sensor_missing_frames") is not None:
            # The gate's per-sensor ToF rule, at this many consecutive cycles (0 states it off).
            env["PRUNING_TOF_SENSOR_MISSING_FRAMES"] = str(int(row["ros2_loop"]["tof_sensor_missing_frames"]))
        if row["ros2_loop"].get("answer_wait_s") is not None:
            # How long the arm side waits for the gate's answer to a bundle; a row that states it pins it.
            env["PRUNING_ROS2_WAIT_S"] = repr(float(row["ros2_loop"]["answer_wait_s"]))
    # A preview-only row stops the recorder once its preview is written: no frame, no command
    # (tools/run_preview_sweep.py). Only a row that names it gets the switch, so no other plan changes.
    if row.get("preview_only"):
        if "ros2_loop" in row:
            raise ValueError("a preview-only row cannot run the ROS 2 live loop")
        env["PRUNING_PREVIEW_ONLY"] = "1"
    # Where the arm waits instead of at home, and how wrong the map was from which that was chosen. The recorder takes
    # it for a preview, or for a run with an approach planned from there.
    if row.get("chosen_start") is not None:
        planned = row.get("strategy", {})
        if not row.get("preview_only") and not (
            planned.get("mode") == "planned_pose_standoff" and planned.get("planned_tool_quat_wxyz")
        ):
            raise ValueError("only a preview or a planned approach can start from a chosen pose")
        if "ros2_loop" in row:
            raise ValueError("a chosen start runs without the ROS 2 live loop")
        if row["chosen_start"]["joints_rad"] is not None:
            env["PRUNING_START_JOINTS_RAD"] = ",".join(repr(float(v)) for v in row["chosen_start"]["joints_rad"])
        env["PRUNING_MAP_ERROR_M"] = ",".join(repr(float(v)) for v in row["chosen_start"]["map_error_m"])
    return env


def run_label(index, row):
    """Name the output directory after the condition that produced it."""
    suffix = f"_{row['strategy']['name']}" if "strategy" in row else ""
    if "ros2_loop" in row:
        suffix += f"_ros2_delay{int(row['ros2_loop']['delay_steps'])}"
        if row["ros2_loop"].get("operator_hold_after_cycles") is not None:
            suffix += "_panel_hold"
        if row["ros2_loop"].get("jaw_reading") is not None:
            suffix += f"_jaw{float(row['ros2_loop']['jaw_reading']['centre_max_mm']):g}mm"
        if row["ros2_loop"].get("tof_sensor_missing_frames") is not None:
            suffix += f"_tofeach{int(row['ros2_loop']['tof_sensor_missing_frames'])}"
        if row["ros2_loop"].get("gate_kill_after_decisions") is not None:
            suffix += f"_gatekill{int(row['ros2_loop']['gate_kill_after_decisions'])}"
    if row.get("robot") is not None:
        suffix += f"_{row['robot']['name']}"
    if "component_first_vertex" in row:
        label = f"run_{index:02d}_{row['daylight']}_tree{row['target_tree_index']}_v{row['component_first_vertex']}"
        return label + suffix
    return f"run_{index:02d}_{row['daylight']}_{row['photometric_normalization']}" + suffix


def _registered_jaw_arms(depth_appearance_arm="strict"):
    """The labelled arms' registered constants from the frozen source, JSON-normalized like a report."""
    try:
        from isaaclab_pruning.perception.depth_appearance import registered_depth_appearance
        from isaaclab_pruning.perception.jaw_self_mask import registered_closure_hold, registered_jaw_self_mask
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source" / "isaaclab_pruning"))
        from isaaclab_pruning.perception.depth_appearance import registered_depth_appearance
        from isaaclab_pruning.perception.jaw_self_mask import registered_closure_hold, registered_jaw_self_mask
    return json.loads(
        json.dumps(
            {
                "jaw_self_mask": registered_jaw_self_mask(),
                "closure_hold": registered_closure_hold(),
                "depth_appearance": registered_depth_appearance(depth_appearance_arm),
            }
        )
    )


def _registered_tracker_repairs(name):
    _registered_jaw_arms()  # puts the frozen source on the path when this file runs outside the package
    from isaaclab_pruning.perception.repair_sets import registered_repairs

    return registered_repairs(name)


def configuration_matches(report, row, plan):
    """Confirm the capture really used the frozen condition, including the target."""
    matches = (
        report.get("photometric_normalization") == row["photometric_normalization"]
        and recording_length_matches(report, plan)
        and report.get("blender_scene", {}).get("daylight", {}).get("preset") == row["daylight"]
    )
    if "component_first_vertex" in row:
        expected = f"tree{row['target_tree_index']}_SPUR_component_{row['component_first_vertex']}"
        matches = matches and report.get("blender_scene", {}).get("target", {}).get("id") == expected
    if "strategy" in row:
        recorded = report.get("approach_strategy") or {}
        wanted = row["strategy"]
        matches = matches and all(recorded.get(key) == wanted[key] for key in ("mode", "standoff_m", "max_step_m"))
        if "motion_model" in wanted:
            tracker = report.get("tracker_config") or {}
            matches = matches and tracker.get("motion_model") == wanted["motion_model"]
        if "mount_side_rule" in wanted:
            mount = report.get("camera_mount_selection") or {}
            matches = matches and mount.get("rule") == wanted["mount_side_rule"]
        if "jaw_casts_shadow" in wanted:
            shadow = report.get("blender_scene", {}).get("jaw_proxy_shadow") or {}
            readback = shadow.get("do_not_cast_shadows_readback") or []
            if wanted["jaw_casts_shadow"]:
                matches = matches and shadow.get("casts_shadow_requested") is True and not any(readback)
            else:
                matches = (
                    matches
                    and shadow.get("casts_shadow_requested") is False
                    and len(readback) == 2
                    and all(value is True for value in readback)
                )
        for flag, registered in (
            ("jaw_self_mask", "constants"),
            ("closure_hold", "thresholds"),
            ("depth_appearance", "constants"),
        ):
            if flag in wanted:
                block = report.get(flag) or {}
                matches = matches and block.get("enabled") is bool(wanted[flag])
                if wanted[flag]:
                    # The capture must also show the registered constants, not merely the flag.
                    arms = _registered_jaw_arms(wanted.get("depth_appearance_arm", "strict"))
                    matches = matches and block.get(registered) == arms[flag]
            else:
                # A row that does not ask for the arm must not have run with it.
                matches = matches and (report.get(flag) or {}).get("enabled") is not True
        matches = matches and tracker_repairs_match(report, wanted.get("tracker_repairs"))
        matches = matches and closing_point_matches(report, wanted.get("closing_point"))
        matches = matches and late_images_match(report, wanted)
        # The ToF mesh list: the recorder lists the ground meshes only when the switch was on.
        ground_paths = (report.get("blender_scene") or {}).get("tof_ground_mesh_paths")
        matches = matches and (bool(ground_paths) if wanted.get("tof_ground") else not ground_paths)
        if wanted.get("jaw_self_mask"):
            # The tracker's own minimum is the one that decided, not only the reported constant.
            tracker = report.get("tracker_config") or {}
            expected = _registered_jaw_arms()["jaw_self_mask"]["min_unmasked_patch_elements"]
            matches = matches and tracker.get("min_unmasked_patch_elements") == expected
        if "planned_tool_quat_wxyz" in wanted:
            recorded_quat = recorded.get("planned_tool_quat_wxyz")
            wanted_quat = wanted["planned_tool_quat_wxyz"]
            if wanted_quat is None:
                matches = matches and recorded_quat is None
            else:
                matches = (
                    matches
                    and recorded_quat is not None
                    and all(abs(float(a) - float(b)) < 1e-6 for a, b in zip(recorded_quat, wanted_quat, strict=True))
                )
    matches = matches and robot_matches(report.get("provenance") or {}, row.get("robot"))
    matches = matches and chosen_start_matches(report, row.get("chosen_start"))
    loop = report.get("ros2_loop") or {}
    if "ros2_loop" in row:
        matches = matches and loop.get("enabled") is True and loop.get("delay_steps") == row["ros2_loop"]["delay_steps"]
    else:
        matches = matches and loop.get("enabled") is not True
    wanted_loop = row.get("ros2_loop") or {}
    return (
        matches
        and jaw_reading_matches(loop, wanted_loop.get("jaw_reading"))
        and tof_per_sensor_matches(loop, wanted_loop.get("tof_sensor_missing_frames"), live="ros2_loop" in row)
        and answer_wait_matches(loop, wanted_loop.get("answer_wait_s"))
    )


def recording_length_matches(report, plan):
    """Whether the recording has the length the plan allows: all its frames, or the registered early end."""
    block, after = report.get("capture_end"), plan.get("end_after_final_frames")
    if not after:
        return block is None and report.get("frame_count") == plan["frames"]
    _registered_jaw_arms()  # puts the frozen source on the path when this file runs outside the package
    from isaaclab_pruning.sim.capture_end import ended_as_planned

    return bool(block) and ended_as_planned(block, int(after), plan["frames"], report.get("frame_count"))


def tracker_repairs_match(report, wanted):
    """Whether the run used the named set of tracker repairs, or none if the row names none.

    Two records must agree with the set in the frozen source: the recorder's block, and what the tracker that ran
    reported about itself. A row that names no set must show neither."""
    block = report.get("tracker_repairs") or {}
    ran = (report.get("final_live_vision") or {}).get("tracker_repairs")
    if wanted is None:
        return block.get("enabled") is not True and ran is None
    expected = json.loads(json.dumps(_registered_tracker_repairs(wanted)))
    return block.get("enabled") is True and block.get("constants") == expected and ran == expected


def closing_point_matches(report, wanted):
    """Whether the approach ended where the row says. A row that says nothing must not have run with another end."""
    recorded = (report.get("closing_point") or {}).get("name", "surface")
    ran = ((report.get("final_live_vision") or {}).get("closing_point") or {}).get("name", "surface")
    return recorded == ran == (wanted or "surface")


def late_images_match(report, wanted):
    """Whether the run had the image fault and the same-picture rule of its row. A row that says nothing had neither."""
    fault = (report.get("late_images") or {}).get("fault")
    named = "0" if fault is None else f"{fault['kind']}:{fault['cycles']}:{fault['stamp']}"
    rule = bool((report.get("same_picture_is_old") or {}).get("enabled", False))
    ran = bool(((report.get("final_live_vision") or {}).get("same_picture_is_old") or {}).get("enabled", False))
    return named == str(wanted.get("late_images") or "0") and rule == ran == bool(wanted.get("same_picture_is_old"))


def robot_matches(provenance, wanted):
    """Whether the run was started with the robot the row names. A row that names none must not have named one.

    This compares names. The recorder echoes what it was told, so the arm itself is checked from the run's own
    measurements where that matters (tools/score_arm_repeats.py)."""
    if wanted is None:
        return provenance.get("robot_name") is None
    return provenance.get("robot_name") == wanted["name"] and provenance.get("asset_id") == wanted["asset_id"]


def chosen_start_matches(report, wanted):
    """Whether the arm began where the row says, with that map error. A row that says nothing must have begun at home
    with an exact map. A run from a chosen start must also show that it looked for its first point from the map."""
    block = report.get("chosen_start")
    if wanted is None:
        return block is None and report.get("map_seed") is None
    if (
        not block
        or report.get("map_seed") is None
        or block.get("weight_carried") is not (wanted["joints_rad"] is not None)
    ):
        return False
    pairs = [(block["map_error_m"], wanted["map_error_m"])]
    if wanted["joints_rad"] is not None:
        pairs.append((block["joints_asked_rad"], wanted["joints_rad"]))
    return all(abs(float(a) - float(b)) < 1e-6 for some in pairs for a, b in zip(*some, strict=True))


def tof_per_sensor_matches(loop, wanted, live=True):
    """Whether the gate's per-sensor ToF rule ran as the row asked.

    Two records must agree: the limit the recorder sent the ROS 2 side, and the limit in the gate's own first
    decision. A row that states a limit (0 is one: the rule off) must show it in both. A row that states none
    must have sent none, and the gate must have decided with its own default. A row without the live loop
    (``live`` false) has no gate, so it must show neither."""
    sent = (loop.get("config") or {}).get("tof_sensor_missing_frames")
    decided = ((loop.get("initial_cycle") or {}).get("gate_decision") or {}).get("tof_sensor_missing_limit")
    if not live:
        return sent is None and decided is None
    if wanted is None:
        return sent is None and decided == GATE_TOF_SENSOR_MISSING_FRAMES_DEFAULT
    return sent == int(wanted) and decided == int(wanted)


def answer_wait_matches(loop, wanted):
    """Whether the arm side's wait for an answer was the one the row states. A row that states none accepts any:
    reports written before December 26, 2026 do not carry the wait."""
    if wanted is None:
        return True
    recorded = loop.get("answer_wait_s")
    return isinstance(recorded, float) and abs(recorded - float(wanted)) < 1e-9


def jaw_reading_matches(loop, wanted):
    """Whether the run's jaw reading was as the row asked: on at that limit and read by the gate, or off.

    Three records must agree when it is on: the recorder's sensor block, the limits it sent the ROS 2 side, and
    the gate's own first decision, which says whether the gate ran with the reading. A row that does not ask
    for the reading must show none of them."""
    sensor = loop.get("jaw_range_sensor") or {}
    sent = (loop.get("config") or {}).get("jaw_reading") or {}
    decided = ((loop.get("initial_cycle") or {}).get("gate_decision") or {}).get("jaw_reading_enabled")
    if wanted is None:
        return sensor.get("enabled") is not True and sent.get("enabled") is not True and decided is not True
    limit_m = float(wanted["centre_max_mm"]) / 1000.0

    def at_limit(block):
        value = block.get("centre_max_m")
        return block.get("enabled") is True and isinstance(value, float) and abs(value - limit_m) < 1e-12

    return at_limit(sensor) and at_limit(sent) and decided is True


def verify_snapshot(batch, plan):
    for name, digest in plan["source_sha256"].items():
        if hashlib.sha256((batch / "code" / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen source changed: {name}")


def execute(batch, index):
    batch = batch.resolve()
    plan = json.loads((batch / "plan.json").read_text())
    if index < 0 or index >= len(plan["runs"]):
        raise ValueError("experiment index is outside the frozen plan")
    row = plan["runs"][index]
    if row.get("preview_only"):
        # A preview has no frames to grade. tools/run_preview_sweep.py records it, and nothing scores it.
        raise ValueError("a preview-only row is recorded by tools/run_preview_sweep.py and is never graded")
    output = batch / run_label(index, row)
    output.mkdir(exist_ok=False)
    result = {"condition": row, "code_revision": plan["code_revision"], "job_id": os.environ.get("SLURM_JOB_ID")}
    try:
        verify_snapshot(batch, plan)
        verify_assets(plan["external_assets_sha256"])
        env = run_environment(plan, row, batch, output, os.environ)
        process = subprocess.run(
            ["bash", str(batch / "code/hpc/inner/render_pruning_workflow.sh")], env=env, check=False
        )
        result["capture_exit_code"] = process.returncode
        report = json.loads((output / "report.json").read_text())
        frames = json.loads((output / "frames.json").read_text())
        grade = grade_sequence(report, frames)
        (output / "sequence_grade.json").write_text(json.dumps(grade, indent=2, allow_nan=False) + "\n")
        result["capture_ok"] = process.returncode == 0
        result["sequence_ok"] = grade["ok"]
        result["task_outcome"] = report.get("task_outcome")
        result["configuration_matches"] = configuration_matches(report, row, plan)
        result["ok"] = result["capture_ok"] and result["sequence_ok"] and result["configuration_matches"]
    except Exception:
        result.update(ok=False, traceback=traceback.format_exc())
    (output / "experiment_result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["ok"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", required=True, type=Path)
    parser.add_argument("--index", required=True, type=int)
    args = parser.parse_args()
    return execute(args.batch_dir, args.index)


if __name__ == "__main__":
    sys.exit(main())
