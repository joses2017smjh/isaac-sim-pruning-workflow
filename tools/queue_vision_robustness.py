#!/usr/bin/env python3
"""Plan or submit six frozen, serial GPU trials without modifying existing jobs."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path

from research_storage import assess
from vision_experiment_assets import inventory_assets, named_robot

MINUTES_PER_TRIAL = 17  # Measured 16.5 on array 21360571; rounded up for the declared budget.
TRIAL_TIME_LIMIT_MINUTES = 25  # The sbatch directive for a 200-frame episode; scaled with the plan's frames.


#: Measured on the September 23-24 sweeps: 398-422 MB per recorded 200-frame run.
BYTES_PER_200_FRAME_RUN = 450 * 1024 * 1024


def estimated_output_bytes(plan):
    """Capture bytes the plan can write: every run recorded at its episode length."""
    return len(plan["runs"]) * BYTES_PER_200_FRAME_RUN * max(1, round(plan["frames"] / 200))


def vision_storage_preflight(batch, plan, share_used_bytes=None, share_du_file=None):
    """Refuse the batch when the projection crosses the share warning line; write the record first."""
    if share_used_bytes is None:
        if share_du_file is None or not Path(share_du_file).is_file():
            raise ValueError("A share measurement is required: pass --share-used-bytes or --share-du-file")
        text = Path(share_du_file).read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError(f"Share measurement file is empty (du still running?): {share_du_file}")
        share_used_bytes = int(text.split()[0])
    report = {
        "schema_version": 1,
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "share_used_bytes": int(share_used_bytes),
        "estimated_output_bytes": estimated_output_bytes(plan),
        "projection": assess(int(share_used_bytes), estimated_output_bytes(plan)),
        "policy": "No heavy home writes; reserve 20 GB; refuse at warning even below hard limit.",
    }
    report["ok"] = bool(report["projection"]["ok"])
    (batch / "storage_preflight.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["ok"]:
        raise RuntimeError("Storage preflight did not pass; nothing was submitted")
    return report


def trial_time_limit(plan):
    """Slurm time limit per task: the 200-frame reservation scaled by the episode length."""
    return f"00:{TRIAL_TIME_LIMIT_MINUTES * max(1, round(plan['frames'] / 200)):02d}:00"


def placement_options(placement):
    """sbatch options that override the frozen script's partition, constraint and time directives.

    ``placement`` is None (the script's own A40 directives stand) or a dict with ``partition`` (comma-separated
    names), ``constraint`` (Slurm feature expression) and ``minutes_per_task``; each is validated so a typo cannot
    reach the scheduler, and the whole dict is recorded in the plan.
    """
    if placement is None:
        return []
    options = []
    partition = placement.get("partition")
    if partition is not None:
        if not re.fullmatch(r"[a-z0-9_-]+(,[a-z0-9_-]+)*", partition):
            raise ValueError(f"Invalid partition list: {partition!r}")
        options += ["--partition", partition]
    constraint = placement.get("constraint")
    if constraint is not None:
        if not re.fullmatch(r"[a-z0-9_]+([|&][a-z0-9_]+)*", constraint):
            raise ValueError(f"Invalid constraint: {constraint!r}")
        options += ["--constraint", constraint]
    minutes = placement.get("minutes_per_task")
    if minutes is not None:
        if not isinstance(minutes, int) or not 1 <= minutes <= 2880:
            raise ValueError("minutes_per_task must be an integer from 1 to 2880")
        options += ["--time", f"{minutes // 60:02d}:{minutes % 60:02d}:00"]
    return options


#: Labelled approach strategies (docs/EVAL_PROTOCOL_STRATEGIES_2026-09-23.md).
#: None changes a gate, a threshold or the grader. ``frames`` is the episode
#: length the strategy needs: the fine step halves the speed of both approach
#: and retreat, so it gets twice the baseline's 200 frames.
STRATEGIES = {
    "baseline": {"name": "baseline", "mode": "straight", "standoff_m": 0.0, "max_step_m": 0.004, "frames": 200},
    "tool_axis_standoff": {
        "name": "tool_axis_standoff",
        "mode": "tool_axis_standoff",
        "standoff_m": 0.06,
        "max_step_m": 0.004,
        "frames": 200,
    },
    "horizontal_standoff": {
        "name": "horizontal_standoff",
        "mode": "horizontal_standoff",
        "standoff_m": 0.08,
        "max_step_m": 0.004,
        "frames": 200,
    },
    "fine_step": {"name": "fine_step", "mode": "straight", "standoff_m": 0.0, "max_step_m": 0.002, "frames": 400},
    # Labelled perception variants (docs/EVAL_PROTOCOL_PERCEPTION_2026-09-26.md): the straight
    # baseline path with the tracker's similarity motion model, the per-target mount side, or both.
    # Neither changes a gate, a threshold or the grader; the mount rule reads the known target axis.
    "similarity_tracker": {
        "name": "similarity_tracker",
        "mode": "straight",
        "standoff_m": 0.0,
        "max_step_m": 0.004,
        "motion_model": "similarity",
        "frames": 200,
    },
    "mount_side": {
        "name": "mount_side",
        "mode": "straight",
        "standoff_m": 0.0,
        "max_step_m": 0.004,
        "mount_side_rule": "mirror_if_end_on",
        "frames": 200,
    },
    "similarity_mount": {
        "name": "similarity_mount",
        "mode": "straight",
        "standoff_m": 0.0,
        "max_step_m": 0.004,
        "motion_model": "similarity",
        "mount_side_rule": "mirror_if_end_on",
        "frames": 200,
    },
    # Known-map re-oriented approach (docs/EVAL_PROTOCOL_PLANNED_APPROACH_2026-09-27.md). The final tool
    # orientation of each target comes from its register entry; None means the home orientation.
    "planned_pose": {
        "name": "planned_pose",
        "mode": "planned_pose_standoff",
        "standoff_m": 0.06,
        "max_step_m": 0.004,
        "max_rotation_deg": 1.5,
        "frames": 200,
    },
    # The baseline with the visual jaw surrogate casting no shadow (docs/EVAL_PROTOCOL_JAW_SHADOW_2026-09-30.md);
    # the jaws stay visible in RGB and depth. A scene counterfactual, not a controller or tracker change.
    "jaw_no_shadow": {
        "name": "jaw_no_shadow",
        "mode": "straight",
        "standoff_m": 0.0,
        "max_step_m": 0.004,
        "jaw_casts_shadow": False,
        "frames": 200,
    },
    # The planned approach with two labelled arms that DO change gates, so its results are never pooled with
    # unchanged-gate runs: the tracker's jaw self-mask (a new jaw_mask_occluded stop, and an appearance check over
    # the unmasked patch elements) and the closure hold (a cut-gate change: freshness and frame reuse are waived on
    # held frames, each certified vision_source=closure_hold). Registered constants: perception/jaw_self_mask.py.
    "planned_pose_jaw_hold": {
        "name": "planned_pose_jaw_hold",
        "mode": "planned_pose_standoff",
        "standoff_m": 0.06,
        "max_step_m": 0.004,
        "max_rotation_deg": 1.5,
        "jaw_self_mask": True,
        "closure_hold": True,
        "frames": 200,
    },
    # The closure-hold generalization test: the same arm on targets the rebuilt known-map planner selected
    # (tools/known_map_planner.py). The first is planned_pose_jaw_hold under its own name; the second differs only
    # in the 100 mm standoff the planner found clear for tree1 18143. Neither changes a gate.
    "planned_pose_jaw_hold_gen": {
        "name": "planned_pose_jaw_hold_gen",
        "mode": "planned_pose_standoff",
        "standoff_m": 0.06,
        "max_step_m": 0.004,
        "max_rotation_deg": 1.5,
        "jaw_self_mask": True,
        "closure_hold": True,
        "frames": 200,
    },
    "planned_pose_jaw_hold_gen_s100": {
        "name": "planned_pose_jaw_hold_gen_s100",
        "mode": "planned_pose_standoff",
        "standoff_m": 0.10,
        "max_step_m": 0.004,
        "max_rotation_deg": 1.5,
        "jaw_self_mask": True,
        "closure_hold": True,
        "frames": 200,
    },
    # The closure-hold sweep: the same arm once on every remaining qualifying planner target (60 mm standoff).
    "planned_pose_jaw_hold_sweep": {
        "name": "planned_pose_jaw_hold_sweep",
        "mode": "planned_pose_standoff",
        "standoff_m": 0.06,
        "max_step_m": 0.004,
        "max_rotation_deg": 1.5,
        "jaw_self_mask": True,
        "closure_hold": True,
        "frames": 200,
    },
    # The control rerun of November 25: the same arm again, on a spur the robot reaches from above the orchard's
    # ground (docs/GROUND_AUDIT_2026-11-25.md). The first differs from planned_pose_jaw_hold in name only. The
    # second also adds the ground relief to the ToF sensors' mesh list (isaaclab_pruning.sim.tof_targets), for the
    # first simulator run of that switch; it changes no gate, tracker or controller setting.
    "planned_pose_jaw_hold_ctl": {
        "name": "planned_pose_jaw_hold_ctl",
        "mode": "planned_pose_standoff",
        "standoff_m": 0.06,
        "max_step_m": 0.004,
        "max_rotation_deg": 1.5,
        "jaw_self_mask": True,
        "closure_hold": True,
        "frames": 200,
    },
    "planned_pose_jaw_hold_ctl_tof_ground": {
        "name": "planned_pose_jaw_hold_ctl_tof_ground",
        "mode": "planned_pose_standoff",
        "standoff_m": 0.06,
        "max_step_m": 0.004,
        "max_rotation_deg": 1.5,
        "jaw_self_mask": True,
        "closure_hold": True,
        "tof_ground": True,
        "frames": 200,
    },
    # The fresh closures of December 16: two existing arms with the ground relief in the ToF sensors' mesh list,
    # which became the recorder's default that day. The first is planned_pose_jaw_hold plus the ground; the second
    # is the baseline plus the ground, for the two spurs whose recorded closures came from the straight approach.
    # Neither changes a gate, tracker or controller setting.
    "planned_pose_jaw_hold_ground": {
        "name": "planned_pose_jaw_hold_ground",
        "mode": "planned_pose_standoff",
        "standoff_m": 0.06,
        "max_step_m": 0.004,
        "max_rotation_deg": 1.5,
        "jaw_self_mask": True,
        "closure_hold": True,
        "tof_ground": True,
        "frames": 200,
    },
    "baseline_ground": {
        "name": "baseline_ground",
        "mode": "straight",
        "standoff_m": 0.0,
        "max_step_m": 0.004,
        "tof_ground": True,
        "frames": 200,
    },
    # planned_pose_jaw_hold_ground with the repaired tracker (perception/repair_sets.py, live_v1), and nothing else.
    # The tracker and its jaw rule change what the gates are given, so this is a different system: it is only ever
    # compared with planned_pose_jaw_hold_ground runs of the same batch pair, never pooled with them.
    "planned_pose_jaw_hold_ground_live_v1": {
        "name": "planned_pose_jaw_hold_ground_live_v1",
        "mode": "planned_pose_standoff",
        "standoff_m": 0.06,
        "max_step_m": 0.004,
        "max_rotation_deg": 1.5,
        "jaw_self_mask": True,
        "closure_hold": True,
        "tof_ground": True,
        "tracker_repairs": "live_v1",
        "frames": 200,
    },
    # planned_pose_jaw_hold_ground that goes on until the branch is in the middle of the jaws, and nothing else.
    # Only ever compared with planned_pose_jaw_hold_ground runs of the same batch pair, never pooled with them.
    "planned_pose_jaw_hold_ground_middle": {
        "name": "planned_pose_jaw_hold_ground_middle",
        "mode": "planned_pose_standoff",
        "standoff_m": 0.06,
        "max_step_m": 0.004,
        "max_rotation_deg": 1.5,
        "jaw_self_mask": True,
        "closure_hold": True,
        "tof_ground": True,
        "closing_point": "middle",
        "frames": 200,
    },
    # The depth-aware appearance check D_strict + J (perception/depth_appearance.py) on three existing approaches.
    # It changes the 0.35 appearance gate's rule, so its results are never pooled with unchanged-gate runs. The
    # jaw keeps casting its shadow; nothing else changes.
    "baseline_depth_appearance": {
        "name": "baseline_depth_appearance",
        "mode": "straight",
        "standoff_m": 0.0,
        "max_step_m": 0.004,
        "depth_appearance": True,
        "frames": 200,
    },
    "planned_pose_depth_appearance": {
        "name": "planned_pose_depth_appearance",
        "mode": "planned_pose_standoff",
        "standoff_m": 0.06,
        "max_step_m": 0.004,
        "max_rotation_deg": 1.5,
        "depth_appearance": True,
        "frames": 200,
    },
    "tool_axis_standoff_depth_appearance": {
        "name": "tool_axis_standoff_depth_appearance",
        "mode": "tool_axis_standoff",
        "standoff_m": 0.06,
        "max_step_m": 0.004,
        "depth_appearance": True,
        "frames": 200,
    },
    # The registered agreement arm of the same check: on an accepted frame the depth-agreement fraction replaces
    # the NCC in the confidence, which also changes the confidence gate's input. Reported apart from D_strict + J
    # and from every unchanged-gate run, never pooled.
    "baseline_depth_agreement": {
        "name": "baseline_depth_agreement",
        "mode": "straight",
        "standoff_m": 0.0,
        "max_step_m": 0.004,
        "depth_appearance": True,
        "depth_appearance_arm": "agreement",
        "frames": 200,
    },
    "planned_pose_depth_agreement": {
        "name": "planned_pose_depth_agreement",
        "mode": "planned_pose_standoff",
        "standoff_m": 0.06,
        "max_step_m": 0.004,
        "max_rotation_deg": 1.5,
        "depth_appearance": True,
        "depth_appearance_arm": "agreement",
        "frames": 200,
    },
    "tool_axis_standoff_depth_agreement": {
        "name": "tool_axis_standoff_depth_agreement",
        "mode": "tool_axis_standoff",
        "standoff_m": 0.06,
        "max_step_m": 0.004,
        "depth_appearance": True,
        "depth_appearance_arm": "agreement",
        "frames": 200,
    },
}

#: The protocol that registered a strategy, where it is not the September 23 strategies protocol.
DEPTH_LOOP_PROTOCOL = "docs/EVAL_PROTOCOL_DEPTH_APPEARANCE_CLOSED_LOOP_2026-10-01.md"
AGREEMENT_LOOP_PROTOCOL = "docs/EVAL_PROTOCOL_AGREEMENT_ARM_CLOSED_LOOP_2026-10-03.md"
HOLD_GEN_PROTOCOL = "docs/EVAL_PROTOCOL_HOLD_GENERALIZATION_2026-10-04.md"
HOLD_SWEEP_PROTOCOL = "docs/EVAL_PROTOCOL_HOLD_SWEEP_2026-10-06.md"
CONTROL_RERUN_PROTOCOL = "docs/EVAL_PROTOCOL_CONTROL_RERUN_2026-11-25.md"
FRESH_CLOSURES_PROTOCOL = "docs/EVAL_PROTOCOL_FRESH_CLOSURES_2026-12-16.md"
TRACKER_LIVE_PROTOCOL = "docs/EVAL_PROTOCOL_TRACKER_LIVE_2026-12-28.md"
STRATEGY_PROTOCOLS = {
    "planned_pose": "docs/EVAL_PROTOCOL_PLANNED_APPROACH_2026-09-27.md",
    "jaw_no_shadow": "docs/EVAL_PROTOCOL_JAW_SHADOW_2026-09-30.md",
    "planned_pose_jaw_hold": "docs/EVAL_PROTOCOL_JAW_IN_VIEW_2026-10-01.md",
    "baseline_depth_appearance": DEPTH_LOOP_PROTOCOL,
    "planned_pose_depth_appearance": DEPTH_LOOP_PROTOCOL,
    "tool_axis_standoff_depth_appearance": DEPTH_LOOP_PROTOCOL,
    "baseline_depth_agreement": AGREEMENT_LOOP_PROTOCOL,
    "planned_pose_depth_agreement": AGREEMENT_LOOP_PROTOCOL,
    "tool_axis_standoff_depth_agreement": AGREEMENT_LOOP_PROTOCOL,
    "planned_pose_jaw_hold_gen": HOLD_GEN_PROTOCOL,
    "planned_pose_jaw_hold_gen_s100": HOLD_GEN_PROTOCOL,
    "planned_pose_jaw_hold_sweep": HOLD_SWEEP_PROTOCOL,
    "planned_pose_jaw_hold_ctl": CONTROL_RERUN_PROTOCOL,
    "planned_pose_jaw_hold_ctl_tof_ground": CONTROL_RERUN_PROTOCOL,
    "planned_pose_jaw_hold_ground": FRESH_CLOSURES_PROTOCOL,
    "baseline_ground": FRESH_CLOSURES_PROTOCOL,
    "planned_pose_jaw_hold_ground_live_v1": TRACKER_LIVE_PROTOCOL,
}

#: Keys a strategy row may carry and their baseline values; a row that omits
#: one runs the baseline for it.
STRATEGY_DEFAULTS = {"motion_model": "translation", "mount_side_rule": "fixed"}

#: Strategies registered before December 16, 2026, when the ground relief became the ToF sensors' default. They
#: recorded against the trees alone and still do: tools/run_vision_experiment.py turns the ground off for a row
#: that does not name it. Every strategy added after that date must state ``tof_ground`` itself.
TREES_ONLY_STRATEGIES = frozenset(
    {
        "baseline",
        "tool_axis_standoff",
        "horizontal_standoff",
        "fine_step",
        "similarity_tracker",
        "mount_side",
        "similarity_mount",
        "planned_pose",
        "jaw_no_shadow",
        "planned_pose_jaw_hold",
        "planned_pose_jaw_hold_gen",
        "planned_pose_jaw_hold_gen_s100",
        "planned_pose_jaw_hold_sweep",
        "planned_pose_jaw_hold_ctl",
        "baseline_depth_appearance",
        "planned_pose_depth_appearance",
        "tool_axis_standoff_depth_appearance",
        "baseline_depth_agreement",
        "planned_pose_depth_agreement",
        "tool_axis_standoff_depth_agreement",
    }
)

#: The pool screen of November 25 (tools/screen_ground.py): for each spur, whether any part of the robot at its
#: home pose is beneath the orchard's ground once that spur is at the target point.
GROUND_SCREEN = Path(__file__).resolve().parents[1] / "docs/evidence/ground_screen_2026-11-25.json"


def beneath_ground_targets(targets, screen_path=GROUND_SCREEN):
    """Registered targets the ground screen puts the robot beneath the ground for, as (tree, first vertex)."""
    rows = json.loads(Path(screen_path).read_text(encoding="utf-8"))["rows"]
    beneath = {(int(row["tree"]), int(row["first_vertex"])) for row in rows if row["any_beneath"]}
    keys = [(int(target["target_tree_index"]), int(target["component_first_vertex"])) for target in targets]
    return [key for key in keys if key in beneath]


def refuse_beneath_ground(targets, allow, screen_path=GROUND_SCREEN):
    """Stop a batch whose target puts the robot beneath the ground, unless the caller asked for exactly that.

    Returns the record that goes into the plan. A scene with the robot beneath the ground is not a physical
    scene (docs/GROUND_AUDIT_2026-11-25.md), so it is run only on purpose, for example to check that the ToF
    clearance stop fires there."""
    beneath = beneath_ground_targets(targets, screen_path)
    if beneath and not allow:
        listed = ", ".join(f"tree{tree} {vertex}" for tree, vertex in beneath)
        raise ValueError(
            f"The ground screen puts the robot beneath the orchard's ground for: {listed}. "
            "Pass --allow-beneath-ground only if that is the point of the run."
        )
    return {
        "screen": "docs/evidence/ground_screen_2026-11-25.json",
        "beneath_ground": [list(key) for key in beneath],
        "allowed": bool(allow),
    }


#: The path check of December 26 (tools/check_path_ground.py): for each modelled path, whether any part of the
#: robot goes beneath the orchard's ground on the way when nothing is beneath it at home.
PATH_GROUND = Path(__file__).resolve().parents[1] / "docs/evidence/path_ground_2026-12-26.json"
#: What the check followed (tools/check_path_ground.py through tools/known_map_planner.py): the planner's step
#: and its rotation limit per frame. A strategy with another value runs a path the check did not follow.
PATH_GROUND_STEP_M = 0.004
PATH_GROUND_MAX_ROTATION_DEG = 1.5
#: Strategy fields that leave the planner's path alone: the tracker, the scene, the jaw rules, the ToF mesh list
#: and the episode length. Any other field is taken to shape the path, so a new one is not checked until it is
#: listed here on purpose.
PATH_NEUTRAL_FIELDS = frozenset(
    {
        "name",
        "frames",
        "motion_model",
        "jaw_casts_shadow",
        "jaw_self_mask",
        "closure_hold",
        "tof_ground",
        "depth_appearance",
        "depth_appearance_arm",
        "tracker_repairs",
    }
)


def modelled_path(strategy):
    """Which of the check's two kinds of path a strategy runs: ``"straight"``, ``"planned"`` or None.

    No strategy is the straight baseline. A mirrored mount, another step, another rotation limit and every other
    standoff mode are paths the check did not model."""
    if strategy is None:
        return "straight"
    shaping = {key: value for key, value in strategy.items() if key not in PATH_NEUTRAL_FIELDS}
    if shaping == {"mode": "straight", "standoff_m": 0.0, "max_step_m": PATH_GROUND_STEP_M}:
        return "straight"
    planned = {
        "mode": "planned_pose_standoff",
        "standoff_m": shaping.get("standoff_m"),
        "max_step_m": PATH_GROUND_STEP_M,
        "max_rotation_deg": PATH_GROUND_MAX_ROTATION_DEG,
    }
    return "planned" if shaping == planned and shaping.get("standoff_m") is not None else None


def path_ground_findings(targets, strategy, path_ground=PATH_GROUND):
    """What the path check says about each target's path under this strategy: (beneath along the path, not checked).

    Both are lists of (tree, first vertex). The check models two kinds of path (``modelled_path``). A straight
    approach is looked up by its spur. A planned approach is looked up by its spur and its standoff, among the
    planned paths the check followed all the way to the target: a run cannot state the short distance three of
    them were modelled with, so those three are not the path a run would take. The check stores one planned path
    per spur and not its orientation, so the orientation is not compared. Every other path, and a spur the check
    has no row for, is not checked. "Not checked" is not "clear"."""
    document = json.loads(Path(path_ground).read_text(encoding="utf-8"))
    straight = {(int(row["tree"]), int(row["first_vertex"])): row["class"] for row in document["straight"]["rows"]}
    planned = {
        (int(row["tree"]), int(row["first_vertex"]), round(float(row["standoff_m"]), 6)): row["class"]
        for row in document["planned"]["rows"]
        if float(row.get("short_m", 0.0)) == 0.0
    }
    kind = modelled_path(strategy)
    along, unchecked = [], []
    for target in targets:
        key = (int(target["target_tree_index"]), int(target["component_first_vertex"]))
        if kind == "straight":
            found = straight.get(key)
        elif kind == "planned" and target.get("planned_final_tool_quat_wxyz") is not None:
            found = planned.get((*key, round(float(strategy["standoff_m"]), 6)))
        else:
            found = None
        if found is None:
            unchecked.append(key)
        elif found == "beneath_along_path":
            along.append(key)
    return along, unchecked


def refuse_path_beneath_ground(targets, strategy, allow, path_ground=PATH_GROUND):
    """Stop a batch with a path that takes the robot beneath the ground on the way, unless that is the point.

    The home screen (``refuse_beneath_ground``) finds a robot that starts beneath the ground. This finds one that
    starts above it and goes beneath it later. On December 26, 2026 no modelled path does, so this refuses
    nothing today. A path the check did not model is not refused: it is listed in the plan as not checked."""
    along, unchecked = path_ground_findings(targets, strategy, path_ground)
    if along and not allow:
        listed = ", ".join(f"tree{tree} {vertex}" for tree, vertex in along)
        raise ValueError(
            f"The path check takes the robot beneath the orchard's ground on the way for: {listed}. "
            "Pass --allow-beneath-ground only if that is the point of the run."
        )
    return {
        "check": "docs/evidence/path_ground_2026-12-26.json",
        "mode": (strategy or {}).get("mode", "straight"),
        "modelled_path": modelled_path(strategy),
        "beneath_along_path": [list(key) for key in along],
        "not_checked": [list(key) for key in unchecked],
        "checked": len(targets) - len(unchecked),
        "allowed": bool(allow),
        "scope": "the planner's model of the path, not recorded motion; a planned path is matched by spur and standoff",
    }


#: Room between the open, half closed and closed jaws and other wood, for each cut pose the planner kept, and the poses
#: themselves (docs/MEASUREMENT_JAW_CLEARANCE_2026-12-28.md).
JAW_ROOM = Path(__file__).resolve().parents[1] / "docs/evidence/jaw_clearance_2026-12-28.json"
PLANNED_POSES = Path(__file__).resolve().parents[1] / "docs/evidence/search_known_map_planner_2026-10-04.json"
#: Asked for on the map. With wood within 5 cm, recorded cuts had up to 11 mm less room than their plan (4 spurs).
JAW_ROOM_ASKED_MM = 15.0


def planned_jaw_room(targets, strategy, room_path=JAW_ROOM, poses_path=PLANNED_POSES):
    """``{(tree, first vertex): mm to the nearest other wood}``; ``None`` for a cut pose nobody has measured.

    The spur's own shoot is not counted: the jaws have to be close to it."""
    room = {row["target"]: row["poses"] for row in json.loads(Path(room_path).read_text(encoding="utf-8"))["spurs"]}
    plans = json.loads(Path(poses_path).read_text(encoding="utf-8"))["units"]
    found = {}
    for target in targets:
        key = (int(target["target_tree_index"]), int(target["component_first_vertex"]))
        found[key], name = None, f"tree{key[0]}_{key[1]}"
        asked = target.get("planned_final_tool_quat_wxyz")
        if (strategy or {}).get("mode") != "planned_pose_standoff" or asked is None or name not in room:
            continue
        for pose, gaps in zip(plans[name]["search"]["kept"], room[name]):
            same = (max(abs(a - sign * b) for a, b in zip(asked, pose["quat_wxyz"])) for sign in (1, -1))
            if min(same) < 1e-6:
                found[key] = min((gap for wood, gap in gaps.items() if wood != "the same shoot"), default=float("inf"))
                break
    return found


def refuse_jaws_that_do_not_fit(targets, strategy, allow, room_path=JAW_ROOM, poses_path=PLANNED_POSES):
    """Stop a batch with a planned cut pose at which the jaws would stand in other wood, unless that is the point.

    The jaws are only drawn, so no recorded run stops by itself when they go through a branch. A pose that was not
    measured is not refused: it is listed in the plan as not checked."""
    room = planned_jaw_room(targets, strategy, room_path, poses_path)
    tight = {key: mm for key, mm in room.items() if mm is not None and mm < JAW_ROOM_ASKED_MM}
    if tight and not allow:
        listed = ", ".join(f"tree{tree} {vertex} ({mm:g} mm)" for (tree, vertex), mm in tight.items())
        raise ValueError(
            f"The jaws have less than {JAW_ROOM_ASKED_MM:g} mm of room to other wood at the planned cut of: {listed}. "
            "Pass --allow-tight-jaws only if that is the point of the run."
        )
    return {
        "check": "docs/evidence/jaw_clearance_2026-12-28.json",
        "room_asked_mm": JAW_ROOM_ASKED_MM,
        "tight": [[*key, mm] for key, mm in tight.items()],
        "not_checked": [list(key) for key, mm in room.items() if mm is None],
        "allowed": bool(allow),
        "scope": "two boxes for the jaws at the planned pose on an exact map, not the pose the run will end in",
    }


#: What the planner expects of each recorded path from the corrected arm's rest pose (tools/plan_arm_repeats.py).
#: The two checks above are for the default robot, which rests about 30 mm lower.
ARM_REPEATS_PROTOCOL = "docs/EVAL_PROTOCOL_ARM_REPEATS_2026-12-28.md"
ARM_REPEATS_FORECAST = Path(__file__).resolve().parents[1] / "docs/evidence/arm_repeats_forecast_2026-12-28.json"


def forecast_for_robot(targets, strategy, robot, allow_beneath=False, forecast_path=ARM_REPEATS_FORECAST):
    """What the forecast says about each target's path under this robot, for the plan.

    It stands in for the home screen and the path check, so it refuses what they refuse: a path that takes the
    robot beneath the ground. It also refuses a path it did not follow, because nothing else has looked at it."""
    document = json.loads(Path(forecast_path).read_text(encoding="utf-8"))
    if document["robot"] != robot or document["outcome"] != "forecast":
        raise ValueError(f"{forecast_path} holds no forecast for the robot {robot!r}")
    kind = modelled_path(strategy)
    rows = []
    for target in targets:
        tree, vertex = int(target["target_tree_index"]), int(target["component_first_vertex"])
        quat = target.get("planned_final_tool_quat_wxyz") if kind == "planned" else None
        found = [
            unit
            for unit in document["units"]
            if (unit["tree"], unit["first_vertex"], unit["kind"]) == (tree, vertex, kind)
            and unit["standoff_m"] == float((strategy or {}).get("standoff_m", 0.0))
            and (
                (quat is None) == (unit["quat_wxyz"] is None)
                and all(abs(float(a) - b) < 1e-6 for a, b in zip(quat or (), unit["quat_wxyz"] or (), strict=True))
            )
        ]
        if len(found) != 1:
            raise ValueError(f"the forecast did not follow this path of tree{tree} {vertex} for {robot}")
        new = found[0]["new"]
        if new["ground"] != "clear" and not allow_beneath:
            raise ValueError(f"the forecast takes {robot} beneath the orchard's ground for tree{tree} {vertex}")
        rows.append({"layout": found[0]["layout"], "expected": new["expected"], "ground": new["ground"]})
    return {"forecast": "docs/evidence/arm_repeats_forecast_2026-12-28.json", "robot": robot, "targets": rows}


#: A way from a chosen start (tools/plan_from_start.py), and what the simulator's physics made of it on the map
#: (tools/check_ways.py). Without a registered protocol for such runs the launcher refuses them.
CHOSEN_START_PROTOCOL = "docs/EVAL_PROTOCOL_CHOSEN_START_LIVE_2027-01-02.md"
WAYS = Path(__file__).resolve().parents[1] / "docs/evidence/approach_2026-12-29.json"
WAYS_TRIED = Path(__file__).resolve().parents[1] / "docs/evidence/ways_in_physics_2026-12-30.json"


def ways_that_passed(targets, strategy, robot, ways_path=WAYS, tried_path=WAYS_TRIED):
    """The trial on the map of every way in the batch, for the plan. Raises for a way that has none or failed it.

    It stands in for the checks of a run from the home pose: the ground, the jaws' room and the path were looked at when
    the way was planned, and only for exactly this start, orientation and standoff."""
    if CHOSEN_START_PROTOCOL is None:
        raise ValueError("no protocol for a whole run from a chosen start is registered")
    if (strategy or {}).get("mode") != "planned_pose_standoff":
        raise ValueError("a run from a chosen start needs a strategy with a planned approach")
    plans = {row["target"]: row["open"] for row in json.loads(Path(ways_path).read_text(encoding="utf-8"))["rows"]}
    tried = json.loads(Path(tried_path).read_text(encoding="utf-8"))
    if tried["robot"] != robot:
        raise ValueError(f"the ways were tried with the robot {tried['robot']!r} and not with {robot!r}")
    found = []
    for target in targets:
        name = f"tree{int(target['target_tree_index'])}_{int(target['component_first_vertex'])}"
        start, way = target.get("chosen_start"), plans.get(name) or {}
        if not start:
            raise ValueError(f"{name} has no chosen start; a batch is from chosen starts or from home, not both")
        plan = way.get("plan")
        if not plan or (
            list(start["joints_rad"]) != way["joints_rad"]
            or list(target["planned_final_tool_quat_wxyz"]) != plan["quat_wxyz"]
            or float(target["planned_standoff_m"]) != plan["standoff_m"]
        ):
            raise ValueError(f"this is not the way that was planned for {name}")
        trial = [row["ends"] for row in tried["rows"] if row["target"] == name and row["start"].startswith("rehearsal")]
        if not trial or set(trial) != {"cut"}:
            raise ValueError(f"the way of {name} did not pass its trial on the map: {trial}")
        found.append({"target": name, "trial": trial})
    return {"check": "docs/evidence/ways_in_physics_2026-12-30.json", "robot": robot, "targets": found}


def _strategy_row(strategy, target):
    """The strategy as frozen in one plan row; a planned approach carries this target's own orientation."""
    row = {k: v for k, v in strategy.items() if k != "frames"}
    if strategy["mode"] == "planned_pose_standoff":
        planned = target.get("planned_final_tool_quat_wxyz")
        row["planned_tool_quat_wxyz"] = None if planned is None else [float(v) for v in planned]
        if target.get("planned_standoff_m") is not None:
            row["standoff_m"] = float(target["planned_standoff_m"])
    return row


def experiment_plan(targets=None, daylight="source", photometric_normalization="raw", strategy=None, robot=None):
    """Build the frozen plan. Without targets this is the original lighting pilot.

    ``robot`` is ``{"name", "asset_id"}`` of a robot other than the default; a plan without one says nothing."""
    base = {
        "schema_version": 1,
        "max_concurrent_gpus": 1,
        "frames": 200,
        "fps": 10,
        "render_samples": 64,
        "overview_width": 1280,
    }
    if strategy is not None:
        if targets is None:
            raise ValueError("A strategy sweep needs a registered target file")
        if strategy not in STRATEGIES:
            raise ValueError(f"Unknown strategy {strategy!r}; registered: {sorted(STRATEGIES)}")
        base["frames"] = STRATEGIES[strategy]["frames"]
    if robot is not None and (targets is None or strategy is None):
        raise ValueError("A run with another robot needs a registered target file and a strategy")
    if targets is None:
        return {
            **base,
            "scope": "Paired one-target lighting pilot; not a population success-rate estimate.",
            "maximum_gpu_minutes": 150,
            "runs": [
                {"index": index, "daylight": light, "photometric_normalization": mode}
                for index, (light, mode) in enumerate(
                    (light, mode) for light in ("source", "morning", "evening") for mode in ("raw", "clahe")
                )
            ],
        }

    runs = [
        {
            "index": index,
            "daylight": daylight,
            "photometric_normalization": photometric_normalization,
            "target_tree_index": int(target["target_tree_index"]),
            "component_first_vertex": int(target["component_first_vertex"]),
            **({"strategy": _strategy_row(STRATEGIES[strategy], target)} if strategy is not None else {}),
            **({"robot": dict(robot)} if robot is not None else {}),
            **({"chosen_start": dict(target["chosen_start"])} if target.get("chosen_start") else {}),
        }
        for index, target in enumerate(targets)
    ]
    if not runs:
        raise ValueError("A target sweep requires at least one registered target")
    seen = {(run["target_tree_index"], run["component_first_vertex"]) for run in runs}
    if len(seen) != len(runs):
        raise ValueError("Registered targets must be unique; a repeated spur would bias the rate")
    return {
        **base,
        "scope": (
            "Pre-registered target sweep for a task success rate over spur geometry, axis "
            "orientation and local occlusion at a canonicalized approach pose. Not a field "
            "success rate and not a reachability study."
        ),
        "protocol": CHOSEN_START_PROTOCOL
        if CHOSEN_START_PROTOCOL and any("chosen_start" in run for run in runs)
        else ARM_REPEATS_PROTOCOL
        if robot is not None
        else "docs/EVAL_PROTOCOL_2026-09-23.md"
        if strategy is None
        else STRATEGY_PROTOCOLS.get(strategy, "docs/EVAL_PROTOCOL_STRATEGIES_2026-09-23.md"),
        "strategy": None if strategy is None else STRATEGIES[strategy],
        "maximum_gpu_minutes": MINUTES_PER_TRIAL * len(runs) * (base["frames"] // 200),
        "runs": runs,
    }


def add_recording_options(plan, end_after_final_frames=None, time_sections=False):
    """State in the plan how its recordings end and whether they time their frames. They apply to every row."""
    if end_after_final_frames is not None:
        if not isinstance(end_after_final_frames, int) or not 1 <= end_after_final_frames <= plan["frames"]:
            raise ValueError("end_after_final_frames must be a number of frames within the plan's length")
        plan["end_after_final_frames"] = end_after_final_frames
    if time_sections:
        plan["time_sections"] = True
    return plan


def unpresentable_targets(targets, manifest, max_radius_m=0.012):
    """Targets the renderer would refuse by construction, before recording anything.

    Until September 26 the renderer accepted only listed tree1 candidates; it now
    resolves any component of tree0 or tree1 from the hash-verified export. What
    it still refuses by construction is a tree index outside the two-tree export,
    or a registered radius beyond the demo jaw geometry. ``manifest`` is kept in
    the signature for the export it is checked against.
    """
    del manifest
    return [
        target
        for target in targets
        if int(target["target_tree_index"]) not in (0, 1) or float(target.get("max_radius_m", 0.0)) > max_radius_m
    ]


DEFAULT_EXPORT_MANIFEST = (
    Path(__file__).resolve().parents[1] / "artifacts/blender_scene/orchard_two_trees_v1/manifest.json"
)


def load_targets(path, manifest_path=DEFAULT_EXPORT_MANIFEST):
    """Read a pre-registered target register and keep its provenance in the plan."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    targets = document["targets"]
    if len(targets) != int(document["target_count"]):
        raise ValueError("Target register disagrees with its own target_count")
    if manifest_path is not None and Path(manifest_path).is_file():
        refused = unpresentable_targets(targets, json.loads(Path(manifest_path).read_text(encoding="utf-8")))
        if refused:
            vertexes = ", ".join(str(item["component_first_vertex"]) for item in refused)
            raise ValueError(
                f"{len(refused)} registered targets are outside the two-tree export or the jaw geometry and would be "
                f"refused by the renderer before recording: {vertexes}"
            )
    return targets, {
        "targets_file": str(path),
        "targets_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "selection_rule": document.get("selection_rule"),
        "seed": document.get("seed"),
    }


def submission_environment(environment):
    # Interactive allocation, old experiment, and sbatch option variables must
    # not become implicit job dependencies, resource requests or tracker modes.
    return {
        key: value
        for key, value in environment.items()
        if not key.startswith(("SLURM_", "SLURMD_", "SBATCH_", "PRUNING_"))
    }


def _git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def freeze_source(root, destination, revision):
    """Archive committed files only, retaining modes and recording each digest."""
    archive = _git(root, "archive", "--format=tar", revision)
    destination.mkdir()
    hashes = {}
    with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
        for item in bundle:
            relative = Path(item.name)
            if relative.is_absolute() or ".." in relative.parts or not (item.isfile() or item.isdir()):
                raise ValueError(f"Unsupported source archive member: {item.name}")
            path = destination / relative
            if item.isdir():
                path.mkdir(parents=True, exist_ok=True)
                continue
            data = bundle.extractfile(item).read()
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)
            path.chmod(item.mode & 0o777)
            hashes[item.name] = hashlib.sha256(data).hexdigest()
    # Assets remain external and are independently checked by the existing
    # pinned-stack/robot preflight and scene exporter provenance.
    for relative in ("artifacts", "third_party/src"):
        source = root / relative
        if source.exists():
            (destination / relative).symlink_to(source.resolve(), target_is_directory=True)
    return hashes


def dependency_option(after):
    """Queue behind an earlier batch so the declared one-GPU-at-a-time limit holds.

    This constrains only the job being submitted. It never edits, holds, releases
    or requeues the job it waits on. ``afterany`` is deliberate: a failed earlier
    batch must still release this one, so its failures stay visible instead of
    leaving a batch stuck pending forever.
    """
    if after is None:
        return []
    if not re.fullmatch(r"[0-9]+", str(after)):
        raise ValueError("--after takes a numeric Slurm job id")
    return ["--dependency", f"afterany:{after}"]


def queue_batch(
    root,
    batch_id,
    targets=None,
    target_provenance=None,
    daylight="source",
    normalization="raw",
    after=None,
    strategy=None,
    share_used_bytes=None,
    share_du_file=None,
    placement=None,
    robot=None,
    recording=None,
):
    root = root.resolve()
    extra_options = placement_options(placement)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", batch_id):
        raise ValueError("batch-id must be a short letters/digits/underscore/dash identifier")
    if _git(root, "diff", "HEAD", "--name-only").strip():
        raise ValueError("Commit tracked changes before freezing experiments; untracked work is preserved")
    revision = _git(root, "rev-parse", "HEAD").decode().strip()
    plan = add_recording_options(
        experiment_plan(targets, daylight, normalization, strategy, robot), **(recording or {})
    )
    if target_provenance:
        plan["target_register"] = target_provenance
    plan["code_revision"] = revision
    plan["created_utc"] = datetime.now(timezone.utc).isoformat()
    if placement is not None:
        plan["placement"] = dict(placement)
        if placement.get("minutes_per_task") is not None:
            plan["maximum_gpu_minutes"] = placement["minutes_per_task"] * len(plan["runs"])
    env = submission_environment(os.environ)
    # Abort before submission if the queue cannot be observed. This never
    # changes priorities, dependencies, running allocations or pending jobs.
    queue_before = subprocess.check_output(
        ["squeue", "--user", os.environ["USER"], "--noheader", "--format=%i|%j|%T|%R"],
        env=env,
        timeout=30,
    ).decode()
    batch = root / "artifacts/vision_robustness" / batch_id
    batch.mkdir(parents=True, exist_ok=False)
    (batch / "logs").mkdir()
    hashes = freeze_source(root, batch / "code", revision)
    for name in ("hpc/slurm/vision_robustness.sbatch", "tools/run_vision_experiment.py"):
        if name not in hashes:
            raise ValueError(f"Required runner is not committed: {name}")
    plan["source_sha256"] = hashes
    plan["external_assets_sha256"] = inventory_assets(batch / "code", *([robot["name"]] if robot else []))
    (batch / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    (batch / "queue_before.txt").write_text(queue_before)
    vision_storage_preflight(batch, plan, share_used_bytes, share_du_file)
    # The array size follows the frozen plan rather than the sbatch directive, so a
    # sweep can never launch more or fewer tasks than it registered. Concurrency
    # stays at one GPU.
    command = [
        "sbatch",
        "--parsable",
        "--array",
        f"0-{len(plan['runs']) - 1}%1",
        "--time",
        trial_time_limit(plan),
        # Later options win: a registered placement overrides the directives and the default time above.
        *extra_options,
        *dependency_option(after),
        "--chdir",
        str(batch / "code"),
        "--output",
        str(batch / "logs/%x-%A_%a.out"),
        "--error",
        str(batch / "logs/%x-%A_%a.out"),
        str(batch / "code/hpc/slurm/vision_robustness.sbatch"),
        str(batch),
    ]
    # Record intent before the only scheduler mutation. Never automatically
    # retry a submission: a client error can occur after Slurm accepts a job.
    (batch / "submission_intent.json").write_text(json.dumps(command, indent=2) + "\n")
    result = subprocess.run(command, env=env, text=True, capture_output=True, timeout=60, check=False)
    receipt = {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
    (batch / "submission_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    if result.returncode:
        raise RuntimeError(f"sbatch failed; inspect {batch}/submission_receipt.json before any retry")
    job_id = result.stdout.strip().split(";")[0]
    if not job_id.isdigit():
        raise RuntimeError(f"Unrecognized sbatch receipt; inspect {batch}; do not resubmit blindly")
    # Return the plan that was actually frozen and submitted, not a fresh one.
    return {"array_job_id": job_id, "batch_dir": str(batch), "code_revision": revision, **plan}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--batch-id", default="lighting-20260919")
    parser.add_argument("--submit", action="store_true", help="Submit once; the default only prints the plan")
    parser.add_argument("--targets-file", type=Path, help="Pre-registered target register; omit for the lighting pilot")
    parser.add_argument("--daylight", default="source", help="Daylight preset for a target sweep")
    parser.add_argument("--photometric-normalization", default="raw", help="Tracker preprocessing for a target sweep")
    parser.add_argument("--after", help="Queue behind this Slurm job id; that job is never modified")
    parser.add_argument("--strategy", choices=sorted(STRATEGIES), help="Labelled approach strategy for a target sweep")
    parser.add_argument("--robot", help="A robot of the configuration's other_robots; omit for the default robot")
    parser.add_argument("--share-used-bytes", type=int, help="Measured du of the user's share, in bytes")
    parser.add_argument("--share-du-file", type=Path, help="File holding 'du -sx -B1' output for the share")
    parser.add_argument("--partition", help="Override the script's partition, e.g. gpu,ampere")
    parser.add_argument("--constraint", help="Override the script's feature constraint, e.g. 'a40|rtx8000'")
    parser.add_argument("--minutes-per-task", type=int, help="Override the per-task time limit")
    parser.add_argument(
        "--end-after-final", type=int, help="End a recording this many frames after its run stopped or came home"
    )
    parser.add_argument("--time-sections", action="store_true", help="Record how long each part of a frame took")
    parser.add_argument(
        "--allow-beneath-ground",
        action="store_true",
        help="Run a target that the ground screen or the path check puts beneath the ground; refused otherwise",
    )
    parser.add_argument(
        "--allow-tight-jaws",
        action="store_true",
        help="Run a planned cut at which the jaws have too little room to other wood; refused otherwise",
    )
    args = parser.parse_args()
    placement = None
    if args.partition or args.constraint or args.minutes_per_task:
        placement = {
            "partition": args.partition,
            "constraint": args.constraint,
            "minutes_per_task": args.minutes_per_task,
        }

    recording = {"end_after_final_frames": args.end_after_final, "time_sections": args.time_sections}
    robot = None
    if args.robot is not None:
        robot = {"name": args.robot, "asset_id": named_robot(args.root, args.robot)["asset_id"]}
    targets, provenance = (None, None)
    if args.targets_file is not None:
        targets, provenance = load_targets(args.targets_file)
        strategy = STRATEGIES.get(args.strategy) if args.strategy else None
        chosen = any(target.get("chosen_start") for target in targets)
        if chosen:
            provenance["ways_tried"] = ways_that_passed(targets, strategy, args.robot)
        elif robot is not None:
            provenance["robot_forecast"] = forecast_for_robot(targets, strategy, args.robot, args.allow_beneath_ground)
        else:
            provenance["ground_screen"] = refuse_beneath_ground(targets, args.allow_beneath_ground)
            provenance["path_ground"] = refuse_path_beneath_ground(targets, strategy, args.allow_beneath_ground)
        if not chosen:
            provenance["jaw_room"] = refuse_jaws_that_do_not_fit(targets, strategy, args.allow_tight_jaws)

    if args.submit:
        result = queue_batch(
            args.root,
            args.batch_id,
            targets,
            provenance,
            args.daylight,
            args.photometric_normalization,
            args.after,
            args.strategy,
            share_used_bytes=args.share_used_bytes,
            share_du_file=args.share_du_file,
            placement=placement,
            robot=robot,
            recording=recording,
        )
    else:
        result = experiment_plan(targets, args.daylight, args.photometric_normalization, args.strategy, robot)
        add_recording_options(result, **recording)
        if placement is not None:
            result["placement"] = placement
            result["sbatch_placement_options"] = placement_options(placement)
        if provenance:
            result["target_register"] = provenance
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
