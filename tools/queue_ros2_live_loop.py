#!/usr/bin/env python3
"""Freeze and submit ROS 2 live-loop trials: a CPU workspace build, then one GPU task per run.

Each run is the known target, ``tree1_SPUR_component_14944`` under the source
daylight with the unchanged baseline controller (straight approach, 4 mm steps,
no labelled arms), driven through ROS 2: Isaac Sim publishes sensors, the
controller and the C++ safety gate run as ROS 2 nodes, and the arm moves only on
the gated command. A row's ``delay_steps`` is the modelled message delay, in
1/60 s control steps of simulated time (0, 2, 4, 6 = 0, 33, 67, 100 ms). A
``panel`` row also runs the Qt/QML operator panel, which clicks its own Hold
button after ``operator_hold_after_cycles`` gate decisions.

The ``jaw_reading`` designs are different rows: each names its own spur, records
with the ground relief in the ToF mesh list (the recorder's default since
December 16, 2026), and turns on the simulated jaw-range sensor and the gate's
jaw reading at a stated centre limit.

Without ``--submit`` this prints the plan and changes nothing. Submission
follows tools/queue_vision_robustness.py: committed files only, a storage
preflight, the intent written before the one scheduler call, no retries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from queue_vision_robustness import (  # noqa: E402
    _git,
    freeze_source,
    submission_environment,
    vision_storage_preflight,
)
from vision_experiment_assets import inventory_assets  # noqa: E402

#: The known target: five of five in-process passes (17/17) under exactly this condition.
KNOWN_TARGET = {
    "daylight": "source",
    "photometric_normalization": "raw",
    "target_tree_index": 1,
    "component_first_vertex": 14944,
    "strategy": {"name": "baseline", "mode": "straight", "standoff_m": 0.0, "max_step_m": 0.004},
}
CONTROL_STEP_S = 1.0 / 60.0
DESIGNS = {
    # Exploratory: does one live ROS 2 run work end to end? Not part of the registered result.
    "smoke": [(0, None)],
    # Registered (docs/EVAL_PROTOCOL_ROS2_LIVE_LOOP_2026-11-05.md): three repeats of four delays,
    # interleaved so no delay runs on a different day or queue position than the others, then the panel.
    "delay_sweep": [(delay, None) for _ in range(3) for delay in (0, 2, 4, 6)] + [(0, 60)],
    # Registered (docs/EVAL_PROTOCOL_DELAY_EPISODE_2026-11-25.md): the two delays that failed on November 5,
    # three repeats each, interleaved, with a 30 s episode instead of 20 s. Nothing else changes.
    "long_episode": [(delay, None) for _ in range(3) for delay in (4, 6)],
}
#: The straight baseline with the ground relief in the ToF mesh list, as the December 16 fresh closures ran.
BASELINE_GROUND = {
    "name": "baseline_ground",
    "mode": "straight",
    "standoff_m": 0.0,
    "max_step_m": 0.004,
    "tof_ground": True,
}
#: The gate's centre limit for the jaw reading, stated in every row that turns it on (8 mm since December 16).
JAW_READING = {"centre_max_mm": 8.0}
#: Rows that turn on the simulated jaw-range sensor: (tree, spur). Zero modelled delay, no panel.
JAW_READING_DESIGNS = {
    # Unscored: one spur that is in no registered row, to show the sensor, the relay and the gate run end to end.
    "jaw_reading_smoke": [(1, 14884)],
    # Registered (docs/EVAL_PROTOCOL_JAW_READING_LIVE_2026-12-26.md): a spur every recorded reading keeps, and
    # one whose recorded closures are all refused because a neighbour is between the jaws.
    "jaw_reading": [(1, 14944), (0, 8235)],
}
#: The arm side's wait for the gate's answer to a bundle, stated in every row below (wall-clock seconds; the
#: recorder's default since December 26, hpc/inner/ros2_loop_bridge.py). A row that states it pins it.
ANSWER_WAIT_S = 30.0
#: The per-sensor ToF rule's limit in a row that turns it on: the pooled rule's limit, as in the harness.
TOF_SENSOR_MISSING_FRAMES = 4
#: A gate-kill row kills the gate once it has logged this many decisions: the first bundle and frames 0 to 38.
#: In every stored live run of these two spurs the tool is then mid-approach, moving about 3.9 mm a frame.
GATE_KILL_AFTER_DECISIONS = 40
#: Rows that change one thing in a jaw-reading row: (tree, spur, the ros2_loop fields added).
LIVE_OPTION_DESIGNS = {
    # Unscored: 14884 is in no registered row. One row per option, so one batch shows both wirings end to end.
    "live_options_smoke": [
        (1, 14884, {"tof_sensor_missing_frames": TOF_SENSOR_MISSING_FRAMES}),
        (1, 14884, {"gate_kill_after_decisions": GATE_KILL_AFTER_DECISIONS}),
    ],
    # Registered (docs/EVAL_PROTOCOL_TOF_PER_SENSOR_LIVE_2026-12-26.md): the December 26 row on 14944 with the
    # gate's per-sensor ToF rule on.
    "tof_per_sensor": [(1, 14944, {"tof_sensor_missing_frames": TOF_SENSOR_MISSING_FRAMES})],
    # Registered (docs/EVAL_PROTOCOL_GATE_KILL_LIVE_2026-12-26.md): the same row with the gate killed mid-approach.
    "gate_kill": [(1, 14944, {"gate_kill_after_decisions": GATE_KILL_AFTER_DECISIONS})],
}
PROTOCOL = "docs/EVAL_PROTOCOL_ROS2_LIVE_LOOP_2026-11-05.md"
#: Per-design episode length (frames at 10 fps), task time limit and protocol; other designs use the defaults.
DESIGN_SETTINGS = {
    # A40 only, like long_episode: the one RTX 8000 timing on record for a 200-frame run is 27 minutes in process,
    # and a registered run that hits its 35-minute limit cannot be quietly repeated.
    "jaw_reading_smoke": {"constraint": "a40"},
    "jaw_reading": {"constraint": "a40", "protocol": "docs/EVAL_PROTOCOL_JAW_READING_LIVE_2026-12-26.md"},
    "live_options_smoke": {"constraint": "a40"},
    "tof_per_sensor": {"constraint": "a40", "protocol": "docs/EVAL_PROTOCOL_TOF_PER_SENSOR_LIVE_2026-12-26.md"},
    "gate_kill": {"constraint": "a40", "protocol": "docs/EVAL_PROTOCOL_GATE_KILL_LIVE_2026-12-26.md"},
    "long_episode": {
        "frames": 300,
        "minutes_per_task": 40,
        # All November 5 runs ran on A40 nodes; an RTX 8000 renders about 1.8x slower and would not fit 40 min.
        "constraint": "a40",
        "protocol": "docs/EVAL_PROTOCOL_DELAY_EPISODE_2026-11-25.md",
    },
}
REQUIRED = (
    "hpc/slurm/ros2_live_loop.sbatch",
    "hpc/slurm/ros2_ws_build.sbatch",
    "hpc/inner/ros2_loop_bridge.py",
    "tools/run_vision_experiment.py",
    "ros2/pruning_sil/pruning_sil/live_bringup.py",
    "ros2/pruning_sil/pruning_sil/live_controller.py",
    "ros2/pruning_sil/pruning_sil/jaw_range_relay.py",
    "ros2/pruning_sil_cpp/src/safety_gate_node.cpp",
    "source/isaaclab_pruning/isaaclab_pruning/sensors/jaw_range_sensor.py",
)
DEFAULT_IMAGE = "/nfs/hpc/share/sanchej7/containers/pruning_sil_humble_qt.sif"
MINUTES_PER_TASK = 35
FRAMES = 200
PROJECT_ID = "30762"


def design_settings(design):
    """Episode length, task time limit and protocol for a design."""
    settings = {
        "frames": FRAMES,
        "minutes_per_task": MINUTES_PER_TASK,
        "constraint": "a40|rtx8000",
        "protocol": PROTOCOL,
    }
    settings.update(DESIGN_SETTINGS.get(design, {}))
    if design in ("smoke", "jaw_reading_smoke", "live_options_smoke"):
        settings["protocol"] = "exploratory smoke run; not part of the registered result"
    return settings


def jaw_reading_runs(design):
    """The rows of a jaw-reading design: one named spur each, ground relief on, the reading on, no delay.

    A live-option design is the same row with one thing added, and it states the answer wait."""
    rows = [(tree, vertex, {}) for tree, vertex in JAW_READING_DESIGNS.get(design, [])]
    rows += [
        (tree, vertex, {"answer_wait_s": ANSWER_WAIT_S, **extra})
        for tree, vertex, extra in LIVE_OPTION_DESIGNS.get(design, [])
    ]
    runs = []
    for index, (tree, vertex, extra) in enumerate(rows):
        runs.append(
            {
                "index": index,
                "daylight": KNOWN_TARGET["daylight"],
                "photometric_normalization": KNOWN_TARGET["photometric_normalization"],
                "target_tree_index": tree,
                "component_first_vertex": vertex,
                "strategy": dict(BASELINE_GROUND),
                "ros2_loop": {
                    "delay_steps": 0,
                    "delay_ms": 0.0,
                    "operator_hold_after_cycles": None,
                    "jaw_reading": dict(JAW_READING),
                    **extra,
                },
            }
        )
    return runs


def experiment_plan(design):
    named_spur = design in JAW_READING_DESIGNS or design in LIVE_OPTION_DESIGNS
    if design not in DESIGNS and not named_spur:
        known = sorted([*DESIGNS, *JAW_READING_DESIGNS, *LIVE_OPTION_DESIGNS])
        raise ValueError(f"Unknown design {design!r}; registered: {known}")
    runs = jaw_reading_runs(design) if named_spur else []
    for index, (delay, hold_after) in enumerate(DESIGNS.get(design, [])):
        runs.append(
            {
                "index": index,
                **json.loads(json.dumps(KNOWN_TARGET)),
                "ros2_loop": {
                    "delay_steps": delay,
                    "delay_ms": round(delay * CONTROL_STEP_S * 1000.0, 1),
                    "operator_hold_after_cycles": hold_after,
                },
            }
        )
    settings = design_settings(design)
    return {
        "schema_version": 1,
        "design": design,
        "max_concurrent_gpus": 1,
        "frames": settings["frames"],
        "fps": 10,
        "render_samples": 64,
        "overview_width": 1280,
        "scope": (
            "Named spurs driven through a live ROS 2 loop in Isaac Sim with a simulated jaw-range sensor feeding "
            "the safety gate's jaw reading. Simulation only; the sensor is ideal geometry, not hardware."
            if named_spur
            else "The known target driven through a live ROS 2 loop in Isaac Sim, with modelled message delay. "
            "Simulation only; one target and one light; not a hardware or latency-guarantee result."
        ),
        "protocol": settings["protocol"],
        "maximum_gpu_minutes": settings["minutes_per_task"] * len(runs),
        "runs": runs,
    }


def share_used_bytes():
    """Project usage from the Lustre project quota (the share's real accounting)."""
    output = subprocess.check_output(["lfs", "quota", "-p", PROJECT_ID, "/nfs/hpc/share"], text=True, timeout=60)
    for line in output.splitlines():
        fields = line.split()
        if fields and fields[0] == "/nfs/hpc/share":
            return int(fields[1].rstrip("*")) * 1024
    raise RuntimeError(f"Could not read project usage:\n{output}")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def queue(root, batch_id, design, image, after=None, submit=False):
    root = root.resolve()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", batch_id):
        raise ValueError("batch-id must be a short letters/digits/underscore/dash identifier")
    plan = experiment_plan(design)
    plan["sil_image"] = str(image)
    minutes, constraint = design_settings(design)["minutes_per_task"], design_settings(design)["constraint"]
    plan["placement"] = {"partition": "gpu,ampere", "constraint": constraint, "minutes_per_task": minutes}
    if not submit:
        print(json.dumps(plan, indent=2))
        return None
    if _git(root, "diff", "HEAD", "--name-only").strip():
        raise ValueError("Commit tracked changes before freezing experiments; untracked work is preserved")
    revision = _git(root, "rev-parse", "HEAD").decode().strip()
    plan["code_revision"] = revision
    plan["created_utc"] = datetime.now(timezone.utc).isoformat()
    plan["sil_image_sha256"] = sha256(image)
    env = submission_environment(os.environ)
    queue_before = subprocess.check_output(
        ["squeue", "--user", os.environ["USER"], "--noheader", "--format=%i|%j|%T|%R"], env=env, timeout=30
    ).decode()
    batch = root / "artifacts/vision_robustness" / batch_id
    batch.mkdir(parents=True, exist_ok=False)
    (batch / "logs").mkdir()
    hashes = freeze_source(root, batch / "code", revision)
    for name in REQUIRED:
        if name not in hashes:
            raise ValueError(f"Required file is not committed: {name}")
    plan["source_sha256"] = hashes
    plan["external_assets_sha256"] = inventory_assets(batch / "code")
    (batch / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    (batch / "queue_before.txt").write_text(queue_before)
    vision_storage_preflight(batch, plan, share_used_bytes())

    build = [
        "sbatch", "--parsable", "--chdir", str(batch / "code"),
        "--output", str(batch / "logs/%x-%j.out"), "--error", str(batch / "logs/%x-%j.out"),
        *(["--dependency", f"afterany:{after}"] if after else []),
        str(batch / "code/hpc/slurm/ros2_ws_build.sbatch"), str(batch),
    ]  # fmt: skip
    intent = {"build": build, "trials": "submitted after the build is accepted, with --dependency afterok:<build>"}
    (batch / "submission_intent.json").write_text(json.dumps(intent, indent=2) + "\n")
    result = subprocess.run(build, env=env, text=True, capture_output=True, timeout=60, check=False)
    receipt = {"build": {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}}
    (batch / "submission_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    build_id = result.stdout.strip().split(";")[0]
    if result.returncode or not build_id.isdigit():
        raise RuntimeError(f"Build submission failed; inspect {batch}/submission_receipt.json before any retry")
    trials = [
        "sbatch", "--parsable", "--array", f"0-{len(plan['runs']) - 1}%1",
        "--time", f"00:{minutes:02d}:00", "--partition", "gpu,ampere", "--constraint", constraint,
        "--dependency", f"afterok:{build_id}", "--chdir", str(batch / "code"),
        "--output", str(batch / "logs/%x-%A_%a.out"), "--error", str(batch / "logs/%x-%A_%a.out"),
        str(batch / "code/hpc/slurm/ros2_live_loop.sbatch"), str(batch),
    ]  # fmt: skip
    intent["trials"] = trials
    (batch / "submission_intent.json").write_text(json.dumps(intent, indent=2) + "\n")
    result = subprocess.run(trials, env=env, text=True, capture_output=True, timeout=60, check=False)
    receipt["trials"] = {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
    (batch / "submission_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    array_id = result.stdout.strip().split(";")[0]
    if result.returncode or not array_id.isdigit():
        raise RuntimeError(f"Trial submission failed; inspect {batch}/submission_receipt.json before any retry")
    return {"batch_dir": str(batch), "build_job_id": build_id, "array_job_id": array_id, "code_revision": revision}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--batch-id", required=True)
    parser.add_argument(
        "--design", choices=sorted([*DESIGNS, *JAW_READING_DESIGNS, *LIVE_OPTION_DESIGNS]), required=True
    )
    parser.add_argument("--image", type=Path, default=Path(DEFAULT_IMAGE))
    parser.add_argument("--after", help="Start the build only after this job ends (afterany); it is never modified")
    parser.add_argument("--submit", action="store_true", help="Freeze and submit; the default only prints the plan")
    args = parser.parse_args()
    result = queue(args.root, args.batch_id, args.design, args.image, args.after, args.submit)
    if result:
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
