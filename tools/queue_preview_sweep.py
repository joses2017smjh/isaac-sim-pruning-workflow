#!/usr/bin/env python3
"""Plan or submit one frozen preview sweep: one allocation, one recorder process per spur, nothing graded.

The plan is an ordinary target-sweep plan whose every row carries ``preview_only``. It is submitted as ONE job
with one time limit, never as an array: an array would reserve the limit once per spur. The loop inside the
job (tools/run_preview_sweep.py) decides how many spurs fit. The default only prints the plan.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import queue_vision_robustness as sweep_tool
from research_storage import assess
from vision_experiment_assets import inventory_assets, named_robot

#: The allocation of the first two sweeps, in minutes. It is a sweep's whole budget and is not an option: a register
#: is run under the note and the minutes its own sweep was approved for (``rules_for``).
JOB_MINUTES = 35
#: The unchanged straight approach with the ground stated: the fixed camera mount most earlier previews used.
STRATEGY = "baseline_ground"
NOTE = "docs/MEASUREMENT_PREVIEW_SWEEP_2026-12-26.md"
#: The note of a sweep whose register continues an earlier one and carries the home check per spur.
SECOND_NOTE = "docs/MEASUREMENT_PREVIEW_SWEEP_2_2026-12-27.md"
#: The third sweep: the spurs left that are clear and visible in the model. Approved at 30 minutes.
THIRD_NOTE = "docs/MEASUREMENT_PREVIEW_SWEEP_3_2026-12-27.md"
THIRD_MINUTES = 30
#: Starts chosen from a map, for spurs the home pose cannot start. Approved at 30 minutes on December 29, 2026.
CHOSEN_STARTS_PROTOCOL = "docs/EVAL_PROTOCOL_START_PREVIEW_2026-12-29.md"
CHOSEN_STARTS_MINUTES = 30
#: The start of a repeat on the corrected arm, where the start alone decides the result.
ARM_REPEATS_MINUTES = 10
#: Worst case per spur: the fallback's 30 frames at the 2.2 MB a frame of a 200-frame run, rounded up.
BYTES_PER_SPUR = 80 * 1024 * 1024
REQUIRED = (
    "hpc/slurm/preview_sweep.sbatch",
    "hpc/inner/preview_sweep.sh",
    "tools/run_preview_sweep.py",
    "tools/run_vision_experiment.py",
)


def rules_for(register):
    """``(note, minutes)`` a register's sweep runs under."""
    if register.get("robot"):
        return sweep_tool.ARM_REPEATS_PROTOCOL, ARM_REPEATS_MINUTES
    if register.get("chosen_starts"):
        return CHOSEN_STARTS_PROTOCOL, CHOSEN_STARTS_MINUTES
    if register.get("sweep") == 3:
        return THIRD_NOTE, THIRD_MINUTES
    return (SECOND_NOTE if "continues" in register else NOTE), JOB_MINUTES


def preview_plan(targets, note=NOTE, minutes=JOB_MINUTES, robot=None):
    """The frozen plan: the straight approach's rows, each marked preview-only, and the sweep's own rules."""
    plan = sweep_tool.experiment_plan(targets, "source", "raw", STRATEGY, robot)
    for run, target in zip(plan["runs"], targets, strict=True):
        run["preview_only"] = True
        # A register that says where a spur is in its list, and what the known-map planner's home-pose
        # clearance expects of the start-up check, has both written into the plan before the job.
        for key in ("list_part", "home_check", "chosen_start", "expected", "smoke"):
            if key in target:
                run[key] = target[key]
    if any("chosen_start" in target for target in targets):
        plan.update(
            scope="Previews from starts chosen from a map (Part B of the protocol): the start pose only, nothing "
            "commanded. A smoke row is never scored, and one that is not where the plan says stops the job.",
            protocol=note,
            maximum_gpu_minutes=minutes,
            preview_sweep={"one_allocation_minutes": minutes, "array": False, "resubmitted": "never"},
        )
        return plan
    scope = (
        "Starts on another robot than the default one, for a protocol's repeats: the start pose only, nothing "
        "commanded. A row marked smoke is never scored. Not a success rate, and no network is trained or tested on it."
    )
    plan.update(
        scope=scope
        if robot
        else (
            "Preview sweep of never-recorded spurs: the start pose only, one preview per spur, as many as fit in "
            "one allocation. A measurement of cost per spur and of how many previews are usable. Not graded, not "
            "a success rate, and no network is trained or tested on it here."
        ),
        protocol=note,
        maximum_gpu_minutes=minutes,
        preview_sweep={
            "one_allocation_minutes": minutes,
            "array": False,
            "resubmitted": "never",
            "usable": (
                "the two preview files exist, the recorder wrote the seed pixel, the recorder found the seed "
                "visible, and the pixel is at least 8 px inside the image: tools/build_branch_finder_index.py's "
                "own test of a preview"
            ),
        },
    )
    return plan


def queue_sweep(
    root,
    batch_id,
    targets,
    provenance,
    share_used_bytes,
    after=None,
    placement=None,
    note=NOTE,
    minutes=JOB_MINUTES,
    robot=None,
):
    root = Path(root).resolve()
    if placement is not None and placement.get("minutes_per_task") is not None:
        raise ValueError(f"a preview sweep is one {minutes}-minute allocation; its time limit is not an option")
    extra_options = sweep_tool.placement_options(placement)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", batch_id):
        raise ValueError("batch-id must be a short letters/digits/underscore/dash identifier")
    if sweep_tool._git(root, "diff", "HEAD", "--name-only").strip():
        raise ValueError("Commit tracked changes before freezing experiments; untracked work is preserved")
    revision = sweep_tool._git(root, "rev-parse", "HEAD").decode().strip()
    plan = preview_plan(targets, note, minutes, robot)
    plan["target_register"] = provenance
    plan["code_revision"] = revision
    plan["created_utc"] = datetime.now(timezone.utc).isoformat()
    if placement is not None:
        plan["placement"] = dict(placement)
    env = sweep_tool.submission_environment(os.environ)
    queue_before = subprocess.check_output(
        ["squeue", "--user", os.environ["USER"], "--noheader", "--format=%i|%j|%T|%R"], env=env, timeout=30
    ).decode()
    batch = root / "artifacts/preview_sweep" / batch_id
    batch.mkdir(parents=True, exist_ok=False)
    (batch / "logs").mkdir()
    hashes = sweep_tool.freeze_source(root, batch / "code", revision)
    for name in REQUIRED:
        if name not in hashes:
            raise ValueError(f"Required file is not committed: {name}")
    plan["source_sha256"] = hashes
    plan["external_assets_sha256"] = inventory_assets(batch / "code", *([robot["name"]] if robot else []))
    (batch / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    (batch / "queue_before.txt").write_text(queue_before)
    storage = {
        "schema_version": 1,
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "share_used_bytes": int(share_used_bytes),
        "estimated_output_bytes": len(plan["runs"]) * BYTES_PER_SPUR,
        "projection": assess(int(share_used_bytes), len(plan["runs"]) * BYTES_PER_SPUR),
    }
    storage["ok"] = bool(storage["projection"]["ok"])
    (batch / "storage_preflight.json").write_text(json.dumps(storage, indent=2) + "\n")
    if not storage["ok"]:
        raise RuntimeError("Storage preflight did not pass; nothing was submitted")
    # One job. No --array: the loop inside the allocation decides how many spurs fit.
    command = [
        "sbatch",
        "--parsable",
        "--time",
        f"00:{minutes:02d}:00",
        *extra_options,
        *sweep_tool.dependency_option(after),
        "--chdir",
        str(batch / "code"),
        "--output",
        str(batch / "logs/%x-%j.out"),
        "--error",
        str(batch / "logs/%x-%j.out"),
        str(batch / "code/hpc/slurm/preview_sweep.sbatch"),
        str(batch),
        str(minutes),
    ]
    # Record intent before the only scheduler mutation, and never retry: a client error can follow acceptance.
    (batch / "submission_intent.json").write_text(json.dumps(command, indent=2) + "\n")
    result = subprocess.run(command, env=env, text=True, capture_output=True, timeout=60, check=False)
    receipt = {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
    (batch / "submission_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    if result.returncode:
        raise RuntimeError(f"sbatch failed; inspect {batch}/submission_receipt.json before any retry")
    job_id = result.stdout.strip().split(";")[0]
    if not job_id.isdigit():
        raise RuntimeError(f"Unrecognized sbatch receipt; inspect {batch}; do not resubmit blindly")
    return {"job_id": job_id, "batch_dir": str(batch), "code_revision": revision, **plan}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--targets-file", required=True, type=Path, help="Ordered register of never-recorded spurs")
    parser.add_argument("--submit", action="store_true", help="Submit once; the default only prints the plan")
    parser.add_argument("--after", help="Queue behind this Slurm job id; that job is never modified")
    parser.add_argument("--share-used-bytes", type=int, help="Measured use of the share, in bytes (needed to submit)")
    parser.add_argument("--partition", help="Override the script's partition, e.g. gpu,ampere")
    parser.add_argument("--constraint", help="Override the script's feature constraint, e.g. 'a40|rtx8000'")
    args = parser.parse_args()
    placement = None
    if args.partition or args.constraint:
        placement = {"partition": args.partition, "constraint": args.constraint, "minutes_per_task": None}
    targets, provenance = sweep_tool.load_targets(args.targets_file)
    register = json.loads(args.targets_file.read_text())
    note, minutes = rules_for(register)
    # A register names the robot its previews are for; one that names none is for the default robot.
    robot = register.get("robot")
    if robot is not None:
        robot = {"name": robot, "asset_id": named_robot(args.root, robot)["asset_id"]}
        provenance["robot_forecast"] = sweep_tool.forecast_for_robot(
            targets, sweep_tool.STRATEGIES[STRATEGY], robot["name"]
        )
    else:
        provenance["ground_screen"] = sweep_tool.refuse_beneath_ground(targets, False)
        provenance["path_ground"] = sweep_tool.refuse_path_beneath_ground(
            targets, sweep_tool.STRATEGIES[STRATEGY], False
        )
    if args.submit:
        if args.share_used_bytes is None:
            parser.error("--submit needs --share-used-bytes")
        result = queue_sweep(
            args.root,
            args.batch_id,
            targets,
            provenance,
            args.share_used_bytes,
            args.after,
            placement,
            note,
            minutes,
            robot,
        )
    else:
        result = preview_plan(targets, note, minutes, robot)
        result["target_register"] = provenance
        if placement is not None:
            result["placement"] = placement
            result["sbatch_placement_options"] = sweep_tool.placement_options(placement)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
