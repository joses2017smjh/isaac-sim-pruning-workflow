#!/usr/bin/env python3
"""Plan or submit one frozen speed ladder of the training environment: one allocation, nothing trained.

The plan lists the rungs (how many copies of the environment, in which scene) and the rules of the climb. It is
submitted as ONE job with one time limit, never as an array; the loop inside the job
(tools/run_env_speed_ladder.py) starts one process per rung. The default only prints the plan.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import queue_vision_robustness as sweep_tool
from vision_experiment_assets import inventory_assets

#: The allocation, in minutes. It is the whole budget of one ladder and is not a parameter.
JOB_MINUTES = 35
NOTE = "docs/MEASUREMENT_ENV_SPEED_2026-12-26.md"
#: The task's own scene: the procedural tree every copy's ToF rays are cast against.
TREE_USD = "artifacts/trees/lpy_envy_00000.usda"
#: Copies per rung. 1,024 is the training protocol's number for the ray-cast variants.
COPIES = (1, 4, 16, 64, 256, 1024)
REQUIRED = (
    "hpc/slurm/env_speed.sbatch",
    "hpc/inner/env_speed_ladder.sh",
    "hpc/inner/measure_env_speed.sh",
    "hpc/inner/measure_env_speed.py",
    "tools/run_env_speed_ladder.py",
    "tools/run_preview_sweep.py",
)


def speed_plan(copies=COPIES):
    """The frozen plan: the rungs in climbing order, the control rung, and the rules."""
    copies = [int(count) for count in copies]
    if not copies or copies != sorted(set(copies)) or copies[0] != 1:
        raise ValueError("the ladder starts at one copy and climbs: give increasing copy counts beginning with 1")
    return {
        "schema_version": 1,
        "scope": (
            "Speed of the training environment (B_tof, the task's tree scene) at a ladder of copy counts, on one "
            "GPU. A measurement: no policy, no learning, no checkpoint, and not a claim that the environment is "
            "ready to train."
        ),
        "protocol": NOTE,
        "maximum_gpu_minutes": JOB_MINUTES,
        "max_concurrent_gpus": 1,
        "env_speed": {
            "one_allocation_minutes": JOB_MINUTES,
            "array": False,
            "observation_variant": "B_tof",
            "rungs": [{"scene": "tree", "copies": count} for count in copies],
            "control": {"scene": "wall", "copies": 1},
            "window_s": 40.0,
            "rung_timeout_s": 540.0,
            "stop": "at the first rung that does not finish; the control rung runs only if the first rung fails",
        },
    }


def queue_ladder(root, batch_id, after=None, placement=None, copies=COPIES):
    root = Path(root).resolve()
    if placement is not None and placement.get("minutes_per_task") is not None:
        raise ValueError(f"a speed ladder is one {JOB_MINUTES}-minute allocation; its time limit is not an option")
    extra_options = sweep_tool.placement_options(placement)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", batch_id):
        raise ValueError("batch-id must be a short letters/digits/underscore/dash identifier")
    if sweep_tool._git(root, "diff", "HEAD", "--name-only").strip():
        raise ValueError("Commit tracked changes before freezing experiments; untracked work is preserved")
    revision = sweep_tool._git(root, "rev-parse", "HEAD").decode().strip()
    plan = speed_plan(copies)
    plan["code_revision"] = revision
    plan["created_utc"] = datetime.now(timezone.utc).isoformat()
    if placement is not None:
        plan["placement"] = dict(placement)
    env = sweep_tool.submission_environment(os.environ)
    queue_before = subprocess.check_output(
        ["squeue", "--user", os.environ["USER"], "--noheader", "--format=%i|%j|%T|%R"], env=env, timeout=30
    ).decode()
    batch = root / "artifacts/env_speed" / batch_id
    batch.mkdir(parents=True, exist_ok=False)
    (batch / "logs").mkdir()
    hashes = sweep_tool.freeze_source(root, batch / "code", revision)
    for name in REQUIRED:
        if name not in hashes:
            raise ValueError(f"Required file is not committed: {name}")
    plan["source_sha256"] = hashes
    assets = inventory_assets(batch / "code")
    tree = (batch / "code" / TREE_USD).absolute()
    assets[str(tree)] = hashlib.sha256(tree.read_bytes()).hexdigest()
    plan["external_assets_sha256"] = assets
    (batch / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    (batch / "queue_before.txt").write_text(queue_before)
    # One job. No --array: the loop inside the allocation starts one process per rung.
    command = [
        "sbatch",
        "--parsable",
        "--time",
        f"00:{JOB_MINUTES:02d}:00",
        *extra_options,
        *sweep_tool.dependency_option(after),
        "--chdir",
        str(batch / "code"),
        "--output",
        str(batch / "logs/%x-%j.out"),
        "--error",
        str(batch / "logs/%x-%j.out"),
        str(batch / "code/hpc/slurm/env_speed.sbatch"),
        str(batch),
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
    parser.add_argument("--submit", action="store_true", help="Submit once; the default only prints the plan")
    parser.add_argument("--after", help="Queue behind this Slurm job id; that job is never modified")
    parser.add_argument("--partition", help="Override the script's partition, e.g. gpu,ampere")
    parser.add_argument("--constraint", help="Override the script's feature constraint, e.g. 'a40|rtx8000'")
    args = parser.parse_args()
    placement = None
    if args.partition or args.constraint:
        placement = {"partition": args.partition, "constraint": args.constraint, "minutes_per_task": None}
    if args.submit:
        result = queue_ladder(args.root, args.batch_id, args.after, placement)
    else:
        result = speed_plan()
        if placement is not None:
            result["placement"] = placement
            result["sbatch_placement_options"] = sweep_tool.placement_options(placement)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
