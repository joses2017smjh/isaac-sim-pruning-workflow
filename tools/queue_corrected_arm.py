#!/usr/bin/env python3
"""Plan or submit the corrected arm's step test: four short runs of the simulator on CPUs. No GPU is asked for.

Two arms at two start poses, one array task each, from a frozen copy of the committed code. The default only prints the
plan. The rule that reads the runs is docs/MEASUREMENT_CORRECTED_ARM_2026-12-27.md; tools/score_corrected_arm.py
applies it.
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

import queue_vision_robustness as sweep_tool
import score_corrected_arm as rule
from vision_experiment_assets import inventory_assets

ROOT = Path(__file__).resolve().parents[1]
ASSET_EVIDENCE = "docs/evidence/corrected_arm_asset_2026-12-27.json"
TREE_USD = "artifacts/trees/lpy_envy_00000.usda"
REQUIRED = (
    rule.NOTE,
    rule.PREDICTIONS,
    ASSET_EVIDENCE,
    "hpc/slurm/corrected_arm.sbatch",
    "hpc/inner/measure_corrected_arm.py",
    "tools/score_corrected_arm.py",
    "tools/make_corrected_arm.py",
    "source/isaaclab_pruning/isaaclab_pruning/policies/rsl_rl_runner.py",
)
#: Loads the robot the way the simulator will, in a process of its own, from the frozen code.
LOAD = "from isaaclab_pruning.robot import assert_runtime_usd_ready as ready; ready(); print('ready')"


def robot_environment(name, code):
    sys.path.insert(0, str(ROOT / "source/isaaclab_pruning"))
    from isaaclab_pruning.robot import robot_environment as named

    return named(None if name == "default" else name, code)


def check_loader(named, code, env=None):
    """Load the robot from the frozen code before anything is submitted. Raises when the loader refuses it."""
    env = sweep_tool.submission_environment(os.environ) if env is None else env
    loader = {**env, **named, "PYTHONPATH": str(Path(code) / "source/isaaclab_pruning")}
    subprocess.run([sys.executable, "-c", LOAD], env=loader, check=True, timeout=60, stdout=subprocess.DEVNULL)


def plan_runs(code):
    return [
        {"name": rule.run_name(arm, pose), "arm": arm, "pose": pose, "robot_environment": robot_environment(arm, code)}
        for arm in rule.ARMS
        for pose in rule.POSES
    ]


def corrected_files(root):
    """Every file of the corrected robot with its hash, after each matches the evidence. The loader reads one."""
    evidence = json.loads((root / ASSET_EVIDENCE).read_text())
    files = {}
    for item in evidence["output"]["files"]:
        path = root / item["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"not the file the evidence names: {item['path']}")
        files[str(path.absolute())] = item["sha256"]
    return files


def queue(root, batch_id):
    root = Path(root).resolve()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", batch_id):
        raise ValueError("batch-id must be a short letters/digits/underscore/dash identifier")
    if sweep_tool._git(root, "diff", "HEAD", "--name-only").strip():
        raise ValueError("Commit tracked changes before freezing experiments; untracked work is preserved")
    revision = sweep_tool._git(root, "rev-parse", "HEAD").decode().strip()
    env = sweep_tool.submission_environment(os.environ)
    batch = root / "artifacts/corrected_arm" / batch_id
    batch.mkdir(parents=True, exist_ok=False)
    for name in ("logs", "runs"):
        (batch / name).mkdir()
    code = batch / "code"
    hashes = sweep_tool.freeze_source(root, code, revision)
    for name in REQUIRED:
        if name not in hashes:
            raise ValueError(f"Required file is not committed: {name}")
    assets = {**inventory_assets(code), **corrected_files(code)}
    tree = (code / TREE_USD).absolute()
    assets[str(tree)] = hashlib.sha256(tree.read_bytes()).hexdigest()
    runs = plan_runs(code)
    for run in runs:
        check_loader(run["robot_environment"], code, env)
    plan = {
        "schema_version": 1,
        "note": rule.NOTE,
        "code_revision": revision,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gpus": 0,
        "runs": runs,
        "source_sha256": hashes,
        "external_assets_sha256": assets,
    }
    (batch / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    log = str(batch / "logs/%x-%A_%a.out")
    command = ["sbatch", "--parsable", "--chdir", str(code), "--output", log, "--error", log]
    command += [str(code / "hpc/slurm/corrected_arm.sbatch"), str(batch)]
    # Record intent before the only scheduler mutation, and never retry: a client error can follow acceptance.
    (batch / "submission_intent.json").write_text(json.dumps(command, indent=2) + "\n")
    result = subprocess.run(command, env=env, text=True, capture_output=True, timeout=60, check=False)
    receipt = {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
    (batch / "submission_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    job_id = result.stdout.strip().split(";")[0]
    if result.returncode or not job_id.isdigit():
        raise RuntimeError(f"sbatch failed or gave no job id; inspect {batch}/submission_receipt.json before any retry")
    return {"job_id": job_id, "batch_dir": str(batch), "code_revision": revision}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--submit", action="store_true", help="Submit once; the default only prints the plan")
    args = parser.parse_args()
    if args.submit:
        result = queue(args.root, args.batch_id)
    else:
        corrected_files(args.root)
        result = {"gpus": 0, "runs": plan_runs(args.root)}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
