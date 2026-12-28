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
RUNNER_NOTE = "docs/MEASUREMENT_RUNNER_SPEED_2026-12-26.md"
RUNNER_REQUIRED = (
    *REQUIRED,
    "hpc/inner/measure_runner_speed.sh",
    "hpc/inner/measure_runner_speed.py",
    "source/isaaclab_pruning/isaaclab_pruning/policies/rsl_rl_runner.py",
    "source/isaaclab_pruning/isaaclab_pruning/config/agents/skrl_ppo_cfg.yaml",
)
#: The one-copy rung is the check that the runner's action step holds the tool; the others are the timing.
RUNNER_FIRST_RUNG = {"hold_steps": 120, "iterations": 3}
RUNNER_LATER_RUNG = {"hold_steps": 60, "iterations": 10}
#: Longer than the ladder's 540 s. The ladder (job 22525805) took 476 s to build 256 copies, so a rung that builds
#: them and then holds and learns would have had about half a minute to spare. Changed after that ladder and
#: before the runner's job was submitted; the copy counts, their order and the stop rule are as first committed.
RUNNER_RUNG_TIMEOUT_S = 900.0


#: The second step-response job. The first (22542736, docs/MEASUREMENT_STEP_RESPONSE_2026-12-27.md, code 37111bf)
#: finished at one copy only and ran one step version.
STEP_NOTE = "docs/MEASUREMENT_STEP_VERSIONS_2026-12-27.md"
STEP_REQUIRED = (
    *RUNNER_REQUIRED,
    "hpc/inner/measure_step_response.sh",
    "hpc/inner/measure_step_response.py",
    "source/isaaclab_pruning/isaaclab_pruning/sim/build_profile.py",
    "docs/evidence/step_version_predictions_2026-12-27.json",
    "tools/score_step_versions.py",
)
#: Smallest first. 256 is the largest count the ladder built, and the one the runner's timing was made at.
STEP_COPIES = (1, 16, 64, 256)
#: Each leg of the step response: 30 control steps, 20 mm if every commanded step were covered in full.
STEP_LEG_STEPS = 30
#: Then nothing is commanded for a second, while the tool still moves from the second leg.
STEP_STOP_STEPS = 60
STEP_FIRST_ITERATIONS, STEP_LATER_ITERATIONS = 3, 10
#: The same test on a robot chosen by name, to see whether a GPU gives the corrected arm what a CPU gave it. 16 copies
#: is the fewest at which every pattern, the zero one too, is commanded in two copies at once.
ROBOT_NOTE = "docs/MEASUREMENT_CORRECTED_ARM_2026-12-27.md"
ROBOT_COPIES = (1, 16)
ROBOT_REQUIRED = (
    *STEP_REQUIRED,
    ROBOT_NOTE,
    "tools/queue_corrected_arm.py",
    "tools/score_corrected_arm.py",
    "docs/evidence/corrected_arm_asset_2026-12-27.json",
    "docs/evidence/corrected_arm_step_test_2026-12-27.json",
)
#: An RTX 8000 took 101 s and 98 s for these two rungs with the default arm (job 22543978), plus the start of the job.
ROBOT_MINUTES = 10


def robot_check_plan(robot):
    """The step-response job's one-copy and 16-copy rungs on the robot called ``robot``.

    Where its files are is filled in when the code is frozen (``name_the_robot``).
    """
    plan = step_response_plan()
    plan["protocol"], plan["maximum_gpu_minutes"] = ROBOT_NOTE, ROBOT_MINUTES
    plan["robot"] = robot
    plan["env_speed"]["one_allocation_minutes"] = ROBOT_MINUTES
    plan["env_speed"]["rungs"] = [r for r in plan["env_speed"]["rungs"] if r["copies"] in ROBOT_COPIES]
    return plan


def name_the_robot(plan, code):
    """Point the rungs of a plan with a robot at its files under ``code``. Returns those files with their hashes."""
    import queue_corrected_arm as corrected

    files = corrected.corrected_files(code)
    plan["env_speed"]["robot_environment"] = corrected.robot_environment(plan["robot"], code)
    corrected.check_loader(plan["env_speed"]["robot_environment"], code)
    return files


def step_response_plan():
    """The frozen plan of the step-response job: known steps through the runner, both step versions, by copy count.

    No rung asks for the build's stack to be sampled: an earlier profiler most likely crashed the first job.
    """
    rungs = [
        {
            "scene": "tree",
            "copies": count,
            "leg_steps": STEP_LEG_STEPS,
            "stop_steps": STEP_STOP_STEPS,
            "iterations": STEP_FIRST_ITERATIONS if count == 1 else STEP_LATER_ITERATIONS,
        }
        for count in STEP_COPIES
    ]
    return {
        "schema_version": 1,
        "scope": (
            "Known steps commanded through the PPO runner's interface on the training environment (B_tof, the "
            "task's tree scene), a different one per copy, with each of two step versions (StepActions, "
            "HeldSteps), and the tool's motion recorded during PPO iterations. "
            "A measurement of how commands are followed. Nothing is kept, evaluated or reported "
            "about the policy, and it is not a claim that the task can be learned."
        ),
        "protocol": STEP_NOTE,
        "maximum_gpu_minutes": JOB_MINUTES,
        "max_concurrent_gpus": 1,
        "env_speed": {
            "one_allocation_minutes": JOB_MINUTES,
            "array": False,
            "observation_variant": "B_tof",
            "inner": "hpc/inner/measure_step_response.sh",
            "label": (
                "Known steps commanded through the runner's interface, and the tool's motion during PPO "
                "iterations. Nothing is kept, evaluated or reported about the policy."
            ),
            "rungs": rungs,
            "control": None,
            "rung_timeout_s": RUNNER_RUNG_TIMEOUT_S,
            "stop": "at the first rung whose process does not reach its end",
            "parts": "a part of a rung that raises is recorded and the rung goes on; see soft_failures",
        },
    }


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


def runner_copies(ladder):
    """The copy counts the runner is timed at, from a finished ladder's results. Written before that ladder ran.

    One copy first. Then the largest count whose rung finished on the task's scene, then the largest below it.
    If the one-copy rung did not finish there is nothing to time the runner on, and no job is planned.
    """
    finished = sorted(
        {
            int(rung["copies"])
            for rung in ladder["rungs"]
            if rung["role"] == "ladder" and rung["scene"] == "tree" and rung["ok"] is True
        }
    )
    if 1 not in finished:
        raise ValueError(
            "the ladder's one-copy rung on the tree scene did not finish: the runner is not timed, and its "
            "allocation stays unused"
        )
    chosen = [1]
    if finished[-1] > 1:
        chosen.append(finished[-1])
    below = [count for count in finished if 1 < count < finished[-1]]
    if below:
        chosen.append(below[-1])
    return chosen


def runner_plan(ladder_path):
    """The frozen plan of the runner's timing, read off a finished ladder by ``runner_copies``."""
    ladder_path = Path(ladder_path)
    data = ladder_path.read_bytes()
    ladder = json.loads(data)
    copies = runner_copies(ladder)
    rungs = [
        {"scene": "tree", "copies": count, **(RUNNER_FIRST_RUNG if count == 1 else RUNNER_LATER_RUNG)}
        for count in copies
    ]
    return {
        "schema_version": 1,
        "scope": (
            "Cost of rsl_rl's collect-and-update loop on the training environment (B_tof, the task's tree scene), "
            "after a zero-output hold through the runner's own interface. PPO updates run for timing; nothing is "
            "kept, evaluated or reported about the policy, and it is not a claim that the task can be learned."
        ),
        "protocol": RUNNER_NOTE,
        "maximum_gpu_minutes": JOB_MINUTES,
        "max_concurrent_gpus": 1,
        "env_speed": {
            "one_allocation_minutes": JOB_MINUTES,
            "array": False,
            "observation_variant": "B_tof",
            "inner": "hpc/inner/measure_runner_speed.sh",
            "label": (
                "Timing of rsl_rl's collect-and-update loop on the training environment. PPO updates ran; "
                "nothing is kept, evaluated or reported about the policy."
            ),
            "rungs": rungs,
            "control": None,
            "rung_timeout_s": RUNNER_RUNG_TIMEOUT_S,
            "stop": "at the first rung that does not finish",
            "copies_rule": runner_copies.__doc__.split("\n\n")[1].strip(),
            "ladder": {
                "results": str(ladder_path),
                "sha256": hashlib.sha256(data).hexdigest(),
                "job_id": ladder.get("job_id"),
                "code_revision": ladder.get("code_revision"),
                "finished_copies": sorted(
                    int(rung["copies"]) for rung in ladder["rungs"] if rung["role"] == "ladder" and rung["ok"] is True
                ),
            },
        },
    }


def queue_ladder(root, batch_id, after=None, placement=None, copies=COPIES, plan=None, required=REQUIRED):
    root = Path(root).resolve()
    if placement is not None and placement.get("minutes_per_task") is not None:
        raise ValueError("a speed ladder is one allocation of its plan's length; its time limit is not an option")
    extra_options = sweep_tool.placement_options(placement)
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", batch_id):
        raise ValueError("batch-id must be a short letters/digits/underscore/dash identifier")
    if sweep_tool._git(root, "diff", "HEAD", "--name-only").strip():
        raise ValueError("Commit tracked changes before freezing experiments; untracked work is preserved")
    revision = sweep_tool._git(root, "rev-parse", "HEAD").decode().strip()
    plan = speed_plan(copies) if plan is None else dict(plan)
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
    for name in required:
        if name not in hashes:
            raise ValueError(f"Required file is not committed: {name}")
    plan["source_sha256"] = hashes
    assets = inventory_assets(batch / "code")
    tree = (batch / "code" / TREE_USD).absolute()
    assets[str(tree)] = hashlib.sha256(tree.read_bytes()).hexdigest()
    if plan.get("robot"):
        assets.update(name_the_robot(plan, batch / "code"))
    plan["external_assets_sha256"] = assets
    (batch / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    (batch / "queue_before.txt").write_text(queue_before)
    # One job. No --array: the loop inside the allocation starts one process per rung.
    command = [
        "sbatch",
        "--parsable",
        "--time",
        f"00:{int(plan['maximum_gpu_minutes']):02d}:00",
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
    parser.add_argument(
        "--runner-from",
        type=Path,
        help="Plan the runner's timing instead, at the copy counts this finished ladder's results allow",
    )
    parser.add_argument("--step-response", action="store_true", help="Plan the step-response job instead")
    parser.add_argument("--robot", help="With --step-response: its two smallest rungs on this robot, by name")
    args = parser.parse_args()
    if args.robot is not None and not args.step_response:
        parser.error("--robot goes with --step-response")
    if args.step_response and args.runner_from is not None:
        parser.error("--step-response and --runner-from are different jobs")
    if args.step_response:
        plan = step_response_plan() if args.robot is None else robot_check_plan(args.robot)
        required = STEP_REQUIRED if args.robot is None else ROBOT_REQUIRED
    elif args.runner_from is not None:
        plan, required = runner_plan(args.runner_from), RUNNER_REQUIRED
    else:
        plan, required = None, REQUIRED
    placement = None
    if args.partition or args.constraint:
        placement = {"partition": args.partition, "constraint": args.constraint, "minutes_per_task": None}
    if args.submit:
        result = queue_ladder(args.root, args.batch_id, args.after, placement, plan=plan, required=required)
    else:
        result = speed_plan() if plan is None else plan
        if placement is not None:
            result["placement"] = placement
            result["sbatch_placement_options"] = sweep_tool.placement_options(placement)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
