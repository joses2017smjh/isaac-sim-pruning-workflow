#!/usr/bin/env python3
"""Time the training environment at a ladder of copy counts inside one allocation. A speed measurement.

One process per rung (hpc/inner/measure_env_speed.py), in the frozen plan's order. There is no policy, no
learning and no checkpoint, and nothing here is graded. The rules, fixed in the plan before the job:

  * the climb stops at the first rung that does not finish: its report and traceback are kept, and a failure
    above one copy is itself the finding;
  * if the very first rung fails, one control rung runs: the one-copy wall scene of the environment smoke
    (job 21208215), which is known to construct. It tells a broken task scene from a broken environment;
  * no rung starts with less than two minutes left, and a rung never gets longer than the time left.

Standard library only. Rewrites ``env_speed_results.json`` in the batch directory after every rung.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from run_preview_sweep import launch
from run_vision_experiment import verify_snapshot
from vision_experiment_assets import verify_assets

#: Kept back at the end of the allocation for the last write and the job script's own exit.
EXIT_MARGIN_S = 75.0
#: A rung does not start with less than this left.
MIN_START_S = 120.0
RESULTS_NAME = "env_speed_results.json"
#: What one rung runs. A plan without an ``inner`` is the plain ladder: the environment alone.
DEFAULT_INNER = "hpc/inner/measure_env_speed.sh"
INNER = (DEFAULT_INNER, "hpc/inner/measure_runner_speed.sh", "hpc/inner/measure_step_response.sh")
DEFAULT_LABEL = "Speed measurement of the training environment. No policy, no learning, no checkpoint."
#: A rung's own settings, beyond its scene and copy count, and the variable each is handed over in.
RUNG_SETTINGS = (
    ("hold_steps", "PRUNING_SPEED_HOLD_STEPS"),
    ("iterations", "PRUNING_SPEED_ITERATIONS"),
    ("leg_steps", "PRUNING_SPEED_LEG_STEPS"),
    ("stop_steps", "PRUNING_SPEED_STOP_STEPS"),
    ("profile_build", "PRUNING_SPEED_PROFILE_BUILD"),
)


def rung_label(index, rung):
    return f"rung_{index:02d}_{rung['scene']}_{int(rung['copies'])}"


def rung_environment(plan, rung, batch, output, inherited):
    """The environment of one rung: nothing inherited that could steer it, then the rung's own settings."""
    env = {key: value for key, value in inherited.items() if not key.startswith(("PRUNING_", "BENCH_"))}
    env.update(
        PRUNING_ROOT=str(Path(batch) / "code"),
        PRUNING_SPEED_COPIES=str(int(rung["copies"])),
        PRUNING_SPEED_SCENE=str(rung["scene"]),
        BENCH_OUT=str(Path(output) / "report.json"),
    )
    if "window_s" in plan["env_speed"]:
        env["PRUNING_SPEED_WINDOW_S"] = repr(float(plan["env_speed"]["window_s"]))
    for setting, variable in RUNG_SETTINGS:
        if setting in rung:
            env[variable] = str(int(rung[setting]))
    # A plan that names a robot says which files that is. Without one the environment loads its default robot.
    env.update(plan["env_speed"].get("robot_environment") or {})
    return env


def rung_report(output):
    try:
        return json.loads((Path(output) / "report.json").read_text())
    except (OSError, ValueError):
        return {}


def climb(batch, end_unix_s, *, clock=time.time, run=launch, environment=None):
    """Run the ladder. Returns the results document."""
    batch = Path(batch).resolve()
    environment = dict(os.environ if environment is None else environment)
    plan = json.loads((batch / "plan.json").read_text())
    rules = plan["env_speed"]
    results_path = batch / RESULTS_NAME
    if results_path.exists():
        raise FileExistsError(f"this ladder has been climbed already and is not run twice: {results_path}")
    document = {
        "schema_version": 1,
        "label": rules.get("label", DEFAULT_LABEL),
        "code_revision": plan["code_revision"],
        "job_id": environment.get("SLURM_JOB_ID"),
        "node": environment.get("SLURMD_NODENAME"),
        "gpu": environment.get("ENV_SPEED_GPU"),
        "started_unix_s": clock(),
        "allocation_ends_unix_s": float(end_unix_s),
        "stopped": None,
        "rungs": [],
    }

    def write():
        partial = results_path.with_suffix(".json.partial")
        partial.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
        os.replace(partial, results_path)

    write()
    verify_snapshot(batch, plan)
    verify_assets(plan["external_assets_sha256"])
    (batch / "rungs").mkdir()
    inner = rules.get("inner", DEFAULT_INNER)
    if inner not in INNER:
        raise ValueError(f"a rung runs one of {INNER}, not {inner!r}")
    command = ["bash", str(batch / "code" / inner)]

    def one(index, rung, role):
        left = float(end_unix_s) - EXIT_MARGIN_S - clock()
        if left < MIN_START_S:
            document["stopped"] = {"reason": "time", "before": rung_label(index, rung), "left_s": left}
            return None
        output = batch / "rungs" / rung_label(index, rung)
        output.mkdir()
        env = rung_environment(plan, rung, batch, output, environment)
        started = clock()
        code, timed_out = run(command, env, min(float(rules["rung_timeout_s"]), left), output / "log.txt")
        ended = clock()
        report = rung_report(output)
        ok = bool(report.get("ok") is True and not timed_out)
        timed = report.get("timed") or {}
        hold = report.get("hold") or {}
        response = report.get("step_response") or {}
        motion = (report.get("iterations") or {}).get("motion") or {}
        held = report.get("step_response_held") or {}
        held_motion = (report.get("iterations_held") or {}).get("motion") or {}
        document["rungs"].append(
            {
                "index": index,
                "role": role,
                "scene": rung["scene"],
                "copies": int(rung["copies"]),
                "output": str(output.relative_to(batch)),
                "wall_s": ended - started,
                "exit_code": code,
                "timed_out": timed_out,
                "ok": ok,
                "phase": report.get("phase"),
                "error": report.get("error"),
                "environment_steps_per_s": timed.get("environment_steps_per_s"),
                "control_steps_per_s": timed.get("control_steps_per_s"),
                "construct_s": report.get("construct_s"),
                # How many episodes ended while the clock ran: a rate made mostly of resets is not a step rate.
                "episodes_ended": timed.get("episodes_ended"),
                "timed_control_steps": timed.get("control_steps"),
                "hold_within_bounds": hold.get("within_bounds"),
                "hold_largest_moved_m": hold.get("largest_moved_m"),
                "hold_largest_turned_deg": hold.get("largest_turned_deg"),
                # The step-response job only. A part that raised is named here; the rung still finished.
                "soft_failures": report.get("soft_failures"),
                "step_applied_in_every_copy": response.get("applied_in_every_copy"),
                "step_orientation_held": response.get("orientation_held"),
                "step_ratio_net_out": (response.get("ratio_net_out_all_commanded") or {}).get("median"),
                "motion_along_ratio": motion.get("along_ratio_median_iteration"),
                "held_applied_in_every_copy": held.get("applied_in_every_copy"),
                "held_orientation_held": held.get("orientation_held"),
                "held_ratio_net_out": (held.get("ratio_net_out_all_commanded") or {}).get("median"),
                "held_motion_along_ratio": held_motion.get("along_ratio_median_iteration"),
                "build_profile_samples": (report.get("build_profile") or {}).get("samples"),
            }
        )
        print(
            f"RUNG {rung_label(index, rung)} {role} wall={ended - started:.1f}s exit={code} timed_out={timed_out} "
            f"ok={ok} phase={report.get('phase')} env_steps_per_s={timed.get('environment_steps_per_s')}",
            flush=True,
        )
        write()
        return ok

    for index, rung in enumerate(rules["rungs"]):
        ok = one(index, rung, "ladder")
        if ok is None:
            break
        if not ok:
            if index == 0 and rules.get("control"):
                one(len(rules["rungs"]), rules["control"], "control")
            document["stopped"] = {"reason": "rung_failed", "at": rung_label(index, rung)}
            break
    else:
        document["stopped"] = {"reason": "ladder_complete"}
    document["ended_unix_s"] = clock()
    write()
    return document


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    end = os.environ.get("ENV_SPEED_END_UNIX")
    if not end:
        parser.error("ENV_SPEED_END_UNIX is required: when the allocation ends (hpc/slurm/env_speed.sbatch)")
    document = climb(args.batch_dir, float(end))
    passed = sum(rung["ok"] for rung in document["rungs"])
    print(f"ENV SPEED: {len(document['rungs'])} rungs run, {passed} finished, stopped {document['stopped']}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
