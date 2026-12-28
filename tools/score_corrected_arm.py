#!/usr/bin/env python3
"""Which step version should training use on the corrected arm? The rule of the note, applied to the four CPU runs.

``predict`` writes down what the model of the arm expects, before the runs. ``score`` reads the runs. The rule and its
limits are in docs/MEASUREMENT_CORRECTED_ARM_2026-12-27.md. The model's figures are expectations: they are set beside
the runs, and the choice does not use them. ``confirm`` sets a GPU job of the corrected arm beside the CPU runs.
``score`` and ``confirm`` need only the standard library.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTE = "docs/MEASUREMENT_CORRECTED_ARM_2026-12-27.md"
PREDICTIONS = "docs/evidence/corrected_arm_predictions_2026-12-27.json"
RESULT = "docs/evidence/corrected_arm_step_test_2026-12-27.json"
#: The same arm, pose, steps and step versions at one copy on a GPU (job 22543978).
GPU_RECORD = "docs/evidence/step_versions_2026-12-27.json"
#: Where the recorder's arm came to rest, in the finished runs.
REST_RECORD = "docs/evidence/arm_mass_from_records_2026-12-27.json"
ARMS, POSES = ("default", "light_frames_v1"), ("zero", "working")
VERSIONS = {"measured": "step_response", "held": "step_response_held"}

# ---- the control: does the simulator on a CPU give what it gave on a GPU, for the arm both have run?
CONTROL_SHARE, CONTROL_MM, CONTROL_KG = 0.01, 0.1, 1.0e-3
CONTROL_REST_MM, CONTROL_REST_RAD = 1.0, 0.005

#: What the step test is compared by, wherever two runs of it are set beside each other: field, scale, tolerance.
STEP_FIELDS = (
    ("ratio_steady_out", 1.0, CONTROL_SHARE),
    ("ratio_net_back", 1.0, CONTROL_SHARE),
    ("after_zero_m", 1e3, CONTROL_MM),
    ("swing_back_m", 1e3, CONTROL_MM),
)

# ---- the choice
#: The share of a commanded step the tool covers once it is up to speed. Above 1 the tool is faster than the 4 cm/s
#: the step limit is meant to allow.
STEADY_SHARE = (0.90, 1.05)
#: K4 of docs/EVAL_PROTOCOL_GATE_KILL_LIVE_2026-12-26.md: the tool's travel after its last command.
AFTER_ZERO_MM = 3.0

# ---- how near the model a figure must be to be called predicted: docs/MEASUREMENT_STEP_VERSIONS_2026-12-27.md's own
SHARE_TOLERANCE = {"measured": 0.03, "held": 0.10}
AFTER_ZERO_TOLERANCE_MM = {"measured": 0.7, "held": 1.5}
MASS_TOLERANCE_KG, TORQUE_TOLERANCE_NM, REST_TOLERANCE_MM = 1.0e-5, 0.01, 1.0


def run_name(arm, pose):
    return f"{arm}__{pose}"


def median(entry, field, scale=1.0):
    """A pattern's figure, or ``None`` when its copy ended early and left none."""
    return None if not entry.get(field) else scale * entry[field]["median"]


def moving(patterns):
    return {name: entry for name, entry in patterns.items() if "commanded_step_m" in entry}


def control(runs, gpu, rest):
    """The default arm on a CPU against what is on record. Every row must be ok for the corrected arm to be scored."""
    rows = []

    def row(what, got, recorded, tolerance):
        ok = got is not None and recorded is not None and abs(got - recorded) <= tolerance
        rows.append({"what": what, "cpu": got, "recorded": recorded, "tolerance": tolerance, "ok": bool(ok)})

    run = runs.get(run_name("default", "zero"))
    if run is None or not run["ok"]:
        rows.append({"what": "default arm, zero pose: the run", "ok": False})
    else:
        for version, key in VERSIONS.items():
            for name, entry in moving(gpu[key]["patterns"]).items():
                mine = run[key]["patterns"][name]
                for field, scale, tolerance in STEP_FIELDS:
                    got, recorded = median(mine, field, scale), median(entry, field, scale)
                    row(f"{version} {name} {field}", got, recorded, tolerance)
        for name, kg in gpu["body_mass"]["kg_first_copy"].items():
            row(f"mass of {name}", run["body_mass"].get(name), kg, CONTROL_KG)
    run = runs.get(run_name("default", "working"))
    if run is None or not run["ok"]:
        rows.append({"what": "default arm, working pose: the run", "ok": False})
    else:
        row("rest: tool drop, mm", run["rest"]["tool_drop_mm"], rest["recorded_tool_drop_mm"], CONTROL_REST_MM)
        for index, angle in enumerate(rest["recorded_rest_joints_rad"]):
            row(f"rest: joint {index}, rad", run["rest"]["joints_rad"][index], angle, CONTROL_REST_RAD)
    return rows


def confirm(rungs, cpu):
    """The note's GPU check: one copy against the CPU run at the same pose, 16 copies against the limits.

    ``rungs`` is ``{copies: report}`` of the GPU job, ``cpu`` the corrected arm's CPU run at the zero pose.
    """
    one, many = rungs.get(1), rungs.get(16)
    if any(r is None or not r.get("ok") or any(k not in r for k in VERSIONS.values()) for r in (one, many)):
        return "not_measured", {}
    rows = []
    for version, key in VERSIONS.items():
        for name, entry in moving(cpu[key]["patterns"]).items():
            for field, scale, tolerance in STEP_FIELDS:
                got, expected = median(one[key]["patterns"][name], field, scale), median(entry, field, scale)
                ok = got is not None and expected is not None and abs(got - expected) <= tolerance
                rows.append({"what": f"{version} {name} {field}", "gpu": got, "cpu": expected, "ok": bool(ok)})
    for name, kg in cpu["body_mass"].items():
        got = one["body_mass"]["kg_first_copy"].get(name)
        ok = got is not None and abs(got - kg) <= CONTROL_KG
        rows.append({"what": f"mass of {name}", "gpu": got, "cpu": kg, "ok": bool(ok)})
    held = many[VERSIONS["held"]]
    worst = {side: limits(held, side) for side in ("min", "max")}
    checks = {
        "same_as_the_cpu": all(row["ok"] for row in rows),
        "holds_with_many_copies": all(entry["meets_every_limit"] for entry in worst.values()),
    }
    table = {"checks": checks, "rows": rows, "sixteen_copies": worst}
    return ("confirmed" if all(checks.values()) else "not_confirmed"), table


def limits(report, side="median"):
    """One step version in one run against the limits, by each commanded pattern's median, smallest or largest copy."""
    patterns = moving(report["patterns"])

    def by_pattern(field, scale=1.0):
        return {name: scale * e[field][side] if e.get(field) else None for name, e in patterns.items()}

    share, after = by_pattern("ratio_steady_out"), by_pattern("after_zero_m", 1e3)
    stop, swing = by_pattern("steps_to_stop"), by_pattern("swing_back_m", 1e3)
    complete = all(value is not None for found in (share, after, stop) for value in found.values())
    low, high = STEADY_SHARE
    passed = {
        "complete": complete,
        "follows_every_command": bool(report["applied_in_every_copy"] and report["orientation_held"]),
        "starts_at_rest": bool(report["at_rest_before_every_round"]),
        "covers_its_step": complete and all(low <= value <= high for value in share.values()),
        "stops_short": complete and all(value <= AFTER_ZERO_MM for value in after.values()),
        "comes_to_rest": complete and all(value <= report["stop_steps"] for value in stop.values()),
    }
    figures = {"steady_share": share, "after_zero_mm": after, "swing_back_mm": swing, "steps_to_stop": stop}
    return {"passed": passed, "meets_every_limit": all(passed.values()), "figures": figures}


def choose(runs, control_ok, arm="light_frames_v1"):
    """The note's rule. A version must meet every limit in both poses; the default wins if both versions do."""
    table = {}
    for version, key in VERSIONS.items():
        table[version] = {}
        for pose in POSES:
            run = runs.get(run_name(arm, pose))
            table[version][pose] = limits(run[key]) if run is not None and run["ok"] else None
    missing = any(entry is None for by_pose in table.values() for entry in by_pose.values())
    if missing or not control_ok:
        return "undecided", table
    good = [version for version, by_pose in table.items() if all(e["meets_every_limit"] for e in by_pose.values())]
    return ("measured" if "measured" in good else good[0]) if good else "neither", table


def against_the_model(runs, predictions):
    """Each expectation: ``held``, ``not_held`` or ``not_measured``, with its rows."""
    rows = {key: [] for key in ("masses", "torque", "rest", "share_measured", "share_held", "after_measured")}
    rows["after_held"] = []
    for pose in POSES:
        run, said = runs.get(run_name("light_frames_v1", pose)), predictions["predicted"][pose]
        if run is None or not run["ok"]:
            continue

        def add(key, what, got, expected, tolerance, pose=pose):
            ok = got is not None and abs(got - expected) <= tolerance
            rows[key].append({"pose": pose, "what": what, "got": got, "predicted": expected, "ok": bool(ok)})

        for name, kg in predictions["masses_kg"].items():
            add("masses", name, run["body_mass"].get(name), kg, MASS_TOLERANCE_KG)
        for index, torque in enumerate(said["gravity_torque_nm"]):
            add("torque", f"joint {index}", run["gravity"]["torque_nm"][index], torque, TORQUE_TOLERANCE_NM)
        add("rest", "tool drop, mm", run["rest"]["tool_drop_mm"], said["rest"]["tool_drop_mm"], REST_TOLERANCE_MM)
        for version, key in VERSIONS.items():
            for name, figures in said["steps"][version].items():
                if "share_last_third_out" not in figures:
                    continue
                entry = run[key]["patterns"][name]
                share, after = median(entry, "ratio_steady_out"), median(entry, "after_zero_m", 1e3)
                add(f"share_{version}", name, share, figures["share_last_third_out"], SHARE_TOLERANCE[version])
                add(f"after_{version}", name, after, figures["after_zero_mm"], AFTER_ZERO_TOLERANCE_MM[version])
    return {
        key: {
            "outcome": "not_measured" if not found else "held" if all(r["ok"] for r in found) else "not_held",
            "rows": found,
        }
        for key, found in rows.items()
    }


def load_runs(batch):
    return {path.stem: json.loads(path.read_text()) for path in sorted((Path(batch) / "runs").glob("*.json"))}


def score(batch, root=ROOT):
    gpu = json.loads((root / GPU_RECORD).read_text())["rung_reports"]["1"]
    rest = json.loads((root / REST_RECORD).read_text())["start_pose"]
    predictions = json.loads((root / PREDICTIONS).read_text())
    runs = load_runs(batch)
    rows = control(runs, gpu, rest)
    control_ok = all(row["ok"] for row in rows)
    choice, table = choose(runs, control_ok)
    result = {
        "schema_version": 1,
        "note": NOTE,
        "control": {"ok": control_ok, "rows": rows},
        "choice": choice,
        "limits": {"steady_share": list(STEADY_SHARE), "after_zero_mm": AFTER_ZERO_MM},
        "corrected_arm": table,
        # The same limits on the arm as every recorded run had it. For comparison; the choice does not use it.
        "default_arm": choose(runs, control_ok, "default")[1],
    }
    if control_ok:
        result["against_the_model"] = against_the_model(runs, predictions)
    return result, runs


def _predict_steps(job):
    import model_step_response as model

    pose, version, joints, mass = job
    return pose, version, model.summary(model.respond(version, mass, start_joints=joints))


def predict():
    """What the model says of the corrected arm at both poses. About half a minute on four cores."""
    import ast
    from concurrent.futures import ProcessPoolExecutor

    import make_corrected_arm as asset
    import model_step_response as model
    import numpy as np
    from weigh_arm_from_records import gravity_torque, sag

    tree = ast.parse((ROOT / "hpc/inner/measure_corrected_arm.py").read_text())
    poses = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign) and node.targets[0].id == "POSES"
    )
    text = Path(model.planner.URDF_DEFAULT).read_text()
    kinematics = model.planner.Kinematics(model.planner.parse_urdf(text))
    links, mass = model.link_inertials(text, asset.FRAME_MASS_KG), asset.FRAME_MASS_KG
    predicted = {}
    for pose in POSES:
        joints = np.array(poses[pose]["joints_rad"], float)
        predicted[pose] = {
            "joints_rad": joints.tolist(),
            "gravity_torque_nm": gravity_torque(kinematics, links, joints).tolist(),
            "rest": sag(mass, joints),
            "steps": {},
        }
    jobs = [(pose, version, poses[pose]["joints_rad"], mass) for pose in POSES for version in VERSIONS]
    with ProcessPoolExecutor(4) as pool:
        for pose, version, figures in pool.map(_predict_steps, jobs):
            predicted[pose]["steps"][version] = figures
    masses = json.loads((ROOT / asset.EVIDENCE).read_text())["masses_kg"]["after"]
    return {
        "schema_version": 1,
        "label": "What a model of the corrected arm expects, written before the simulator ran the step test on it.",
        "frame_mass_kg": mass,
        # The base is fixed to the world and keeps the simulator's 1 kg: it is not in the arm's motion.
        "masses_kg": {name: 1.0 if kg is None else kg for name, kg in masses.items()},
        "predicted": predicted,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("predict", "score", "confirm"))
    parser.add_argument("--batch-dir", type=Path, help="The finished batch, for score and confirm")
    parser.add_argument("--output", type=Path, help="Also write the result here; never overwritten")
    args = parser.parse_args(argv)
    if args.output is not None and args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    if args.action == "predict":
        result = predict()
        shown = result
    elif args.batch_dir is None:
        parser.error(f"{args.action} needs --batch-dir")
    elif args.action == "confirm":
        rungs = {}
        for path in sorted((args.batch_dir / "rungs").glob("*/report.json")):
            report = json.loads(path.read_text())
            rungs[int(report["copies"])] = report
        cpu = json.loads((ROOT / RESULT).read_text())["runs"][run_name("light_frames_v1", "zero")]
        outcome, table = confirm(rungs, cpu)
        result = {"schema_version": 1, "note": NOTE, "outcome": outcome, **table, "rung_reports": rungs}
        shown = {"outcome": outcome, "checks": table.get("checks")}
        shown["rows_failed"] = [row for row in table.get("rows", []) if not row["ok"]]
    else:
        result, runs = score(args.batch_dir)
        plan = args.batch_dir / "plan.json"
        result["batch"] = args.batch_dir.name
        result["plan_sha256"] = hashlib.sha256(plan.read_bytes()).hexdigest()
        shown = {
            "choice": result["choice"],
            "control_ok": result["control"]["ok"],
            "control_rows_failed": [row for row in result["control"]["rows"] if not row["ok"]],
            "against_the_model": {k: v["outcome"] for k, v in result.get("against_the_model", {}).items()},
        }
        result["runs"] = runs
    print(json.dumps(shown, indent=2, allow_nan=False))
    if args.output is not None:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
