#!/usr/bin/env python3
"""Score the jerk-before-the-limit study against docs/EVAL_PROTOCOL_JERK_BEFORE_LIMIT_2026-12-16.md. CPU only.

Reads the one file tools/run_jerk_before_limit_study.py writes. Per seed there is one starting policy and three
fine-tuned copies of it: ``sparse``, ``jerk`` (the jerk term measured on the command as executed, after the limit)
and ``jerk_requested`` (the same term measured on the command as requested, before the limit). K1, K2, K3, K5 and
K6 use the sampled evaluation; K4 uses the mean-action evaluation.

Committed with the protocol before the registered run. It refuses a pilot.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "source/isaaclab_pruning", ROOT / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import run_jerk_before_limit_study as study  # noqa: E402

SCHEMA_VERSION = 1
PROTOCOL = "docs/EVAL_PROTOCOL_JERK_BEFORE_LIMIT_2026-12-16.md"
#: K0: the starting policy must leave room to improve and room to get worse (as in the earlier study).
BASE_SUCCESS_RANGE = (0.60, 0.95)
#: K1: the before-limit arm is at the limit about as often as the sparse arm, and much less than the after-limit arm.
AT_LIMIT_NEAR_SPARSE = 0.10
AT_LIMIT_BELOW_AFTER_LIMIT_ARM = 0.25
#: K2: its requested jerk is at most this share of the sparse arm's.
REQUESTED_JERK_RATIO = 0.75
#: K3: its mean still repeats at least this much of its previous command.
PREVIOUS_COMMAND_GAIN = 0.4
#: K5: its mean sampled success is below the sparse arm's by an amount in this range.
SUCCESS_COST_RANGE = (0.02, 0.09)
POLICIES = ("base", "sparse", "jerk", "jerk_requested")


def registered_settings():
    from isaaclab_pruning.policies import cut_approach_env as task
    from isaaclab_pruning.policies import grpo

    return {
        "arms": list(grpo.BEFORE_LIMIT_ARMS),
        "seeds": list(study.SEEDS),
        "train_config": json.loads(json.dumps(dataclasses.asdict(grpo.TrainConfig()))),
        "env_config": json.loads(json.dumps(dataclasses.asdict(task.EnvConfig()))),
        "eval": {"scenes": study.earlier.EVAL_SCENES, "seed": study.earlier.EVAL_SEED},
    }


def complete(document, arms):
    runs = document.get("runs") or []
    return bool(runs) and all(run.get("base") and set(run.get("arms") or {}) == set(arms) for run in runs)


def problems(document, registered, code_revision):
    """Why this file is not the registered run; empty when it is."""
    out = []
    if document.get("tool") != "tools/run_jerk_before_limit_study.py" or document.get("pilot") is not False:
        out.append("not_a_registered_run")
    provenance = document.get("provenance") or {}
    if provenance.get("tracked_tree_clean") is not True or provenance.get("code_revision") != code_revision:
        out.append("not_run_from_a_clean_tree_at_the_scored_revision")
    for key in ("arms", "seeds", "train_config", "env_config", "eval"):
        if document.get(key) != registered[key]:
            out.append(f"not_the_registered_{key}")
    runs = document.get("runs") or []
    if [run.get("seed") for run in runs] != registered["seeds"] or not complete(document, registered["arms"]):
        out.append("a_seed_or_an_arm_is_missing")
    return out


def table(document):
    """One row per seed and policy: the sampled evaluation, with the mean-action evaluation beside it."""
    keys = (
        "success",
        "hazard_contact",
        "timeout",
        "jerk",
        "jerk_requested",
        "action_rate",
        "saturated_steps",
        "overshoot",
        "previous_command_gain",
        "steps_on_successes",
    )

    def one(result):
        row = {key: result["sampled"].get(key) for key in keys}
        row["std"] = result["std"]
        for key in ("success", "jerk", "jerk_requested", "saturated_steps", "overshoot", "hazard_contact"):
            row[f"mean_action_{key}"] = result["mean_action"].get(key)
        return row

    return [
        {"seed": run["seed"], "base": one(run["base"]), **{arm: one(result) for arm, result in run["arms"].items()}}
        for run in document.get("runs") or []
    ]


def mean(values):
    values = [value for value in values if value is not None]
    return round(sum(values) / len(values), 5) if values else None


def verdicts(rows, faults):
    unscored = "not supported: not the registered run"
    base_ok = bool(rows) and all(
        BASE_SUCCESS_RANGE[0] <= row["base"]["success"] <= BASE_SUCCESS_RANGE[1] for row in rows
    )
    scored = not faults and base_ok

    def judge(holds):
        return unscored if not scored else ("supported" if holds else "refuted")

    def per_seed(function):
        return [function(row) for row in rows] if not faults else []

    near_sparse = per_seed(
        lambda r: round(abs(r["jerk_requested"]["saturated_steps"] - r["sparse"]["saturated_steps"]), 5)
    )
    below_after = per_seed(lambda r: round(r["jerk"]["saturated_steps"] - r["jerk_requested"]["saturated_steps"], 5))
    requested_ratio = per_seed(
        lambda r: round(r["jerk_requested"]["jerk_requested"] / r["sparse"]["jerk_requested"], 4)
    )
    gains = per_seed(lambda r: r["jerk_requested"]["previous_command_gain"])
    quiet = per_seed(lambda r: {p: r[p]["mean_action_jerk"] for p in POLICIES})
    costs = per_seed(lambda r: round(r["sparse"]["success"] - r["jerk_requested"]["success"], 5))
    executed = per_seed(lambda r: {p: r[p]["jerk"] for p in ("sparse", "jerk", "jerk_requested")})
    cost = mean(costs)
    return {
        "K0_the_registered_run_with_a_usable_starting_policy": {
            "verdict": "supported" if scored else "refuted",
            "problems": list(faults),
            "base_success_range": list(BASE_SUCCESS_RANGE),
            "base_success_by_seed": [row["base"]["success"] for row in rows],
        },
        "K1_measured_before_the_limit_the_command_stops_saturating": {
            "prediction": "in every seed the before-limit arm's command is at the limit on a share within "
            f"{AT_LIMIT_NEAR_SPARSE} of the sparse arm's, and at least {AT_LIMIT_BELOW_AFTER_LIMIT_ARM} below the "
            "after-limit arm's",
            "verdict": judge(
                all(value <= AT_LIMIT_NEAR_SPARSE for value in near_sparse)
                and all(value >= AT_LIMIT_BELOW_AFTER_LIMIT_ARM for value in below_after)
            ),
            "distance_from_sparse_by_seed": near_sparse,
            "below_the_after_limit_arm_by_seed": below_after,
            "at_limit_by_seed": per_seed(lambda r: {p: r[p]["saturated_steps"] for p in POLICIES}),
        },
        "K2_the_requested_command_gets_smoother": {
            "prediction": f"in every seed the before-limit arm's requested jerk is at most {REQUESTED_JERK_RATIO} of "
            "the sparse arm's and below the after-limit arm's",
            "verdict": judge(
                all(ratio <= REQUESTED_JERK_RATIO for ratio in requested_ratio)
                and all(r["jerk_requested"]["jerk_requested"] < r["jerk"]["jerk_requested"] for r in rows)
            ),
            "ratio_to_sparse_by_seed": requested_ratio,
            "requested_jerk_by_seed": per_seed(lambda r: {p: r[p]["jerk_requested"] for p in POLICIES}),
        },
        "K3_it_still_repeats_its_previous_command": {
            "prediction": f"in every seed the before-limit arm's mean repeats at least {PREVIOUS_COMMAND_GAIN} of its "
            "previous command",
            "verdict": judge(all(gain >= PREVIOUS_COMMAND_GAIN for gain in gains)),
            "previous_command_gain_by_seed": gains,
        },
        "K4_without_noise_it_lies_between_the_sparse_and_the_after_limit_arm": {
            "prediction": "in every seed the before-limit arm's mean-action jerk is below the after-limit arm's and "
            "above the sparse arm's",
            "verdict": judge(
                all(
                    r["sparse"]["mean_action_jerk"]
                    < r["jerk_requested"]["mean_action_jerk"]
                    < r["jerk"]["mean_action_jerk"]
                    for r in rows
                )
            ),
            "mean_action_jerk_by_seed": quiet,
        },
        "K5_it_costs_success": {
            "prediction": "the before-limit arm's mean sampled success is below the sparse arm's by "
            f"{SUCCESS_COST_RANGE[0]} to {SUCCESS_COST_RANGE[1]}",
            "verdict": judge(cost is not None and SUCCESS_COST_RANGE[0] <= cost <= SUCCESS_COST_RANGE[1]),
            "mean_cost": cost,
            "cost_by_seed": costs,
        },
        "K6_the_executed_command_is_rougher_than_the_after_limit_arms": {
            "prediction": "in every seed the before-limit arm's executed (sampled) jerk is above the after-limit arm's",
            "verdict": judge(all(r["jerk_requested"]["jerk"] > r["jerk"]["jerk"] for r in rows)),
            "executed_jerk_by_seed": executed,
        },
    }


def summary(rows):
    """Means over seeds, per policy, for the result table."""
    if not rows:
        return {}
    return {policy: {key: mean(row[policy].get(key) for row in rows) for key in rows[0][policy]} for policy in POLICIES}


def score(document, code_revision, registered=None):
    registered = registered or registered_settings()
    faults = problems(document, registered, code_revision)
    rows = table(document) if complete(document, registered["arms"]) else []
    return {
        "schema_version": SCHEMA_VERSION,
        "tool": "tools/score_jerk_before_limit_study.py",
        "protocol": PROTOCOL,
        "registered": {
            **registered,
            "base_success_range": list(BASE_SUCCESS_RANGE),
            "at_limit_near_sparse": AT_LIMIT_NEAR_SPARSE,
            "at_limit_below_after_limit_arm": AT_LIMIT_BELOW_AFTER_LIMIT_ARM,
            "requested_jerk_ratio": REQUESTED_JERK_RATIO,
            "previous_command_gain": PREVIOUS_COMMAND_GAIN,
            "success_cost_range": list(SUCCESS_COST_RANGE),
        },
        "verdicts": verdicts(rows, faults),
        "mean_over_seeds": summary(rows),
        "scripted_demonstrator": document.get("scripted_demonstrator"),
        "by_seed": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=Path, required=True, help="tools/run_jerk_before_limit_study.py output")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    dirty = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=True,
    )
    document = json.loads(args.study.read_text())
    result = score(document, head.stdout.strip())
    result["inputs_sha256"] = {"study": hashlib.sha256(args.study.read_bytes()).hexdigest()}
    result["study"] = {key: document.get(key) for key in ("minutes", "torch", "provenance")}
    result["provenance"] = {"code_revision": head.stdout.strip(), "tracked_tree_clean": dirty.stdout.strip() == ""}
    args.output.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    for policy, row in result["mean_over_seeds"].items():
        keys = ("success", "jerk", "jerk_requested", "saturated_steps", "previous_command_gain", "mean_action_jerk")
        print(policy, {key: row.get(key) for key in keys})
    print(json.dumps({name: item["verdict"] for name, item in result["verdicts"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
