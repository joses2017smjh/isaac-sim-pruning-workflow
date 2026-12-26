#!/usr/bin/env python3
"""Score the jerk-on-the-mean-action study against docs/EVAL_PROTOCOL_JERK_MEAN_ACTION_2026-12-26.md. CPU only.

Reads the one file tools/run_jerk_mean_action_study.py writes. Per seed there is one starting policy and three
fine-tuned copies of it: ``sparse``, ``jerk_requested`` (the jerk term measured on the command as requested, before
the limit, as on December 16) and ``jerk_mean`` (the same term measured on the policy's mean command at the states
the rollout visited). M1, M2, M4, M5 and M6 use the sampled evaluation; M3 uses the mean-action evaluation.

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

import run_jerk_mean_action_study as study  # noqa: E402

SCHEMA_VERSION = 1
PROTOCOL = "docs/EVAL_PROTOCOL_JERK_MEAN_ACTION_2026-12-26.md"
#: M0: the starting policy must leave room to improve and room to get worse (as in the earlier studies).
BASE_SUCCESS_RANGE = (0.60, 0.95)
#: M1: the mean-action arm's command is at the limit this much more often than the sparse and the before-limit arm's.
AT_LIMIT_ABOVE_BOTH = 0.15
#: M2: its mean repeats at least this much of its previous command.
PREVIOUS_COMMAND_GAIN = 0.4
#: M4: its mean sampled success is below the sparse arm's by an amount in this range.
SUCCESS_COST_RANGE = (0.05, 0.16)
POLICIES = ("base", "sparse", "jerk_requested", "jerk_mean")


def registered_settings():
    from isaaclab_pruning.policies import cut_approach_env as task
    from isaaclab_pruning.policies import grpo

    return {
        "arms": list(grpo.MEAN_ACTION_ARMS),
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
    if document.get("tool") != "tools/run_jerk_mean_action_study.py" or document.get("pilot") is not False:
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
        "jerk_mean",
        "action_rate",
        "saturated_steps",
        "overshoot",
        "previous_command_gain",
        "steps_on_successes",
    )

    def one(result):
        row = {key: result["sampled"].get(key) for key in keys}
        row["std"] = result["std"]
        for key in ("success", "jerk", "saturated_steps", "overshoot", "hazard_contact"):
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

    def by_policy(key):
        return per_seed(lambda r: {p: r[p][key] for p in POLICIES})

    above_sparse = per_seed(lambda r: round(r["jerk_mean"]["saturated_steps"] - r["sparse"]["saturated_steps"], 5))
    above_requested = per_seed(
        lambda r: round(r["jerk_mean"]["saturated_steps"] - r["jerk_requested"]["saturated_steps"], 5)
    )
    gains = per_seed(lambda r: r["jerk_mean"]["previous_command_gain"])
    costs = per_seed(lambda r: round(r["sparse"]["success"] - r["jerk_mean"]["success"], 5))
    cost = mean(costs)
    requested_costs = per_seed(lambda r: round(r["sparse"]["success"] - r["jerk_requested"]["success"], 5))
    requested_cost = mean(requested_costs)
    return {
        "M0_the_registered_run_with_a_usable_starting_policy": {
            "verdict": "supported" if scored else "refuted",
            "problems": list(faults),
            "base_success_range": list(BASE_SUCCESS_RANGE),
            "base_success_by_seed": [row["base"]["success"] for row in rows],
        },
        "M1_measured_on_the_mean_the_command_saturates_again": {
            "prediction": "in every seed the mean-action arm's command is at the limit on a share at least "
            f"{AT_LIMIT_ABOVE_BOTH} above the sparse arm's and at least {AT_LIMIT_ABOVE_BOTH} above the before-limit "
            "arm's",
            "verdict": judge(
                all(value >= AT_LIMIT_ABOVE_BOTH for value in above_sparse)
                and all(value >= AT_LIMIT_ABOVE_BOTH for value in above_requested)
            ),
            "above_sparse_by_seed": above_sparse,
            "above_the_before_limit_arm_by_seed": above_requested,
            "at_limit_by_seed": by_policy("saturated_steps"),
        },
        "M2_it_still_repeats_its_previous_command": {
            "prediction": f"in every seed the mean-action arm's mean repeats at least {PREVIOUS_COMMAND_GAIN} of its "
            "previous command",
            "verdict": judge(all(gain >= PREVIOUS_COMMAND_GAIN for gain in gains)),
            "previous_command_gain_by_seed": by_policy("previous_command_gain"),
        },
        "M3_without_noise_it_is_rougher_than_both": {
            "prediction": "in every seed the mean-action arm's mean-action jerk is above the sparse arm's and above "
            "the before-limit arm's",
            "verdict": judge(
                all(
                    r["jerk_mean"]["mean_action_jerk"]
                    > max(r["sparse"]["mean_action_jerk"], r["jerk_requested"]["mean_action_jerk"])
                    for r in rows
                )
            ),
            "mean_action_jerk_by_seed": by_policy("mean_action_jerk"),
        },
        "M4_it_costs_success": {
            "prediction": "the mean-action arm's mean sampled success is below the sparse arm's by "
            f"{SUCCESS_COST_RANGE[0]} to {SUCCESS_COST_RANGE[1]}",
            "verdict": judge(cost is not None and SUCCESS_COST_RANGE[0] <= cost <= SUCCESS_COST_RANGE[1]),
            "mean_cost": cost,
            "cost_by_seed": costs,
        },
        "M5_it_costs_more_success_than_measuring_before_the_limit": {
            "prediction": "the mean-action arm's mean sampled success is below the before-limit arm's",
            "verdict": judge(cost is not None and requested_cost is not None and cost > requested_cost),
            "mean_cost": cost,
            "before_limit_arm_mean_cost": requested_cost,
            "before_limit_arm_cost_by_seed": requested_costs,
        },
        "M6_the_term_it_was_trained_on_does_not_fall_below_the_starting_policys": {
            "prediction": "in every seed the mean-action arm's mean-command jerk on sampled rollouts, the measure "
            "its reward used, is above the starting policy's",
            "verdict": judge(all(r["jerk_mean"]["jerk_mean"] > r["base"]["jerk_mean"] for r in rows)),
            "mean_command_jerk_by_seed": by_policy("jerk_mean"),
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
        "tool": "tools/score_jerk_mean_action_study.py",
        "protocol": PROTOCOL,
        "registered": {
            **registered,
            "base_success_range": list(BASE_SUCCESS_RANGE),
            "at_limit_above_both": AT_LIMIT_ABOVE_BOTH,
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
    parser.add_argument("--study", type=Path, required=True, help="tools/run_jerk_mean_action_study.py output")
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
        keys = ("success", "jerk", "jerk_mean", "saturated_steps", "previous_command_gain", "mean_action_jerk")
        print(policy, {key: row.get(key) for key in keys})
    print(json.dumps({name: item["verdict"] for name, item in result["verdicts"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
