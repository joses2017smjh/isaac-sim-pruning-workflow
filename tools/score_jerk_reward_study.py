#!/usr/bin/env python3
"""Score the jerk-reward study against docs/EVAL_PROTOCOL_JERK_REWARD_2026-12-16.md (J0 to J6). CPU only.

Reads the one file tools/run_jerk_reward_study.py writes. J1 to J5 use the *sampled* evaluation: each policy run
with its own learned noise on the same 2,000 held-out scenes. J6 uses the mean-action evaluation, the same
policies without noise. Per seed there is one starting policy and three fine-tuned copies of it, so the arms are
compared within a seed.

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
if str(ROOT / "source/isaaclab_pruning") not in sys.path:
    sys.path.insert(0, str(ROOT / "source/isaaclab_pruning"))

import run_jerk_reward_study as study  # noqa: E402

SCHEMA_VERSION = 1
PROTOCOL = "docs/EVAL_PROTOCOL_JERK_REWARD_2026-12-16.md"
#: J0: the starting policy must leave room to improve and room to get worse.
BASE_SUCCESS_RANGE = (0.60, 0.95)
#: J1: the sparse arm gains at least this much success over the starting policy, in every seed.
SPARSE_GAIN = 0.05
#: J2: the jerk arm's jerk is at most this share of the sparse arm's, in every seed.
JERK_RATIO = 0.6
#: J3: the jerk arm's mean success is below the sparse arm's by an amount in this range.
SUCCESS_COST_RANGE = (0.01, 0.06)
#: J4: the jerk arm beats the action-rate arm on success in at least this many seeds.
JERK_OVER_RATE_SEEDS = 4
#: J5: how the jerk arm gets smooth. Its command is at the limit on at least this share of steps, and its mean
#: repeats at least this much of its previous command, in every seed.
SATURATED_SHARE = 0.65
PREVIOUS_COMMAND_GAIN = 0.4
#: Independent noise of standard deviation s on each of three axes gives a second difference whose mean length
#: is sqrt(6) * s * 2 * sqrt(2 / pi). Reported beside each policy's jerk: the share of that which is measured.
INDEPENDENT_NOISE_JERK = 3.909


def registered_settings():
    from isaaclab_pruning.policies import cut_approach_env as task
    from isaaclab_pruning.policies import grpo

    return {
        "arms": list(grpo.ARMS),
        "seeds": list(study.SEEDS),
        "train_config": json.loads(json.dumps(dataclasses.asdict(grpo.TrainConfig()))),
        "env_config": json.loads(json.dumps(dataclasses.asdict(task.EnvConfig()))),
        "eval": {"scenes": study.EVAL_SCENES, "seed": study.EVAL_SEED},
    }


def complete(document, arms):
    """Every run in the file has a starting policy and every arm, so its table can be drawn."""
    runs = document.get("runs") or []
    return bool(runs) and all(run.get("base") and set(run.get("arms") or {}) == set(arms) for run in runs)


def problems(document, registered, code_revision):
    """Why this file is not the registered run; empty when it is."""
    out = []
    if document.get("tool") != "tools/run_jerk_reward_study.py" or document.get("pilot") is not False:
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
    """One row per seed: the sampled evaluation of the starting policy and of each arm, with the mean-action
    success and jerk beside it."""
    keys = (
        "success",
        "hazard_contact",
        "timeout",
        "jerk",
        "action_rate",
        "saturated_steps",
        "previous_command_gain",
        "steps_on_successes",
    )

    def one(result):
        row = {key: result["sampled"].get(key) for key in keys}
        row["std"] = result["std"]
        row["mean_action_success"] = result["mean_action"].get("success")
        row["mean_action_jerk"] = result["mean_action"].get("jerk")
        if row["jerk"] is not None and row["std"]:
            row["jerk_over_independent_noise"] = round(row["jerk"] / (INDEPENDENT_NOISE_JERK * row["std"]), 4)
        return row

    rows = []
    for run in document.get("runs") or []:
        rows.append({"seed": run["seed"], "base": one(run["base"]), **{a: one(r) for a, r in run["arms"].items()}})
    return rows


def mean(values):
    values = [value for value in values if value is not None]
    return round(sum(values) / len(values), 5) if values else None


def verdicts(rows, faults):
    unscored = "not supported: not the registered run"
    seeds = len(rows)
    base_ok = bool(rows) and all(
        BASE_SUCCESS_RANGE[0] <= row["base"]["success"] <= BASE_SUCCESS_RANGE[1] for row in rows
    )
    scored = not faults and base_ok

    def judge(holds):
        return unscored if not scored else ("supported" if holds else "refuted")

    gains = [round(row["sparse"]["success"] - row["base"]["success"], 5) for row in rows] if not faults else []
    ratios = [round(row["jerk"]["jerk"] / row["sparse"]["jerk"], 4) for row in rows] if not faults else []
    costs = [round(row["sparse"]["success"] - row["jerk"]["success"], 5) for row in rows] if not faults else []
    over_rate = [round(row["jerk"]["success"] - row["action_rate"]["success"], 5) for row in rows] if not faults else []
    at_limit = [row["jerk"]["saturated_steps"] for row in rows] if not faults else []
    repeats = [row["jerk"]["previous_command_gain"] for row in rows] if not faults else []
    cost = mean(costs)
    return {
        "J0_the_registered_run_with_a_usable_starting_policy": {
            "verdict": "supported" if scored else "refuted",
            "problems": list(faults),
            "base_success_range": list(BASE_SUCCESS_RANGE),
            "base_success_by_seed": [row["base"]["success"] for row in rows],
        },
        "J1_sparse_fine_tuning_raises_success": {
            "prediction": f"the sparse arm gains at least {SPARSE_GAIN} success over the starting policy in every seed",
            "verdict": judge(all(gain >= SPARSE_GAIN for gain in gains)),
            "gain_by_seed": gains,
        },
        "J2_the_jerk_term_makes_it_smoother": {
            "prediction": f"the jerk arm's jerk is at most {JERK_RATIO} of the sparse arm's in every seed",
            "verdict": judge(all(ratio <= JERK_RATIO for ratio in ratios)),
            "jerk_ratio_by_seed": ratios,
        },
        "J3_and_it_costs_success": {
            "prediction": "the jerk arm's mean success is below the sparse arm's by "
            f"{SUCCESS_COST_RANGE[0]} to {SUCCESS_COST_RANGE[1]}",
            "verdict": judge(cost is not None and SUCCESS_COST_RANGE[0] <= cost <= SUCCESS_COST_RANGE[1]),
            "mean_cost": cost,
            "cost_by_seed": costs,
        },
        "J4_the_jerk_term_keeps_more_success_than_the_action_rate_term": {
            "prediction": f"the jerk arm's success is above the action-rate arm's in at least {JERK_OVER_RATE_SEEDS} "
            f"of {seeds} seeds",
            "verdict": judge(sum(difference > 0 for difference in over_rate) >= JERK_OVER_RATE_SEEDS),
            "difference_by_seed": over_rate,
        },
        "J5_the_smoothness_comes_from_the_limit_and_from_repeating_the_command": {
            "prediction": f"in every seed the jerk arm's command is at the limit on at least {SATURATED_SHARE} of "
            f"steps and its mean repeats at least {PREVIOUS_COMMAND_GAIN} of its previous command",
            "verdict": judge(
                all(share >= SATURATED_SHARE for share in at_limit)
                and all(gain >= PREVIOUS_COMMAND_GAIN for gain in repeats)
            ),
            "at_limit_by_seed": at_limit,
            "previous_command_gain_by_seed": repeats,
            "sparse_at_limit_by_seed": [row["sparse"]["saturated_steps"] for row in rows] if not faults else [],
            "sparse_previous_command_gain_by_seed": [row["sparse"]["previous_command_gain"] for row in rows]
            if not faults
            else [],
        },
        "J6_without_its_noise_the_jerk_arm_is_rougher_not_smoother": {
            "prediction": "in every seed the jerk arm's mean-action jerk is above the starting policy's and above "
            "the sparse arm's",
            "verdict": judge(
                all(
                    row["jerk"]["mean_action_jerk"] > row["base"]["mean_action_jerk"]
                    and row["jerk"]["mean_action_jerk"] > row["sparse"]["mean_action_jerk"]
                    for row in rows
                )
            ),
            "mean_action_jerk_by_seed": [
                {policy: row[policy]["mean_action_jerk"] for policy in ("base", "sparse", "jerk", "action_rate")}
                for row in rows
            ]
            if not faults
            else [],
        },
    }


def summary(rows):
    """Means over seeds, per policy, for the result table."""
    if not rows:
        return {}
    return {
        policy: {key: mean(row[policy].get(key) for row in rows) for key in rows[0][policy]}
        for policy in ("base", *study_arms(rows))
    }


def study_arms(rows):
    return [key for key in rows[0] if key not in ("seed", "base")] if rows else []


def score(document, code_revision, registered=None):
    registered = registered or registered_settings()
    faults = problems(document, registered, code_revision)
    # A refused file still gets its table, when it has one; only the verdicts are withheld.
    rows = table(document) if complete(document, registered["arms"]) else []
    return {
        "schema_version": SCHEMA_VERSION,
        "tool": "tools/score_jerk_reward_study.py",
        "protocol": PROTOCOL,
        "registered": {
            **registered,
            "base_success_range": list(BASE_SUCCESS_RANGE),
            "sparse_gain": SPARSE_GAIN,
            "jerk_ratio": JERK_RATIO,
            "success_cost_range": list(SUCCESS_COST_RANGE),
            "jerk_over_rate_seeds": JERK_OVER_RATE_SEEDS,
            "saturated_share": SATURATED_SHARE,
            "previous_command_gain": PREVIOUS_COMMAND_GAIN,
        },
        "verdicts": verdicts(rows, faults),
        "mean_over_seeds": summary(rows),
        "scripted_demonstrator": document.get("scripted_demonstrator"),
        "by_seed": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=Path, required=True, help="tools/run_jerk_reward_study.py output")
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
        keys = ("success", "jerk", "saturated_steps", "previous_command_gain", "std", "mean_action_jerk")
        print(policy, {key: row.get(key) for key in keys})
    print(json.dumps({name: item["verdict"] for name, item in result["verdicts"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
