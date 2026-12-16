#!/usr/bin/env python3
"""Fine-tune one starting policy with three rewards on the fast cut-approach task and measure each. CPU only.

For every seed: fit a starting policy to the scripted demonstrator, then fine-tune a copy of it with each reward
(sparse success; success scaled by a jerk term; success scaled by an action-rate term), and evaluate all four
policies on the same held-out scenes. Only the reward differs between the fine-tuned copies of one seed: they
start from the same weights and see the same training scenes and the same noise.

Protocol: docs/EVAL_PROTOCOL_JERK_REWARD_2026-12-16.md. The registered run uses the registered seeds and
settings; ``--pilot`` marks a run on other seeds or settings, which the scorer refuses.

This is a toy with exact positions and no robot (see isaaclab_pruning.policies.cut_approach_env). It says which
reward gives the smoother policy here. It says nothing about a vision-language-action model.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "source/isaaclab_pruning") not in sys.path:
    sys.path.insert(0, str(ROOT / "source/isaaclab_pruning"))

SCHEMA_VERSION = 1
PROTOCOL = "docs/EVAL_PROTOCOL_JERK_REWARD_2026-12-16.md"
#: Registered seeds. Seeds below 100 are for pilots.
SEEDS = (101, 102, 103, 104, 105)
#: Held-out scenes every policy is evaluated on, and the seed that draws them. No training stream uses it.
EVAL_SCENES = 2000
EVAL_SEED = 990001


def run_seed(seed, arms, train_config, env_config, torch, grpo, task, log):
    """One starting policy and its fine-tuned copies. Returns the evaluation of each."""
    generator = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    base = grpo.GaussianPolicy(train_config.hidden, train_config.initial_std, train_config.std_range)
    clone_error = grpo.behaviour_clone(base, generator, train_config, env_config)
    scenes = task.sample_scenes(EVAL_SCENES, torch.Generator().manual_seed(EVAL_SEED), env_config)

    def measure(policy):
        # The same evaluation noise for every policy of every seed.
        return {
            "sampled": grpo.evaluate(policy, scenes, torch.Generator().manual_seed(EVAL_SEED + 1), env_config),
            "mean_action": grpo.evaluate(
                policy, scenes, torch.Generator().manual_seed(EVAL_SEED + 1), env_config, deterministic=True
            ),
            "std": round(float(policy.std().mean().detach()), 5),
        }

    out = {"seed": seed, "clone_error": round(clone_error, 6), "base": measure(base), "arms": {}}
    log({"seed": seed, "policy": "base", **out["base"]["sampled"]})
    for arm in arms:
        policy = copy.deepcopy(base)
        # Every arm of a seed draws the same training scenes and noise.
        history = grpo.fine_tune(policy, arm, torch.Generator().manual_seed(1000 * seed + 7), train_config, env_config)
        out["arms"][arm] = {**measure(policy), "history": history[:: max(len(history) // 30, 1)]}
        log({"seed": seed, "policy": arm, **out["arms"][arm]["sampled"], "std": out["arms"][arm]["std"]})
    return out


def scripted_reference(torch, grpo, task, env_config):
    """The scripted demonstrator on the held-out scenes, as a reference that learns nothing."""

    class Scripted:
        def __init__(self, std):
            self._std = torch.full((task.ACTION_SIZE,), std, dtype=torch.float64)

        def mean(self, observation):
            return task.scripted_action(observation, env_config)

        def std(self):
            return self._std

        def log_prob(self, observation, action):
            return torch.zeros(observation.shape[0], dtype=torch.float64)

    scenes = task.sample_scenes(EVAL_SCENES, torch.Generator().manual_seed(EVAL_SEED), env_config)
    return grpo.evaluate(
        Scripted(0.0), scenes, torch.Generator().manual_seed(EVAL_SEED + 1), env_config, deterministic=True
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="New JSON file outside the repository")
    parser.add_argument("--pilot", action="store_true", help="Not the registered run; the scorer refuses it")
    parser.add_argument("--seeds", type=int, nargs="+", help="Pilot only")
    parser.add_argument("--iterations", type=int, help="Pilot only")
    parser.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE", help="Pilot only: a training setting")
    args = parser.parse_args(argv)
    if (args.seeds or args.iterations or args.set) and not args.pilot:
        parser.error("seeds and settings can only be changed in a pilot")
    output = args.output.expanduser().resolve()
    if ROOT.resolve() in output.parents:
        parser.error(f"refusing {output}: it is inside the repository")
    if output.exists():
        parser.error(f"refusing to overwrite {output}")
    import torch

    from isaaclab_pruning.policies import cut_approach_env as task
    from isaaclab_pruning.policies import grpo

    torch.set_num_threads(2)
    train_config, env_config = grpo.TrainConfig(), task.EnvConfig()
    changes = {name: json.loads(value) for name, value in (item.split("=", 1) for item in args.set)}
    if args.iterations:
        changes["iterations"] = args.iterations
    if changes:
        train_config = dataclasses.replace(train_config, **changes)
    seeds = tuple(args.seeds) if args.seeds else SEEDS
    if args.pilot and any(seed in SEEDS for seed in seeds):
        parser.error("a pilot must not use a registered seed")
    started = time.time()

    def log(row):
        print(json.dumps(row), flush=True)

    runs = [run_seed(seed, grpo.ARMS, train_config, env_config, torch, grpo, task, log) for seed in seeds]
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    dirty = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=True,
    )
    document = {
        "schema_version": SCHEMA_VERSION,
        "tool": "tools/run_jerk_reward_study.py",
        "protocol": PROTOCOL,
        "pilot": bool(args.pilot),
        "seeds": list(seeds),
        "arms": list(grpo.ARMS),
        "train_config": dataclasses.asdict(train_config),
        "env_config": dataclasses.asdict(env_config),
        "eval": {"scenes": EVAL_SCENES, "seed": EVAL_SEED},
        "scripted_demonstrator": scripted_reference(torch, grpo, task, env_config),
        "runs": runs,
        "minutes": round((time.time() - started) / 60.0, 2),
        "torch": torch.__version__,
        "provenance": {"code_revision": head.stdout.strip(), "tracked_tree_clean": dirty.stdout.strip() == ""},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
    print(
        json.dumps({"runs": len(runs), "minutes": document["minutes"], "scripted": document["scripted_demonstrator"]})
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
