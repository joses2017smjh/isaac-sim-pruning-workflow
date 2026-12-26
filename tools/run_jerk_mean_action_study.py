#!/usr/bin/env python3
"""The second jerk-reward follow-up: jerk measured on the policy's mean command. CPU only.

The December 16 follow-up measured the jerk term on the command as requested, before the 10 mm limit. That closed
one way to satisfy the term without being smooth (asking for more than the limit) and left the other: the policy
repeating its previous command, which filters its own noise. Its protocol named the next lever: measure the term
on the mean action. This study fine-tunes the same kind of starting policy with three rewards: sparse success, the
jerk term on the requested command (``jerk_requested``, as on December 16), and the same term on the policy's mean
command at the states the rollout visited, before its noise and before the limit (``jerk_mean``). Everything else
is the earlier studies' code and settings: the seed loop, the held-out scenes and the evaluation noise come from
``tools/run_jerk_reward_study.py``.

Protocol: docs/EVAL_PROTOCOL_JERK_MEAN_ACTION_2026-12-26.md. The registered run uses the registered seeds;
``--pilot`` marks a run on other seeds or settings, which the scorer refuses.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "source/isaaclab_pruning", ROOT / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import run_jerk_reward_study as earlier  # noqa: E402

SCHEMA_VERSION = 1
PROTOCOL = "docs/EVAL_PROTOCOL_JERK_MEAN_ACTION_2026-12-26.md"
#: Registered seeds. Seeds below 100 are for pilots; 101 to 105 and 201 to 205 belong to the two earlier studies.
SEEDS = (301, 302, 303, 304, 305)
EARLIER_SEEDS = (*earlier.SEEDS, 201, 202, 203, 204, 205)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="New JSON file outside the repository")
    parser.add_argument("--pilot", action="store_true", help="Not the registered run; the scorer refuses it")
    parser.add_argument("--seeds", type=int, nargs="+", help="Pilot only")
    parser.add_argument("--iterations", type=int, help="Pilot only")
    args = parser.parse_args(argv)
    if (args.seeds or args.iterations) and not args.pilot:
        parser.error("seeds and settings can only be changed in a pilot")
    output = args.output.expanduser().resolve()
    if ROOT.resolve() in output.parents:
        parser.error(f"refusing {output}: it is inside the repository")
    if output.exists():
        parser.error(f"refusing to overwrite {output}")
    seeds = tuple(args.seeds) if args.seeds else SEEDS
    if args.pilot and any(seed in SEEDS or seed in EARLIER_SEEDS for seed in seeds):
        parser.error("a pilot must not use a registered seed of this study or an earlier one")
    import torch

    from isaaclab_pruning.policies import cut_approach_env as task
    from isaaclab_pruning.policies import grpo

    torch.set_num_threads(2)
    train_config, env_config = grpo.TrainConfig(), task.EnvConfig()
    if args.iterations:
        train_config = dataclasses.replace(train_config, iterations=args.iterations)
    started = time.time()

    def log(row):
        print(json.dumps(row), flush=True)

    arms = grpo.MEAN_ACTION_ARMS
    runs = [earlier.run_seed(seed, arms, train_config, env_config, torch, grpo, task, log) for seed in seeds]
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    dirty = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=True,
    )
    document = {
        "schema_version": SCHEMA_VERSION,
        "tool": "tools/run_jerk_mean_action_study.py",
        "protocol": PROTOCOL,
        "pilot": bool(args.pilot),
        "seeds": list(seeds),
        "arms": list(arms),
        "train_config": dataclasses.asdict(train_config),
        "env_config": dataclasses.asdict(env_config),
        "eval": {"scenes": earlier.EVAL_SCENES, "seed": earlier.EVAL_SEED},
        "scripted_demonstrator": earlier.scripted_reference(torch, grpo, task, env_config),
        "runs": runs,
        "minutes": round((time.time() - started) / 60.0, 2),
        "torch": torch.__version__,
        "provenance": {"code_revision": head.stdout.strip(), "tracked_tree_clean": dirty.stdout.strip() == ""},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"runs": len(runs), "minutes": document["minutes"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
