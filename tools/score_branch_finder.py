#!/usr/bin/env python3
"""Score the branch finder against docs/EVAL_PROTOCOL_BRANCH_FINDER_2026-12-16.md (L0 to L3). CPU only.

Two folds: trained on tree0 and tested on tree1, and the reverse. A test image is the preview a recording's tracker
was seeded on. For each one the predicted seed is compared with the oracle seed the recorder projected from the
known target point: both pixels are lifted to 3-D with the recorded depth, and the prediction is a **hit** when the
two surface points are within 8 mm. Previews whose oracle seed the recorder itself found not visible are left out:
there is nothing to land on.

Three baselines that learn nothing are scored on the same images:
  fixed_pixel         the mean oracle seed pixel of the training tree's previews. The robot is placed with the
                      known map, so the target is in much the same part of the image every time; this measures
                      how much.
  nearest_depth       the nearest surface inside a box around that pixel, two standard deviations of the
                      training tree's seed pixels wide each way.
  nearest_depth_wide  the same with the box widened by the training shift, so it covers every place the network
                      was shown a label.

A target with several recordings counts once: it is hit when more than half of its previews are.

Committed with the protocol before the registered training runs. It refuses a smoke run's predictions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "source/isaaclab_pruning") not in sys.path:
    sys.path.insert(0, str(ROOT / "source/isaaclab_pruning"))

import train_branch_finder as trainer  # noqa: E402

from isaaclab_pruning.perception import branch_finder as bf  # noqa: E402

SCHEMA_VERSION = 1
PROTOCOL = "docs/EVAL_PROTOCOL_BRANCH_FINDER_2026-12-16.md"
FOLDS = {"tree0_to_tree1": (0, 1), "tree1_to_tree0": (1, 0)}
METHODS = ("model", "fixed_pixel", "nearest_depth", "nearest_depth_wide")
#: The bar for proposing a closed-loop run with a learned seed: this share of held-out targets hit, in each fold.
CLOSED_LOOP_BAR = 0.8
WINDOW_SIGMAS = 2.0
#: The index keeps every second approach frame.
REGISTERED_STEP = 2


def usable_previews(index, tree):
    """Recordings of one tree whose preview has a visible oracle seed inside the image, by capture name."""
    return {
        capture["capture"]: capture
        for capture in index["captures"]
        if capture["tree"] == tree and capture["preview"]["inside"] and capture["preview"]["oracle_visible"]
    }


def tree_of(target_id):
    return int(str(target_id).split("_", 1)[0].removeprefix("tree"))


def fold_problems(document, fold, expected, index_sha256, code_revision):
    """Why a predictions file cannot be scored as this fold; empty when it can."""
    train_tree, test_tree = FOLDS[fold]
    problems = []
    if document.get("tool") != "tools/train_branch_finder.py" or document.get("smoke") is not False:
        problems.append("not_a_registered_training_run")
    provenance = document.get("provenance") or {}
    if provenance.get("tracked_tree_clean") is not True or provenance.get("code_revision") != code_revision:
        problems.append("not_trained_from_a_clean_tree_at_the_scored_revision")
    if document.get("config") != trainer.CONFIG:
        problems.append("not_the_registered_settings")
    if (document.get("fold"), document.get("train_tree"), document.get("test_tree")) != (fold, train_tree, test_tree):
        problems.append("not_this_fold")
    if (document.get("inputs_sha256") or {}).get("index") != index_sha256:
        problems.append("trained_on_another_index")
    seen = set((document.get("training") or {}).get("targets") or [])
    seen |= set((document.get("validation") or {}).get("targets") or [])
    if not seen or any(tree_of(target) != train_tree for target in seen):
        problems.append("a_target_outside_the_training_tree_was_trained_on")
    predicted = [row["capture"] for row in document.get("predictions") or []]
    if sorted(predicted) != sorted(expected):
        problems.append("predictions_do_not_cover_exactly_the_held_out_previews")
    return problems


def summarise(rows):
    """Hits per method over captures and over targets, and the pixel error."""
    out = {}
    for method in METHODS:
        by_target = defaultdict(list)
        for row in rows:
            by_target[row["target"]].append(bool(row[method]["hit"]))
        errors = [row[method]["error_px"] for row in rows if row[method]["error_px"] is not None]
        targets_hit = sorted(target for target, hits in by_target.items() if 2 * sum(hits) > len(hits))
        out[method] = {
            "captures": len(rows),
            "captures_hit": sum(bool(row[method]["hit"]) for row in rows),
            "targets": len(by_target),
            "targets_hit": len(targets_hit),
            "targets_missed": sorted(set(by_target) - set(targets_hit)),
            "median_error_px": round(float(np.median(errors)), 2) if errors else None,
            "no_seed": sum(row[method]["error_px"] is None for row in rows),
        }
    return out


def fold_deviations(document):
    """What is reported beside a scored fold without unscoring it."""
    epochs = (document.get("config") or {}).get("epochs")
    if document.get("epochs_run") != epochs:
        return [f"training_stopped_by_the_time_limit_after_{document.get('epochs_run')}_of_{epochs}_epochs"]
    return []


def score_fold(index, document, fold, index_sha256, code_revision, load_depth):
    train_tree, test_tree = FOLDS[fold]
    expected = usable_previews(index, test_tree)
    problems = fold_problems(document, fold, expected, index_sha256, code_revision)
    training_pixels = np.array([c["preview"]["pixel_xy"] for c in usable_previews(index, train_tree).values()], float)
    centre = bf.constant_pixel(training_pixels)
    half_window = WINDOW_SIGMAS * training_pixels.std(axis=0)
    wide_window = half_window + np.array(trainer.CONFIG["shift_px"], float)
    predicted = {row["capture"]: row["pixel_xy"] for row in document.get("predictions") or []}
    rows = []
    for name, capture in sorted(expected.items()):
        depth = load_depth(name)
        oracle, matrix = capture["preview"]["pixel_xy"], capture["camera_matrix"]
        seeds = {
            "model": predicted.get(name),
            "fixed_pixel": centre,
            "nearest_depth": bf.nearest_depth_pixel(depth, centre, half_window),
            "nearest_depth_wide": bf.nearest_depth_pixel(depth, centre, wide_window),
        }
        rows.append(
            {
                "capture": name,
                "target": capture["target"],
                **{method: bf.seed_hit(depth, matrix, seeds[method], oracle) for method in METHODS},
            }
        )
    return {
        "fold": fold,
        "train_tree": train_tree,
        "test_tree": test_tree,
        "scored": not problems,
        "problems": problems,
        "deviations": fold_deviations(document),
        "fixed_pixel_xy": [round(float(v), 2) for v in centre],
        "nearest_depth_half_window_px": [round(float(v), 2) for v in half_window],
        "nearest_depth_wide_half_window_px": [round(float(v), 2) for v in wide_window],
        "training_previews": len(training_pixels),
        "previews_left_out_oracle_not_visible": sum(
            capture["tree"] == test_tree and not (capture["preview"]["inside"] and capture["preview"]["oracle_visible"])
            for capture in index["captures"]
        ),
        "selected_epoch": document.get("selected_epoch"),
        "summary": summarise(rows),
        "rows": rows,
    }


def index_problems(index, code_revision):
    """Why the index is not the registered one; empty when it is."""
    provenance = index.get("provenance") or {}
    problems = []
    if index.get("tool") != "tools/build_branch_finder_index.py" or index.get("step") != REGISTERED_STEP:
        problems.append("not_the_registered_index_build")
    if provenance.get("tracked_tree_clean") is not True or provenance.get("code_revision") != code_revision:
        problems.append("index_not_built_from_a_clean_tree_at_the_scored_revision")
    return problems


def verdicts(folds, index_faults=()):
    scored = (
        not index_faults
        and all(fold["scored"] for fold in folds)
        and sorted(fold["fold"] for fold in folds) == sorted(FOLDS)
    )

    def compare(*others):
        if not scored:
            return "not supported: unscored fold"
        wins = [
            fold["summary"]["model"]["targets_hit"] > fold["summary"][other]["targets_hit"]
            for fold in folds
            for other in others
        ]
        return "supported" if all(wins) else "refuted"

    def rate(fold):
        model = fold["summary"]["model"]
        return model["targets_hit"] / max(model["targets"], 1)

    def counts(method):
        return {
            fold["fold"]: f"{fold['summary'][method]['targets_hit']} of {fold['summary'][method]['targets']}"
            for fold in folds
        }

    return {
        "L0_both_folds_scored": {
            "verdict": "supported" if scored else "refuted",
            "problems": {
                **({"index": list(index_faults)} if index_faults else {}),
                **{fold["fold"]: fold["problems"] for fold in folds if fold["problems"]},
            },
            "deviations": {fold["fold"]: fold["deviations"] for fold in folds if fold["deviations"]},
        },
        "L1_beats_the_fixed_pixel": {
            "prediction": "in each fold the network's seed hits more held-out targets than the fixed pixel",
            "verdict": compare("fixed_pixel"),
            "model_targets_hit": counts("model"),
            "fixed_pixel_targets_hit": counts("fixed_pixel"),
        },
        "L2_beats_the_nearest_surface": {
            "prediction": "in each fold the network's seed hits more held-out targets than the nearest surface in "
            "a box around the fixed pixel, for the narrow box and for the wide one",
            "verdict": compare("nearest_depth", "nearest_depth_wide"),
            "model_targets_hit": counts("model"),
            "nearest_depth_targets_hit": counts("nearest_depth"),
            "nearest_depth_wide_targets_hit": counts("nearest_depth_wide"),
        },
        "L3_bar_for_a_closed_loop_run": {
            "bar": f"at least {CLOSED_LOOP_BAR:.0%} of held-out targets hit in each fold",
            "verdict": "not supported: unscored fold"
            if not scored
            else ("met" if all(rate(fold) >= CLOSED_LOOP_BAR for fold in folds) else "not met"),
            "share_of_targets_hit": {fold["fold"]: round(rate(fold), 3) for fold in folds},
        },
    }


def score(index, documents, index_sha256, code_revision, load_depth):
    folds = []
    for document in documents:
        fold = document.get("fold")
        if fold not in FOLDS:
            raise ValueError(f"{fold!r} is not a registered fold")
        folds.append(score_fold(index, document, fold, index_sha256, code_revision, load_depth))
    if sorted(fold["fold"] for fold in folds) != sorted(FOLDS):
        raise ValueError("the two registered folds must be scored together")
    folds.sort(key=lambda fold: fold["fold"])
    return {
        "schema_version": SCHEMA_VERSION,
        "tool": "tools/score_branch_finder.py",
        "protocol": PROTOCOL,
        "registered": {
            "folds": {name: {"train_tree": a, "test_tree": b} for name, (a, b) in FOLDS.items()},
            "hit_tolerance_m": bf.HIT_TOLERANCE_M,
            "closed_loop_bar": CLOSED_LOOP_BAR,
            "nearest_depth_window_sigmas": WINDOW_SIGMAS,
            "nearest_depth_wide_adds_px": trainer.CONFIG["shift_px"],
            "config": trainer.CONFIG,
            "index_step": REGISTERED_STEP,
        },
        "verdicts": verdicts(folds, index_problems(index, code_revision)),
        "folds": folds,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, nargs=2, required=True, help="One file per fold")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    index = json.loads(args.index.read_text())
    index_sha256 = hashlib.sha256(args.index.read_bytes()).hexdigest()

    def load_depth(capture):
        return np.load(ROOT / capture / "preview_depth.npy").astype(np.float32).squeeze()

    documents = [json.loads(path.read_text()) for path in args.predictions]
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    result = score(index, documents, index_sha256, head.stdout.strip(), load_depth)
    dirty = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=True,
    )
    result["inputs_sha256"] = {
        "index": index_sha256,
        **{f"predictions:{path.name}": hashlib.sha256(path.read_bytes()).hexdigest() for path in args.predictions},
    }
    result["training"] = {
        document["fold"]: {
            key: document.get(key)
            for key in ("config", "selected_epoch", "epochs_run", "device", "minutes", "weights", "provenance")
        }
        for document in documents
    }
    result["provenance"] = {"code_revision": head.stdout.strip(), "tracked_tree_clean": dirty.stdout.strip() == ""}
    args.output.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    for fold in result["folds"]:
        print(
            fold["fold"],
            {
                m: f"{s['targets_hit']}/{s['targets']} targets, {s['captures_hit']}/{s['captures']} previews"
                for m, s in fold["summary"].items()
            },
        )
    print(json.dumps({name: item["verdict"] for name, item in result["verdicts"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
