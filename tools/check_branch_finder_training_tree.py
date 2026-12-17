#!/usr/bin/env python3
"""Unregistered side check of the December 16 branch finder: does it find the cut point on its own training tree?

Runs each fold's saved weights on the previews of its TRAINING tree, split into the targets it was fitted on and the
targets held back for validation, and on every fourth approach frame of the fitted targets. Small error on fitted
targets with large error on held-back ones means the network memorised the spurs it saw; large error everywhere
would mean a defect in the input or decoding path. It uses the trainer's own loader, input and decoding, reads no
image of either fold's test tree, and is not evidence for any registered prediction.

    python tools/check_branch_finder_training_tree.py --run-dir RUN --index INDEX.json --output OUT.json

Run it from a clean clone at the commit that trained the weights.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_branch_finder as tb  # noqa: E402

FRAME_STEP = 4


def stats(errors):
    e = np.asarray(errors, float)
    return {
        "images": int(e.size),
        "median_px": round(float(np.median(e)), 2) if e.size else None,
        "mean_px": round(float(np.mean(e)), 2) if e.size else None,
        "within_6_5_px": int((e <= 6.5).sum()),
        "within_13_px": int((e <= 13.0).sum()),
    }


def uncapped(predictions, pixels):
    """Pixel error with no cap; an image with no seed counts as 1e9 px."""
    return [1e9 if p is None else float(np.linalg.norm(p - t)) for (p, _), t in zip(predictions, pixels)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True, help="Holds model_<fold>.pt for both folds")
    parser.add_argument("--index", type=Path, required=True, help="tools/build_branch_finder_index.py output")
    parser.add_argument("--output", type=Path, required=True, help="JSON file outside the repository")
    args = parser.parse_args(argv)
    import torch

    output = args.output.expanduser().resolve()
    if tb.ROOT.resolve() in output.parents:
        parser.error(f"refusing {output}: it is inside the repository")
    if output.exists():
        parser.error(f"refusing to overwrite {output}")
    torch.set_num_threads(4)
    device = torch.device("cpu")
    index = json.loads(args.index.read_text())
    head = subprocess.run(["git", "-C", str(tb.ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(
        ["git", "-C", str(tb.ROOT), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True
    )
    result = {
        "label": "unregistered diagnostic; not evidence",
        "clone_head": head.stdout.strip(),
        "tracked_tree_clean": dirty.stdout.strip() == "",
        "folds": {},
    }
    for fold, (train_tree, test_tree) in tb.FOLDS.items():
        model = tb.bf.build_model(tb.CONFIG["base_channels"])
        model.load_state_dict(torch.load(args.run_dir / f"model_{fold}.pt", map_location="cpu"))
        model.to(device)
        captures = [c for c in index["captures"] if c["tree"] == train_tree]
        assert all(c["tree"] != test_tree for c in captures)
        held = tb.validation_targets(c["target"] for c in captures)
        out = {"train_tree": train_tree, "validation_targets": sorted(held)}
        rgb, depth, pixels, meta, _ = tb.load_images(captures, previews_only=True)
        errors = uncapped(tb.predict(torch, model, rgb, depth, device), pixels)
        out["fit_previews"] = stats([e for e, m in zip(errors, meta) if m["target"] not in held])
        out["validation_previews"] = stats([e for e, m in zip(errors, meta) if m["target"] in held])
        # Per target, so that a target with many recordings does not stand for the rest.
        for name, chosen in (("fit", lambda t: t not in held), ("validation", lambda t: t in held)):
            per_target = {}
            for error, row in zip(errors, meta):
                if chosen(row["target"]):
                    per_target.setdefault(row["target"], []).append(error)
            out[f"{name}_previews_by_target"] = {target: stats(values) for target, values in sorted(per_target.items())}
            medians = [float(np.median(values)) for values in per_target.values()]
            out[f"{name}_target_medians"] = stats(medians)
        frames_only = []
        for capture in captures:
            if capture["target"] in held:
                continue
            frames_only.append(
                dict(capture, frames=capture["frames"][::FRAME_STEP], preview=dict(capture["preview"], inside=False))
            )
        rgb, depth, pixels, _, _ = tb.load_images(frames_only)
        out["fit_frames_quarter"] = stats(uncapped(tb.predict(torch, model, rgb, depth, device), pixels))
        result["folds"][fold] = out
        print(fold, json.dumps(out), flush=True)
    output.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print("wrote", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
