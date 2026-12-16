#!/usr/bin/env python3
"""Train the branch finder on one tree's recordings and predict seeds on the other tree's previews. Needs a GPU.

One fold of docs/EVAL_PROTOCOL_BRANCH_FINDER_2026-12-16.md: every training image shows a spur on one tree, every
test image a spur on the other. The network (isaaclab_pruning.perception.branch_finder) reads a wrist RGB-D image
and returns a heatmap; its peak is the predicted seed pixel.

  training    previews and approach frames of the training tree, from tools/build_branch_finder_index.py. A
              frame is used only if the recorded depth under its label is within 20 mm of the label's depth, the
              recorder's own test of whether a seed is visible.
  validation  every fourth target of the training tree, by component number. It picks the epoch. The test tree
              is never used to pick anything.
  test        the other tree's previews whose oracle seed the recorder found visible. Predicted once, at the end.

It writes the predictions and the training record as one JSON file, and the weights beside it. It does not judge
the predictions: tools/score_branch_finder.py does, from the recorded depth.

``--smoke`` trains two epochs on a few recordings and predicts only on validation previews of the training tree.
It touches no test image, and the scorer refuses its output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "source/isaaclab_pruning") not in sys.path:
    sys.path.insert(0, str(ROOT / "source/isaaclab_pruning"))

from isaaclab_pruning.perception import branch_finder as bf  # noqa: E402

SCHEMA_VERSION = 1
PROTOCOL = "docs/EVAL_PROTOCOL_BRANCH_FINDER_2026-12-16.md"
#: Fold name -> (training tree, test tree).
FOLDS = {"tree0_to_tree1": (0, 1), "tree1_to_tree0": (1, 0)}
#: The recorder's seed check: the depth under a seed must be this close to the target's depth.
VISIBLE_TOLERANCE_M = 0.02
VALIDATION_EVERY = 4
#: Registered training settings. Changing one is a new experiment.
CONFIG = {
    "epochs": 30,
    # Images are drawn with replacement, every target equally often, so an epoch is a number of steps and not a
    # pass over the data. Both folds train for the same 2,400 steps.
    "steps_per_epoch": 80,
    "batch_size": 16,
    "learning_rate": 2.0e-3,
    "weight_decay": 1.0e-4,
    "base_channels": 24,
    "label_sigma_px": bf.LABEL_SIGMA_PX,
    "shift_px": [32, 24],
    "brightness": 0.3,
    "channel_gain": 0.1,
    "noise": 0.02,
    "seed": 20261216,
}
ERROR_CAP_PX = 50.0


def component(target_id):
    return int(str(target_id).rsplit("_", 1)[1])


def validation_targets(targets):
    """Every fourth target by component number, starting with the fourth."""
    ordered = sorted(set(targets), key=component)
    return {target for position, target in enumerate(ordered) if position % VALIDATION_EVERY == VALIDATION_EVERY - 1}


def smoke_captures(captures, tree, limit=16):
    """A few recordings of one tree, spread over its targets, for the smoke run."""
    by_target = {}
    for capture in captures:
        if capture["tree"] == tree:
            by_target.setdefault(capture["target"], capture)
    return [by_target[target] for target in sorted(by_target, key=component)][:limit]


def items_of(capture, previews_only=False):
    """``(kind, frame index, rgb path, depth path, pixel, z)`` for each labelled image of one recording."""
    run_dir = ROOT / capture["capture"]
    preview = capture["preview"]
    out = []
    if preview["inside"] and preview["oracle_visible"]:
        out.append(
            ("preview", None, run_dir / "preview_wrist.png", run_dir / "preview_depth.npy", preview["pixel_xy"], None)
        )
    if not previews_only:
        for sample in capture["frames"]:
            name = f"{sample['index']:05d}"
            out.append(
                (
                    "frame",
                    sample["index"],
                    run_dir / "frames" / f"wrist_{name}.png",
                    run_dir / "frames" / f"depth_{name}.npy",
                    sample["pixel_xy"],
                    sample["z_m"],
                )
            )
    return out


def load_one(item):
    """One image as arrays, or the reason it is left out."""
    from PIL import Image

    kind, index, rgb_path, depth_path, pixel, z = item
    width, height = bf.IMAGE_WH
    try:
        depth = np.load(depth_path).astype(np.float32).squeeze()
        rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
    except (OSError, ValueError):
        return None, "unreadable_image"
    if rgb.shape != (height, width, 3) or depth.shape != (height, width):
        return None, "unexpected_image_size"
    if kind == "frame":
        measured = bf.depth_at(depth, pixel)
        if measured is None or abs(measured - z) > VISIBLE_TOLERANCE_M:
            return None, "label_not_on_a_visible_surface"
    return (rgb, depth.astype(np.float16)), None


def load_images(captures, previews_only=False, threads=8):
    """Arrays for a list of recordings: images, depths, label pixels and one meta row per image."""
    items, meta = [], []
    for capture in captures:
        for item in items_of(capture, previews_only):
            items.append(item)
            meta.append({"capture": capture["capture"], "target": capture["target"], "kind": item[0], "index": item[1]})
    dropped = Counter()
    with ThreadPoolExecutor(max_workers=threads) as pool:
        loaded = list(pool.map(load_one, items))
    keep = [position for position, (arrays, reason) in enumerate(loaded) if arrays is not None]
    for _, reason in loaded:
        if reason:
            dropped[reason] += 1
    width, height = bf.IMAGE_WH
    rgb = np.zeros((len(keep), height, width, 3), np.uint8)
    depth = np.zeros((len(keep), height, width), np.float16)
    for row, position in enumerate(keep):
        rgb[row], depth[row] = loaded[position][0]
    pixels = np.array([items[position][4] for position in keep], np.float32).reshape(-1, 2)
    return rgb, depth, pixels, [meta[position] for position in keep], dict(dropped)


def to_input(torch, rgb, depth, device):
    """The network input for a batch, the same numbers as branch_finder.network_input."""
    colour = torch.as_tensor(rgb, device=device).permute(0, 3, 1, 2).float() / 255.0
    z = torch.as_tensor(np.asarray(depth, np.float32), device=device)
    usable = torch.isfinite(z) & (z > 0.0)
    z = torch.where(usable, z.clamp(max=bf.DEPTH_CLIP_M), torch.full_like(z, bf.DEPTH_CLIP_M)) / bf.DEPTH_CLIP_M
    return torch.cat([colour, z[:, None]], dim=1)


def augment(torch, x, pixels, generator, config):
    """Shift each image by whole pixels and jitter its colour. The label moves with the image."""
    batch, _, height, width = x.shape
    max_dx, max_dy = config["shift_px"]
    dx = torch.randint(-max_dx, max_dx + 1, (batch,), generator=generator, device=x.device)
    dy = torch.randint(-max_dy, max_dy + 1, (batch,), generator=generator, device=x.device)
    moved_x, moved_y = pixels[:, 0] + dx, pixels[:, 1] + dy
    border = 8
    stays = (
        (moved_x >= border) & (moved_x <= width - 1 - border) & (moved_y >= border) & (moved_y <= height - 1 - border)
    )
    dx, dy = torch.where(stays, dx, torch.zeros_like(dx)), torch.where(stays, dy, torch.zeros_like(dy))
    out = torch.zeros_like(x)
    out[:, 3] = 1.0  # uncovered pixels read as far away
    for row in range(batch):
        sx, sy = int(dx[row]), int(dy[row])
        source = x[row, :, max(-sy, 0) : height - max(sy, 0), max(-sx, 0) : width - max(sx, 0)]
        out[row, :, max(sy, 0) : height - max(-sy, 0), max(sx, 0) : width - max(-sx, 0)] = source
    gain = 1.0 + config["brightness"] * (2.0 * torch.rand((batch, 1, 1, 1), generator=generator, device=x.device) - 1.0)
    tint = 1.0 + config["channel_gain"] * (
        2.0 * torch.rand((batch, 3, 1, 1), generator=generator, device=x.device) - 1.0
    )
    noise = config["noise"] * torch.randn(out[:, :3].shape, generator=generator, device=x.device)
    out[:, :3] = (out[:, :3] * gain * tint + noise).clamp(0.0, 1.0)
    return out, torch.stack([pixels[:, 0] + dx, pixels[:, 1] + dy], dim=1)


def labels(torch, pixels, height, width, sigma):
    """Gaussian heatmaps with their peak, exactly 1, on the pixel nearest each label."""
    centre = torch.round(pixels)
    ys = torch.arange(height, device=pixels.device).view(1, height, 1)
    xs = torch.arange(width, device=pixels.device).view(1, 1, width)
    squared = (xs - centre[:, 0].view(-1, 1, 1)) ** 2 + (ys - centre[:, 1].view(-1, 1, 1)) ** 2
    return torch.exp(-squared / (2.0 * sigma**2)).unsqueeze(1)


def focal_loss(torch, logits, target, alpha=2.0, beta=4.0):
    """Penalty-reduced focal loss for one peak per image (the CenterNet form)."""
    predicted = torch.sigmoid(logits.float()).clamp(1.0e-4, 1.0 - 1.0e-4)
    positive = (target >= 1.0 - 1.0e-6).float()
    positive_loss = -(torch.log(predicted) * (1.0 - predicted) ** alpha * positive).sum(dim=(1, 2, 3))
    negative_loss = -(torch.log(1.0 - predicted) * predicted**alpha * (1.0 - target) ** beta * (1.0 - positive)).sum(
        dim=(1, 2, 3)
    )
    return ((positive_loss + negative_loss) / positive.sum(dim=(1, 2, 3)).clamp(min=1.0)).mean()


def predict(torch, model, rgb, depth, device, batch_size=32):
    """Seed pixel and peak value for each image."""
    out = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(rgb), batch_size):
            x = to_input(torch, rgb[start : start + batch_size], depth[start : start + batch_size], device)
            heat = torch.sigmoid(model(x).float())[:, 0].cpu().numpy()
            out.extend(bf.decode_heatmap(h) for h in heat)
    return out


def pixel_errors(predictions, pixels):
    return [
        ERROR_CAP_PX if pixel is None else min(float(np.linalg.norm(pixel - truth)), ERROR_CAP_PX)
        for (pixel, _), truth in zip(predictions, pixels)
    ]


def balanced_error(errors, targets):
    """Mean pixel error with every target weighing the same, however many images it has."""
    by_target = {}
    for error, target in zip(errors, targets):
        by_target.setdefault(target, []).append(error)
    return float(np.mean([np.mean(values) for values in by_target.values()])) if by_target else None


def train(torch, arrays, validation, config, device, log, max_minutes=None):
    """Train, pick the epoch with the lowest validation error, and return the model with its history.

    The validation error is the mean over validation targets of each target's mean pixel error, so a target
    with many recordings does not pick the epoch on its own.
    """
    rgb, depth, pixels, meta = arrays
    generator = torch.Generator(device=device).manual_seed(config["seed"])
    torch.manual_seed(config["seed"])
    model = bf.build_model(config["base_channels"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    steps_per_epoch = config["steps_per_epoch"] or max(len(rgb) // config["batch_size"], 1)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config["learning_rate"], total_steps=steps_per_epoch * config["epochs"]
    )
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    # Each target is drawn equally often, however many recordings it has.
    counts = Counter(row["target"] for row in meta)
    weights = torch.tensor([1.0 / counts[row["target"]] for row in meta], dtype=torch.float64)
    sampler = torch.Generator().manual_seed(config["seed"])
    height, width = rgb.shape[1:3]
    history, best, started = [], None, time.time()
    for epoch in range(config["epochs"]):
        model.train()
        order = torch.multinomial(weights, steps_per_epoch * config["batch_size"], replacement=True, generator=sampler)
        total = 0.0
        for step in range(steps_per_epoch):
            rows = np.sort(order[step * config["batch_size"] : (step + 1) * config["batch_size"]].numpy())
            x = to_input(torch, rgb[rows], depth[rows], device)
            x, moved = augment(torch, x, torch.as_tensor(pixels[rows], device=device), generator, config)
            target = labels(torch, moved, height, width, config["label_sigma_px"])
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(x)
            loss = focal_loss(torch, logits, target)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            total += float(loss.detach())
        errors = pixel_errors(predict(torch, model, validation[0], validation[1], device), validation[2])
        row = {
            "epoch": epoch + 1,
            "train_loss": round(total / steps_per_epoch, 5),
            "validation_error_px": round(balanced_error(errors, validation[3]), 3) if errors else None,
            "validation_median_error_px": round(float(np.median(errors)), 3) if errors else None,
            "minutes": round((time.time() - started) / 60.0, 2),
        }
        history.append(row)
        log(json.dumps(row))
        score = row["validation_error_px"] if errors else row["train_loss"]
        if best is None or score < best[0]:
            best = (
                score,
                epoch + 1,
                {name: value.detach().cpu().clone() for name, value in model.state_dict().items()},
            )
        if max_minutes is not None and (time.time() - started) / 60.0 > max_minutes:
            log(f"time limit reached after epoch {epoch + 1}")
            break
    model.load_state_dict(best[2])
    return model, history, best[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", type=Path, required=True, help="tools/build_branch_finder_index.py output")
    parser.add_argument("--fold", choices=sorted(FOLDS), required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory outside the repository")
    parser.add_argument("--smoke", action="store_true", help="Two epochs on a few recordings; no test image is read")
    parser.add_argument("--max-minutes", type=float, help="Stop training after the epoch that crosses this")
    parser.add_argument("--allow-cpu", action="store_true", help="For tests only")
    args = parser.parse_args(argv)
    import torch

    output_dir = args.output_dir.expanduser().resolve()
    if ROOT.resolve() in output_dir.parents or output_dir == ROOT.resolve():
        parser.error(f"refusing {output_dir}: it is inside the repository")
    name = f"{'smoke_' if args.smoke else ''}{args.fold}"
    predictions_path, weights_path = output_dir / f"predictions_{name}.json", output_dir / f"model_{name}.pt"
    if predictions_path.exists() or weights_path.exists():
        parser.error(f"refusing to overwrite {predictions_path} or {weights_path}")
    if not torch.cuda.is_available() and not args.allow_cpu:
        parser.error("no GPU is visible; this is not a CPU job")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    index = json.loads(args.index.read_text())
    train_tree, test_tree = FOLDS[args.fold]
    config = dict(CONFIG)
    captures = [capture for capture in index["captures"] if capture["tree"] == train_tree]
    if args.smoke:
        config["epochs"], config["steps_per_epoch"] = 2, None  # one pass over the few smoke images per epoch
        captures = smoke_captures(index["captures"], train_tree)
    held = validation_targets(capture["target"] for capture in captures)
    started = time.time()
    rgb, depth, pixels, meta, dropped = load_images(captures)
    is_validation = np.array([row["target"] in held for row in meta], bool)
    fit = (
        rgb[~is_validation],
        depth[~is_validation],
        pixels[~is_validation],
        [m for m in meta if m["target"] not in held],
    )
    validation_meta = [row for row in meta if row["target"] in held]
    validation = (
        rgb[is_validation],
        depth[is_validation],
        pixels[is_validation],
        [row["target"] for row in validation_meta],
    )
    print(
        f"loaded {len(rgb)} images in {time.time() - started:.0f} s; {int(is_validation.sum())} for validation",
        flush=True,
    )
    if len(fit[0]) < config["batch_size"]:
        parser.error("too few training images")
    model, history, selected = train(
        torch, fit, validation, config, device, lambda text: print(text, flush=True), args.max_minutes
    )
    validation_predictions = predict(torch, model, *validation[:2], device)
    validation_errors = pixel_errors(validation_predictions, validation[2])
    if args.smoke:
        # The smoke run reports on validation previews of the training tree and reads nothing from the test tree.
        chosen = [position for position, row in enumerate(validation_meta) if row["kind"] == "preview"]
        test_meta = [validation_meta[position] for position in chosen]
        test_predictions = [validation_predictions[position] for position in chosen]
        test_dropped = {}
    else:
        test_captures = [capture for capture in index["captures"] if capture["tree"] == test_tree]
        test_rgb, test_depth, _, test_meta, test_dropped = load_images(test_captures, previews_only=True)
        test_predictions = predict(torch, model, test_rgb, test_depth, device)
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    dirty = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=True,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), weights_path)
    document = {
        "schema_version": SCHEMA_VERSION,
        "tool": "tools/train_branch_finder.py",
        "protocol": PROTOCOL,
        "fold": args.fold,
        "smoke": bool(args.smoke),
        "train_tree": train_tree,
        "test_tree": None if args.smoke else test_tree,
        "config": config,
        "selected_epoch": selected,
        "epochs_run": len(history),
        "history": history,
        "training": {
            "images": len(fit[0]),
            "targets": sorted({row["target"] for row in fit[3]}),
            "dropped": dropped,
        },
        "validation": {
            "images": int(is_validation.sum()),
            "targets": sorted(held),
            "error_px": round(balanced_error(validation_errors, validation[3]), 3) if validation_errors else None,
            "median_error_px": round(float(np.median(validation_errors)), 3) if validation_errors else None,
        },
        "test_dropped": test_dropped,
        "predictions": [
            {
                "capture": row["capture"],
                "target": row["target"],
                "pixel_xy": None if pixel is None else [round(float(v), 3) for v in pixel],
                "peak": round(float(peak), 5),
            }
            for row, (pixel, peak) in zip(test_meta, test_predictions)
        ],
        "weights": {"file": weights_path.name, "sha256": hashlib.sha256(weights_path.read_bytes()).hexdigest()},
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "minutes": round((time.time() - started) / 60.0, 2),
        "inputs_sha256": {"index": hashlib.sha256(args.index.read_bytes()).hexdigest()},
        "provenance": {"code_revision": head.stdout.strip(), "tracked_tree_clean": dirty.stdout.strip() == ""},
    }
    predictions_path.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "fold": args.fold,
                "smoke": bool(args.smoke),
                "selected_epoch": selected,
                "validation_median_error_px": document["validation"]["median_error_px"],
                "predictions": len(document["predictions"]),
                "minutes": document["minutes"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
