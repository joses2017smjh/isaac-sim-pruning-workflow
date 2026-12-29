"""Can an open vision-language model point at the wood it is asked for, in the wrist camera's pictures?

docs/EVAL_PROTOCOL_VLM_POINTING_2026-12-28.md. Three questions a picture. What is right is worked out from the orchard's
geometry, pixel by pixel. Every answer is set against what somebody would get who does not read the question.

  python tools/score_vlm_pointing.py ask --group unseen --model <folder> --shard 1/4 --output part_1.json
  python tools/score_vlm_pointing.py score part_*.json --output docs/evidence/vlm_pointing_2026-12-28.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "source/isaaclab_pruning"), str(ROOT / "tools")]

import measure_branch_network as mbn  # noqa: E402
import score_map_seed as sms  # noqa: E402

FORM = ' Point on the wood itself. Answer only with JSON: [{"point_2d": [x, y], "label": "wood"}]'
SCENE = "This is a close-up of a leafless fruit tree. "
QUESTIONS = {
    "middle": SCENE + "Point to the thin side shoot that is closest to the middle of the picture." + FORM,
    "left": SCENE + "Point to the thin side shoot that is furthest to the left in the picture." + FORM,
    "thick": SCENE + "Point to the thickest piece of wood in the picture, the trunk or a main branch." + FORM,
}
#: The model sees the picture upright and at twice its size, and answers on a scale of 0 to 1000.
LARGER, SCALE = 2, 1000.0
#: An answer this close to a pixel of the right wood counts. On a dot at a known place the model was at most 8 off at
#: half the size it is given here, and at most 4 off at this size.
REACH_PX = 6
#: Wood further away than this is background, in metres. A shoot needs this many pixels to be asked for. Shoots that are
#: this close to being the nearest to the middle, or the leftmost, are right as well.
FAR_M, FEWEST_PX, TIE_PX = 1.5, 40, 15
#: What the model sees in place of the background.
GREY = 190
THIN, THICK, OTHER = 1, 2, 0
ON_WOOD, RIGHT, APART = 0.90, 0.50, 0.30


def pictures(group):
    """``[(root, run)]`` of a group. The unseen one is that of the map-seed study, targets seen or not."""
    if group == "development":
        return [(root, run) for root, run, _, _ in sms.group("development")]
    return [(root, run) for (root, run, _), _ in sms.members("unseen", sms.read_wood()[2])]


def place(answer, width, height):
    """The pixel of an answer in the upright picture, or None."""
    found = re.search(r"\[\s*(\d+(?:\.\d+)?)\s*,?\s+(\d+(?:\.\d+)?)\s*\]", answer)
    if not found:
        return None
    x, y = float(found[1]) / SCALE * width, float(found[2]) / SCALE * height
    return [x, y] if x <= width and y <= height else None


def shown(rgb, depth, near_only=True):
    """The picture the model gets: upright, twice its size, and without what the depth camera puts in the background."""
    from PIL import Image

    rgb = np.array(rgb)
    if near_only:
        rgb[~((depth > 0) & (depth < FAR_M))] = GREY
    picture = Image.fromarray(np.ascontiguousarray(rgb[::-1, ::-1]))
    return picture.resize((picture.width * LARGER, picture.height * LARGER), Image.LANCZOS)


def ask(root_runs, folder, threads, near_only=True, say=print):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    torch.set_num_threads(threads)
    model = Qwen3VLForConditionalGeneration.from_pretrained(folder, dtype=torch.float32).eval()
    processor = AutoProcessor.from_pretrained(folder)
    rows = []
    for root, run in root_runs:
        picture = shown(*mbn.read_preview(run, root)[:2], near_only)
        row = {"root": str(root), "run": run, "answers": {}, "seconds": {}}
        for name, question in QUESTIONS.items():
            content = [{"type": "image", "image": picture}, {"type": "text", "text": question}]
            given = processor.apply_chat_template(
                [{"role": "user", "content": content}],
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
            began = time.time()
            with torch.inference_mode():
                out = model.generate(**given, max_new_tokens=60, do_sample=False)
            row["answers"][name] = processor.batch_decode(
                out[:, given["input_ids"].shape[1] :], skip_special_tokens=True
            )[0]
            row["seconds"][name] = round(time.time() - began, 1)
        rows.append(row)
        say(json.dumps(row), flush=True)
    return rows


def label(root, run, wood):
    """What every pixel of the upright picture shows: ``(kind, shoot)``, and the pixel's shoot as a number."""
    import known_map_planner as kmp
    from replay_jaw_self_mask import preview_transform

    from isaaclab_pruning.perception.map_seed import surface_points

    tree, names, numbers = wood
    report = json.loads((Path(root) / run / "report.json").read_text())
    _, depth, camera, _ = mbn.read_preview(run, root)
    view = np.asarray(preview_transform(report), float)
    shift, turn = kmp.placement_from_report(report)
    points = surface_points(depth, camera).reshape(-1, 3)
    use = np.isfinite(points).all(axis=1) & (depth.reshape(-1) > 0) & (depth.reshape(-1) < FAR_M)
    on = np.full(len(points), -1)
    in_orchard = (points[use] @ view[:3, :3].T + view[:3, 3] - shift) @ np.asarray(turn)
    apart, index = tree.query(in_orchard, distance_upper_bound=sms.ON_WOOD_M)
    found = np.where(np.isfinite(apart), numbers[np.minimum(index, len(numbers) - 1)], -1)
    on[use] = found
    on = on.reshape(depth.shape)[::-1, ::-1]
    thick = np.array([name.endswith(("_BRANCH", "_TRUNK")) for name in names])
    kind = np.where(on < 0, OTHER, np.where(thick[on], THICK, THIN))
    return kind, on


def nearest(pixels, x, y):
    return pixels[np.argmin((pixels[:, 1] - x) ** 2 + (pixels[:, 0] - y) ** 2)]


def judge(kind, on, answers):
    """One picture. ``None`` if it has no thin shoot or no thick wood to ask for."""
    height, width = kind.shape
    shoots = [n for n in np.unique(on[kind == THIN]) if (on == n).sum() >= FEWEST_PX]
    if not shoots or (kind == THICK).sum() < FEWEST_PX:
        return None
    wood = np.argwhere(kind != OTHER)
    middle = (width / 2, height / 2)
    spots = {n: np.argwhere(on == n) for n in shoots}
    from_middle = {n: np.hypot(at[:, 1] - middle[0], at[:, 0] - middle[1]).min() for n, at in spots.items()}
    from_left = {n: at[:, 1].min() for n, at in spots.items()}
    right = {
        name: np.isin(on, [n for n in shoots if gap[n] <= min(gap.values()) + TIE_PX])
        for name, gap in (("middle", from_middle), ("left", from_left))
    }
    right["thick"] = kind == THICK
    # Somebody who does not read: the wood nearest to the middle, whatever the question. And a rule without a model,
    # which finds wood in the depth picture and knows left from middle, but not thin from thick.
    still = nearest(wood, *middle)
    rule = {"middle": still, "left": wood[np.argmin(wood[:, 1])], "thick": still}
    out = {}
    for name, answer in answers.items():
        spot = place(answer, width, height)
        row = {"answered": spot is not None, "wood": False, "right": False, "thin": False}
        if spot:
            gap = np.hypot(wood[:, 1] - spot[0], wood[:, 0] - spot[1])
            row["wood"] = bool(gap.min() <= REACH_PX)
            row["thin"] = row["wood"] and bool(kind[tuple(wood[gap.argmin()])] == THIN)
            own = np.argwhere(right[name])
            row["right"] = bool(np.hypot(own[:, 1] - spot[0], own[:, 0] - spot[1]).min() <= REACH_PX)
            row["spot"] = [round(value, 1) for value in spot]
        row["still_right"] = bool(right[name][tuple(still)])
        row["rule_right"] = bool(right[name][tuple(rule[name])])
        row["chance_right"] = round(float(right[name].sum() / len(wood)), 4)
        out[name] = row
    return {"shoots": len(shoots), "thin_share": round(float((kind == THIN).sum() / len(wood)), 3), "questions": out}


def interval(values, groups, draws=10000, seed=20261228):
    """A mean and its 95% interval, whole groups drawn again."""
    keys = sorted(set(groups))
    sums = np.array([[sum(v for v, g in zip(values, groups) if g == key), groups.count(key)] for key in keys], float)
    pick = np.random.default_rng(seed).integers(len(keys), size=(draws, len(keys)))
    means = sums[pick, 0].sum(axis=1) / sums[pick, 1].sum(axis=1)
    return [round(float(value), 3) for value in (np.mean(values), *np.percentile(means, [2.5, 97.5]))]


def summary(rows):
    groups = [row["shoot"] for row in rows]

    def share(name, key):
        return interval([float(row["questions"][name][key]) for row in rows], groups)

    out = {
        name: {
            key: share(name, key)
            for key in ("answered", "wood", "right", "thin", "still_right", "rule_right", "chance_right")
        }
        for name in QUESTIONS
    }
    asked = [
        0.5 * (row["questions"]["middle"]["thin"] + row["questions"]["left"]["thin"])
        - row["questions"]["thick"]["thin"]
        for row in rows
    ]

    def ahead(of, names):
        gaps = [np.mean([row["questions"][n]["right"] - float(row["questions"][n][of]) for n in names]) for row in rows]
        return interval([float(gap) for gap in gaps], groups)

    out["thin_when_asked_minus_when_not"] = interval(asked, groups)
    out["ahead_of_not_reading"] = ahead("still_right", list(QUESTIONS))
    out["ahead_of_the_rule"] = ahead("rule_right", ["middle", "left"])
    on_wood = np.mean([row["questions"][name]["wood"] for row in rows for name in QUESTIONS])
    out["statements"] = {
        "V1 on wood": bool(on_wood >= ON_WOOD),
        "V2 closest to the middle": bool(out["middle"]["right"][0] >= RIGHT),
        "V3 furthest to the left": bool(out["left"]["right"][0] >= RIGHT),
        "V4 tells thin from thick": bool(out["thin_when_asked_minus_when_not"][0] >= APART),
        "V5 ahead of not reading": bool(out["ahead_of_not_reading"][1] > 0.0),
        "V6 ahead of a rule without a model": bool(out["ahead_of_the_rule"][1] > 0.0),
    }
    out["on_wood_all_questions"] = round(float(on_wood), 3)
    return out


def score(answered):
    from scipy.spatial import cKDTree

    points, names, pieces = sms.read_wood()
    called, numbers = np.unique(names, return_inverse=True)
    wood = cKDTree(points), [str(name) for name in called], numbers
    rows, left_out = [], []
    for row in answered:
        target = json.loads((Path(row["root"]) / row["run"] / "report.json").read_text())["blender_scene"]["target"]
        judged = judge(*label(row["root"], row["run"], wood), row["answers"])
        if judged is None:
            left_out.append(row["run"])
            continue
        rows.append(
            {"run": row["run"], "shoot": pieces[sms.short(target["id"])][0], **judged, "answers": row["answers"]}
        )
    return {"summary": summary(rows), "pictures": len(rows), "left_out": left_out, "rows": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("ask", "score"))
    parser.add_argument("parts", type=Path, nargs="*")
    parser.add_argument("--group", choices=("development", "unseen"), default="unseen")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--shard", default="1/1")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--with-background", action="store_true", help="development only: leave the background in")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "ask":
        number, of = map(int, args.shard.split("/"))
        if args.with_background and args.group != "development":
            parser.error("the background is only left in on the development group")
        rows = ask(pictures(args.group)[number - 1 :: of], str(args.model), args.threads, not args.with_background)
        args.output.write_text(json.dumps({"group": args.group, "rows": rows}, indent=1) + "\n")
        return 0
    parts = [json.loads(path.read_text()) for path in args.parts]
    document = {"schema_version": 1, "kind": "vlm_pointing", "group": parts[0]["group"], "questions": QUESTIONS}
    document.update(score([row for part in parts for row in part["rows"]]))
    args.output.write_text(json.dumps(document, indent=1) + "\n")
    print(json.dumps(document["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
