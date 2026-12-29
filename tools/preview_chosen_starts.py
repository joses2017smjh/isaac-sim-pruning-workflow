"""Starts chosen from a map, in the simulator: can the arm wait there, and does the first picture show its spur?

docs/EVAL_PROTOCOL_START_PREVIEW_2026-12-29.md. tools/choose_start_view.py chose the starts by geometry alone. Here the
simulator judges them, in two parts:

  the arm      every spur, from home and from its chosen start, with the simulator's physics on a CPU
               (hpc/inner/check_start_pose.py)
  the picture  spurs that home cannot start, one per shoot, in one preview job on a GPU (tools/run_preview_sweep.py)

  python tools/preview_chosen_starts.py lists --export export.npz
  python tools/preview_chosen_starts.py judge-arm <folder of reports> --output docs/evidence/...
  python tools/preview_chosen_starts.py judge-pictures <batch folder> --export export.npz --output docs/evidence/...
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "source/isaaclab_pruning"), str(ROOT / "tools")]

import choose_start_view as view  # noqa: E402
import score_map_seed as sms  # noqa: E402

EVIDENCE = ROOT / "docs/evidence"
STUDY = EVIDENCE / "start_view_2026-12-28.json"
GROUND = EVIDENCE / "ground_screen_2026-11-25.json"
KNOWN = EVIDENCE / "start_pose_clearance_2026-12-27.json"
STARTS = EVIDENCE / "starts_to_check_2026-12-29.json"
REGISTER = EVIDENCE / "eval_targets_start_preview_2026-12-29.json"
SEED, DRAW = 20261229, 0
#: Unscored spurs at the head of the preview job, from the study's development group: one turned to the side and one
#: turned upwards. The starts are the ones the study chose.
SMOKE = {
    "tree1_22885": {"joints_rad": [-0.2975, -0.7029, 1.7057, -0.8583, -0.7332, 0.0062]},
    "tree1_8721": {"joints_rad": [0.0499, -1.0919, 1.3644, -0.9189, -0.7582, 0.6365]},
}
#: Where the arm comes to rest at home in every recorded run. Sent there with its weight carried it does not pass the
#: tree on its way down, so this tells the place apart from the way.
HOME_AT_REST_RAD = [-0.0002, -0.5279, 1.2371, -0.56, -0.6986, 0.0]
#: The recorder's own limit on the contact force, and how near its start the arm has to rest.
CONTACT_N, AT_REST_DEG = 5.0, 0.5
#: Fewer complete pictures than this decide nothing.
FEWEST = 25


def study():
    """The study's spurs, without those for which the arm at home is beneath the orchard's ground."""
    beneath = {
        f"tree{r['tree']}_{r['first_vertex']}" for r in json.loads(GROUND.read_text())["rows"] if r["any_beneath"]
    }
    return [row for row in json.loads(STUDY.read_text())["rows"] if row["target"] not in beneath]


def map_error(target):
    return [round(float(value), 5) for value in view.errors(target)[DRAW]]


def starts_to_check(rows):
    out = []
    for row in rows:
        error = map_error(row["target"])
        for start, joints in (("home", None), ("home_held", HOME_AT_REST_RAD)):
            out.append({"target": row["target"], "start": start, "joints_rad": joints, "map_error_m": error})
        if "start" in row:
            joints = row["start"]["joints_rad"]
            out.append({"target": row["target"], "start": "chosen", "joints_rad": joints, "map_error_m": error})
    return out


def picked(rows, refused, seed=SEED):
    """One spur of every shoot that home cannot start and that has a chosen start, those the simulator refused first."""
    shoots = {}
    for row in rows:
        if "start" in row and row["home_room_mm"] < 1000 * view.CLEAR_M:
            shoots.setdefault(row["shoot"], []).append(row)
    draw = random.Random(f"{seed}:start preview")
    one_each = []
    for shoot in sorted(shoots):
        known = [row for row in shoots[shoot] if row["target"] in refused]
        one_each.append(draw.choice(known or shoots[shoot]))
    draw.shuffle(one_each)
    return sorted(one_each, key=lambda row: row["target"] not in refused)


def workshop(export_path):
    """What is needed to place an orchard: the planner, its robot, the export, the arm at home and all wood by name."""
    import known_map_planner as kmp

    with np.load(export_path, allow_pickle=False) as data:
        export = {name: data[name] for name in data.files}
    robot, _ = kmp.load_robot(str(kmp.URDF_DEFAULT))
    recorded = json.loads((Path(kmp.RUNS_DEFAULT) / kmp.RECORDED["14944"] / "report.json").read_text())
    return kmp, robot, export, recorded["initial_control_state"]["joint_pos"][0]


def numbers(target):
    return (int(part) for part in target.removeprefix("tree").split("_"))


def register_row(target, joints, shop, **more):
    kmp, robot, export, home = shop
    tree, vertex = numbers(target)
    place = view.Place(kmp, robot, export, tree, vertex, home)
    return {
        "target_tree_index": tree,
        "component_first_vertex": vertex,
        "chosen_start": {"joints_rad": joints, "map_error_m": map_error(target)},
        "expected": {
            "tool_position_m": [round(float(value), 5) for value in robot.kin.tool_pose(np.asarray(joints, float))[0]],
            "camera_in_tool_m": [round(float(value), 5) for value in place.mount],
            "camera_turn_in_tool": [[round(float(value), 6) for value in line] for line in place.camera_turn],
        },
        **more,
    }


def write_lists(shop):
    rows = study()
    refused = {key for key, one in json.loads(KNOWN.read_text())["spurs"].items() if one["outcome"] == "refused"}
    starts = starts_to_check(rows)
    body = ",\n".join("  " + json.dumps(one) for one in starts)
    STARTS.write_text(f'{{\n "schema_version": 1,\n "kind": "starts_to_check",\n "starts": [\n{body}\n ]\n}}\n')
    chosen = [register_row(target, start["joints_rad"], shop, smoke=True) for target, start in SMOKE.items()]
    for row in picked(rows, refused):
        chosen.append(
            register_row(
                row["target"],
                row["start"]["joints_rad"],
                shop,
                shoot=row["shoot"],
                refused_at_home_before=row["target"] in refused,
                home_room_mm=row["home_room_mm"],
            )
        )
    head = {
        "schema_version": 1,
        "scope": "Previews from starts chosen from a map. No frame is recorded and the arm is never commanded.",
        "selection_rule": (
            "The test group of docs/EVAL_PROTOCOL_START_VIEW_2026-12-28.md without the spurs beneath the ground, whose "
            "home pose has under 5 mm of room and that have a chosen start: one spur per shoot, those the simulator "
            "has refused at home first, each part shuffled. Two smoke spurs before them are never scored."
        ),
        "chosen_starts": True,
        "seed": SEED,
        "target_count": len(chosen),
    }
    body = ",\n".join("  " + json.dumps(one) for one in chosen)
    REGISTER.write_text(json.dumps(head, indent=1)[:-2] + f',\n "targets": [\n{body}\n ]\n}}\n')
    print(f"{len(starts)} starts of {len(rows)} spurs; {len(chosen) - 2} spurs for the job, {len(SMOKE)} smoke")


def by_shoot(rows, test):
    shoots = {}
    for row in rows:
        shoots.setdefault(row["shoot"], []).append(float(test(row)))
    return {shoot: float(np.mean(values)) for shoot, values in shoots.items()}


def starts(report):
    """The arm waits where it was sent and touches nothing. A run without a result is not a start."""
    return bool(report and report["ok"] and not report["refused"])


def judge_arm(reports, rows):
    out = []
    for row in rows:
        one = {"target": row["target"], "shoot": row["shoot"], "home_room_mm": row["home"][DRAW]["room_mm"]}
        for start in ("home", "home_held", "chosen") if "start" in row else ("home", "home_held"):
            report = reports.get((row["target"], start))
            one[start] = {"starts": starts(report)}
            if report and report["ok"]:
                one[start].update(
                    contact_n=round(report["startup_contact_force_n"], 2),
                    most_contact_n=round(report["largest_contact_on_the_way_n"], 2),
                    off_deg=round(report["largest_joint_error_deg"], 3),
                )
        out.append(one)
    has = [one for one in out if "chosen" in one]
    accepted = [one for one in has if one["chosen"]["starts"]]
    home = by_shoot(out, lambda one: one["home"]["starts"])
    chosen = by_shoot(out, lambda one: one.get("chosen", {}).get("starts", False))
    share = float(np.mean([one["chosen"]["starts"] for one in has]))
    off = max(one["chosen"]["off_deg"] for one in accepted)
    gain = sms.interval([chosen[shoot] - home[shoot] for shoot in home])
    agree = [(one["home_room_mm"] >= 0) == one["home"]["starts"] for one in out]
    return {
        "spurs": len(out),
        "shoots": len(home),
        "without_a_result": sum(
            "contact_n" not in one[k] for one in out for k in ("home", "home_held", "chosen") if k in one
        ),
        "chosen_starts": len(has),
        "chosen_accepted": len(accepted),
        "chosen_touched_nothing_at_any_time": sum(one["chosen"].get("most_contact_n") == 0 for one in has),
        "furthest_from_the_start_deg": off,
        "starts_at_home": sms.interval(list(home.values())),
        "starts_at_home_with_the_weight_carried": sms.interval(
            list(by_shoot(out, lambda one: one["home_held"]["starts"]).values())
        ),
        "starts_where_chosen": sms.interval(list(chosen.values())),
        "chosen_minus_home": gain,
        "home_as_the_model_said": {"spurs": sum(agree), "of": len(agree)},
        "statements": {
            "A1 the simulator accepts at least 97% of the chosen starts": share >= 0.97,
            "A2 the arm rests within 0.5 degrees of the start": off <= AT_REST_DEG,
            "A3 more spurs can be started than from home": gain["low"] > 0,
        },
    }, out


def judge_pictures(batch, shop, arm):
    """Every scored spur the job started: the seed from the rendered depth picture, against the wood."""
    from isaaclab_pruning.perception.map_seed import seed_from_map

    kmp, robot, export, home = shop
    wood = sms.read_wood()
    said = {row["target"]: row["chosen"][DRAW] for row in study() if "chosen" in row}
    on_a_cpu = {row["target"]: row["chosen"]["starts"] for row in arm if "chosen" in row}
    plan = json.loads((batch / "plan.json").read_text())["runs"]
    out = []
    for spur in json.loads((batch / "preview_sweep_results.json").read_text())["spurs"]:
        planned = plan[spur["index"]]
        if planned.get("smoke"):
            continue
        target = f"tree{planned['target_tree_index']}_{planned['component_first_vertex']}"
        row = {"target": target, "shoot": wood[2][target][0], "complete": spur["preview_complete"]}
        row["model_said_good"] = bool(view.good(said[target]))
        row["starts"], row["starts_on_a_cpu"] = spur["passed_startup_check"], on_a_cpu[target]
        out.append(row)
        if not row["complete"]:
            row.update(on="no picture", good=False, error=spur["error"])
            continue
        report = json.loads((batch / spur["output"] / "report.json").read_text())
        depth = np.load(batch / spur["output"] / "preview_depth.npy")
        start = report["chosen_start"]
        place = view.Place(kmp, robot, export, *numbers(target), home)
        shift = np.asarray(start["map_error_m"])
        pose, camera = np.asarray(report["initial_tool_pose_wxyz"][0]), report["camera"]
        turn = kmp.quat_wxyz_to_R(pose[3:])
        where = pose[:3] + turn @ np.asarray(camera["wrist_position_in_tool_m"])
        facing = turn @ np.asarray(camera["wrist_rotation_in_tool_ros"])
        found = seed_from_map(depth, kmp.K_CAM, (np.asarray(start["told_target_w_m"]) - where) @ facing)
        if "refused" in found:
            row.update(on="refused", why=found["refused"])
        else:
            row.update(view.Judge(wood, row["shoot"])(place, where - shift, facing, found))
        modelled = place.depth(np.asarray(start["joints_at_rest_rad"]), shift)
        both = np.isfinite(depth) & (depth > 0) & (modelled > 0)
        row.update(
            good=bool(sms.is_good(row)),
            seed_seen=spur["oracle_visible"],
            depth_off_mm=round(1000 * float(np.median(np.abs(depth - modelled)[both])), 2),
        )
    pictures = [row for row in out if row["complete"]]
    count = len(pictures)

    def share(test, of):
        return float(np.mean([test(row) for row in of])) if of else 0.0

    good = share(lambda row: row["good"], out)
    wrong = share(sms.is_wrong, pictures)
    same = share(lambda row: row["good"] == row["model_said_good"], out)
    near = share(lambda row: row["depth_off_mm"] <= 2, pictures)
    return {
        "spurs": len(out),
        "pictures": count,
        "good_seed": sms.interval([row["good"] for row in out]) if out else None,
        "model_said_good": share(lambda row: row["model_said_good"], out),
        "on_wrong_wood": wrong,
        "as_the_model_said": same,
        "start_as_part_a_said": sum(row["starts"] == row["starts_on_a_cpu"] for row in out),
        "seed_seen": share(lambda row: row["seed_seen"] is True, pictures),
        "enough_pictures": count >= FEWEST,
        "statements": {
            "B1 a picture for at least 95%": share(lambda row: row["complete"], out) >= 0.95,
            "B2 a good seed for at least 80%": good >= 0.80,
            "B3 on wrong wood in at most 15%": wrong <= 0.15,
            "B4 good or not as the model said for at least 85%": same >= 0.85,
            "B5 the depth picture is the modelled one, within 2 mm, for at least 95%": near >= 0.95,
        },
    }, out


def write(path, kind, summary, rows):
    head = {"schema_version": 1, "kind": kind, "summary": summary}
    body = ",\n".join("  " + json.dumps(row) for row in rows)
    path.write_text(json.dumps(head, indent=1)[:-2] + f',\n "rows": [\n{body}\n ]\n}}\n')
    print(json.dumps(summary, indent=1))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("lists", "judge-arm", "judge-pictures"))
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("--export", type=Path, help="the orchard's meshes, as tools/known_map_planner.py streams them")
    parser.add_argument("--arm", type=Path, help="judge-pictures: the judged Part A")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.command == "lists":
        write_lists(workshop(args.export))
    elif args.command == "judge-arm":
        reports = [json.loads(path.read_text()) for path in sorted(args.folder.glob("*.json"))]
        write(
            args.output, "chosen_starts_arm", *judge_arm({(r["target"], r["asked_for"]): r for r in reports}, study())
        )
    else:
        arm = json.loads(args.arm.read_text())["rows"]
        write(args.output, "chosen_starts_pictures", *judge_pictures(args.folder, workshop(args.export), arm))
    return 0


if __name__ == "__main__":
    sys.exit(main())
