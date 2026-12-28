"""Does a clearance check at the arm's commanded start pose predict start-up refusals better than at the settled one?

The home check (tools/home_overlap_check.py) reads a clearance computed where the arm comes to rest: the shoulder
sags from the commanded -0.650 rad to -0.528. The simulator places the arm at the commanded pose and lets it sag
before it measures contact, so a layout can be clear where the arm rests and overlap where it starts.

For every spur whose start-up the simulator has judged, this computes the known-map planner's clearance (its robot
hulls, its placed orchard, its clearance function; nothing in tools/known_map_planner.py is changed) at five joint
poses on the line from the commanded pose to the settled one, and counts how three rules agree with the recorder:

  settled     refused when the clearance at the settled pose is below zero: the October rule
  commanded   the same at the commanded pose
  sag         refused when any of the five is below zero

It was written on December 27, 2026, to explain one refusal the October rule missed, after every outcome it is
compared with was known. It is a comparison of rules on known outcomes, not a test of one. CPU only.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from home_overlap_check import SEARCH, STARTUP_CONTACT_LIMIT_N, load_search, sha256  # noqa: E402

#: Where on the line from the commanded pose (0) to the settled one (1) the clearance is computed.
FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
RULES = {
    "settled": lambda clearances: clearances[-1],
    "commanded": lambda clearances: clearances[0],
    "sag": min,
}


def collect_layouts(paths):
    """One layout per spur, with every start-up contact force the recorder wrote for it."""
    layouts, read = {}, 0
    for path in paths:
        try:
            report = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            continue
        read += 1
        scene, force = report.get("blender_scene"), report.get("startup_contact_force_n")
        if force is None or not isinstance(scene, dict):
            continue
        vertices = ((scene.get("target") or {}).get("source_component") or {}).get("source_vertex_indices")
        if not vertices:
            continue
        tree = scene.get("target_tree_index", 1 if str(scene.get("tree_path", "")).endswith("Tree1") else 0)
        key = f"tree{int(tree)}_{int(min(vertices))}"
        layout = layouts.setdefault(
            key,
            {
                "tree": int(tree),
                "vertices": vertices,
                "translation_w_m": scene["translation_w_m"],
                "yaw_degrees": scene["yaw_degrees"],
                "forces_n": [],
            },
        )
        layout["forces_n"].append(float(force))
    return layouts, read


def outcome(forces):
    """What the recorder did with a layout: "refused", "started", or "mixed" when its runs differ."""
    refused = {force > STARTUP_CONTACT_LIMIT_N for force in forces}
    return "mixed" if len(refused) == 2 else ("refused" if refused.pop() else "started")


def count(spurs):
    """Each rule against the recorder: agreements, refusals it missed and false alarms."""
    table = {}
    for name, rule in RULES.items():
        cells = {"refused_refused": 0, "starts_started": 0, "starts_refused": 0, "refused_started": 0}
        for spur in spurs.values():
            if spur["outcome"] == "mixed":
                continue
            predicted = "refused" if rule(spur["clearance_m"]) < 0 else "starts"
            cells[f"{predicted}_{spur['outcome']}"] += 1
        table[name] = {
            "spurs": sum(cells.values()),
            "agree": cells["refused_refused"] + cells["starts_started"],
            "refusals_missed": cells["starts_refused"],
            "false_alarms": cells["refused_started"],
            "cells": cells,
        }
    clear_at_rest = [s for s in spurs.values() if s["clearance_m"][-1] >= 0 and min(s["clearance_m"]) < 0]
    table["overlaps_on_the_way_and_clear_at_rest"] = {
        "spurs": len(clear_at_rest),
        "refused": sum(s["outcome"] == "refused" for s in clear_at_rest),
        "started": sum(s["outcome"] == "started" for s in clear_at_rest),
    }
    return table


_STATE: dict = {}


def _load(export_path, urdf, commanded, settled):
    import known_map_planner as planner
    import numpy as np

    with np.load(export_path, allow_pickle=False) as data:
        export = {name: data[name] for name in data.files}
    line = [np.asarray(commanded) + f * (np.asarray(settled) - np.asarray(commanded)) for f in FRACTIONS]
    _STATE.update(planner=planner, export=export, robot=planner.load_robot(urdf)[0], poses=line)


def _one(item):
    key, layout = item
    planner = _STATE["planner"]
    translation, rotation = planner.placement_from_report({"blender_scene": layout})
    orchard = planner.Orchard(_STATE["export"], translation, rotation, layout["tree"], layout["vertices"])
    nearest = []
    for pose in _STATE["poses"]:
        links = planner.clearance2(_STATE["robot"], orchard, pose)
        link = min(links, key=lambda name: links[name]["min_m"])
        nearest.append(
            (links[link]["min_m"], link, f"{links[link]['nearest']}:{links[link]['component_first_vertex']}")
        )
    return key, {
        "outcome": outcome(layout["forces_n"]),
        "largest_startup_contact_n": max(layout["forces_n"]),
        "runs": len(layout["forces_n"]),
        "clearance_m": [entry[0] for entry in nearest],
        "nearest": [f"{entry[1]} to {entry[2]}" for entry in nearest],
    }


def main(argv=None):
    import known_map_planner as planner
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-root", type=Path, action="append", default=[], help="<root>/<batch>/run_*/report.json")
    parser.add_argument("--sweep", type=Path, action="append", default=[], help="A preview sweep's batch directory")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--isaac-python", default=planner.ISAAC_PYTHON_DEFAULT, help="Python with pxr")
    parser.add_argument("--output", required=True, type=Path, help="New JSON file; never overwritten")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    paths = [path for root in args.runs_root for path in sorted(root.glob("*/run_*/report.json"))]
    paths += [path for batch in args.sweep for path in sorted(batch.glob("previews/run_*/report.json"))]
    layouts, read = collect_layouts(paths)
    reference = json.loads((Path(planner.RUNS_DEFAULT) / planner.RECORDED["14944"] / "report.json").read_text())
    commanded = [float(reference["initial_joint_position_rad"][name]) for name in planner.ARM_JOINTS]
    settled = [float(value) for value in reference["initial_control_state"]["joint_pos"][0]]
    inputs = {}
    with tempfile.TemporaryDirectory() as folder:
        export_path = str(Path(folder) / "export.npz")
        np.savez(export_path, **planner.stream_export(planner.EXPORT_DEFAULT, args.isaac_python, inputs))
        with ProcessPoolExecutor(
            args.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_load,
            initargs=(export_path, str(planner.URDF_DEFAULT), commanded, settled),
        ) as pool:
            spurs = dict(sorted(pool.map(_one, sorted(layouts.items()), chunksize=4)))
    units = load_search(ROOT / SEARCH)["units"]
    gaps = [abs(s["clearance_m"][-1] - units[k]["home_min_clear_m"]) for k, s in spurs.items() if k in units]
    document = {
        "schema_version": 1,
        "label": (
            "Three clearance rules against the recorder's start-up check, compared after every outcome was known. "
            "Not a test of any of them."
        ),
        "fractions_from_commanded_to_settled": list(FRACTIONS),
        "commanded_joints_rad": commanded,
        "settled_joints_rad": settled,
        "reports_read": read,
        "spurs_compared": len(spurs),
        "settled_pose_against_the_october_file": {"spurs": len(gaps), "largest_difference_m": max(gaps)},
        "code_sha256": {
            name: sha256(ROOT / name) for name in ("tools/start_pose_clearance.py", "tools/known_map_planner.py")
        },
        "export_sha256": {Path(path).name: digest for path, digest in inputs.items()},
        "counts": count(spurs),
        "spurs": spurs,
    }
    args.output.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {k: document[k] for k in ("spurs_compared", "settled_pose_against_the_october_file", "counts")}, indent=2
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
