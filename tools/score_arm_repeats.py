#!/usr/bin/env python3
"""Did a finished closed-loop run end differently on the corrected arm? docs/EVAL_PROTOCOL_ARM_REPEATS_2026-12-28.md

Each repeat is compared with the recorded runs of the same setting on the same spur. A repeat is

  unchanged     same outcome, same reason for stopping, same grader checks failed
  changed       anything else
  not_measured  no finished run, another configuration than the plan's, or an arm that did not rest where the
                corrected one does. An arm refused at the start leans on wood, so it is told by its file instead

A spur whose recorded runs were all refused at the start, for touching wood before the arm moved, is repeated as a
preview (--preview-dir): the recorder stops after the start, and the start decides. Refused again is unchanged.

``forecast_fits`` is about the path alone: the planner cannot see the tracker, so a clear path fits a tracker stop.
``first_tracker_refusal`` says why the tracker stopped, if it did.

The numbers beside it (frames, contact, how far the piece fell) are reported and decide nothing. The grader is the
one that graded the originals, and these runs are never pooled with theirs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import plan_arm_repeats as plan_tool  # noqa: E402
from run_vision_experiment import configuration_matches, robot_matches, run_label, verify_snapshot  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SELECTION = ROOT / "docs/evidence/arm_repeats_selection_2026-12-28.json"
FORECAST = ROOT / "docs/evidence/arm_repeats_forecast_2026-12-28.json"
#: The two arms rest about 30 mm apart. A run used the corrected one if its tool rested this close to where that
#: arm was measured to rest.
REST_TOLERANCE_M = 0.003
NUMBERS = (
    "applied_vision_command_frames",
    "maximum_captured_contact_force_n",
    "maximum_post_detach_drop_m",
    "final_home_error_m",
    "post_detach_retreat_frames",
)


def grade_numbers(grade):
    metrics = grade.get("metrics") or {}
    events = metrics.get("detach_event_frame_indexes") or []
    return {"detach_frame": events[0] if events else None, **{key: metrics.get(key) for key in NUMBERS}}


def end_of_run(result, report, grade):
    """The run's result in the same words as the recorded runs' (plan_arm_repeats.recorded_runs)."""
    outcome, reason = result.get("task_outcome"), report.get("stopped_reason")
    if (report.get("startup_contact_force_n") or 0.0) > plan_tool.START_CONTACT_LIMIT_N:
        outcome, reason = "refused_at_start", "startup_contact"
    failed = sorted(name for name, value in grade["checks"].items() if value is not True)
    return {"outcome": outcome, "stopped_reason": reason, "checks_failed": failed}


def first_tracker_refusal(frames):
    """The first frame the tracker did not accept, and why. Later frames only say that it is lost."""
    for frame in frames:
        seen = (frame.get("live_vision") or {}).get("measurement") or {}
        if seen.get("state") not in (None, "tracking"):
            return {
                "frame": frame.get("index"),
                "state": seen["state"],
                "patch_elements_left": seen.get("jaw_mask_patch_unmasked"),
                "jaw_was_closing": bool(frame.get("visual_jaw_closure_progress") or 0),
            }
    return None


def arm_at_rest(report, forecast_unit):
    """How far the tool rested from where each arm rests, and whether that is the corrected arm."""
    pose = (report.get("initial_tool_pose_wxyz") or [None])[0]
    if pose is None:
        return {"ok": False, "why": "the run recorded no rest pose"}
    apart = {
        arm: sum((a - b) ** 2 for a, b in zip(pose[:3], forecast_unit[arm]["tool_at_rest_m"], strict=True)) ** 0.5
        for arm in ("old", "new")
    }
    return {
        "ok": apart["new"] <= REST_TOLERANCE_M < apart["old"],
        "from_the_corrected_arm_m": apart["new"],
        "from_the_old_arm_m": apart["old"],
    }


def score_run(plan, index, output, originals, forecast_unit):
    """One repeat against the recorded runs of its setting."""
    row = plan["runs"][index]
    base = {
        "layout": forecast_unit["layout"],
        "strategy": row["strategy"]["name"],
        "run": output.name,
        "original_runs": [other["run"] for other in originals],
        "original_end": {
            key: originals[0][key] for key in ("outcome", "stopped_reason", "checks_failed", "checks_passed")
        },
        "originals_all_the_same": plan_tool.the_same(originals),
        "forecast": forecast_unit["new"]["expected"],
    }
    files = {name: output / f"{name}.json" for name in ("experiment_result", "report", "sequence_grade")}
    missing = [name for name, path in files.items() if not path.is_file()]
    if missing:
        return {**base, "verdict": "not_measured", "why": f"missing: {', '.join(missing)}"}
    result, report, grade = (json.loads(path.read_text()) for path in files.values())
    end = end_of_run(result, report, grade)
    arm = arm_at_rest(report, forecast_unit)
    # A start in contact is refused before the first frame, so the report has no frames and no tracker to compare.
    # That is a result. Its spur and its robot are what there is to check.
    if end["outcome"] == "refused_at_start":
        spur_id = f"tree{row['target_tree_index']}_SPUR_component_{row['component_first_vertex']}"
        on_spur = ((report.get("blender_scene") or {}).get("target") or {}).get("id") == spur_id
        configured = on_spur and robot_matches(report.get("provenance") or {}, row["robot"])
    else:
        configured = configuration_matches(report, row, plan)
    out = {**base, "end": end, "arm": arm, "configuration_matches": configured, "numbers": grade_numbers(grade)}
    frames = output / "frames.json"
    out["first_tracker_refusal"] = (
        first_tracker_refusal(json.loads(frames.read_text())["frames"]) if frames.is_file() else None
    )
    # Wood that stops an arm at the start also moves it off its rest pose. The robot's file then says which arm it was.
    arm_known = arm["ok"] or end["outcome"] == "refused_at_start"
    if end["outcome"] == "runtime_failure" or not configured or not arm_known:
        return {**out, "verdict": "not_measured", "why": "the run, its configuration or its arm is not the planned one"}
    same = plan_tool.end_of(end) == plan_tool.end_of(originals[0])
    fits = plan_tool.agrees_with_record(forecast_unit["new"]["expected"], [end["stopped_reason"]])
    return {**out, "verdict": "unchanged" if same else "changed", "forecast_fits": fits}


def check_smoke(row, output, forecast_unit):
    """The unscored preview that comes first. No full run is submitted unless it passed."""
    path = output / "report.json"
    report = json.loads(path.read_text()) if path.is_file() else {}
    force = report.get("startup_contact_force_n")
    checks = {
        "the_start_was_written": report.get("stage") == "preview_only",
        "the_report_names_the_corrected_arm": robot_matches(report.get("provenance") or {}, row["robot"]),
        "the_arm_rests_where_forecast": arm_at_rest(report, forecast_unit)["ok"],
        "nothing_touches": force is not None and force <= plan_tool.START_CONTACT_LIMIT_N,
    }
    return {"layout": forecast_unit["layout"], "checks": checks, "passed": all(checks.values())}


def score_preview(row, output, originals, forecast_unit):
    """A repeat that is decided at the start: whether the arm touches wood before it moves, as it did before."""
    base = {
        "layout": forecast_unit["layout"],
        "strategy": row["strategy"]["name"],
        "run": output.name,
        "preview_only": True,
        "original_runs": [other["run"] for other in originals],
        "original_end": {key: originals[0][key] for key in ("outcome", "stopped_reason")},
        "originals_all_the_same": plan_tool.the_same(originals),
        "forecast": forecast_unit["new"]["expected"],
    }
    if originals[0]["outcome"] != "refused_at_start" or not base["originals_all_the_same"]:
        raise ValueError(f"{base['layout']}: a preview decides only a spur that was always refused at the start")
    path = output / "report.json"
    if not path.is_file():
        return {**base, "verdict": "not_measured", "why": "missing: report"}
    report = json.loads(path.read_text())
    force, arm = report.get("startup_contact_force_n"), arm_at_rest(report, forecast_unit)
    configured = robot_matches(report.get("provenance") or {}, row["robot"])
    seen = ((report.get("vision_initialization") or {}).get("visibility") or {}).get("visible")
    out = {**base, "arm": arm, "configuration_matches": configured, "startup_contact_n": force, "spur_visible": seen}
    refused = force is not None and force > plan_tool.START_CONTACT_LIMIT_N
    if force is None or not configured or not (arm["ok"] or refused):
        return {**out, "verdict": "not_measured", "why": "no start was recorded, or not with the planned arm"}
    if not refused and seen is None:
        return {**out, "verdict": "changed", "why": "the arm starts; the camera's view of the spur was not recorded"}
    now = "refused_at_start" if refused else "clear" if seen else "not_visible_at_start"
    expected = forecast_unit["new"]["expected"]
    # A start the camera can see says nothing about the path after it, so only what the start shows is compared.
    fits = now == expected or (now == "clear" and expected not in ("refused_at_start", "not_visible_at_start"))
    return {**out, "start": now, "verdict": "unchanged" if refused else "changed", "forecast_fits": fits}


def originals_of(row, recorded):
    wanted = plan_tool.setting(row["strategy"])
    key = (row["target_tree_index"], row["component_first_vertex"])
    return [r for r in recorded if plan_tool.spur(r) == key and plan_tool.setting(r["strategy"]) == wanted]


def forecast_of(row, forecast):
    quat = row["strategy"].get("planned_tool_quat_wxyz")
    kind = plan_tool.modelled_path({k: v for k, v in row["strategy"].items() if k != "planned_tool_quat_wxyz"})
    found = [
        unit
        for unit in forecast["units"]
        if (unit["tree"], unit["first_vertex"], unit["kind"], unit["standoff_m"])
        == (row["target_tree_index"], row["component_first_vertex"], kind, row["strategy"]["standoff_m"])
        and all(abs(a - b) < 1e-6 for a, b in zip(unit["quat_wxyz"] or (), quat or (), strict=True))
    ]
    if len(found) != 1:
        raise ValueError(f"the forecast holds {len(found)} paths for {row}")
    return found[0]


def expected_runs(selection, forecast):
    """The registered repeats: part 1's spurs and, if there is one, part 2's."""
    names = {
        f"{entry['spur']}/{'straight' if entry['approach'] == 'straight' else 'planned/60mm'}"
        for entry in selection["chosen"]
    }
    if forecast["chosen_by_part_2"]:
        names.add(forecast["chosen_by_part_2"])
    return names


def score(batches, selection, forecast, recorded, runs_root=plan_tool.RUNS, previews=()):
    rows, smoke = [], []
    for batch in map(Path, previews):
        plan = json.loads((batch / "plan.json").read_text())
        verify_snapshot(batch, plan)
        if plan["protocol"] != plan_tool.PROTOCOL or not plan.get("preview_sweep"):
            raise ValueError(f"{batch.name} is not a preview batch of this protocol")
        for index, row in enumerate(plan["runs"]):
            unit, output = forecast_of(row, forecast), batch / "previews" / run_label(index, row)
            if row.get("list_part") == "smoke":
                smoke.append({**check_smoke(row, output, unit), "batch": batch.name})
                continue
            if unit["layout"] != forecast["chosen_by_part_2"]:
                raise ValueError(f"{unit['layout']} is not registered as a preview")
            scored = score_preview(row, output, originals_of(row, recorded), unit)
            rows.append({**scored, "batch": batch.name, "code_revision": plan["code_revision"]})
    for batch in batches:
        batch = Path(batch)
        plan = json.loads((batch / "plan.json").read_text())
        verify_snapshot(batch, plan)
        if plan["protocol"] != plan_tool.PROTOCOL or plan.get("preview_sweep"):
            raise ValueError(f"{batch.name} is not a batch of this protocol's recorded runs")
        for index, row in enumerate(plan["runs"]):
            if (row.get("robot") or {}).get("name") != plan_tool.ROBOT:
                raise ValueError(f"{batch.name} run {index} does not name the corrected arm")
            unit = forecast_of(row, forecast)
            originals = originals_of(row, recorded)
            if not originals:
                raise ValueError(f"no recorded run has the setting of {batch.name} run {index}")
            scored = score_run(plan, index, batch / run_label(index, row), originals, unit)
            grades = [
                json.loads((Path(runs_root) / other["run"] / "sequence_grade.json").read_text()) for other in originals
            ]
            scored["original_numbers"] = [grade_numbers(grade) for grade in grades]
            scored["batch"] = batch.name
            scored["code_revision"] = plan["code_revision"]
            rows.append(scored)
    names = [row["layout"] for row in rows]
    if len(set(names)) != len(names):
        raise ValueError("a spur was repeated twice; the protocol gives each one run")
    wanted = expected_runs(selection, forecast)
    if not set(names) <= wanted:
        raise ValueError(f"not registered: {sorted(set(names) - wanted)}")
    tally = {v: sum(row["verdict"] == v for row in rows) for v in ("unchanged", "changed", "not_measured")}
    return {
        "schema_version": 1,
        "kind": "arm_repeats_verdicts",
        "protocol": plan_tool.PROTOCOL,
        "robot": plan_tool.ROBOT,
        "tally": tally,
        "registered_but_not_run": sorted(wanted - set(names)),
        "smoke": smoke,
        "rows": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-dir", type=Path, action="append", default=[])
    parser.add_argument("--preview-dir", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    document = score(
        args.batch_dir,
        json.loads(SELECTION.read_text()),
        json.loads(FORECAST.read_text()),
        plan_tool.recorded_runs(),
        previews=args.preview_dir,
    )
    for row in document["rows"]:
        print(row["layout"], row["verdict"], row.get("end", {}).get("stopped_reason"), "forecast:", row["forecast"])
    for row in document["smoke"]:
        print("smoke", row["layout"], "passed" if row["passed"] else "FAILED", row["checks"])
    print(document["tally"], "not run:", document["registered_but_not_run"])
    plan_tool.write_new(args.output, document)
    return 0


if __name__ == "__main__":
    sys.exit(main())
