"""tools/score_fresh_closures.py on the four registered batches, synthetic, with the offline geometry stubbed."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
GROUND = ["/World/Orchard/ground/ground_mesh"]
ALL_SUPPORTED = {
    "G0_scored_runs": "supported",
    "G1_the_ground_stops_530_at_frame_0": "supported",
    "G2_above_the_ground_no_first_hold_moves": "supported",
    "G3_the_sensors_read_the_ground": "supported",
    "C1_every_fresh_run_reaches_closing": "supported",
    "C2_earlier_passes_pass_again": "supported",
    "W1_8mm_keeps_recorded_cuts": "supported",
    "W2_8mm_refuses_the_short_jaw": "supported",
    "W3_8mm_refuses_other_wood": "supported",
    "W4_8mm_fewer_false_acceptances": "supported",
}


@pytest.fixture(scope="module")
def scorer():
    sys.path.insert(0, str(TOOLS))
    spec = importlib.util.spec_from_file_location("score_fresh_closures", TOOLS / "score_fresh_closures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _frames(start=71, tof_stop=None):
    frames = []
    for index in range(200):
        closing = start is not None and start <= index < start + 6
        cut = {"phase": "closing" if closing else "approach"}
        if start is not None and index == start + 6:
            cut["detach_event"] = True
        stopped = tof_stop is not None and index >= tof_stop
        frames.append(
            {
                "index": index,
                "phase": "stopped_failure" if stopped else "vision_approach",
                "sensor_stop_reason": "tof_minimum_clearance" if stopped else None,
                "tool_position_m": [0.4, 0.3, 0.7 if stopped else 0.7 + 0.001 * min(index, 60)],
                "live_vision": {"cut": cut, "closure_hold": {"held": False}},
            }
        )
    return frames


def _target(tree, vertex):
    return f"tree{tree}_SPUR_component_{vertex}"


def _batch(root, scorer, name, overrides):
    arm, targets = scorer.BATCHES[name]
    batch = root / name
    rows = []
    for index, target in enumerate(targets):
        tree, vertex = int(target[4]), int(target.rsplit("_", 1)[1])
        row = {
            "index": index,
            "daylight": "source",
            "photometric_normalization": "raw",
            "target_tree_index": tree,
            "component_first_vertex": vertex,
            "strategy": {"name": arm},
        }
        rows.append(row)
        options = overrides.get(target, {})
        stop_run = name == scorer.STOP_BATCH
        frames = options.get("frames", _frames(start=None, tof_stop=0) if stop_run else _frames())
        run = batch / scorer.run_label(index, row)
        run.mkdir(parents=True)
        scene = {"target": {"id": target}}
        if options.get("ground_paths", GROUND):
            scene["tof_ground_mesh_paths"] = options.get("ground_paths", GROUND)
        report = {"blender_scene": scene, "node": "cn-gpu5", "job_id": "1"}
        if frames and frames[0]["sensor_stop_reason"]:
            report["sensor_stop_frame"] = 0
        (run / "report.json").write_text(json.dumps(report))
        (run / "frames.json").write_text(json.dumps({"frames": frames}))
        checks = {f"check_{k}": True for k in range(17)}
        (run / "sequence_grade.json").write_text(json.dumps({"checks": checks, "failed_checks": []}))
        ok = options.get("ok", not stop_run)
        (run / "experiment_result.json").write_text(json.dumps({"ok": ok, "configuration_matches": True}))
    (batch / "plan.json").write_text(json.dumps({"protocol": scorer.PROTOCOL, "strategy": {"name": arm}, "runs": rows}))
    return batch


def _all(root, scorer, **overrides):
    return [_batch(root, scorer, name, overrides) for name in scorer.BATCHES]


def _geometry(scorer, beneath=(), moved=()):
    """Stub: the 530 run and ``beneath`` targets are beneath the ground; ``moved`` targets hold earlier with it."""

    def check():
        return {"zones": 1000, "validity_same": 1000, "both_valid": 400, "within_1mm_as_ray_length": 400}

    def geometry(run_dir, report, frames, last):
        target = report["blender_scene"]["target"]["id"]
        below = target in beneath or target == scorer.BATCHES[scorer.STOP_BATCH][1][0]
        hold = [0, "tof_minimum_clearance"] if below or target in moved else [None, None]
        return {
            "ground": {
                "class": "tool" if below else "above",
                "anything_beneath_frames": 200 if below else 0,
                "kinematics_ok": True,
                "max_tool_point_error_mm": 0.01,
            },
            "tof_trees_only": check(),
            "tof_with_ground": check(),
            "replay": {
                "first_hold_recorded": hold,
                "first_hold_trees_only_cast": [None, None],
                "first_hold_with_ground": hold,
                "frames_with_the_ground_in_view": 120,
                "nearest_ground_return_mm": 30.0 if below else 400.0,
                "zones_changed_by_the_ground": 5000,
            },
        }

    return geometry


def _centre(scorer, *, wide_refuses=(), wide_keeps_other_wood=False, leave_out=(), not_closing=()):
    """A tools/score_centre_limit.py document for the ten fresh captures."""
    rows = []
    for name, (arm, targets) in scorer.BATCHES.items():
        if name == scorer.STOP_BATCH:
            continue
        for index, target in enumerate(targets):
            if target in leave_out:
                continue
            tree, vertex = int(target[4]), int(target.rsplit("_", 1)[1])
            run = f"run_{index:02d}_source_tree{tree}_v{vertex}_{arm}"
            other_wood = target == scorer.OTHER_WOOD_TARGET
            closes = target not in not_closing
            narrow_kept = not other_wood and vertex != 8175

            def rule(kept, short_refused, false_in, closes=closes):
                row = {"displaced": {"without_target_accepted": false_in, "without_target_refused": 14 - false_in}}
                if closes:
                    row.update(recorded_kept=kept, short_refused=short_refused)
                return row

            rows.append(
                {
                    "capture": f"artifacts/vision_robustness/{name}/{run}",
                    "target": target,
                    "divided": other_wood,
                    "reaches_closing": closes,
                    "rules": {
                        "one_beam": rule(True, not other_wood, 2),
                        "centred_6mm": rule(narrow_kept, True, 0),
                        "centred_8mm": rule(
                            (not other_wood and target not in wide_refuses) or (other_wood and wide_keeps_other_wood),
                            True,
                            1 if other_wood else 0,
                        ),
                    },
                }
            )
    return {"tool": "tools/score_centre_limit.py", "data": "new", "rows": rows, "inputs_sha256": {}, "provenance": {}}


def _verdicts(result):
    return {name: item["verdict"] for name, item in result["verdicts"].items()}


def test_eleven_clean_runs_support_every_prediction(scorer, tmp_path):
    result = scorer.score(_all(tmp_path, scorer), _geometry(scorer), _centre(scorer))
    assert _verdicts(result) == ALL_SUPPORTED
    assert len(result["runs"]) == 11 and scorer.FRESH_RUNS == 10
    stop = next(run for run in result["runs"] if run["batch"] == scorer.STOP_BATCH)
    assert stop["tool_travel_mm"] == 0.0 and stop["first_frame"]["sensor_stop_reason"] == "tof_minimum_clearance"
    # Reported beside the registered limit: 6 mm stops the fresh cut on 8175 here, 8 mm keeps it.
    reading = result["jaw_reading"]["summary"]
    assert reading["centred_6mm"]["other_targets"]["recorded_kept"] == 8
    assert reading["centred_8mm"]["other_targets"]["recorded_kept"] == 9
    w4 = result["verdicts"]["W4_8mm_fewer_false_acceptances"]
    assert (w4["accepted"], w4["one_beam_accepted"], w4["poses_without_the_target"]) == (1, 20, 140)


def test_a_ground_stop_that_comes_late_or_not_at_all_refutes_g1(scorer, tmp_path):
    stop_target = scorer.BATCHES[scorer.STOP_BATCH][1][0]
    late = {stop_target: {"frames": _frames(start=None, tof_stop=40)}}
    verdicts = _verdicts(scorer.score(_all(tmp_path / "late", scorer, **late), _geometry(scorer), _centre(scorer)))
    assert verdicts["G1_the_ground_stops_530_at_frame_0"] == "refuted"
    cut = {stop_target: {"frames": _frames(), "ok": True}}
    result = scorer.score(_all(tmp_path / "cut", scorer, **cut), _geometry(scorer), _centre(scorer))
    assert _verdicts(result)["G1_the_ground_stops_530_at_frame_0"] == "refuted"
    assert _verdicts(result)["G2_above_the_ground_no_first_hold_moves"] == "supported"


def test_a_fresh_run_beneath_the_ground_is_not_scored_and_supports_nothing(scorer, tmp_path):
    buried = "tree0_SPUR_component_21386"
    result = scorer.score(_all(tmp_path, scorer), _geometry(scorer, beneath=(buried,)), _centre(scorer))
    verdicts = _verdicts(result)
    assert verdicts["G0_scored_runs"] == "refuted" and result["verdicts"]["G0_scored_runs"]["scored"] == 10
    assert verdicts["C1_every_fresh_run_reaches_closing"] == "not supported: unscored runs"
    assert verdicts["W1_8mm_keeps_recorded_cuts"] == "not supported: unscored runs or missing readings"
    assert verdicts["G1_the_ground_stops_530_at_frame_0"] == "supported"


def test_the_stop_run_must_be_beneath_the_ground_and_every_run_must_list_it(scorer, tmp_path):
    stop_target = scorer.BATCHES[scorer.STOP_BATCH][1][0]

    def above(run_dir, report, frames, last):
        out = _geometry(scorer)(run_dir, report, frames, last)
        out["ground"]["class"] = "above"
        return out

    result = scorer.score(_all(tmp_path / "above", scorer), above, _centre(scorer))
    unscored = result["verdicts"]["G0_scored_runs"]["unscored"]
    assert list(unscored.values()) == [["the_robot_is_not_beneath_the_ground"]]
    assert _verdicts(result)["G1_the_ground_stops_530_at_frame_0"] == "not supported: unscored runs"
    silent = {"tree1_SPUR_component_14884": {"ground_paths": None}, stop_target: {}}
    result = scorer.score(_all(tmp_path / "silent", scorer, **silent), _geometry(scorer), _centre(scorer))
    assert list(result["verdicts"]["G0_scored_runs"]["unscored"].values()) == [
        ["the_ground_is_not_among_the_tof_meshes"]
    ]


def test_a_hold_the_ground_moves_and_a_missed_closure_refute_their_predictions(scorer, tmp_path):
    moved = "tree0_SPUR_component_8235"
    result = scorer.score(_all(tmp_path / "moved", scorer), _geometry(scorer, moved=(moved,)), _centre(scorer))
    assert result["verdicts"]["G2_above_the_ground_no_first_hold_moves"]["departures"] == [
        "fresh-straight-20261216/run_00_source_tree0_v8235_baseline_ground"
    ]
    assert _verdicts(result)["G3_the_sensors_read_the_ground"] == "supported"
    missed = "tree0_SPUR_component_12261"
    overrides = {missed: {"frames": _frames(start=None), "ok": False}, "tree1_SPUR_component_15004": {"ok": False}}
    result = scorer.score(
        _all(tmp_path / "missed", scorer, **overrides), _geometry(scorer), _centre(scorer, not_closing=(missed,))
    )
    verdicts = _verdicts(result)
    assert verdicts["C1_every_fresh_run_reaches_closing"] == "refuted"
    assert verdicts["C2_earlier_passes_pass_again"] == "refuted"
    # The limits are still judged, on the nine closures that exist.
    assert verdicts["W1_8mm_keeps_recorded_cuts"] == "supported"
    assert result["verdicts"]["W1_8mm_keeps_recorded_cuts"]["of"] == 8


def test_the_8_mm_limit_is_refuted_by_a_stopped_cut_or_a_kept_crowded_one(scorer, tmp_path):
    batches = _all(tmp_path, scorer)
    stopped = _centre(scorer, wide_refuses=("tree0_SPUR_component_8175",))
    result = scorer.score(batches, _geometry(scorer), stopped)
    assert _verdicts(result)["W1_8mm_keeps_recorded_cuts"] == "refuted"
    assert result["verdicts"]["W1_8mm_keeps_recorded_cuts"]["changed"] == [
        "artifacts/vision_robustness/fresh-hold-tree0-20261216/run_00_source_tree0_v8175_planned_pose_jaw_hold_ground"
    ]
    kept = scorer.score(batches, _geometry(scorer), _centre(scorer, wide_keeps_other_wood=True))
    assert _verdicts(kept)["W3_8mm_refuses_other_wood"] == "refuted"
    missing = scorer.score(batches, _geometry(scorer), _centre(scorer, leave_out=("tree1_SPUR_component_36786",)))
    assert _verdicts(missing)["W2_8mm_refuses_the_short_jaw"] == "not supported: unscored runs or missing readings"
    assert missing["jaw_reading"]["missing_readings"] == [
        "fresh-hold-tree1-20261216/run_02_source_tree1_v36786_planned_pose_jaw_hold_ground"
    ]


def test_only_the_four_registered_batches_and_a_new_data_reading_are_scored(scorer, tmp_path):
    batches = _all(tmp_path, scorer)
    with pytest.raises(ValueError, match="scored together"):
        scorer.score(batches[:3], _geometry(scorer), _centre(scorer))
    with pytest.raises(ValueError, match="new recordings"):
        scorer.score(batches, _geometry(scorer), {**_centre(scorer), "data": "seen"})
    stray = tmp_path / "some-other-batch"
    stray.mkdir()
    (stray / "plan.json").write_text(json.dumps({"protocol": scorer.PROTOCOL, "runs": []}))
    with pytest.raises(ValueError, match="not a batch registered"):
        scorer.score([*batches, stray], _geometry(scorer), _centre(scorer))
    assert scorer.capture_key("artifacts/vision_robustness/b/run_00") == "b/run_00"
