"""tools/score_jaw_reading_live.py on hand-built runs: each prediction's rule, and what makes a run not count."""

from __future__ import annotations

import gzip
import importlib.util
import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
POSE = [0.3, 0.6, 0.9, 1.0, 0.0, 0.0, 0.0]
PIECE = [0.25, 0.63, 0.81, 1.0, 0.0, 0.0, 0.0]
CLEAR = {"gap_m": 0.032, "near_m": [-1.0] * 9, "far_m": [-1.0] * 9}
# A 10 mm spur centred in the open gap: 11 mm either side on every beam.
SPUR = {"gap_m": 0.032, "near_m": [0.011] * 9, "far_m": [0.011] * 9}
# The same spur with a neighbour 13 mm off centre on one beam.
NEIGHBOUR = {"gap_m": 0.032, "near_m": [0.011] * 8 + [0.028], "far_m": [0.011] * 8 + [0.002]}
REFUSED = "jaw_reading_refused_during_closure"


@pytest.fixture(scope="module")
def scorer():
    sys.path.insert(0, str(TOOLS))
    spec = importlib.util.spec_from_file_location("score_jaw_reading_live", TOOLS / "score_jaw_reading_live.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def decision(passed=True, reason="", authorized=False, accept=False, spur=0, foreign=0, enabled=True):
    return {
        "passed": passed,
        "reason": reason,
        "closure_authorized": authorized,
        "jaw_reading_enabled": enabled,
        "jaw_reading_accept": accept,
        "jaw_reading_spur_beams": spur,
        "jaw_reading_foreign_beams": foreign,
    }


def frame(index, verdict, jaw, reading, phase="live_visual_servo", piece=PIECE, released=False, tool=(0.3, 0.6, 0.9)):
    return {
        "index": index,
        "phase": phase,
        "tool_position_m": list(tool),
        "tool_pose_wxyz": [*tool, 1.0, 0.0, 0.0, 0.0],
        "command_pose_root_wxyz": POSE,
        "selected_piece_pose_wxyz": piece,
        "detachment_requested_after_capture": released,
        "ros2_loop": {
            "gate_decision_next_cycle": verdict,
            "gated_command_next_cycle_wxyz": POSE,
            "gated_jaw_next_cycle": jaw,
            "jaw_ranges": reading,
        },
    }


def kept_frames():
    """Approach, two accepted closing cycles, release after frame 3, then two cycles with the piece falling."""
    fallen = [0.25, 0.63, 0.2, 1.0, 0.0, 0.0, 0.0]
    return [
        frame(0, decision(), 0.0, CLEAR),
        frame(1, decision(accept=True, spur=9), 0.0, SPUR),
        frame(2, decision(authorized=True, accept=True, spur=9), 0.5, SPUR),
        frame(3, decision(authorized=True, accept=True, spur=9), 1.0, SPUR, released=True),
        frame(4, decision(authorized=True), 1.0, CLEAR, piece=fallen),
        frame(5, decision(authorized=True), 1.0, CLEAR, piece=fallen),
    ]


def refused_frames():
    """Approach, the controller starts closing after frame 2, the gate holds on frame 3's bundle."""
    held = decision(False, REFUSED, spur=8, foreign=1)
    return [
        frame(0, decision(), 0.0, CLEAR),
        frame(1, decision(spur=8, foreign=1), 0.0, NEIGHBOUR),
        frame(2, decision(spur=8, foreign=1), 0.0, NEIGHBOUR),
        frame(3, held, 0.0, NEIGHBOUR),
        frame(4, held, 0.0, NEIGHBOUR, phase="stopped_failure"),
        frame(5, held, 0.0, NEIGHBOUR, phase="stopped_failure"),
    ]


def write_run(batch, scorer, row, frames, ok, outcome):
    run_dir = batch / scorer.run_label(row["index"], row)
    run_dir.mkdir()
    cycles = len(frames) + 1
    report = {
        "task_outcome": outcome,
        "initial_piece_pose_wxyz": PIECE,
        "initial_control_state": {"root_pose_w_xyzw": [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]},
        "blender_scene": {"target": {"radius_m": 0.005}},
        "ros2_loop": {
            "enabled": True,
            "delay_steps": 0,
            "in_process_sensor_guard": "disabled; the C++ gate checks ToF",
            "timed_out": None,
            "jaw_range_sensor": {"enabled": True, "centre_max_m": 0.008},
            "initial_cycle": {
                "gate_decision": decision(),
                "gated_command_wxyz": POSE,
                "gated_jaw": 0.0,
                "jaw_ranges": CLEAR,
            },
        },
    }
    bringup = {
        "gate_command": [
            "gate",
            "--ros-args",
            "-p",
            "jaw_reading_enabled:=true",
            "-p",
            "jaw_reading_centre_max_m:=0.008",
        ],
        "jaw_range_relay": {"received": cycles, "relayed": cycles, "rejected": 0, "never_delivered": 0},
    }
    files = {
        "experiment_result.json": {"ok": ok, "configuration_matches": True, "job_id": "1"},
        "report.json": report,
        "frames.json": {"fps": 10, "frames": frames},
        "sequence_grade.json": {"ok": ok, "failed_checks": [] if ok else ["detachment_requested"]},
        "ros2_loop_bringup.json": bringup,
    }
    for name, content in files.items():
        (run_dir / name).write_text(json.dumps(content))
    (run_dir / "ros2_loop_decisions.jsonl").write_text("\n".join(json.dumps({"cycle": i}) for i in range(cycles)))
    return run_dir


def edit(run_dir, name, change):
    path = run_dir / name
    content = json.loads(path.read_text())
    change(content)
    path.write_text(json.dumps(content))


@pytest.fixture
def batch(tmp_path, scorer):
    sys.path.insert(0, str(TOOLS))
    spec = importlib.util.spec_from_file_location("queue_ros2_live_loop_for_score", TOOLS / "queue_ros2_live_loop.py")
    queue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(queue)
    plan = queue.experiment_plan("jaw_reading")
    root = tmp_path / scorer.BATCH
    root.mkdir()
    # The hand-built runs are six frames long; everything else in the plan is the registered one.
    assert plan["frames"] == 200
    (root / "plan.json").write_text(json.dumps({**plan, "frames": 6, "code_revision": "abc"}))
    kept = write_run(
        root, scorer, plan["runs"][0], kept_frames(), True, "vision_guided_simulated_detachment_and_retreat"
    )
    refused = write_run(root, scorer, plan["runs"][1], refused_frames(), False, "stopped_failure")
    return root, kept, refused


def rebuilt(frames):
    def rebuild(run_dir):
        return [{"index": f["index"]} for f in frames(run_dir)], None, 0

    return rebuild


def agreeing_replay(scorer, monkeypatch, tamper=None):
    """Stand in for the reference replay: answer exactly what the run recorded, and keep what it was asked."""
    asked = []

    def replay(records, *, node_rules, jaw_reading, ranges_key):
        asked.append((records, node_rules, jaw_reading, ranges_key))
        out = []
        for record in records:
            live = record["_live"]
            out.append(
                {
                    "passed": live["passed"],
                    "reason": live["reason"] or None,
                    "closure_authorized": live["closure_authorized"],
                    "gated_jaw": record["_jaw"],
                    "jaw_reading_ok": live["jaw_reading_accept"],
                }
            )
        if tamper:
            tamper(out)
        return out

    def rebuild(run_dir):
        frames = json.loads((Path(run_dir) / "frames.json").read_text())["frames"]
        records = [
            {
                "index": f["index"],
                "_live": f["ros2_loop"]["gate_decision_next_cycle"],
                "_jaw": f["ros2_loop"]["gated_jaw_next_cycle"],
            }
            for f in frames
        ]
        return records, None, 0

    monkeypatch.setattr(scorer.gate_replay, "replay", replay)
    return rebuild, asked


def write_cast(path, runs):
    with gzip.open(path, "wt") as stream:
        for run_dir, change in runs:
            frames = json.loads((run_dir / "frames.json").read_text())["frames"]
            readings = [f["ros2_loop"]["jaw_ranges"] for f in frames]
            line = {
                "capture": f"artifacts/vision_robustness/x/{run_dir.name}",
                "index": [f["index"] for f in frames],
                "gap_mm": [round(1000 * r["gap_m"], 3) for r in readings],
                "ranges": [
                    [
                        [-1.0 if n < 0 else round(1000 * n, 1), -1.0 if f < 0 else round(1000 * f, 1)]
                        for n, f in zip(r["near_m"], r["far_m"])
                    ]
                    for r in readings
                ],  # fmt: skip
            }
            if change:
                change(line)
            stream.write(json.dumps(line) + "\n")
    return path


def test_two_clean_runs_support_all_five_predictions(batch, scorer, monkeypatch, tmp_path):
    root, kept, refused = batch
    rebuild, asked = agreeing_replay(scorer, monkeypatch)
    cast = write_cast(tmp_path / "beams.jsonl.gz", [(kept, None), (refused, None)])
    result = scorer.score(root, cast, rebuild)
    assert (result["supported"], result["refuted"], result["unscored"], result["predictions"]) == (5, 0, 0, 5)
    assert all(v["supported"] and v["state"] == "supported" for v in result["verdicts"].values())
    assert result["runs_scored"] == {"kept": True, "refused": True}
    l1, l2 = result["verdicts"]["L1_the_kept_spur_is_cut"], result["verdicts"]["L2_the_refused_spur_is_not_cut"]
    assert l1["max_gated_jaw"] == 1.0 and l1["piece_released_after_frame"] == 3 and l1["first_hold"] is None
    assert l2["first_hold"] == {"index": 3, "reason": REFUSED} and l2["foreign_beams_at_the_hold"] == 1
    assert l2["max_gated_jaw"] == 0.0 and l2["tool_travel_after_the_hold_mm"] == 0.0
    # The reference was asked with the node's jaw rule, the registered limit and the published readings in metres.
    records, node_rules, limits, key = asked[0]
    assert node_rules is True and limits.centre_max_m == 0.008 and key == "jaw_ranges"
    assert records[1]["jaw_ranges"] == SPUR and scorer.gate_replay.ranges_m(SPUR).near_m[0] == 0.011
    # L4 compares only while the piece is where it started: two kept cycles after the release are left out.
    l4 = result["verdicts"]["L4_published_readings_equal_the_offline_cast"]
    assert (l4["kept"]["cycles"], l4["kept"]["cycles_not_compared_piece_moved"]) == (4, 2)
    assert l4["refused"]["cycles"] == 6 and l4["kept"]["sides"] == 4 * 18 == l4["kept"]["identical"]


def test_l0_fails_when_any_part_of_the_reading_path_is_missing(batch, scorer, monkeypatch):
    root, kept, refused = batch
    rebuild, _ = agreeing_replay(scorer, monkeypatch)

    def problems():
        verdict = scorer.score(root, None, rebuild)["verdicts"]
        return verdict["L0_each_run_is_its_row"], verdict["L1_the_kept_spur_is_cut"]

    assert problems()[0]["supported"] is True
    edit(kept, "experiment_result.json", lambda r: r.update(configuration_matches=False))
    l0, l1 = problems()
    assert l0["kept"] == ["configuration_does_not_match_the_row"] and l0["supported"] is False
    assert l1["supported"] is False and l1["ok"] is True, "a run that is not its row tests nothing"
    edit(kept, "experiment_result.json", lambda r: r.update(configuration_matches=True))

    edit(kept, "frames.json", lambda d: d["frames"][2]["ros2_loop"].pop("jaw_ranges"))
    assert "bundles_without_a_published_reading" in problems()[0]["kept"]
    edit(kept, "frames.json", lambda d: d["frames"][2]["ros2_loop"].update(jaw_ranges=SPUR))

    edit(
        kept,
        "frames.json",
        lambda d: d["frames"][0]["ros2_loop"]["gate_decision_next_cycle"].update(jaw_reading_enabled=False),
    )
    assert "cycles_the_gate_decided_without_the_jaw_reading" in problems()[0]["kept"]
    edit(
        kept,
        "frames.json",
        lambda d: d["frames"][0]["ros2_loop"]["gate_decision_next_cycle"].update(jaw_reading_enabled=True),
    )

    edit(refused, "ros2_loop_bringup.json", lambda b: b["jaw_range_relay"].update(relayed=6))
    assert problems()[0]["refused"] == ["relay_did_not_deliver_every_reading"]
    edit(refused, "ros2_loop_bringup.json", lambda b: b["jaw_range_relay"].update(relayed=7, rejected=1))
    assert problems()[0]["refused"] == ["relay_did_not_deliver_every_reading"]
    edit(refused, "ros2_loop_bringup.json", lambda b: b["jaw_range_relay"].update(rejected=0))

    edit(
        refused,
        "ros2_loop_bringup.json",
        lambda b: b.update(
            gate_command=["gate", "-p", "jaw_reading_enabled:=true", "-p", "jaw_reading_centre_max_m:=0.006"]
        ),
    )
    assert problems()[0]["refused"] == ["gate_not_started_with_the_registered_limit"]


def test_an_input_fault_is_not_a_jaw_refusal(batch, scorer, monkeypatch):
    root, kept, refused = batch
    rebuild, _ = agreeing_replay(scorer, monkeypatch)

    def missing(document):
        for item in document["frames"][3:]:
            item["ros2_loop"]["gate_decision_next_cycle"].update(reason="input_missing:jaw_ranges")

    edit(refused, "frames.json", missing)
    verdicts = scorer.score(root, None, rebuild)["verdicts"]
    assert "input_faults" in verdicts["L0_each_run_is_its_row"]["refused"]
    l2 = verdicts["L2_the_refused_spur_is_not_cut"]
    assert l2["supported"] is False and l2["first_hold"]["reason"] == "input_missing:jaw_ranges"


def test_l1_needs_the_cut_and_no_closure_without_an_accepted_reading(batch, scorer, monkeypatch):
    root, kept, _ = batch
    rebuild, _ = agreeing_replay(scorer, monkeypatch)

    def l1():
        return scorer.score(root, None, rebuild)["verdicts"]["L1_the_kept_spur_is_cut"]

    edit(
        kept,
        "frames.json",
        lambda d: d["frames"][2]["ros2_loop"]["gate_decision_next_cycle"].update(jaw_reading_accept=False),
    )
    verdict = l1()
    assert verdict["supported"] is False and verdict["closure_authorized_without_an_accepted_reading"] == [2]
    edit(
        kept,
        "frames.json",
        lambda d: d["frames"][2]["ros2_loop"]["gate_decision_next_cycle"].update(jaw_reading_accept=True),
    )
    assert l1()["supported"] is True
    # After the release the gate no longer reads the jaw: authorizing there needs no accepted reading.
    assert l1()["accepted_reading_cycles"] == 3

    edit(kept, "experiment_result.json", lambda r: r.update(ok=False))
    assert l1()["supported"] is False
    edit(kept, "experiment_result.json", lambda r: r.update(ok=True))
    edit(
        kept,
        "frames.json",
        lambda d: [
            f["ros2_loop"].update(gated_jaw_next_cycle=min(f["ros2_loop"]["gated_jaw_next_cycle"], 0.5))
            for f in d["frames"]
        ],
    )
    assert l1()["supported"] is False and l1()["max_gated_jaw"] == 0.5


def test_l2_needs_that_reason_a_still_jaw_a_piece_in_place_and_a_held_arm(batch, scorer, monkeypatch):
    root, _, refused = batch
    rebuild, _ = agreeing_replay(scorer, monkeypatch)

    def l2():
        return scorer.score(root, None, rebuild)["verdicts"]["L2_the_refused_spur_is_not_cut"]

    def each(change):
        return lambda d: [change(f) for f in d["frames"]]

    assert l2()["supported"] is True
    edit(
        refused,
        "frames.json",
        each(
            lambda f: (
                f["ros2_loop"]["gate_decision_next_cycle"].update(reason="closure_without_ready_gate")
                if f["index"] >= 3
                else None
            )
        ),
    )
    assert l2()["supported"] is False
    edit(
        refused,
        "frames.json",
        each(lambda f: f["ros2_loop"]["gate_decision_next_cycle"].update(reason=REFUSED) if f["index"] >= 3 else None),
    )

    edit(refused, "frames.json", lambda d: d["frames"][2]["ros2_loop"].update(gated_jaw_next_cycle=0.1))
    assert l2()["supported"] is False and l2()["max_gated_jaw"] == 0.1
    edit(refused, "frames.json", lambda d: d["frames"][2]["ros2_loop"].update(gated_jaw_next_cycle=0.0))

    edit(refused, "frames.json", lambda d: d["frames"][5].update(phase="live_visual_servo"))
    assert l2()["supported"] is False and l2()["frames_not_held_after_the_hold"] == [5]
    edit(refused, "frames.json", lambda d: d["frames"][5].update(phase="stopped_failure"))

    edit(
        refused, "frames.json", lambda d: d["frames"][5].update(selected_piece_pose_wxyz=[0.25, 0.63, 0.8, 1, 0, 0, 0])
    )
    assert l2()["supported"] is False and l2()["frames_with_the_piece_at_its_start"] == 5
    edit(refused, "frames.json", lambda d: d["frames"][5].update(selected_piece_pose_wxyz=PIECE))

    edit(refused, "frames.json", lambda d: d["frames"][5].update(tool_position_m=[0.3, 0.6, 0.903]))
    verdict = l2()
    assert verdict["tool_travel_after_the_hold_mm"] == 3.0 and verdict["supported"] is True, (
        "travel is reported, not scored"
    )
    # No hold at all: the cut went ahead.
    edit(
        refused,
        "frames.json",
        each(lambda f: f["ros2_loop"]["gate_decision_next_cycle"].update(passed=True, reason="")),
    )
    assert l2()["supported"] is False and l2()["first_hold"] is None


def test_l3_reports_every_cycle_where_the_node_and_the_reference_part(batch, scorer, monkeypatch):
    root, _, _ = batch

    def tamper(verdicts):
        if len(verdicts) == 6 and verdicts[3]["passed"] is False:  # the refused run
            verdicts[3].update(passed=True, reason=None)

    rebuild, _ = agreeing_replay(scorer, monkeypatch, tamper)
    l3 = scorer.score(root, None, rebuild)["verdicts"]["L3_node_equals_reference_live"]
    assert l3["supported"] is False and l3["kept"]["ok"] is True
    assert l3["refused"]["cycles_that_differ"] == 1
    assert l3["refused"]["first_differences"] == [{"index": 3, "passed": [True, False], "reason": [None, REFUSED]}]

    def cannot(run_dir):
        raise scorer.egp.Skip("no_tof_grids")

    l3 = scorer.score(root, None, cannot)["verdicts"]["L3_node_equals_reference_live"]
    assert l3["supported"] is False and "could not be rebuilt" in l3["kept"]["reason"]
    short = scorer.score(root, None, lambda run_dir: ([{"index": 0}], None, 0))
    assert "not the same cycles" in short["verdicts"]["L3_node_equals_reference_live"]["kept"]["reason"]


def test_l4_allows_one_step_of_the_grid_and_nothing_else(batch, scorer, monkeypatch, tmp_path):
    root, kept, refused = batch
    rebuild, _ = agreeing_replay(scorer, monkeypatch)

    def l4(name, change):
        cast = write_cast(tmp_path / f"{name}.jsonl.gz", [(kept, change), (refused, None)])
        return scorer.score(root, cast, rebuild)["verdicts"]["L4_published_readings_equal_the_offline_cast"]

    one_step = l4("step", lambda line: line["ranges"][1][0].__setitem__(0, 11.1))
    assert one_step["supported"] is True and (one_step["kept"]["one_step"], one_step["kept"]["more"]) == (1, 0)
    assert one_step["kept"]["max_abs_diff_mm"] == 0.1
    more = l4("more", lambda line: line["ranges"][1][0].__setitem__(0, 11.3))
    assert more["supported"] is False and more["kept"]["more"] == 1
    miss = l4("miss", lambda line: line["ranges"][1][0].__setitem__(0, -1.0))
    assert miss["supported"] is False and miss["kept"]["hit_or_miss"] == 1
    # A change that flips the rule's answer is reported as that: every beam 3 mm thicker than the spur may be.
    thick = l4("thick", lambda line: line["ranges"].__setitem__(1, [[9.4, 9.4]] * 9))
    assert thick["supported"] is False and thick["kept"]["cycles_whose_answer_differs"] == [1]
    gap = l4("gap", lambda line: line["gap_mm"].__setitem__(0, 31.0))
    assert gap["supported"] is False and gap["kept"]["gap_differs"] == 1
    # A difference after the release is not compared: the offline cast leaves the spur where it started.
    late = l4("late", lambda line: line["ranges"].__setitem__(5, [[16.0, 16.0]] * 9))
    assert late["supported"] is True
    # No cast, no verdict.
    none = scorer.score(root, None, rebuild)["verdicts"]["L4_published_readings_equal_the_offline_cast"]
    assert none["supported"] is False and none["kept"]["reason"] == "no offline cast of this run"
    wrong = l4("cycles", lambda line: line["index"].pop())
    assert wrong["supported"] is False and "not the same cycles" in wrong["kept"]["reason"]


def test_only_the_registered_batch_is_scored(batch, scorer, monkeypatch, tmp_path):
    root, _, _ = batch
    rebuild, _ = agreeing_replay(scorer, monkeypatch)
    other = tmp_path / "jaw-reading-smoke-20261226"
    other.mkdir()
    (other / "plan.json").write_text((root / "plan.json").read_text())
    with pytest.raises(ValueError, match="the registered batch is"):
        scorer.score(other, None, rebuild)
    edit(root, "plan.json", lambda p: p.update(protocol="exploratory smoke run; not part of the registered result"))
    with pytest.raises(ValueError, match="not a batch registered"):
        scorer.score(root, None, rebuild)


def test_a_reading_in_metres_reaches_the_reference_unchanged(scorer):
    ranges = scorer.gate_replay.ranges_m({"gap_m": 0.0204, "near_m": [0.0204, -1.0], "far_m": [0.0116, -1.0]})
    assert (ranges.gap_m, ranges.near_m, ranges.far_m) == (0.0204, (0.0204, -1.0), (0.0116, -1.0))
    # The millimetre form is still converted as before.
    old = scorer.gate_replay.ranges_m({"gap_mm": 32.0, "ranges": [[20.4, 11.6], [-1.0, -1.0]]})
    assert old.near_m == (20.4 / 1000.0, -1.0) and old.gap_m == 0.032
    assert scorer.published_mm({"gap_m": 0.0204, "near_m": [0.0204, -1.0], "far_m": [0.0116, -1.0]}) == (
        20.4,
        [[20.4, 11.6], [-1.0, -1.0]],
    )


def test_a_run_that_did_not_record_every_planned_frame_is_unscored_and_refutes_nothing(batch, scorer, monkeypatch):
    """A run cut short (a time limit, a lost node) leaves the predictions that need it neither way."""
    root, kept, refused = batch
    rebuild, _ = agreeing_replay(scorer, monkeypatch)
    cast = write_cast(root.parent / "beams.jsonl.gz", [(kept, None), (refused, None)])
    # The refused run stops two frames early. What it did record still looks like a refusal.
    edit(refused, "frames.json", lambda document: document.update(frames=document["frames"][:4]))
    result = scorer.score(root, cast, rebuild)
    states = {name: verdict["state"] for name, verdict in result["verdicts"].items()}
    assert result["runs_scored"] == {"kept": True, "refused": False}
    assert result["runs"][1]["frames_recorded"] == 4 and result["runs"][1]["frames_planned"] == 6
    assert states == {
        "L0_each_run_is_its_row": "unscored",
        "L1_the_kept_spur_is_cut": "supported",
        "L2_the_refused_spur_is_not_cut": "unscored",
        "L3_node_equals_reference_live": "unscored",
        "L4_published_readings_equal_the_offline_cast": "unscored",
    }
    assert (result["supported"], result["refuted"], result["unscored"]) == (1, 0, 4)
    assert not result["verdicts"]["L2_the_refused_spur_is_not_cut"]["supported"]


def test_states_separate_a_refutation_from_a_comparison_that_could_not_be_made(batch, scorer, monkeypatch):
    root, kept, refused = batch
    rebuild, _ = agreeing_replay(scorer, monkeypatch)
    # No offline cast at all: L4 could not be tested, which is not a refutation.
    assert scorer.score(root, None, rebuild)["verdicts"]["L4_published_readings_equal_the_offline_cast"]["state"] == (
        "unscored"
    )
    # A scored refused run whose jaw moved refutes L2, and only L2.
    edit(refused, "frames.json", lambda d: d["frames"][5]["ros2_loop"].update(gated_jaw_next_cycle=0.2))
    cast = write_cast(root.parent / "beams.jsonl.gz", [(kept, None), (refused, None)])
    rebuild, _ = agreeing_replay(scorer, monkeypatch)
    result = scorer.score(root, cast, rebuild)
    states = {name[:2]: verdict["state"] for name, verdict in result["verdicts"].items()}
    assert states == {"L0": "supported", "L1": "supported", "L2": "refuted", "L3": "supported", "L4": "supported"}
    # A run that is not its row tests nothing: L1 is then unscored, and L0 is what is refuted.
    edit(kept, "experiment_result.json", lambda r: r.update(configuration_matches=False))
    result = scorer.score(root, cast, rebuild)
    assert result["verdicts"]["L0_each_run_is_its_row"]["state"] == "refuted"
    assert result["verdicts"]["L1_the_kept_spur_is_cut"]["state"] == "unscored"


def test_state_rule(scorer):
    assert scorer.state([(True, True), (True, True)]) == "supported"
    assert scorer.state([(True, True), (True, False)]) == "refuted"
    assert scorer.state([(True, True), (False, False)]) == "unscored"
    assert scorer.state([(False, True), (True, False)]) == "refuted"
    assert scorer.state([(False, False)]) == "unscored"
