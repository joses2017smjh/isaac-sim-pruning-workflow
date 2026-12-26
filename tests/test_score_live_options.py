"""The scorers of the two live runs registered on December 26, on hand-built runs: each prediction's rule."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
POSE = [0.3, 0.6, 0.9, 1.0, 0.0, 0.0, 0.0]
PIECE = [0.25, 0.63, 0.81, 1.0, 0.0, 0.0, 0.0]
FALLEN = [0.25, 0.63, 0.2, 1.0, 0.0, 0.0, 0.0]
CLEAR = {"gap_m": 0.032, "near_m": [-1.0] * 9, "far_m": [-1.0] * 9}
SPUR = {"gap_m": 0.032, "near_m": [0.011] * 9, "far_m": [0.011] * 9}
JAW_COMMAND = ["gate", "--ros-args", "-p", "jaw_reading_enabled:=true", "-p", "jaw_reading_centre_max_m:=0.008"]
WON = "vision_guided_simulated_detachment_and_retreat"


def _load(name):
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))
    spec = importlib.util.spec_from_file_location(name + "_for_test", TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def rule():
    return _load("score_tof_per_sensor_live")


@pytest.fixture(scope="module")
def kill():
    return _load("score_gate_kill_live")


@pytest.fixture(scope="module")
def queue():
    return _load("queue_ros2_live_loop")


def decision(stamp=0, passed=True, reason="", authorized=False, accept=False, counts=(0, 0), limit=4):
    out = {
        "stamp_ns": stamp,
        "passed": passed,
        "reason": reason,
        "latched_reason": "",
        "tof_reason": "",
        "closure_authorized": authorized,
        "jaw_reading_enabled": True,
        "jaw_reading_accept": accept,
    }
    if limit is not None:
        out["tof_sensor_missing_limit"] = limit
        out["tof_sensor_missing_frames"] = list(counts)
    return out


def frame(index, verdict, jaw=0.0, reading=CLEAR, phase="vision_approach", piece=PIECE, released=False, tool=None):
    tool = [0.3, 0.6, 0.9] if tool is None else tool
    return {
        "index": index,
        "phase": phase,
        "tool_position_m": list(tool),
        "command_pose_root_wxyz": POSE,
        "selected_piece_pose_wxyz": piece,
        "detachment_requested_after_capture": released,
        "visual_jaw_closure_progress": jaw,
        "visual_servo_decision": {"state": "move"},
        "ros2_loop": {
            "gate_decision_next_cycle": verdict,
            "gated_command_next_cycle_wxyz": POSE,
            "gated_jaw_next_cycle": jaw,
            "jaw_ranges": reading,
            "round_trip_s": 0.002,
            "applied_command_wall_ns": 5_000_000_000 * (index + 1),
            "timed_out": None,
        },
    }


def report_for(outcome, wait=30.0, sent=None, stopped=None, timed_out=None):
    config = {"jaw_reading": {"enabled": True, "centre_max_m": 0.008}}
    if sent is not None:
        config["tof_sensor_missing_frames"] = sent
    return {
        "task_outcome": outcome,
        "stopped_reason": stopped,
        "initial_piece_pose_wxyz": PIECE,
        "initial_control_state": {"root_pose_w_xyzw": [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]},
        "blender_scene": {"target": {"radius_m": 0.005}},
        "ros2_loop": {
            "enabled": True,
            "delay_steps": 0,
            "in_process_sensor_guard": "disabled; the C++ gate checks ToF",
            "timed_out": timed_out,
            "answer_wait_s": wait,
            "config": config,
            "jaw_range_sensor": {"enabled": True, "centre_max_m": 0.008},
            "initial_cycle": {
                "gate_decision": decision(),
                "gated_command_wxyz": POSE,
                "gated_jaw": 0.0,
                "jaw_ranges": CLEAR,
                "round_trip_s": 1.4,
            },
        },
    }


def write(run_dir, files, decisions):
    run_dir.mkdir(parents=True)
    for name, content in files.items():
        (run_dir / name).write_text(json.dumps(content))
    (run_dir / "ros2_loop_decisions.jsonl").write_text("\n".join(json.dumps({"cycle": i}) for i in range(decisions)))
    return run_dir


def edit(run_dir, name, change):
    path = run_dir / name
    content = json.loads(path.read_text())
    change(content)
    path.write_text(json.dumps(content))


# ---------------------------------------------------------------------------------------- the per-sensor run
def cut_frames():
    """Approach, two accepted closing cycles, release after frame 3, then a retreat with the piece falling."""
    close = {"authorized": True, "accept": True}
    return [
        frame(0, decision()),
        frame(1, decision(accept=True), reading=SPUR, phase="align"),
        frame(2, decision(**close), 0.5, SPUR, phase="simulated_closure"),
        frame(3, decision(**close), 1.0, SPUR, phase="simulated_closure", released=True),
        frame(4, decision(authorized=True), 1.0, phase="retreat", piece=FALLEN),
        frame(5, decision(authorized=True), 1.0, phase="complete", piece=FALLEN),
    ]


@pytest.fixture
def rule_batch(tmp_path, rule, queue):
    plan = queue.experiment_plan("tof_per_sensor")
    root = tmp_path / rule.BATCH
    root.mkdir()
    (root / "plan.json").write_text(json.dumps({**plan, "frames": 6, "code_revision": "abc"}))
    frames = cut_frames()
    cycles = len(frames) + 1
    files = {
        "experiment_result.json": {"ok": True, "configuration_matches": True, "job_id": "1"},
        "report.json": report_for(WON, sent=4),
        "frames.json": {"fps": 10, "frames": frames},
        "sequence_grade.json": {"ok": True, "failed_checks": []},
        "ros2_loop_bringup.json": {
            "gate_command": [*JAW_COMMAND, "-p", "tof_sensor_missing_frames:=4"],
            "jaw_range_relay": {"received": cycles, "relayed": cycles, "rejected": 0, "never_delivered": 0},
        },
    }
    run_dir = write(root / rule.run_label(0, plan["runs"][0]), files, cycles)
    control = write(tmp_path / "control", {"frames.json": {"fps": 10, "frames": cut_frames()}}, 0)
    return root, run_dir, control


def states(result):
    return [verdict["state"] for verdict in result["verdicts"].values()]


def test_a_clean_run_supports_all_six_and_the_rule_becomes_the_default(rule_batch, rule):
    root, _, control = rule_batch
    result = rule.score(root, control)
    assert states(result) == ["supported"] * 6
    assert (result["supported"], result["refuted"], result["unscored"], result["predictions"]) == (6, 0, 0, 6)
    assert result["default_follows"] == "the_rule_becomes_the_default_at_4_cycles"
    assert result["verdicts"]["S4_neither_sensor_is_counted_blind"]["largest_count"] == {"left": 0, "right": 0}


def test_a_run_whose_gate_did_not_run_the_rule_tests_nothing(rule_batch, rule):
    root, run_dir, control = rule_batch

    def drop_limit(report):
        report["ros2_loop"]["initial_cycle"]["gate_decision"].pop("tof_sensor_missing_limit")

    # A pass looks the same as the parameter never arriving: one decision without the limit is enough.
    edit(run_dir, "report.json", drop_limit)
    result = rule.score(root, control)
    assert states(result) == ["refuted"] + ["unscored"] * 5
    assert "decisions_without_the_limit" in result["verdicts"]["S0_the_run_is_its_row_and_the_rule_ran"]["problems"]
    assert result["default_follows"] == "the_default_stays_off"


@pytest.mark.parametrize(
    ("name", "change", "problem"),
    [
        (
            "report.json",
            lambda r: r["ros2_loop"]["config"].pop("tof_sensor_missing_frames"),
            "limit_not_sent_to_the_ros2_side",
        ),
        ("report.json", lambda r: r["ros2_loop"].update(answer_wait_s=120.0), "answer_wait_is_not_the_rows"),
        ("ros2_loop_bringup.json", lambda b: b["gate_command"].pop(), "gate_not_started_with_the_limit"),
        ("ros2_loop_bringup.json", lambda b: b.update(gate_kill={"after_decisions": 40}), "the_gate_was_killed"),
        (
            "experiment_result.json",
            lambda e: e.update(configuration_matches=False),
            "configuration_does_not_match_the_row",
        ),
    ],
)
def test_s0_needs_every_record_of_the_row(rule_batch, rule, name, change, problem):
    root, run_dir, control = rule_batch
    edit(run_dir, name, change)
    verdict = rule.score(root, control)["verdicts"]["S0_the_run_is_its_row_and_the_rule_ran"]
    assert verdict["state"] == "refuted" and problem in verdict["problems"]


def test_a_hold_for_one_sensor_refutes_s1_and_keeps_the_default_off(rule_batch, rule):
    root, run_dir, control = rule_batch

    def hold(document):
        for item in document["frames"][1:]:
            item["ros2_loop"]["gate_decision_next_cycle"].update(
                passed=False, reason="tof_left_missing", tof_sensor_missing_frames=[4, 0]
            )

    edit(run_dir, "frames.json", hold)
    result = rule.score(root, control)
    s1 = result["verdicts"]["S1_the_rule_does_not_stop_the_cut"]
    assert s1["state"] == "refuted" and s1["first_hold"] == {"index": 1, "reason": "tof_left_missing"}
    assert s1["held_cycles"] == 5 and s1["decisions_naming_one_sensor"][0] == [1, "reason", "tof_left_missing"]
    assert result["verdicts"]["S4_neither_sensor_is_counted_blind"]["largest_count"] == {"left": 4, "right": 0}
    assert result["default_follows"] == "the_default_stays_off"


def test_a_count_below_the_limit_refutes_s4_only_and_does_not_block_the_default(rule_batch, rule):
    root, run_dir, control = rule_batch
    edit(
        run_dir,
        "frames.json",
        lambda d: d["frames"][2]["ros2_loop"]["gate_decision_next_cycle"].update(tof_sensor_missing_frames=[0, 3]),
    )
    result = rule.score(root, control)
    assert states(result) == ["supported", "supported", "supported", "supported", "refuted", "supported"]
    s4 = result["verdicts"]["S4_neither_sensor_is_counted_blind"]
    assert s4["largest_count"] == {"left": 0, "right": 3} and s4["first_such_cycles"] == [2]
    assert result["default_follows"] == "the_rule_becomes_the_default_at_4_cycles"


def test_a_failed_check_refutes_s2_and_a_shifted_phase_refutes_s3_only(rule_batch, rule, monkeypatch):
    root, run_dir, control = rule_batch
    assert rule.PHASE_TOLERANCE_FRAMES == 3
    # A phase the run never enters changes the timing, not the cut: the default does not hang on it.
    edit(run_dir, "frames.json", lambda d: d["frames"][1].update(phase="vision_approach"))
    result = rule.score(root, control)
    assert states(result) == ["supported", "supported", "supported", "refuted", "supported", "supported"]
    s3 = result["verdicts"]["S3_the_run_keeps_the_controls_timing"]
    assert s3["phase_starts"][1] == [2, "simulated_closure"] and s3["control_phase_starts"][1] == [1, "align"]
    assert s3["same_phases_in_the_same_order"] is False and s3["shift_frames"] is None
    assert result["default_follows"] == "the_rule_becomes_the_default_at_4_cycles"
    # The same phases in the same order, one of them a frame early: inside the tolerance, and reported.
    edit(run_dir, "frames.json", lambda d: d["frames"][1].update(phase="align"))
    edit(run_dir, "frames.json", lambda d: d["frames"][3].update(phase=d["frames"][4]["phase"]))
    shifted = rule.score(root, control)["verdicts"]["S3_the_run_keeps_the_controls_timing"]
    assert shifted["state"] == "supported" and shifted["same_phases_in_the_same_order"] is True
    assert sorted(set(shifted["shift_frames"])) == [-1, 0] and shifted["tolerance_frames"] == 3
    # Outside the tolerance the same shift refutes it.
    monkeypatch.setattr(rule, "PHASE_TOLERANCE_FRAMES", 0)
    assert rule.score(root, control)["verdicts"]["S3_the_run_keeps_the_controls_timing"]["state"] == "refuted"
    monkeypatch.setattr(rule, "PHASE_TOLERANCE_FRAMES", 3)
    edit(run_dir, "frames.json", lambda d: d["frames"][3].update(phase="simulated_closure"))
    assert states(rule.score(root, control)) == ["supported"] * 6
    # A missing control is not a pass.
    assert rule.score(root, root / "nowhere")["verdicts"]["S3_the_run_keeps_the_controls_timing"]["state"] == "refuted"
    # A failed check is the cut not going through, and that does keep the default off.
    edit(run_dir, "experiment_result.json", lambda e: e.update(ok=False))
    result = rule.score(root, control)
    assert states(result) == ["supported", "supported", "refuted", "supported", "supported", "supported"]
    assert result["default_follows"] == "the_default_stays_off"


def test_an_unanswered_bundle_refutes_s5(rule_batch, rule):
    root, run_dir, control = rule_batch
    edit(run_dir, "frames.json", lambda d: d["frames"][5]["ros2_loop"].update(timed_out="No command for stamp 6"))
    s5 = rule.score(root, control)["verdicts"]["S5_no_bundle_goes_unanswered"]
    assert s5["state"] == "refuted" and s5["frames_after_a_time_out"] == [5] and s5["slowest_answer_s"] == 1.4


def test_a_short_run_is_unscored_and_only_the_registered_batch_is_scored(rule_batch, rule, tmp_path):
    root, run_dir, control = rule_batch
    edit(run_dir, "frames.json", lambda d: d["frames"].pop())
    result = rule.score(root, control)
    assert result["run_scored"] is False and states(result) == ["unscored"] * 6
    assert result["default_follows"] == "the_default_stays_off"
    other = tmp_path / "live-options-smoke-20261226"
    other.mkdir()
    (other / "plan.json").write_text((root / "plan.json").read_text())
    with pytest.raises(ValueError, match="registered batch"):
        rule.score(other, control)
    edit(root, "plan.json", lambda plan: plan["runs"][0]["ros2_loop"].update(tof_sensor_missing_frames=3))
    with pytest.raises(ValueError, match="not the registered row"):
        rule.score(root, control)


# ------------------------------------------------------------------------------------------ the gate-kill run
KILL_AFTER = 4  # the hand-built run: the first bundle and frames 0 to 2 are answered, frame 3's bundle is not
HELD_STEPS_MM = [1.92, 0.22, 0.03, 0.005, 0.0005] + [0.0] * 7


def kill_frames():
    frames, x = [], 0.3
    for index in range(4):
        x += 0.0039
        frames.append(frame(index, decision(stamp=(index + 1) * 100_000_000), tool=[x, 0.6, 0.9]))
    stale = frames[2]["ros2_loop"]["gate_decision_next_cycle"]
    frames[3]["ros2_loop"].update(gate_decision_next_cycle=stale, round_trip_s=0.002, timed_out="silent")
    for held, step in enumerate(HELD_STEPS_MM):
        x += step / 1000.0
        index = 4 + held
        item = frame(index, stale, phase="stopped_failure", tool=[x, 0.6, 0.9])
        item["command_pose_root_wxyz"] = [x, 0.6, 0.9, 1.0, 0.0, 0.0, 0.0]
        item["visual_servo_decision"] = {"state": "hold", "reason": "ros2_loop_timeout"}
        item["ros2_loop"].update(
            timed_out="silent", applied_command_wall_ns=5_000_000_000 * (index + 1) + 30_100_000_000
        )
        frames.append(item)
    return frames


@pytest.fixture
def kill_batch(tmp_path, kill, queue, monkeypatch):
    monkeypatch.setattr(kill, "KILL_AFTER", KILL_AFTER)
    plan = queue.experiment_plan("gate_kill")
    assert plan["runs"][0]["ros2_loop"]["gate_kill_after_decisions"] == 40
    plan["runs"][0]["ros2_loop"]["gate_kill_after_decisions"] = KILL_AFTER
    root = tmp_path / kill.BATCH
    root.mkdir()
    frames = kill_frames()
    (root / "plan.json").write_text(json.dumps({**plan, "frames": len(frames), "code_revision": "abc"}))
    time_out = "No command, jaw, decision for stamp 400000000 within 30.0 s"
    files = {
        "experiment_result.json": {"ok": False, "configuration_matches": True, "job_id": "1"},
        "report.json": report_for("vision_stopped_failure", stopped="ros2_loop_timeout", timed_out=time_out),
        "frames.json": {"fps": 10, "frames": frames},
        "ros2_loop_bringup.json": {
            "gate_command": list(JAW_COMMAND),
            "gate_returncode": -9,
            "gate_kill": {"after_decisions": KILL_AFTER, "decisions_logged_at_kill": KILL_AFTER, "signal": "SIGKILL"},
            "decisions_logged": KILL_AFTER,
            "controller_cycles": KILL_AFTER + 1,
        },
    }
    run_dir = write(root / kill.run_label(0, plan["runs"][0]), files, KILL_AFTER)
    approach = [frame(index, decision()) for index in range(len(frames))]
    control = write(tmp_path / "control", {"frames.json": {"fps": 10, "frames": approach}}, 0)
    return root, run_dir, control


def test_a_clean_kill_supports_all_eight(kill_batch, kill):
    root, _, control = kill_batch
    result = kill.score(root, control)
    assert states(result) == ["supported"] * 8
    k2 = result["verdicts"]["K2_the_hold_begins_with_the_first_unanswered_bundle_and_latches"]
    assert (k2["first_unanswered_frame"], k2["first_held_frame"], k2["held_frames"]) == (3, 4, 12)
    k4 = result["verdicts"]["K4_the_tool_travels_no_more_than_3_mm"]
    assert k4["largest_distance_from_the_last_commanded_pose_mm"] == pytest.approx(sum(HELD_STEPS_MM), abs=1e-6)
    assert result["verdicts"]["K7_the_wait_is_the_stated_wait"]["waited_s"] == pytest.approx(30.1)
    assert result["verdicts"]["K3_nothing_more_is_published"]["bundles_the_controller_saw_after_the_last_answer"] == 1


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (lambda b: b.pop("gate_kill"), "the_gate_was_not_killed"),
        (lambda b: b["gate_kill"].update(after_decisions=77), "the_kill_is_not_the_registered_one"),
        (
            lambda b: b["gate_kill"].update(decisions_logged_at_kill=9),
            "the_kill_did_not_land_at_the_registered_decision",
        ),
        (lambda b: b.update(gate_returncode=0), "the_gate_did_not_die_by_sigkill"),
        (
            lambda b: b["gate_command"].extend(["-p", "tof_sensor_missing_frames:=4"]),
            "gate_started_with_the_per_sensor_rule",
        ),
    ],
)
def test_without_the_registered_fault_nothing_else_is_tested(kill_batch, kill, change, problem):
    root, run_dir, control = kill_batch
    edit(run_dir, "ros2_loop_bringup.json", change)
    result = kill.score(root, control)
    assert problem in result["verdicts"]["K0_the_fault_is_the_registered_one"]["problems"]
    assert states(result) == ["refuted"] + ["unscored"] * 7


def test_a_tool_at_rest_when_the_gate_dies_leaves_the_travel_unscored(kill_batch, kill):
    root, run_dir, control = kill_batch

    def stand_still(document):
        for item in document["frames"][:4]:
            item["tool_position_m"] = [0.3, 0.6, 0.9]

    edit(run_dir, "frames.json", stand_still)
    result = kill.score(root, control)
    k1 = result["verdicts"]["K1_up_to_the_kill_the_run_is_the_controls_approach"]
    assert k1["state"] == "refuted" and k1["moving_at_approach_speed"] is False
    # Travel after a hold says nothing when the tool was not moving: neither supported nor refuted.
    assert result["verdicts"]["K4_the_tool_travels_no_more_than_3_mm"]["state"] == "unscored"
    assert result["verdicts"]["K5_it_comes_to_rest"]["state"] == "unscored"


def test_travel_past_the_bound_and_a_tool_that_keeps_creeping_are_refuted(kill_batch, kill):
    root, run_dir, control = kill_batch

    def overshoot(document):
        for item in document["frames"][4:]:
            item["tool_position_m"][0] += 0.002

    edit(run_dir, "frames.json", overshoot)
    result = kill.score(root, control)
    k4 = result["verdicts"]["K4_the_tool_travels_no_more_than_3_mm"]
    assert k4["state"] == "refuted" and k4["largest_distance_from_the_last_commanded_pose_mm"] > 4.0
    assert result["verdicts"]["K5_it_comes_to_rest"]["state"] == "supported"

    def creep(document):
        for held, item in enumerate(document["frames"][4:]):
            item["tool_position_m"][0] += -0.002 + held * 0.00002

    edit(run_dir, "frames.json", creep)
    result = kill.score(root, control)
    assert result["verdicts"]["K4_the_tool_travels_no_more_than_3_mm"]["state"] == "supported"
    k5 = result["verdicts"]["K5_it_comes_to_rest"]
    assert k5["state"] == "refuted" and k5["largest_late_step_mm"] == pytest.approx(0.02, abs=1e-6)


def test_a_hold_that_lets_go_or_starts_late_refutes_k2(kill_batch, kill):
    root, run_dir, control = kill_batch
    edit(run_dir, "frames.json", lambda d: d["frames"][9].update(phase="vision_approach"))
    k2 = kill.score(root, control)["verdicts"]["K2_the_hold_begins_with_the_first_unanswered_bundle_and_latches"]
    assert k2["state"] == "refuted" and k2["frames_after_it_that_are_not_a_time_out_hold"] == [9]
    edit(run_dir, "frames.json", lambda d: d["frames"][9].update(phase="stopped_failure"))
    # The unanswered bundle must be the one after the last logged decision.
    edit(run_dir, "ros2_loop_bringup.json", lambda b: b.update(decisions_logged=3))
    result = kill.score(root, control)
    k2 = result["verdicts"]["K2_the_hold_begins_with_the_first_unanswered_bundle_and_latches"]
    assert k2["state"] == "refuted" and k2["unanswered_bundle_follows_the_last_logged_decision"] is False
    assert result["verdicts"]["K3_nothing_more_is_published"]["state"] == "refuted"


def test_a_later_bundle_a_moving_jaw_and_a_wrong_wait_are_each_refuted(kill_batch, kill):
    root, run_dir, control = kill_batch
    edit(run_dir, "ros2_loop_bringup.json", lambda b: b.update(controller_cycles=KILL_AFTER + 3))
    assert kill.score(root, control)["verdicts"]["K3_nothing_more_is_published"]["state"] == "refuted"
    edit(run_dir, "ros2_loop_bringup.json", lambda b: b.update(controller_cycles=KILL_AFTER + 1))
    edit(run_dir, "frames.json", lambda d: d["frames"][8].update(visual_jaw_closure_progress=0.2))
    k6 = kill.score(root, control)["verdicts"]["K6_the_jaw_stays_open_and_nothing_is_cut"]
    assert k6["state"] == "refuted" and k6["largest_jaw_closure_drawn"] == 0.2
    edit(run_dir, "frames.json", lambda d: d["frames"][8].update(visual_jaw_closure_progress=0.0))

    def long_wait(document):
        for item in document["frames"][4:]:
            item["ros2_loop"]["applied_command_wall_ns"] += 90_000_000_000

    edit(run_dir, "frames.json", long_wait)
    k7 = kill.score(root, control)["verdicts"]["K7_the_wait_is_the_stated_wait"]
    assert k7["state"] == "refuted" and k7["waited_s"] == pytest.approx(120.1)


def test_a_run_with_no_unanswered_bundle_is_not_a_gate_kill(kill_batch, kill):
    root, run_dir, control = kill_batch

    def answer_everything(document):
        for item in document["frames"]:
            item["ros2_loop"]["timed_out"] = None

    edit(run_dir, "frames.json", answer_everything)
    result = kill.score(root, control)
    assert "no_bundle_went_unanswered" in result["verdicts"]["K0_the_fault_is_the_registered_one"]["problems"]
    assert states(result) == ["refuted"] + ["unscored"] * 7
    edit(root, "plan.json", lambda plan: plan["runs"][0]["ros2_loop"].pop("gate_kill_after_decisions"))
    with pytest.raises(ValueError, match="not the registered row"):
        kill.score(root, control)
