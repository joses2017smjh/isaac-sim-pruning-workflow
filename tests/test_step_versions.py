"""The arm model behind the step versions' predictions, and the scorer that sets the job beside them."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "source/isaaclab_pruning"))

import model_step_response as model  # noqa: E402
import predict_step_ratio  # noqa: E402
import score_step_versions as scorer  # noqa: E402

from isaaclab_pruning.policies import rsl_rl_runner as runner  # noqa: E402

PREDICTIONS = json.loads((ROOT / scorer.PREDICTIONS).read_text())
#: The generated robot description is an artifact of the machine that runs the simulator, not a file of the repository.
needs_robot = pytest.mark.skipif(not Path(model.planner.URDF_DEFAULT).is_file(), reason="needs the generated URDF")


@pytest.fixture(scope="module")
def held():
    return model.respond("held")


@needs_robot
def test_the_mass_matrix_is_that_of_a_pendulum_where_the_arm_is_one():
    env = model.ArmModel(1, frame_mass_kg=0.0)
    assert np.allclose(env.mass, env.mass.T) and np.linalg.eigvalsh(env.mass).min() > 0
    # A kilogram added at the flange adds r^2 about the first, vertical, axis, and its own ball's inertia.
    text = Path(model.planner.URDF_DEFAULT).read_text()
    links = model.link_inertials(text, 0.0)
    links["ur5e__flange"] = (1.0, np.zeros(3), 0.004 * np.eye(3))
    heavier = model.mass_matrix(env.kinematics, links, np.zeros(6))
    base = env.kinematics.link_transform(np.zeros(6), "ur5e__shoulder_link")[:3, 3]
    flange = env.kinematics.link_transform(np.zeros(6), "ur5e__flange")[:3, 3]
    assert heavier[0, 0] - env.mass[0, 0] == pytest.approx(((flange - base)[:2] ** 2).sum() + 0.004, abs=1e-6)


@needs_robot
def test_the_model_settles_where_the_formula_says_and_matches_the_recorded_job():
    steady = predict_step_ratio.predict()["along"]
    env = model.ArmModel(8)
    vector = model._Interface(env, runner.StepActions(control_dt_s=env.step_dt))
    report = runner.step_response(vector, leg_steps=90)
    for axis in "xyz":
        share = report["patterns"][f"+{axis}"]["ratio_per_step_median_copy"][89]
        assert share == pytest.approx(steady[axis]["steady_ratio"], abs=0.01), axis
    record = model.against_the_record()
    assert max(record["1_kg"]["rms_share_per_pattern"].values()) < 0.013
    assert record["0_kg"]["largest_miss_of_one_step"] > 4 * record["1_kg"]["largest_miss_of_one_step"]


@needs_robot
def test_the_committed_predictions_are_what_the_model_and_the_runner_say_today(held):
    said = PREDICTIONS["predicted"]["held"]
    for name, figures in model.summary(held).items():
        for key, value in figures.items():
            assert value == pytest.approx(said["patterns"][name][key], abs=1e-2), (name, key)


def test_the_predictions_were_made_for_the_runners_own_settings():
    actions = runner.HeldSteps(1.0 / 60.0)
    assert PREDICTIONS["held_settings"] == {
        "reach_m": actions.reach_m,
        "brake_s": actions.brake_s,
        "max_speed_m_s": actions.max_speed_m_s,
    }
    # The brake is the drives' own damping over their stiffness, not a tuned figure.
    assert actions.brake_s == predict_step_ratio.DRIVE_DAMPING / predict_step_ratio.STIFFNESS
    assert "chosen after seeing" in PREDICTIONS["frame_mass_note"]


@needs_robot
def test_the_held_version_stays_stable_when_the_frames_weigh_nothing(held):
    light = model.respond("held", frame_mass_kg=0.0)
    for report in (held, light):
        assert report["applied_in_every_copy"] and report["orientation_held"]
        assert all(p["steps_to_stop"]["max"] <= 60 for p in report["patterns"].values() if "steps_to_stop" in p)
    # Without the added frame masses it swings back less: part of the swing is the masses'.
    swing = [r["patterns"]["+z"]["swing_back_m"]["median"] for r in (held, light)]
    assert swing[1] < 0.3 * swing[0]


def _rung(copies):
    """A report that says exactly what was predicted, as a rung would write it."""

    def spread(value):
        return {"n": 1, "median": value, "min": value, "max": value}

    report = {"copies": copies, "body_mass": {"kg_first_copy": dict.fromkeys(PREDICTIONS["massless_frames"], 1.0)}}
    for version, key in scorer.VERSIONS.items():
        patterns = {}
        for name, said in PREDICTIONS["predicted"][version]["patterns"].items():
            patterns[name] = {"copies": 1}
            if "share_last_third_out" in said:
                patterns[name].update(
                    ratio_steady_out=spread(said["share_last_third_out"]),
                    after_zero_m=spread(said["after_zero_mm"] / 1e3),
                    steps_to_stop=spread(said["steps_to_stop"]),
                )
        report[key] = {
            "applied_in_every_copy": True,
            "orientation_held": True,
            "commanded": 14,
            "commanded_and_followed_their_own_command": 14,
            "uncommanded": 2,
            "uncommanded_and_left_alone": 2,
            "smallest_direction_cosine": 0.99,
            "patterns": patterns,
        }
    return report


def test_an_expectation_holds_only_where_it_was_measured(tmp_path):
    found = {count: _rung(count) for count in (1, 16, 64, 256)}
    outcomes = scorer.compare(found, PREDICTIONS)
    assert len(outcomes) == 8 and {entry["outcome"] for entry in outcomes.values()} == {"held"}
    assert outcomes["E1_measured"]["measured_at_copies"] == [16, 64, 256]  # one copy cannot show it
    # One copy that followed another's command, at one count, is enough to fail that version and no other.
    crossed = copy.deepcopy(found)
    crossed[64]["step_response"]["applied_in_every_copy"] = False
    outcomes = scorer.compare(crossed, PREDICTIONS)
    assert (outcomes["E1_measured"]["outcome"], outcomes["E2_held"]["outcome"]) == ("not_held", "held")
    # A share outside its tolerance, a tool that never stops, and a frame with no kilogram.
    off = copy.deepcopy(found)
    off[16]["step_response_held"]["patterns"]["+y"]["ratio_steady_out"]["median"] += 0.11
    off[16]["step_response_held"]["patterns"]["+z"]["steps_to_stop"]["max"] = 61.0
    off[256]["body_mass"]["kg_first_copy"]["ur5e__flange"] = 0.0
    outcomes = scorer.compare(off, PREDICTIONS)
    failed = {name for name, entry in outcomes.items() if entry["outcome"] == "not_held"}
    assert failed == {"E4_held", "E7_held", "E8_masses"}
    # Only the one-copy rung finished, as in the first job: nothing about many copies is called held.
    outcomes = scorer.compare({1: _rung(1)}, PREDICTIONS)
    assert [name for name, entry in outcomes.items() if entry["outcome"] != "not_measured"] == ["E8_masses"]
    # From the batch directory, as the job leaves it.
    batch = tmp_path / "batch"
    for index, count in enumerate((1, 16)):
        rung = batch / f"rungs/rung_{index:02d}_tree_{count}"
        rung.mkdir(parents=True)
        (rung / "report.json").write_text(json.dumps(_rung(count)))
    (batch / "env_speed_results.json").write_text(json.dumps({"job_id": "1"}))
    assert scorer.main(["--batch-dir", str(batch), "--output", str(tmp_path / "out.json")]) == 0
    document = json.loads((tmp_path / "out.json").read_text())
    assert document["copies_with_a_report"] == [1, 16]
    assert document["expectations"]["E2_held"]["measured_at_copies"] == [16]
    with pytest.raises(SystemExit):
        scorer.main(["--batch-dir", str(batch), "--output", str(tmp_path / "out.json")])


def test_the_committed_job_says_what_the_result_quotes():
    document = json.loads((ROOT / "docs/evidence/step_versions_2026-12-27.json").read_text())
    found = {int(count): report for count, report in document["rung_reports"].items()}
    assert document["copies_with_a_report"] == [1, 16, 64, 256]
    assert all(report["ok"] and not report["soft_failures"] for report in found.values())
    # The committed outcomes are what the scorer says of the committed reports, against the committed predictions.
    outcomes = scorer.compare(found, PREDICTIONS)
    assert {name: entry["outcome"] for name, entry in outcomes.items()} == dict.fromkeys(outcomes, "held")
    assert outcomes == document["expectations"]
    for key in scorer.VERSIONS.values():
        response = found[256][key]
        assert (response["commanded_and_followed_their_own_command"], response["commanded"]) == (224, 224)
        assert (response["uncommanded_and_left_alone"], response["uncommanded"]) == (32, 32)
    # The simulator's own masses agree with the torques that earlier runs recorded.
    for report in found.values():
        masses = report["body_mass"]["kg_first_copy"]
        assert {masses[name] for name in PREDICTIONS["massless_frames"]} == {1.0}
        assert report["body_mass"]["same_in_every_copy"]
