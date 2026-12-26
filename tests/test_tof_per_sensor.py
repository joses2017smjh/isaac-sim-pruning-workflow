"""The per-sensor ToF rule in the Python reference gate: one sensor that reports nothing stops the arm."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from isaaclab_pruning.sim.vision_demo_controller import demo_cut_config
from isaaclab_pruning.task.safety_gate import (
    MISSING_FRAMES_LIMIT,
    TOF_SENSOR_MISSING,
    TOF_SENSOR_MISSING_FRAMES_DEFAULT,
    GateCycle,
    SafetyGateReference,
    sensor_missing_guard,
)
from isaaclab_pruning.task.simulated_cut import CutObservation

ROOT = Path(__file__).resolve().parents[1]
TARGET = "tree0_SPUR_component_530"
LEFT, RIGHT = slice(0, 64), slice(64, 128)


def observation(**changes):
    values = dict(
        time_s=5.0,
        vision_timestamp_s=5.0,
        target_id=TARGET,
        target_semantic="branch",
        vision_valid=True,
        target_position_w=(0.25, 0.63, 0.81),
        target_axis_w=(0.0, 0.0, 1.0),
        target_radius_m=0.005,
        mouth_position_w=(0.252, 0.63, 0.81),
        cutter_closing_axis_w=(1.0, 0.0, 0.0),
    )
    values.update(changes)
    return CutObservation(**values)


def cycle(dead=(), near=None, **changes):
    """Both sensors see 0.3 m everywhere, except the sides in ``dead`` (no usable zone) and one ``near`` zone."""
    kwargs = {k: changes.pop(k) for k in ("prior_cut_phase", "prior_detached", "operator_hold") if k in changes}
    grid = np.full(128, 0.3, dtype=float)
    for side in dead:
        grid[side] = np.nan
    if near is not None:
        grid[near] = 0.05
    return GateCycle(tof_ranges=grid, tof_valid=np.isfinite(grid), observation=observation(**changes), **kwargs)


def gate(limit=4):
    return SafetyGateReference(demo_cut_config(TARGET), tof_sensor_missing_frames=limit)


def test_the_rule_is_on_by_default_at_the_pooled_limit():
    """A gate built without a limit stops for one dead sensor at its fourth cycle."""
    assert TOF_SENSOR_MISSING_FRAMES_DEFAULT == MISSING_FRAMES_LIMIT == 4
    default = SafetyGateReference(demo_cut_config(TARGET))
    assert default.tof_sensor_missing_frames == TOF_SENSOR_MISSING_FRAMES_DEFAULT
    verdicts = [default.step(cycle(dead=(LEFT,))) for _ in range(6)]
    assert [v.passed for v in verdicts] == [True, True, True, False, False, False]
    assert verdicts[3].reason == "tof_left_missing" and verdicts[3].tof_sensor_missing_frames == (4, 0)
    # The same gate as one that states the default.
    stated = gate(TOF_SENSOR_MISSING_FRAMES_DEFAULT).step(cycle(dead=(LEFT,)))
    assert stated == SafetyGateReference(demo_cut_config(TARGET)).step(cycle(dead=(LEFT,)))


def test_switched_off_by_a_stated_zero_a_dead_sensor_is_invisible():
    """What the gate did before the rule was the default: with the pooled rule alone, one dead sensor never stops
    the arm. Off now has to be stated."""
    plain = gate(0)
    verdicts = [plain.step(cycle(dead=(LEFT,))) for _ in range(12)]
    assert all(v.passed and v.tof_sensor_missing_frames is None for v in verdicts)
    assert all(v.tof_missing_frames == 0 for v in verdicts)


def test_with_healthy_sensors_the_rule_changes_nothing_but_its_own_count():
    plain, checked = gate(0), gate()
    for _ in range(6):
        left, right = plain.step(cycle(prior_cut_phase="closing")), checked.step(cycle(prior_cut_phase="closing"))
        assert right.tof_sensor_missing_frames == (0, 0)
        assert dataclasses.replace(right, tof_sensor_missing_frames=None) == left


@pytest.mark.parametrize("side,reason", [(LEFT, "tof_left_missing"), (RIGHT, "tof_right_missing")])
def test_one_dead_sensor_stops_at_the_limit_and_latches(side, reason):
    checked = gate()
    verdicts = [checked.step(cycle(dead=(side,))) for _ in range(4)]
    assert [v.reason for v in verdicts] == [None, None, None, reason]
    counts = [v.tof_sensor_missing_frames[0 if side == LEFT else 1] for v in verdicts]
    assert counts == [1, 2, 3, 4] and not verdicts[-1].closure_authorized
    # The pooled count never moved: the other sensor saw something in every cycle.
    assert [v.tof_missing_frames for v in verdicts] == [0, 0, 0, 0]
    recovered = checked.step(cycle())
    assert not recovered.passed and recovered.latched_reason == reason
    assert reason in TOF_SENSOR_MISSING


def test_a_dropout_shorter_than_the_limit_is_tolerated():
    checked = gate()
    sequence = [(RIGHT,)] * 3 + [()] + [(RIGHT,)] * 3 + [()] + [(LEFT,)] * 3
    verdicts = [checked.step(cycle(dead=dead)) for dead in sequence]
    assert all(v.passed for v in verdicts)
    assert verdicts[2].tof_sensor_missing_frames == (0, 3) and verdicts[3].tof_sensor_missing_frames == (0, 0)


def test_the_limit_is_a_parameter():
    checked = gate(limit=2)
    assert [checked.step(cycle(dead=(RIGHT,))).reason for _ in range(2)] == [None, "tof_right_missing"]


def test_both_sensors_dead_keeps_the_pooled_reason_when_the_limits_coincide():
    checked = gate()
    reasons = [checked.step(cycle(dead=(LEFT, RIGHT))).reason for _ in range(4)]
    assert reasons == [None, None, None, "both_tof_missing_4_frames"]


def test_a_shorter_per_sensor_limit_stops_first_and_names_the_left_sensor():
    checked = gate(limit=2)
    reasons = [checked.step(cycle(dead=(LEFT, RIGHT))).reason for _ in range(2)]
    assert reasons == [None, "tof_left_missing"]


def test_precedence_operator_then_clearance_then_the_missing_sensor():
    checked = gate(limit=1)
    assert checked.step(cycle(dead=(LEFT,), near=100)).reason == "tof_minimum_clearance"
    assert gate(limit=1).step(cycle(dead=(LEFT,), operator_hold=True)).reason == "operator_hold"
    # A missing sensor is a ToF stop: it comes before the cut check, and it still stops after detachment.
    assert gate(limit=1).step(cycle(dead=(LEFT,), vision_valid=False)).reason == "tof_left_missing"
    assert gate(limit=1).step(cycle(dead=(RIGHT,), prior_detached=True)).reason == "tof_right_missing"


def test_zones_count_as_in_the_pooled_rule():
    """Flagged invalid, non-finite, zero and negative zones are all unusable."""
    grid = np.full(128, 0.3)
    valid = np.ones(128, dtype=bool)
    grid[0:16], grid[16:32], grid[32:48] = np.inf, 0.0, -1.0
    valid[48:64] = False
    assert sensor_missing_guard(grid, valid, (0, 0), 4) == (None, (1, 0))
    assert sensor_missing_guard(grid, valid, (3, 2), 4) == ("tof_left_missing", (4, 0))
    grid[7] = 0.2
    assert sensor_missing_guard(grid, valid, (3, 0), 4) == (None, (0, 0))


def test_bad_limits_and_unsplittable_grids_are_refused():
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError):
            SafetyGateReference(demo_cut_config(TARGET), tof_sensor_missing_frames=bad)
    odd = np.full(127, 0.3)
    with pytest.raises(ValueError):
        gate().step(GateCycle(tof_ranges=odd, tof_valid=np.isfinite(odd), observation=observation()))
    # With the rule off the grid's shape is not looked at, as before.
    assert gate(0).step(GateCycle(tof_ranges=odd, tof_valid=np.isfinite(odd), observation=observation())).passed


def test_the_cpp_gate_names_the_same_reasons_and_parameter():
    header = (ROOT / "ros2/pruning_sil_cpp/include/pruning_sil_cpp/safety_gates.hpp").read_text()
    for reason in TOF_SENSOR_MISSING:
        assert f'"{reason}"' in header
    node = (ROOT / "ros2/pruning_sil_cpp/src/safety_gate_node.cpp").read_text()
    # One default in three places: the Python reference, the C++ class and the node's parameter. The node and the
    # class both take theirs from the header's constant, and the runner keeps the same number.
    assert f"inline constexpr int kTofSensorMissingFramesDefault = {TOF_SENSOR_MISSING_FRAMES_DEFAULT};" in header
    assert "int tof_sensor_missing_frames = kTofSensorMissingFramesDefault);" in header
    assert '"tof_sensor_missing_frames", pruning_sil_cpp::kTofSensorMissingFramesDefault));' in " ".join(node.split())
    assert "int tof_sensor_missing_frames_{pruning_sil_cpp::kTofSensorMissingFramesDefault};" in node
    runner = (ROOT / "tools/run_vision_experiment.py").read_text()
    assert f"GATE_TOF_SENSOR_MISSING_FRAMES_DEFAULT = {TOF_SENSOR_MISSING_FRAMES_DEFAULT}\n" in runner
    # Reported in the decision mirror, so a run's own log says which limit decided it.
    assert "tof_sensor_missing_limit" in node and '\\"tof_sensor_missing_frames\\":[' in node
