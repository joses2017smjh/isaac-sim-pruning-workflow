"""The ranged jaw reading inside the safety gate: the rule against recorded readings, and the gate channel."""

from __future__ import annotations

import importlib.util
import math
import re
from pathlib import Path

import numpy as np
import pytest

from isaaclab_pruning.sim.vision_demo_controller import demo_cut_config
from isaaclab_pruning.task import jaw_reading
from isaaclab_pruning.task.jaw_reading import JawRanges, JawReadingConfig
from isaaclab_pruning.task.safety_gate import (
    JAW_EMPTY_DURING_CLOSURE,
    JAW_READING_MISSING,
    JAW_READING_REFUSED_DURING_CLOSURE,
    GateCycle,
    SafetyGateReference,
)
from isaaclab_pruning.task.simulated_cut import CutObservation

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "ros2/pruning_sil_cpp/test/jaw_reading_fixture.txt"
TARGET = "tree0_SPUR_component_530"
RADIUS_M = 0.005
GAP_M = 0.032
CLEAR = (-1.0, -1.0)


def _registered_rule():
    spec = importlib.util.spec_from_file_location("jaw_reading_rules", ROOT / "tools/jaw_reading_rules.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture_rows():
    lines = FIXTURE.read_text().splitlines()
    assert lines[0] == "pruning_jaw_reading_fixture 1"
    rows = []
    for line in lines[1:]:
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        radius_m, gap_mm = float(fields[0]), float(fields[1])
        accepts = (fields[2] == "1", fields[3] == "1")
        beams = int(fields[4])
        values = [float(v) for v in fields[5:]]
        assert len(values) == 2 * beams
        pairs = [(values[2 * i], values[2 * i + 1]) for i in range(beams)]
        rows.append((radius_m, gap_mm, accepts, pairs))
    return rows


def ranges_m(gap_mm, pairs):
    return JawRanges(
        gap_m=gap_mm / 1000.0,
        near_m=tuple(near / 1000.0 for near, _ in pairs),
        far_m=tuple(far / 1000.0 for _, far in pairs),
    )


# ---- the rule against recorded readings ------------------------------------------------------------------------


def test_the_gate_rule_gives_the_recorded_fixture_answers_at_both_limits():
    rows = fixture_rows()
    assert len(rows) > 300
    classes = {accepts for _, _, accepts, _ in rows}
    # Accepted at both limits, refused at both, and accepted only at the wider one: all three are exercised.
    assert {(True, True), (False, False), (False, True)} <= classes
    for radius_m, gap_mm, accepts, pairs in rows:
        reading = ranges_m(gap_mm, pairs)
        assert jaw_reading.usable(reading)
        got = tuple(
            jaw_reading.accepts(reading, radius_m, JawReadingConfig(centre_max_m=limit)) for limit in (0.006, 0.008)
        )
        assert got == accepts, (radius_m, gap_mm, pairs)


def test_the_registered_code_differs_from_the_fixture_only_where_the_header_says():
    registered = _registered_rule()
    header = FIXTURE.read_text()
    stated = int(re.search(r"differs from the exact answer on (\d+) of them", header).group(1))
    differ = 0
    for radius_m, gap_mm, accepts, pairs in fixture_rows():
        code = tuple(registered.accepts(pairs, gap_mm, 1000.0 * radius_m, limit) for limit in (6.0, 8.0))
        differ += code != accepts
    assert differ == stated <= 1


def test_beam_kinds():
    # The default is 8 mm since December 16, 2026; the 6 mm cases below are pinned.
    assert JawReadingConfig().centre_max_m == 0.008
    cfg = JawReadingConfig(centre_max_m=0.006)
    gap = GAP_M
    assert jaw_reading.beam_kind(-1.0, -1.0, gap, RADIUS_M, cfg) == jaw_reading.CLEAR
    # Seen from one side only: not explained by a spur.
    assert jaw_reading.beam_kind(0.010, -1.0, gap, RADIUS_M, cfg) == jaw_reading.FOREIGN
    # A 10 mm spur in the middle of a 32 mm gap.
    assert jaw_reading.beam_kind(0.011, 0.011, gap, RADIUS_M, cfg) == jaw_reading.SPUR
    # The same spur 7 mm off centre: foreign at 6 mm, a spur at 8 mm.
    assert jaw_reading.beam_kind(0.018, 0.004, gap, RADIUS_M, cfg) == jaw_reading.FOREIGN
    assert jaw_reading.beam_kind(0.018, 0.004, gap, RADIUS_M, JawReadingConfig()) == "spur"
    # Thicker than the claimed diameter plus the slack: something else.
    assert jaw_reading.beam_kind(0.009, 0.009, gap, RADIUS_M, cfg) == jaw_reading.FOREIGN
    # Exactly on the limit counts as within it, whichever way the arithmetic rounds.
    on_limit = 0.016 + 0.006 - 0.005
    assert jaw_reading.beam_kind(on_limit, gap - on_limit - 0.010, gap, RADIUS_M, cfg) == jaw_reading.SPUR


def test_the_reading_needs_two_spur_beams_and_nothing_else():
    cfg = JawReadingConfig()
    spur = (0.011, 0.011)
    assert jaw_reading.read(JawRanges(GAP_M, *zip(spur, spur, CLEAR)), RADIUS_M, cfg) == {
        "accept": True,
        "spur_beams": 2,
        "foreign_beams": 0,
    }
    assert not jaw_reading.accepts(JawRanges(GAP_M, *zip(spur, CLEAR, CLEAR)), RADIUS_M, cfg)
    neighbour = (0.002, 0.026)
    assert not jaw_reading.accepts(JawRanges(GAP_M, *zip(spur, spur, neighbour)), RADIUS_M, cfg)
    assert jaw_reading.accepts(JawRanges(GAP_M, *zip(spur, CLEAR)), RADIUS_M, JawReadingConfig(min_spur_beams=1))


def test_only_a_complete_finite_reading_is_usable():
    assert not jaw_reading.usable(None)
    assert not jaw_reading.usable(JawRanges(GAP_M, (), ()))
    assert not jaw_reading.usable(JawRanges(GAP_M, (0.01, 0.01), (0.01,)))
    assert not jaw_reading.usable(JawRanges(0.0, (0.01,), (0.01,)))
    assert not jaw_reading.usable(JawRanges(math.nan, (0.01,), (0.01,)))
    assert not jaw_reading.usable(JawRanges(GAP_M, (math.inf,), (0.01,)))
    assert jaw_reading.usable(JawRanges(GAP_M, (-1.0,), (-1.0,)))


@pytest.mark.parametrize(
    "changes",
    [
        {"centre_max_m": 0.0},
        {"centre_max_m": math.nan},
        {"thickness_slack_m": -0.001},
        {"min_spur_beams": 0},
        {"min_spur_beams": 1.5},
        {"min_spur_beams": True},
    ],
)
def test_bad_limits_are_refused(changes):
    with pytest.raises(ValueError):
        JawReadingConfig(**changes).validate()
    with pytest.raises(ValueError):
        SafetyGateReference(demo_cut_config(TARGET), jaw_reading=JawReadingConfig(**changes))


# ---- the gate channel ------------------------------------------------------------------------------------------


def observation(**changes):
    values = dict(
        time_s=5.0,
        vision_timestamp_s=5.0,
        target_id=TARGET,
        target_semantic="branch",
        vision_valid=True,
        target_position_w=(0.25, 0.63, 0.81),
        target_axis_w=(0.0, 0.0, 1.0),
        target_radius_m=RADIUS_M,
        mouth_position_w=(0.252, 0.63, 0.81),
        cutter_closing_axis_w=(1.0, 0.0, 0.0),
    )
    values.update(changes)
    return CutObservation(**values)


def cycle(ranges=None, **changes):
    names = ("prior_cut_phase", "prior_detached", "operator_hold", "jaw_beams_blocked")
    kwargs = {k: changes.pop(k) for k in names if k in changes}
    grid = np.full(128, 0.3)
    return GateCycle(
        tof_ranges=grid, tof_valid=np.isfinite(grid), observation=observation(**changes), jaw_ranges=ranges, **kwargs
    )


SPUR = JawRanges(GAP_M, (0.011, 0.011, -1.0), (0.011, 0.011, -1.0))
EMPTY = JawRanges(GAP_M, (-1.0, -1.0, -1.0), (-1.0, -1.0, -1.0))
OTHER_WOOD = JawRanges(GAP_M, (0.011, 0.011, 0.002), (0.011, 0.011, 0.026))


def gate(**kwargs):
    return SafetyGateReference(demo_cut_config(TARGET), **kwargs)


def test_the_channel_is_off_by_default_and_then_changes_nothing():
    for ranges in (None, SPUR, EMPTY, OTHER_WOOD):
        for phase in ("approach", "closing"):
            left = gate().step(cycle(ranges, prior_cut_phase=phase))
            right = gate().step(cycle(None, prior_cut_phase=phase))
            assert left == right and left.passed and left.closure_authorized and left.jaw_reading_ok is None


def test_closure_needs_one_centred_spur_and_nothing_else():
    on = JawReadingConfig()
    for ranges in (EMPTY, OTHER_WOOD):
        verdict = gate(jaw_reading=on).step(cycle(ranges))
        # Approaching with nothing usable in the jaw is fine; closing is not authorized.
        assert verdict.passed and not verdict.closure_authorized and verdict.jaw_reading_ok is False
    verdict = gate(jaw_reading=on).step(cycle(SPUR))
    assert verdict.passed and verdict.closure_authorized and verdict.jaw_reading_ok is True


def test_closing_on_other_wood_stops_and_latches():
    reference = gate(jaw_reading=JawReadingConfig())
    assert reference.step(cycle(SPUR, prior_cut_phase="closing")).passed
    verdict = reference.step(cycle(OTHER_WOOD, prior_cut_phase="closing"))
    assert not verdict.passed and verdict.reason == JAW_READING_REFUSED_DURING_CLOSURE
    later = reference.step(cycle(SPUR, prior_cut_phase="closing"))
    assert not later.passed and later.latched_reason == JAW_READING_REFUSED_DURING_CLOSURE


def test_a_required_reading_that_is_missing_or_unusable_holds():
    bad = JawRanges(GAP_M, (math.nan, 0.011), (0.011, 0.011))
    for ranges in (None, bad, JawRanges(GAP_M, (0.011,), ())):
        verdict = gate(jaw_reading=JawReadingConfig()).step(cycle(ranges))
        assert not verdict.passed and verdict.reason == JAW_READING_MISSING and verdict.jaw_reading_ok is False


def test_the_channel_keeps_the_existing_precedence():
    on = JawReadingConfig()
    # The cut check speaks first.
    assert gate(jaw_reading=on).step(cycle(None, vision_valid=False)).reason == "vision_invalid"
    # Losing readiness during closure is reported before the reading.
    lost = gate(jaw_reading=on).step(cycle(OTHER_WOOD, prior_cut_phase="closing", mouth_position_w=(0.27, 0.63, 0.81)))
    assert lost.reason == "gate_lost_during_closure"
    # After detachment the piece has left the jaw; only contact still stops.
    released = gate(jaw_reading=on).step(cycle(None, prior_cut_phase="released", prior_detached=True))
    assert released.passed and released.closure_authorized


def test_with_both_jaw_channels_on_both_must_agree():
    both = dict(jaw_presence_min_beams=1, jaw_reading=JawReadingConfig())
    assert gate(**both).step(cycle(SPUR, jaw_beams_blocked=2)).closure_authorized
    assert not gate(**both).step(cycle(OTHER_WOOD, jaw_beams_blocked=3)).closure_authorized
    assert not gate(**both).step(cycle(SPUR, jaw_beams_blocked=0)).closure_authorized
    closing = gate(**both).step(cycle(SPUR, prior_cut_phase="closing", jaw_beams_blocked=0))
    assert closing.reason == JAW_EMPTY_DURING_CLOSURE


def test_the_wider_limit_keeps_a_spur_seven_millimetres_off_centre():
    off_centre = JawRanges(GAP_M, (0.018, 0.018), (0.004, 0.004))
    assert not gate(jaw_reading=JawReadingConfig(centre_max_m=0.006)).step(cycle(off_centre)).closure_authorized
    assert gate(jaw_reading=JawReadingConfig()).step(cycle(off_centre)).closure_authorized


def test_the_cpp_gate_uses_the_same_reasons_limits_and_allowance():
    header = (ROOT / "ros2/pruning_sil_cpp/include/pruning_sil_cpp/safety_gates.hpp").read_text()
    source = (ROOT / "ros2/pruning_sil_cpp/src/safety_gates.cpp").read_text()
    node = (ROOT / "ros2/pruning_sil_cpp/src/safety_gate_node.cpp").read_text()
    for reason in (JAW_READING_MISSING, JAW_READING_REFUSED_DURING_CLOSURE):
        assert f'"{reason}"' in header
    defaults = JawReadingConfig()
    assert f"centre_max_m{{{defaults.centre_max_m}}}" in header
    assert f"thickness_slack_m{{{defaults.thickness_slack_m}}}" in header
    assert f"min_spur_beams{{{defaults.min_spur_beams}}}" in header
    assert f"kAllowanceM = {jaw_reading.LIMIT_ROUNDING_ALLOWANCE_M:.1e}".replace("e-09", "e-9") in source
    # The node's defaults are the registered limits, and the channel is off unless asked for.
    assert 'declare_parameter<bool>("jaw_reading_enabled", false)' in node
    assert f'declare_parameter<double>("jaw_reading_centre_max_m", {defaults.centre_max_m})' in node
