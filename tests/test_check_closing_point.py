"""The offline check of the closing point: its path, its limits and what counts as passed. No orchard is read here."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tool():
    pytest.importorskip("trimesh")
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        yield importlib.import_module("check_closing_point")
    finally:
        sys.path.remove(str(ROOT / "tools"))


def reading(**changes):
    good = {"middle": True, "tof_m": 0.08, "wood_m": 0.02, "target_m": 0.012, "beneath": [], "visible": 169}
    return {**good, **changes}


def test_the_path_goes_straight_to_the_end_and_then_on_by_the_overshoot(tool):
    axis = np.array([0.0, 0.0, 1.0])
    points = tool.path_points(np.array([0.001, 0.0, 0.0]), np.array([0.0, 0.0, 0.0113]), axis)
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    assert steps.max() <= tool.STEP_M + 1e-12
    np.testing.assert_allclose(points[-2], [0.0, 0.0, 0.0113])
    np.testing.assert_allclose(points[-1], [0.0, 0.0, 0.0113 + tool.OVERSHOOT_M])


def test_every_question_can_fail_and_alone(tool):
    today = reading(middle=False)
    assert tool.judge(today, reading(), [reading()] * 2, [reading()] * 3) == []
    assert tool.judge(today, reading(), [reading(), reading(middle=False)], [reading()]) == ["middle"]
    assert tool.judge(today, reading(middle=False), [reading()] * 2, [reading()]) == ["middle"]
    for change, name in (
        ({"tof_m": 0.0599}, "tof"),
        ({"wood_m": 0.0029}, "clearance"),
        ({"target_m": -0.001}, "clearance"),
        ({"beneath": ["mouth"]}, "ground"),
        ({"visible": 139}, "view"),
    ):
        assert tool.judge(today, reading(), [reading()] * 2, [reading(), reading(**change)]) == [name]


def test_what_is_already_so_today_is_not_held_against_the_new_end(tool):
    today = reading(tof_m=0.055, beneath=["tool_point"])
    path = [reading(tof_m=0.052, beneath=["tool_point"])]
    assert tool.judge(today, reading(), [reading()] * 2, path) == []
    # No valid range at all is no reading below the limit.
    assert tool.judge(reading(tof_m=float("inf")), reading(), [reading()] * 2, [reading(tof_m=float("inf"))]) == []


def test_every_recorded_cut_and_all_plans_but_two(tool):
    def row(kind, number, failed=()):
        spur = f"tree1_SPUR_component_{number}"
        return {"kind": kind, "run": f"batch/{kind}_{number}", "spur": spur, "failed": list(failed), "today": reading()}

    recorded, planned = [row("recorded", n) for n in range(3)], [row("planned", n) for n in range(10, 20)]
    assert tool.verdict(recorded + planned)["passes"]
    assert not tool.verdict([row("recorded", 9, ["tof"])] + recorded + planned)["P1_every_recorded_cut"]
    two = planned + [row("planned", 30, ["tof"]), row("planned", 31, ["view"])]
    assert tool.verdict(recorded + two)["passes"]
    three = tool.verdict(recorded + two + [row("planned", 32, ["middle"])])
    assert not three["passes"] and three["planned_failed"]["tree1_SPUR_component_32"] == ["middle"]
    assert not tool.verdict(recorded)["passes"] and not tool.verdict(planned)["passes"]


def test_the_spurs_the_rule_was_chosen_on_are_left_out(tool):
    cuts = tool.recorded_runs()
    assert len(cuts) == 39 and {tool.spur_of(spur)[1] for _, spur in cuts} == {"15004", "14884", "8235"}
