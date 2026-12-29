"""The recorded gate bags: how their runs are chosen, what is put into them, and that every limit is covered."""

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BAGS = ROOT / "ros2/pruning_sil_cpp/test/bags"


@pytest.fixture(scope="module")
def bags():
    sys.path.insert(0, str(ROOT / "tools"))
    spec = importlib.util.spec_from_file_location("gate_bags", ROOT / "tools/gate_bags.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["gate_bags"] = module
    spec.loader.exec_module(module)
    return module


def record(index, *, clearance=0.3, mouth=0.2, force=0.0, phase="approach", prior="approach", progress=0.0):
    time_s = 1.0 + index * 0.1
    return {
        "index": index,
        "stamp_ns": 1_000_000_000 + index * 100_000_000,
        "tool_pose_wxyz": [mouth, 0.0, -0.07, 1.0, 0.0, 0.0, 0.0],
        "mouth_offset_tool_m": [0.0, 0.0, 0.07],
        "closing_axis_tool": [1.0, 0.0, 0.0],
        "contact_force_n": force,
        "tof_left": [clearance] * 64,
        "tof_right": [0.5] * 64,
        "target": {
            "id": "tree0_SPUR_component_1",
            "semantic": "branch",
            "valid": True,
            "source": "live",
            "vision_time_s": time_s,
            "held_time_s": None,
            "position": [0.0, 0.0, 0.0],
            "axis": [0.0, 1.0, 0.0],
            "radius_m": 0.005,
        },
        "prior_cut_phase": prior,
        "prior_detached": False,
        "proposal": {"cut_phase": phase, "cut_detached": False, "closure_progress": progress},
        "python": {"tof_missing_frames": 0, "tof_min_range_m": clearance},
    }


def approach(bags, count=16, **changes):
    return [record(index, **changes) for index in range(count)]


def stops(bags, records):
    return [(i, v["reason"]) for i, v in enumerate(bags.verdicts(records)) if not v["passed"]]


def test_the_verdicts_are_the_shared_replays(bags):
    import gate_replay

    records = [record(0), record(1, mouth=0.002), record(2, mouth=0.002, phase="closing", progress=0.2)]
    records += [record(3, mouth=0.02, phase="closing", prior="closing", progress=0.4), record(4, clearance=0.05)]
    keys = ("passed", "reason", "latched_reason", "closure_authorized")
    expected = gate_replay.replay(records, node_rules=True, tof_sensor_missing_frames=None)
    assert bags.verdicts(records) == [{key: row[key] for key in keys} for row in expected]
    assert stops(bags, records)[0] == (3, "gate_lost_during_closure")


def test_the_limits_are_the_gates_own(bags):
    node = (ROOT / "ros2/pruning_sil_cpp/src/safety_gate_node.cpp").read_text()
    header = (ROOT / "ros2/pruning_sil_cpp/include/pruning_sil_cpp/safety_gates.hpp").read_text()
    for name, value in bags.LIMITS.items():
        stated = f'"{name}", {value}' in node
        named = {"minimum_clearance_m": "kMinimumClearanceM", "hazard_contact_force_n": "kHazardContactForceN"}.get(
            name
        )
        assert stated or f"{named} = {value}" in header, name


def test_the_scan_finds_the_run_nearest_to_a_limit(bags):
    near, far = approach(bags), approach(bags)
    near[7] = record(7, clearance=0.0607)  # 1.2% above the limit: a limit 2% higher stops here
    far[3] = record(3, clearance=0.075)
    found = {name: bags._notices((name, records))[1] for name, records in (("near", near), ("far", far))}
    assert found["near"]["minimum_clearance_m higher"] == [0.02, 7]
    assert found["far"]["minimum_clearance_m higher"] == [0.30, 3]
    assert "minimum_clearance_m lower" not in found["near"] and "alignment_tolerance_deg lower" not in found["near"]


@pytest.mark.parametrize(
    "name,first",
    [
        ("injected_left_sensor_dead", (12, "tof_left_missing")),
        ("injected_both_sensors_dead", (12, "both_tof_missing_4_frames")),
        ("injected_old_picture", (8, "vision_stale_or_future")),
        ("injected_thick_branch", (8, "branch_exceeds_demo_cut_limit")),
        ("injected_person_holds", (6, "operator_hold")),
    ],
)
def test_an_injected_case_is_tolerated_inside_the_limit_and_stops_past_it(bags, name, first):
    records = approach(bags)
    bags.INJECTED[name][1](records)
    assert stops(bags, records)[0] == first and len(stops(bags, records)) == 16 - first[0]


def test_the_slanted_branch_may_be_cut_just_inside_the_limit_only(bags):
    records = approach(bags, mouth=0.002)
    bags.slanted_branch(records)
    verdicts = bags.verdicts(records)
    assert stops(bags, records) == []
    assert [verdict["closure_authorized"] for verdict in verdicts[:3]] == [True, False, True]


def test_the_injected_cases_leave_the_recording_alone(bags):
    captures = {"run": approach(bags, mouth=0.002)}
    before = copy.deepcopy(captures)
    window = bags.window(captures["run"], 5)
    bags.thick_branch(window)
    assert captures == before


def test_a_live_bag_may_miss_its_ends_but_not_a_cycle_between(bags):
    topics = ("/a", "/b")
    whole = {"messages": [("/a", 1), ("/b", 2)], "verdict": {}}
    part, silent = {"messages": [("/a", 1)], "verdict": {}}, {"messages": whole["messages"]}
    assert bags.without_gaps([part, silent, whole, whole, part], topics) == ([whole, whole], 3)
    assert bags.without_gaps([whole] * 3, topics) == ([whole] * 3, 0)
    for gap in (part, silent):
        with pytest.raises(ValueError, match="gap: cycle 1 of 3"):
            bags.without_gaps([whole, gap, whole], topics)
    with pytest.raises(ValueError, match="no complete cycle"):
        bags.without_gaps([part, silent], topics)


def test_every_limit_and_every_stop_is_in_the_committed_bags(bags):
    table = json.loads((BAGS / "bags.json").read_text())["bags"]
    assert {row["name"] for row in table} == {path.name for path in BAGS.iterdir() if path.is_dir()}
    for row in table:
        assert (BAGS / row["name"] / f"{row['name']}_0.mcap").is_file()
    assert {row["first_stop"] for row in table} >= {
        "hazard_contact",
        "tof_minimum_clearance",
        "tof_left_missing",
        "both_tof_missing_4_frames",
        "vision_invalid",
        "vision_stale_or_future",
        "branch_exceeds_demo_cut_limit",
        "gate_lost_during_closure",
        "jaw_reading_refused_during_closure",
        "operator_hold",
    }
    changes = json.loads((ROOT / "docs/evidence/gate_bags_sensitivity_2026-12-28.json").read_text())["changes"]
    named = {change["limit"] for change in changes}
    assert named == set(bags.LIMITS) | {"tof_sensor_missing_frames"}
    for name in named:
        rows = [change for change in changes if change["limit"] == name]
        assert {change["direction"] for change in rows} == {"lower", "higher"} and all(r["noticed_by"] for r in rows)
