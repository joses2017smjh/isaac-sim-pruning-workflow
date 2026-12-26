"""tools/replay_tof_per_sensor.py and the per-sensor option of tools/gate_replay.py, on hand-built cycles."""

from __future__ import annotations

import gzip
import importlib.util
import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
TARGET = "tree0_SPUR_component_8175"
DEAD = [None] * 64


@pytest.fixture(scope="module")
def tool():
    sys.path.insert(0, str(TOOLS))
    spec = importlib.util.spec_from_file_location("replay_tof_per_sensor", TOOLS / "replay_tof_per_sensor.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def record(index, *, left=None, right=None, valid=True, capture="a"):
    """One approach cycle 30 mm from the mouth, so the cut check never holds and never closes."""
    return {
        "capture": capture,
        "index": index,
        "stamp_ns": 1_000_000_000 + index * 100_000_000,
        "tool_pose_wxyz": [0.03, 0.0, -0.07, 1.0, 0.0, 0.0, 0.0],
        "mouth_offset_tool_m": [0.0, 0.0, 0.07],
        "closing_axis_tool": [1.0, 0.0, 0.0],
        "contact_force_n": 0.0,
        "tof_left": [0.3] * 64 if left is None else left,
        "tof_right": [0.3] * 64 if right is None else right,
        "target": {
            "id": TARGET,
            "semantic": "branch",
            "valid": valid,
            "source": "live",
            "vision_time_s": 1.0 + index * 0.1,
            "held_time_s": None,
            "position": [0.0, 0.0, 0.0],
            "axis": [0.0, 1.0, 0.0],
            "radius_m": 0.005,
        },
        "prior_cut_phase": "approach",
        "prior_detached": False,
        "proposal": {"cut_phase": "approach", "cut_detached": False, "closure_progress": 0.0},
        "python": {"tof_missing_frames": 0, "tof_min_range_m": 0.3},
    }


def run(blind, **kwargs):
    """Ten cycles; ``blind`` maps a cycle index to the sides that see nothing in it."""
    out = []
    for index in range(10):
        sides = blind.get(index, "")
        out.append(record(index, left=DEAD if "l" in sides else None, right=DEAD if "r" in sides else None, **kwargs))
    return out


def test_a_recorded_run_is_replayed_with_the_gate_it_was_recorded_with(tool):
    repo = Path(__file__).resolve().parents[1]
    records = run({2: "l", 3: "l", 4: "l", 5: "l"})
    # No limit stated: the recording's gate, which had no per-sensor rule. The gate's default is not used, so a
    # score of a stored run does not change when the default does.
    assert tool.gate_replay.first_hold(tool.gate_replay.replay(records), records) == (None, None)
    # None asks for the gate's own default, which holds for the silent sensor at its fourth cycle.
    default = tool.gate_replay.replay(records, tof_sensor_missing_frames=None)
    assert tool.gate_replay.first_hold(default, records) == (5, "tof_left_missing")
    assert default == tool.gate_replay.replay(records, tof_sensor_missing_frames=4)
    # The export of recorded cycles states the same thing, and the harness runs the node at its own default.
    assert (
        "SafetyGateReference(config, tof_sensor_missing_frames=0)" in (repo / "tools/export_gate_parity.py").read_text()
    )
    harness = (repo / "tools/validate_safety_gate.py").read_text()
    assert '"tof_one_sensor_dead": (lambda r: _tof(r, left=[None] * 64), None, "tof_left_missing", 3, True),' in harness
    assert "NON_STOPPING" not in harness and '"tof_one_sensor_dead_rule_off"' in harness
    assert "if tof_sensor_missing_frames is not None:" in harness
    assert "expected = gate_replay.replay(records, tof_sensor_missing_frames=None)" in harness


def test_the_replay_passes_the_limit_to_the_reference(tool):
    records = run({2: "l", 3: "l", 4: "l", 5: "l"})
    plain = tool.gate_replay.replay(records)
    assert all(v["passed"] and v["tof_sensor_missing_frames"] is None for v in plain)
    ruled = tool.gate_replay.replay(records, tof_sensor_missing_frames=4)
    assert [v["tof_sensor_missing_frames"] for v in ruled[1:6]] == [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0]]
    assert tool.gate_replay.first_hold(ruled, records) == (5, "tof_left_missing")
    assert tool.gate_replay.first_hold(tool.gate_replay.replay(records, tof_sensor_missing_frames=5), records) == (
        None,
        None,
    )


def test_a_capture_row_counts_blind_cycles_and_what_each_limit_changes(tool):
    row = tool.capture_row("a", run({1: "r", 2: "r", 3: "r", 6: "l", 7: "lr"}))
    assert (row["cycles_left_blind_only"], row["cycles_right_blind_only"], row["cycles_both_blind"]) == (1, 3, 1)
    assert row["longest_blind_run"] == {"left": 2, "right": 3}
    assert row["first_hold_without_the_rule"] == {"index": None, "reason": None}
    with_rule = row["with_the_rule"]
    assert with_rule["4"] == {"index": None, "reason": None, "changed": False, "new_stop": False}
    assert with_rule["3"] == {"index": 3, "reason": "tof_right_missing", "changed": True, "new_stop": True}
    assert with_rule["2"]["index"] == 2 and with_rule["1"]["index"] == 1


def test_a_capture_the_gate_already_holds_is_changed_only_by_an_earlier_stop(tool):
    # Vision is lost from the first cycle, so the gate holds at 0 whatever the ToF sensors do.
    row = tool.capture_row("b", run({0: "l", 1: "l", 2: "l", 3: "l"}, valid=False))
    assert row["first_hold_without_the_rule"] == {"index": 0, "reason": "vision_invalid"}
    assert row["with_the_rule"]["4"] == {"index": 0, "reason": "vision_invalid", "changed": False, "new_stop": False}
    # With a limit of one cycle the missing sensor is the reason at cycle 0: changed, but not a new stop.
    assert row["with_the_rule"]["1"] == {"index": 0, "reason": "tof_left_missing", "changed": True, "new_stop": False}


def test_the_summary_and_the_command_line(tool, tmp_path, capsys):
    cycles = tmp_path / "cycles.jsonl.gz"
    with gzip.open(cycles, "wt") as stream:
        for row in run({1: "r", 2: "r", 3: "r", 4: "r"}, capture="stops") + run({}, capture="clean"):
            stream.write(json.dumps(row) + "\n")
    output = tmp_path / "out.json"
    assert tool.main(["--cycles", str(cycles), "--output", str(output), "--seen", "hand-built"]) == 0
    document = json.loads(output.read_text())
    summary = document["summary"]
    assert (summary["captures"], summary["cycles"], summary["captures_the_gate_never_holds"]) == (2, 20, 2)
    assert summary["cycles_right_blind_only"] == 4 and summary["longest_blind_run_of_one_sensor"] == 4
    assert summary["by_limit"]["4"] == {
        "first_hold_changed": 1,
        "new_stops_on_captures_the_gate_never_holds": 1,
        "reasons": {"tof_right_missing": 1},
        "captures": ["stops"],
    }
    assert summary["by_limit"]["5"]["first_hold_changed"] == 0
    assert document["seen_before_this_run"] == "hand-built" and document["limit_the_harness_uses"] == 4
    with pytest.raises(SystemExit):
        tool.main(["--cycles", str(cycles), "--output", str(output), "--seen", "again"])
    capsys.readouterr()
