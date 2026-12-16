"""tools/score_centre_limit.py: the centred-spur jaw reading at 6 mm and at 8 mm on the same captures."""

from __future__ import annotations

import gzip
import importlib.util
import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
CLEAR = [-1.0, -1.0]
SPUR = [10.0, 10.0]  # in a 32 mm gap: 12 mm thick, centred
OFF = [17.0, 3.0]  # 12 mm thick, its centre 7 mm from the middle: outside 6 mm, inside 8 mm
EDGE = [1.0, 22.0]  # 9 mm thick, hugging the first jaw face: centre 10.5 mm off the middle
THICK = [3.0, 4.0]  # 25 mm thick: a spur with something else beside it


@pytest.fixture(scope="module")
def tools():
    sys.path.insert(0, str(TOOLS))
    out = {}
    for name in ("gate_replay", "jaw_reading_rules", "score_centre_limit"):
        spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
        out[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(out[name])
    return out


def _grid(*beams):
    """Nine beams: the given ones on the tip row (indices 6 to 8), the rest clear unless more are given."""
    grid = [CLEAR] * 9
    for index, beam in zip((6, 7, 8, 3, 4, 5), beams):
        grid[index] = beam
    return grid


def test_the_centre_limit_is_an_argument_and_defaults_to_the_registered_6_mm(tools):
    rules = tools["jaw_reading_rules"]
    assert (rules.CENTRE_MAX_MM, rules.CENTRE_MAX_WIDE_MM) == (6.0, 8.0)
    assert rules.beam_kind(*OFF, 32.0, 6.7) == rules.FOREIGN
    assert rules.beam_kind(*OFF, 32.0, 6.7, 8.0) == rules.SPUR
    # The wide limit itself: 8 mm off centre is still spur-like, a little more is not.
    assert rules.beam_kind(18.0, 2.0, 32.0, 6.7, 8.0) == rules.SPUR
    assert rules.beam_kind(18.1, 1.9, 32.0, 6.7, 8.0) == rules.FOREIGN
    # The thickness test does not move with the centre limit.
    assert rules.beam_kind(*THICK, 32.0, 6.7, 8.0) == rules.FOREIGN
    assert not rules.accepts(_grid(OFF, OFF, OFF), 32.0, 6.7)
    assert rules.accepts(_grid(OFF, OFF, OFF), 32.0, 6.7, 8.0)
    assert rules.read(_grid(OFF, OFF, SPUR), 32.0, 6.7) == {"accept": False, "spur_beams": 1, "foreign_beams": 2}


def _records(label, target):
    rows = []
    phases = [("approach", "approach", 0.0), ("align", "approach", 0.0), ("closing", "align", 0.0)]
    phases += [("closing", "closing", 0.25), ("closing", "closing", 0.5)]
    for index, (phase, prior, progress) in enumerate(phases):
        rows.append(
            {
                "capture": label,
                "index": index,
                "stamp_ns": 1_000_000_000 + index * 100_000_000,
                "tool_pose_wxyz": [0.002, 0.0, -0.07, 1.0, 0.0, 0.0, 0.0],
                "mouth_offset_tool_m": [0.0, 0.0, 0.07],
                "closing_axis_tool": [1.0, 0.0, 0.0],
                "contact_force_n": 0.0,
                "tof_left": [0.3] * 64,
                "tof_right": [0.3] * 64,
                "target": {
                    "id": target,
                    "semantic": "branch",
                    "valid": True,
                    "source": "live",
                    "vision_time_s": 1.0 + index * 0.1,
                    "held_time_s": None,
                    "position": [0.0, 0.0, 0.0],
                    "axis": [0.0, 1.0, 0.0],
                    "radius_m": 0.0067,
                },
                "prior_cut_phase": prior,
                "prior_detached": False,
                "proposal": {"cut_phase": phase, "cut_detached": False, "closure_progress": progress},
                "python": {"tof_missing_frames": 0, "tof_min_range_m": 0.3},
            }
        )
    return rows


def _reading(replay, records, recorded, short, beneath=False):
    n = len(records)
    return {
        "capture": records[0]["capture"],
        "index": [r["index"] for r in records],
        "stamp_ns": [r["stamp_ns"] for r in records],
        "pose_digest": [replay.pose_digest(r["tool_pose_wxyz"]) for r in records],
        "gap_mm": [32.0] * n,
        "beams": ["".join("." if b == CLEAR else "W" for b in recorded)] * n,
        "ranges": [recorded] * n,
        "back_beams": ["".join("." if b == CLEAR else "W" for b in short)] * n,
        "back_ranges": [short] * n,
        "beneath": ["100" if beneath else "000"] * n,
        "displaced_at_first_ready": [
            {"axis": "tool", "offset_mm": -20.0, "beams": "......W..", "target": "000000000", "ranges": _grid(EDGE)},
            {
                "axis": "lateral",
                "offset_mm": 50.0,
                "beams": "......WWW",
                "target": "000000000",
                "ranges": _grid(OFF, OFF, OFF),
            },
            {
                "axis": "tool",
                "offset_mm": 5.0,
                "beams": "......TTT",
                "target": "000000111",
                "ranges": _grid(SPUR, SPUR, SPUR),
            },
        ],
    }


def test_both_limits_are_scored_side_by_side_without_a_split_or_a_verdict(tools, tmp_path):
    replay, scorer = tools["gate_replay"], tools["score_centre_limit"]
    clean = "artifacts/vision_robustness/fresh/run_clean"
    off = "artifacts/vision_robustness/fresh/run_off_centre"
    crowded = "artifacts/vision_robustness/fresh/run_crowded"
    buried = "artifacts/vision_robustness/fresh/run_buried"
    captures = {
        clean: _records(clean, "tree1_SPUR_component_14944"),
        off: _records(off, "tree0_SPUR_component_8175"),
        crowded: _records(crowded, "tree0_SPUR_component_8235"),
        buried: _records(buried, "tree1_SPUR_component_14944"),
    }
    readings = [
        _reading(replay, captures[clean], _grid(SPUR, SPUR, SPUR), _grid(EDGE)),
        # The target 7 mm off centre: the cut the 6 mm limit stops and the 8 mm limit keeps.
        _reading(replay, captures[off], _grid(OFF, OFF, OFF), _grid(EDGE)),
        _reading(replay, captures[crowded], _grid(THICK, THICK, THICK, EDGE), _grid(EDGE)),
        _reading(replay, captures[buried], _grid(SPUR, SPUR, SPUR), _grid(), beneath=True),
    ]
    cycles, beams, out = tmp_path / "cycles.jsonl.gz", tmp_path / "beams" / "jaw_beams.jsonl.gz", tmp_path / "out.json"
    beams.parent.mkdir()
    with gzip.open(cycles, "wt", encoding="utf-8") as stream:
        for records in captures.values():
            for record in records:
                stream.write(json.dumps(record) + "\n")
    with gzip.open(beams, "wt", encoding="utf-8") as stream:
        for reading in readings:
            stream.write(json.dumps(reading) + "\n")
    argv = ["--cycles", str(cycles), "--beams", str(beams), "--data", "new", "--output", str(out)]
    assert scorer.main(argv) == 0
    result = json.loads(out.read_text())
    assert result["data"] == "new" and "verdicts" not in result
    assert result["captures"] == 3 and result["skipped"] == {"tool_beneath_the_ground": 1}
    assert result["rules"]["centred_6mm"]["centre_max_mm"] == 6.0
    assert result["rules"]["centred_8mm"]["centre_max_mm"] == 8.0
    one, narrow, wide = (result["summary"][name] for name in ("one_beam", "centred_6mm", "centred_8mm"))
    # 6 mm stops the off-centre cut; 8 mm keeps it. Both refuse the crowded cut and every short jaw.
    assert narrow["other_targets"]["recorded_kept"] == 1 and narrow["other_targets"]["recorded_refused"] == [off]
    assert wide["other_targets"]["recorded_kept"] == 2 and wide["other_targets"]["recorded_refused"] == []
    assert narrow["target_8235"]["recorded_kept"] == 0 and wide["target_8235"]["recorded_kept"] == 0
    assert narrow["all"]["short_refused"] == 3 and wide["all"]["short_refused"] == 3
    assert one["all"]["recorded_kept"] == 3 and one["all"]["short_refused"] == 0
    # The cost of the wider limit: the displaced pose onto off-centre spur-sized wood is accepted at 8 mm only.
    assert narrow["all"]["displaced"].get("without_target_accepted", 0) == 0
    assert wide["all"]["displaced"]["without_target_accepted"] == 3
    assert one["all"]["displaced"]["without_target_accepted"] == 6
    rows = {row["capture"]: row for row in result["rows"]}
    assert rows[off]["off_centre_during_closing_mm"] == {"min": 7.0, "max": 7.0, "beam_readings": 9}
    assert rows[clean]["off_centre_during_closing_mm"]["max"] == 0.0
    assert rows[crowded]["divided"] and not rows[off]["divided"]
    with pytest.raises(SystemExit):
        scorer.main(argv)  # never overwrites
