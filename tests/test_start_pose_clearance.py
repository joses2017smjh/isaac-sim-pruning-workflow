"""The comparison of start-pose clearance rules: bookkeeping on made-up layouts, and the committed counts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import start_pose_clearance as tool  # noqa: E402

EVIDENCE = ROOT / "docs/evidence/start_pose_clearance_2026-12-27.json"


def _report(path, vertices, force, tree=1):
    path.parent.mkdir(parents=True)
    scene = {
        "target_tree_index": tree,
        "translation_w_m": [0.0, 0.0, 0.0],
        "yaw_degrees": 150.0,
        "target": {"source_component": {"source_vertex_indices": vertices}},
    }
    path.write_text(json.dumps({"startup_contact_force_n": force, "blender_scene": scene}))
    return path


def test_runs_of_one_spur_become_one_layout_and_reports_without_a_check_are_left_out(tmp_path):
    paths = [
        _report(tmp_path / "a/report.json", [9, 7, 8], 0.0),
        _report(tmp_path / "b/report.json", [9, 7, 8], 6.0),
        _report(tmp_path / "c/report.json", [3], 5.0, tree=0),
        _report(tmp_path / "d/report.json", [4], None),
        tmp_path / "missing/report.json",
    ]
    layouts, read = tool.collect_layouts(paths)
    assert read == 4 and set(layouts) == {"tree1_7", "tree0_3"}
    assert layouts["tree1_7"]["forces_n"] == [0.0, 6.0]
    # The recorder refuses above 5 N, not at it.
    assert [tool.outcome(layout["forces_n"]) for layout in layouts.values()] == ["mixed", "started"]
    assert tool.outcome([5.1]) == "refused"


def test_each_rule_is_counted_against_what_the_recorder_did():
    def spur(outcome, commanded, settled):
        return {"outcome": outcome, "clearance_m": [commanded, (commanded + settled) / 2, settled]}

    counts = tool.count(
        {
            "overlaps throughout": spur("refused", -0.02, -0.01),
            "clear throughout": spur("started", 0.02, 0.03),
            "sags clear, refused": spur("refused", -0.03, 0.03),
            "sags clear, started": spur("started", -0.03, 0.03),
            "sags into wood": spur("refused", 0.02, -0.01),
            "left out": spur("mixed", -0.1, -0.1),
        }
    )
    assert counts["settled"]["agree"] == 4 and counts["settled"]["refusals_missed"] == 1
    assert counts["settled"]["false_alarms"] == 0
    assert counts["commanded"]["agree"] == 3 and counts["commanded"]["refusals_missed"] == 1
    assert counts["commanded"]["false_alarms"] == 1
    assert counts["sag"]["agree"] == 4 and counts["sag"]["refusals_missed"] == 0 and counts["sag"]["false_alarms"] == 1
    assert counts["overlaps_on_the_way_and_clear_at_rest"] == {"spurs": 2, "refused": 1, "started": 1}
    assert all(counts[name]["spurs"] == 5 for name in tool.RULES)


def test_the_committed_comparison_recounts_and_matches_october_at_the_settled_pose():
    if not EVIDENCE.exists():
        pytest.fail(f"missing {EVIDENCE}")
    document = json.loads(EVIDENCE.read_text())
    assert document["counts"] == tool.count(document["spurs"])
    assert document["fractions_from_commanded_to_settled"] == list(tool.FRACTIONS)
    # The settled pose is October's: the same clearance to a micrometre for every spur in that file.
    assert document["settled_pose_against_the_october_file"]["largest_difference_m"] < 1e-6
    assert document["counts"]["settled"]["agree"] > document["counts"]["sag"]["agree"]
    assert document["counts"]["settled"]["agree"] > document["counts"]["commanded"]["agree"]
    assert "Not a test" in document["label"]
