"""Every recorded run falls in exactly one category, and the page says what the evidence says."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("failure_taxonomy", ROOT / "tools/failure_taxonomy.py")
tax = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tax)
PASSED = {
    "no_recorded_stops": True,
    "piece_dropped_after_release": True,
    "returned_home_and_final_phase_complete": True,
}


def frame(**seen):
    return {"live_vision": {"measurement": {"state": "tracking", **seen}}}


def ending(outcome="done", reason=None, name="b/run_00", checks=PASSED, frames=(), error=None):
    return tax.classify(name, {"task_outcome": outcome, "stopped_reason": reason, "error": error}, checks, frames)


def test_a_finished_run_is_told_by_its_failed_check():
    assert ending() == "complete"
    assert ending(checks={**PASSED, "piece_dropped_after_release": False}) == "piece_did_not_fall"
    assert ending(checks={**PASSED, "returned_home_and_final_phase_complete": None}) == "still_returning"


@pytest.mark.parametrize("refusal,category", sorted(tax.TRACKER.items()))
def test_a_tracker_stop_is_told_by_the_first_check_that_refused(refusal, category):
    frames = [frame(), frame(state="tracking_lost", reason=refusal), frame(state="tracking_lost", reason="later")]
    assert ending(reason="vision_invalid", frames=frames) == category


def test_the_detail_goes_before_the_general_reason():
    lost = frame(state="tracking_lost", reason="optical_flow_failed", flow_reason="incoherent_motion")
    assert ending(reason="vision_invalid", frames=[lost]) == "flow_lost"


def test_a_late_answer_is_a_failure_unless_the_gate_was_killed_on_purpose():
    assert ending(reason="ros2_loop_timeout") == "reply_late"
    assert ending(reason="ros2_loop_timeout", name="b/run_00_gatekill40") == "deliberate_stop"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"reason": "something_new"},
        {"reason": "vision_invalid", "frames": [frame(state="tracking_lost", reason="new_check")]},
        {"outcome": "runtime_failure", "error": "disk full"},
        {"checks": {**PASSED, "no_recorded_stops": False}},
    ],
)
def test_what_is_not_listed_is_an_error(kwargs):
    with pytest.raises(ValueError):
        ending(**kwargs)


def test_every_category_named_by_a_rule_exists():
    assert set(tax.STOPS.values()) | set(tax.TRACKER.values()) <= set(tax.CATEGORIES)
    assert {stage for stage, _, _ in tax.CATEGORIES.values()} == set(tax.STAGES)


def test_a_spur_counts_once():
    kinds = {
        "a": ["too_close", "too_close", "complete"],
        "b": ["start_in_contact", "start_in_contact", "flow_lost"],
        "c": ["start_in_contact"],
        "d": ["touched_wood", "flow_lost"],
        "e": ["deliberate_stop", "deliberate_stop", "piece_did_not_fall"],
    }
    rows = [{"spur": spur, "category": kind} for spur, seen in kinds.items() for kind in seen]
    found = {spur: one["category"] for spur, one in tax.summarise(rows)["by_spur"].items()}
    assert found == {
        "a": "complete",
        "b": "flow_lost",
        "c": "start_in_contact",
        "d": "flow_lost",
        "e": "piece_did_not_fall",
    }


def test_the_page_and_figure_are_the_evidence():
    document = json.loads(tax.EVIDENCE.read_text())
    assert document["summary"] == tax.summarise(document["rows"])
    assert len({row["run"] for row in document["rows"]}) == len(document["rows"]) and document["unfinished"] == []
    assert tax.PAGE.read_text() == tax.page(document)
    assert tax.FIGURE.read_text() == tax.figure(document["summary"])
