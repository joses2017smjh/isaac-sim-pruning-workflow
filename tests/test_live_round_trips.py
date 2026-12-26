"""tools/live_round_trips.py: what stored live runs say about how long the gate took to answer."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tool():
    for path in (ROOT / "hpc/inner", ROOT / "tools"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    spec = importlib.util.spec_from_file_location("live_round_trips_for_test", ROOT / "tools/live_round_trips.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(directory, first, later, enabled=True, timed_out=None):
    directory.mkdir(parents=True)
    loop = {"enabled": enabled, "initial_cycle": {"round_trip_s": first}, "timed_out": timed_out}
    (directory / "report.json").write_text(json.dumps({"ros2_loop": loop}))
    frames = [{"index": index, "ros2_loop": {"round_trip_s": trip}} for index, trip in enumerate(later)]
    (directory / "frames.json").write_text(json.dumps({"frames": frames}))


def test_a_runs_round_trips_are_its_first_bundle_and_every_answered_frame(tool, tmp_path):
    _run(tmp_path / "batch/run_00", 1.5, [0.002, None, 0.004])
    found = tool.run_round_trips(tmp_path / "batch/run_00")
    # A frame with no answer has no round trip and is not counted as a fast one.
    assert found["trips"] == [("first", 1.5), (0, 0.002), (2, 0.004)]
    assert found["timed_out"] is None and found["names_a_timeout"] is False
    # A run that did not use the ROS 2 loop, and a directory with no report, are not live runs.
    _run(tmp_path / "batch/run_01", 9.0, [9.0], enabled=False)
    assert tool.run_round_trips(tmp_path / "batch/run_01") is None
    assert tool.run_round_trips(tmp_path / "batch/run_02") is None


def test_the_summary_names_the_slowest_answer_and_measures_the_limit_against_it(tool, tmp_path):
    _run(tmp_path / "a/run_00", 1.5, [0.002, 0.004])
    _run(tmp_path / "a/run_01", 0.5, [0.003, 0.2], timed_out="No command for stamp 5 within 30.0 s")
    runs = {name: tool.run_round_trips(tmp_path / "a" / name) for name in ("run_00", "run_01")}
    summary = tool.summarise(runs, limit_s=30.0)
    assert (summary["live_runs"], summary["live_runs_with_timing"], summary["answered_bundles"]) == (2, 2, 6)
    assert (summary["slowest_answer_s"], summary["slowest_answer_run"], summary["slowest_answer_bundle"]) == (
        1.5,
        "run_00",
        "first",
    )
    assert summary["slowest_answer_after_the_first_bundle_s"] == 0.2
    assert summary["limit_over_slowest"] == pytest.approx(20.0)
    assert summary["answers_slower_than_the_limit"] == 0
    assert summary["runs_that_timed_out"] == ["run_01"]
    # Against a shorter limit the slow first bundle would have stopped its run.
    assert tool.summarise(runs, limit_s=1.0)["answers_slower_than_the_limit"] == 1


def test_the_limit_the_tool_measures_against_is_the_bridges_own(tool):
    bridge = importlib.util.spec_from_file_location("ros2_loop_bridge_rt", ROOT / "hpc/inner/ros2_loop_bridge.py")
    module = importlib.util.module_from_spec(bridge)
    bridge.loader.exec_module(module)
    assert tool.ANSWER_WAIT_S == module.ANSWER_WAIT_S


def test_the_tool_writes_a_new_file_and_refuses_to_overwrite(tool, tmp_path):
    _run(tmp_path / "batch/run_00", 1.5, [0.002])
    output = tmp_path / "trips.json"
    assert tool.main(["--roots", str(tmp_path / "batch"), "--output", str(output), "--seen", "a test"]) == 0
    document = json.loads(output.read_text())
    assert document["summary"]["answered_bundles"] == 2 and document["seen_before_this_run"] == "a test"
    assert list(document["by_batch"]) == ["batch"]
    with pytest.raises(SystemExit):
        tool.main(["--roots", str(tmp_path / "batch"), "--output", str(output)])
