"""The verdict of the replay through the recorder's controller. The replay itself needs the recordings."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location(
        "replay_through_controller", ROOT / "tools/replay_through_controller.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rows(count=9, spurs=3):
    default = {"differs_at": None, "jaw_differs_at": None}
    repaired = {
        "cut": "retreat",
        "closing_started": True,
        "jaw_differs_at": None,
        "largest_error_while_closing_m": 0.002,
    }
    return [
        {
            "run": f"batch/run_{k:02d}_source_tree0_v{k % spurs}_planned_pose_jaw_hold",
            "default": dict(default),
            "repaired": dict(repaired),
        }
        for k in range(count)
    ]


def test_it_passes_only_when_all_three_hold(tool):
    assert tool.verdict(rows())["passes"]
    for part, key, value, failed in (
        ("default", "differs_at", 12, "A1_default_is_the_recording"),
        ("default", "jaw_differs_at", 12, "A1_default_is_the_recording"),
        ("repaired", "cut", "stopped", "A2_every_closure_is_finished"),
        ("repaired", "largest_error_while_closing_m", 0.0101, "A3_no_wrong_point_while_closing"),
    ):
        changed = rows()
        changed[4][part][key] = value
        found = tool.verdict(changed)
        assert not found["passes"] and not found[failed]
        assert sum(not found[name] for name in found if name.startswith("A")) == 1


def test_it_needs_enough_runs_it_could_follow(tool):
    assert not tool.verdict(rows(count=7))["passes"] and not tool.verdict(rows(spurs=2))["passes"]
    lost = rows()
    lost[0]["repaired"].update(jaw_differs_at=73, cut="closing")
    found = tool.verdict(lost)
    assert found["passes"] and found["followed"] == 8 and len(found["not_followed"]) == 1
    # A run that stopped before it closed is no closure, finished or not; a skipped one is no run.
    early = [*rows(), {"run": "x", "skipped": "hidden"}]
    early[0]["repaired"].update(closing_started=False, cut="stopped", largest_error_while_closing_m=None)
    assert tool.verdict(early)["passes"] and tool.verdict(early)["runs"] == 9
