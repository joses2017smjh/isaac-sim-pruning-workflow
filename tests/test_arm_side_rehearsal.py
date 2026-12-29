"""The conditions of the arm-side rehearsal. The rehearsal itself needs ROS 2 and runs in CI and as a job."""

import importlib.util
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools/rehearse_arm_side.py"
spec = importlib.util.spec_from_file_location("rehearse_arm_side", TOOL)
arm_side = importlib.util.module_from_spec(spec)
spec.loader.exec_module(arm_side)

HELD = {
    "reason": "no_command",
    "ended": False,
    "seconds_watched": 1.4,
    "moved_while_held_m": 0.0,
    "jaw_moved_while_held": 0.0,
    "updates_after_last_command": 26,
    "seconds_after_last_command": 0.26,
}
RESTART = {**HELD, "new_gate_passed": 45, "obeyed_after": 0, "moved_after_m": 0.0}
CONTROL = {"reason": None, "new_gate_passed": 45, "obeyed_after": 30, "moved_after_m": 0.05}


@pytest.mark.parametrize(
    "name, row, change",
    [
        ("restart", RESTART, {"obeyed_after": 1}),  # a held arm obeyed the new gate
        ("restart", RESTART, {"new_gate_passed": 9}),
        ("restart", RESTART, {"updates_after_last_command": 31}),
        ("restart", RESTART, {"seconds_after_last_command": 0.31}),
        ("restart", RESTART, {"moved_while_held_m": 2e-6}),
        ("restart", RESTART, {"seconds_watched": 0.9}),
        ("restart", RESTART, {"ended": True}),
        (
            "restart_without_the_deadline",
            CONTROL,
            {"obeyed_after": 9},
        ),  # too few commands reached the arm to say anything
        ("restart_without_the_deadline", CONTROL, {"moved_after_m": 0.0055}),
        ("restart_without_the_deadline", CONTROL, {"reason": "no_command"}),
    ],
)
def test_one_broken_condition_fails_the_run(name, row, change):
    assert all(arm_side.as_promised(name, row).values())
    assert not all(arm_side.as_promised(name, {**row, **change}).values())


def test_a_run_that_breaks_is_a_failed_run():
    assert arm_side.as_promised("restart", {"error": "the gate did not come up"}) == {"ran": False}
