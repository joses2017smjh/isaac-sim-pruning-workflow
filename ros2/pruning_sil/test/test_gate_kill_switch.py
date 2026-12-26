"""The bring-up's gate-kill switch: fault injection for the gate-loss test, off unless asked for."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("rclpy")
pytest.importorskip("pruning_sil_msgs.msg")

from pruning_sil import live_bringup  # noqa: E402


def test_the_gate_kill_is_off_unless_asked_for():
    args = live_bringup.build_parser().parse_args(["--gate", "safety_gate_node"])
    assert args.kill_gate_after_decisions == 0
    assert not any(live_bringup.gate_kill_due(0, logged) for logged in (0, 1, 77, 10**6))


def test_the_gate_kill_is_due_once_the_logged_decisions_reach_the_limit():
    assert [live_bringup.gate_kill_due(77, logged) for logged in (0, 76, 77, 78)] == [False, False, True, True]


def test_the_kill_flag_is_read_only_before_the_panels_arguments():
    parser = live_bringup.build_parser()
    args = parser.parse_args(
        ["--gate", "gate", "--kill-gate-after-decisions", "7", "--panel", "panel", "--kill-gate-after-decisions", "9"]
    )
    assert args.kill_gate_after_decisions == 7
    assert args.panel == ["panel", "--kill-gate-after-decisions", "9"]
    # The other defaults are the ones the live job relies on.
    plain = parser.parse_args(["--gate", "gate"])
    assert (plain.input_timeout_s, plain.config_timeout_s, plain.run_timeout_s, plain.panel) == (
        10.0,
        1800.0,
        3600.0,
        None,
    )
