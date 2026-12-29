"""The network and the stop measure of the real-time rehearsal, without ROS."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import rehearse_real_time as real_time  # noqa: E402


def test_delays_lie_in_their_range_and_the_share_of_losses_is_right():
    network, rng = real_time.Network(0.05, 0.10, 0.2), random.Random(1)
    drawn = [network.draw(rng) for _ in range(20000)]
    came = [one for one in drawn if one is not None]
    assert min(came) >= 0.05 and max(came) <= 0.15
    assert sum(came) / len(came) == pytest.approx(0.10, abs=0.002)
    assert 1 - len(came) / len(drawn) == pytest.approx(0.2, abs=0.01)


def test_the_button_is_late_but_never_lost():
    network, rng = real_time.Network(0.05, 0.0, 1.0), random.Random(1)
    assert {network.draw(rng, may_be_lost=False) for _ in range(100)} == {0.05}
    assert {network.draw(rng) for _ in range(100)} == {None}


def test_the_same_seed_loses_the_same_messages_at_any_delay():
    lost = [
        [real_time.Network(delay, 0.0, 0.1).draw(rng) is None for _ in range(500)]
        for delay, rng in ((0.0, random.Random(3)), (0.2, random.Random(3)))
    ]
    assert lost[0] == lost[1]


def test_a_hole_is_the_contact_message_of_that_bundle_and_nothing_else():
    network = real_time.HOLES["holes_apart"]
    assert [number for number in range(200) if network.digs(number)] == [12 * 6 + 3, 14 * 6 + 3]
    assert not any(real_time.LEVELS["loss_5"].digs(number) for number in range(200))


def log(places, start=10.0, state="following"):
    return [
        {"at": start + 0.01 * k, "measured": [0.0, 0.0, z], "state": state, "reason": "none"}
        for k, z in enumerate(places)
    ]


def test_the_time_to_rest_runs_from_the_press_to_the_last_movement():
    moving = [0.001 * k for k in range(21)]  # 1 mm an update until 10.20
    found = real_time.stop_after(log(moving + [moving[-1]] * 150), pressed_at=10.05)
    assert found["rest_ms"] == pytest.approx(150, abs=0.2)
    assert found["furthest_mm"] == found["path_mm"] == found["end_mm"] == pytest.approx(15)


def test_an_arm_that_goes_back_has_a_longer_path_than_distance():
    there = [0.001 * k for k in range(11)]
    found = real_time.stop_after(log(there + there[::-1] + [0.0] * 150), pressed_at=10.0)
    assert found["furthest_mm"] == pytest.approx(10)
    assert found["path_mm"] == pytest.approx(20)
    assert found["end_mm"] == 0


def test_an_arm_that_swings_until_the_end_did_not_stop():
    swing = [0.001 * (k % 10) for k in range(300)]
    assert real_time.stop_after(log(swing), pressed_at=10.0)["rest_ms"] is None


def test_an_arm_that_was_at_rest_stopped_at_once():
    assert real_time.stop_after(log([0.05] * 200), pressed_at=10.005)["rest_ms"] == pytest.approx(5, abs=0.2)


def test_the_summary_keeps_runs_apart_that_ended_before_the_press():
    base = {"level": "loss_1", "sent": 1, "lost": 0}
    stopped = {"rest_ms": 100.0, "furthest_mm": 1.0, "path_mm": 1.0}
    rows = [
        {**base, "kind": "press/gate", "seed": 1, "pressed": True, **stopped},
        {**base, "kind": "press/gate", "seed": 2, "pressed": True, **stopped, "rest_ms": None},
        {**base, "kind": "press/gate", "seed": 3, "pressed": False, "stopped_before": "arm: no_command"},
        {**base, "kind": "press/gate", "seed": 4, "error": "no service"},
        {**base, "kind": "undisturbed/gate", "seed": 1, "cut_and_back": False, "stopped_by": "arm: no_command"},
    ]
    found = real_time.summary(rows)["loss_1"]
    assert {key: found["press/gate"][key] for key in ("runs", "errors", "pressed", "stopped")} == {
        "runs": 4,
        "errors": 1,
        "pressed": 2,
        "stopped": 1,
    }
    assert found["press/gate"]["stopped_before"] == {"arm: no_command": 1}
    assert found["undisturbed/gate"]["stopped_by"] == {"arm: no_command": 1}


def test_a_run_says_where_a_stop_is_obeyed_whatever_the_controllers_default_is(monkeypatch):
    monkeypatch.setattr(real_time.arm_side.Bench, "arm", lambda self: dict(self.arm_parameters))
    bench = real_time.LateBench.__new__(real_time.LateBench)
    for at_the_arm, said in ((True, "true"), (False, "false")):
        bench.arm_parameters, bench.stop_at_the_arm = {}, at_the_arm
        assert bench.arm() == {"stop_at_the_arm": said}


def test_the_arm_obeys_a_stop_itself_unless_it_is_told_otherwise():
    """Decided by the user on December 29, 2026. In the shipped settings, and in the code if there are none."""
    package = ROOT / "ros2/pruning_arm_control"
    assert "    stop_at_the_arm: true\n" in (package / "config/controllers.yaml").read_text()
    assert 'auto_declare<bool>("stop_at_the_arm", true);' in (package / "src/gated_tool_controller.cpp").read_text()
