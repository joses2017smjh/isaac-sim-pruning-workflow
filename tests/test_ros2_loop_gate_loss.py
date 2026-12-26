"""What the simulator's arm side does when the safety gate stops answering. No ROS 2 is needed here."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
HOME = [0.3, 0.5, 0.8, 1.0, 0.0, 0.0, 0.0]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def loop():
    # Importing the bridge needs no ROS 2: it imports rclpy only when a bridge is built.
    return _load("ros2_loop_bridge_for_gate_loss", ROOT / "hpc/inner/ros2_loop_bridge.py")


@pytest.fixture(scope="module")
def rehearsal():
    for path in (ROOT / "hpc/inner", ROOT / "tools"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    return _load("rehearse_gate_loss_for_test", ROOT / "tools/rehearse_gate_loss.py")


class FakeBridge:
    """Answers every bundle like a gate that passes, except the bundles numbered in ``silent`` (counted from 0)."""

    def __init__(self, loop, silent, refuse=()):
        self.loop, self.silent, self.refuse = loop, set(silent), set(refuse)
        self.published = []

    def publish_cycle(self, stamp, marker, **sensors):
        del marker, sensors
        self.published.append(stamp)

    def wait(self, stamp):
        number = len(self.published) - 1
        if number in self.silent:
            raise self.loop.RosLoopTimeout(f"No command, jaw, decision for stamp {stamp} within 0.0 s")
        passed = number not in self.refuse
        return {
            "command": [0.3 + 0.01 * (number + 1), 0.5, 0.8, 1.0, 0.0, 0.0, 0.0],
            "jaw": 0.25 * number,
            "evidence": {
                "stamp_ns": stamp,
                "phase": "simulated_closure",
                "decision": {"state": "move"},
                "live_vision": {"cut": {"phase": "closing", "stopped_reason": None}},
                "vision_command_count": number,
            },
            "decision": {"passed": passed, "reason": "" if passed else "tof_too_close"},
            "publish_wall_ns": 1,
            "command_arrival_wall_ns": 2,
            "round_trip_s": 1.0e-9,
        }


def _proxy(loop, bridge):
    proxy = loop.RosControllerProxy(bridge, SimpleNamespace(mouth_offset=None, evidence=lambda: None))
    proxy.initialize(None, None, [320.0, 240.0])
    return proxy


def _observe(proxy, number, pose=HOME, sensors=True):
    if sensors:
        proxy.next_sensors = {"tof": None, "contact_force_w": [0.0, 0.0, 0.0], "joints": None}
    return proxy.observe(None, None, None, np.eye(4), number / 10.0, pose)


def test_an_answered_bundle_gives_the_gates_command(loop):
    bridge = FakeBridge(loop, silent=())
    proxy = _proxy(loop, bridge)
    _observe(proxy, 0)
    command, phase, decision = proxy.command(HOME, 0.0)
    assert command.tolist() == [0.3 + 0.01 * 1, 0.5, 0.8, 1.0, 0.0, 0.0, 0.0]
    assert (phase, decision) == ("simulated_closure", {"state": "move"})
    assert proxy.timed_out is None and bridge.published == [0]


def test_the_arm_side_holds_at_the_measured_pose_when_no_gated_command_arrives(loop):
    bridge = FakeBridge(loop, silent={3})
    proxy = _proxy(loop, bridge)
    for number in range(3):
        _observe(proxy, number)
        proxy.command(HOME, number / 10.0)
    assert proxy.cut_step.closure_progress == 0.5 and proxy.cut_step.phase == "closing"

    measured = [0.33, 0.51, 0.79, 0.0, 1.0, 0.0, 0.0]
    _observe(proxy, 3, measured)
    assert "No command, jaw, decision" in proxy.timed_out
    # The cut is stopped for the recorder, with the jaw where the gate last put it and no detach.
    step = proxy.cut_step
    assert (step.phase, step.stopped_reason) == ("stopped", "ros2_loop_timeout")
    assert step.closure_progress == 0.5 and step.detach_event is False
    # The command is the pose the arm is measured at, not the last command and not the controller's proposal.
    command, phase, decision = proxy.command(measured, 0.3)
    assert command.tolist() == measured
    assert (phase, decision) == ("stopped_failure", {"state": "hold", "reason": "ros2_loop_timeout"})


def test_the_hold_is_latched_and_nothing_more_is_published_even_if_the_gate_answers_again(loop):
    bridge = FakeBridge(loop, silent={2})  # one unanswered bundle; a later one would be answered
    proxy = _proxy(loop, bridge)
    for number in range(3):
        _observe(proxy, number)
        proxy.command(HOME, number / 10.0)
    first = proxy.timed_out
    assert first and len(bridge.published) == 3
    for number in range(3, 8):
        pose = [0.3 + 0.001 * number, 0.5, 0.8, 1.0, 0.0, 0.0, 0.0]
        # The recorder may not even hand over sensors: the proxy no longer reads them.
        _observe(proxy, number, pose, sensors=number % 2 == 0)
        command, phase, decision = proxy.command(pose, number / 10.0)
        assert command.tolist() == pose and phase == "stopped_failure"
        assert decision == {"state": "hold", "reason": "ros2_loop_timeout"}
        assert proxy.cut_step.phase == "stopped" and proxy.cut_step.closure_progress == 0.25
    assert len(bridge.published) == 3 and proxy.timed_out == first


def test_a_gate_that_refuses_is_passed_on_with_its_own_reason_and_is_not_a_timeout(loop):
    bridge = FakeBridge(loop, silent=(), refuse={1})
    proxy = _proxy(loop, bridge)
    _observe(proxy, 0)
    proxy.command(HOME, 0.0)
    _observe(proxy, 1)
    command, phase, decision = proxy.command(HOME, 0.1)
    # The gate's own hold command is applied, and the reason is the gate's.
    assert command.tolist() == [0.3 + 0.01 * 2, 0.5, 0.8, 1.0, 0.0, 0.0, 0.0]
    assert (phase, decision) == ("stopped_failure", {"state": "hold", "reason": "tof_too_close"})
    assert proxy.timed_out is None and proxy.cut_step.stopped_reason == "tof_too_close"


def test_a_graph_that_never_connects_ends_the_run_before_its_frame_loop():
    source = (ROOT / "hpc/inner/render_pruning_workflow.py").read_text()
    wait = source.index("ros_bridge.wait_for_graph(")
    proxy = source.index("demo = RosControllerProxy(ros_bridge, demo)")
    frames = source.index("for index in range(frame_count):")
    assert wait < proxy < frames
    # Nothing between the wait and the arm side catches its failure. The recorder's outer handler does, and it
    # ends the run as a runtime failure: the frame loop, the only place a controller or gate command is applied,
    # is never entered. Before the wait the simulation steps only to settle, at the arm's default joints.
    assert source[:wait].count("env.step(") == 1 and "env.settling = True" in source[:wait]
    assert "except" not in source[wait:proxy]
    handler = source.index("except Exception as error:  # noqa: BLE001 - preserve the actual failure")
    assert frames < handler and 'report["task_outcome"] = "runtime_failure"' in source[handler : handler + 400]


def test_the_gate_kill_is_fault_injection_that_is_off_by_default_and_kills_by_handle():
    source = (ROOT / "ros2/pruning_sil/pruning_sil/live_bringup.py").read_text()
    flag = source.index('"--kill-gate-after-decisions"')
    assert "default=0," in source[flag : flag + 80]
    assert "return limit > 0 and decisions_logged >= limit" in source
    assert "gate.kill()" in source and "pkill" not in source and "killall" not in source
    # The live job passes the flag only for a run whose plan asks for it, and before the panel's arguments.
    job = (ROOT / "hpc/slurm/ros2_live_loop.sbatch").read_text()
    assert 'get("gate_kill_after_decisions")' in job
    assert job.index("$KILL_GATE") < job.index("${PANEL[*]}")


def _rows(count, unanswered_from=None, jaw=0.5):
    rows = []
    for number in range(count):
        timed_out = unanswered_from is not None and number >= unanswered_from
        published = number + 1 if unanswered_from is None else min(number + 1, unanswered_from + 1)
        pose = [0.3 + 0.001 * number, 0.5, 0.8, 1.0, 0.0, 0.0, 0.0]
        rows.append(
            {
                "index": number - 1,
                "observe_wall_s": 60.0 if timed_out and number == unanswered_from else 0.2,
                "bundles_published": published,
                "timed_out": timed_out,
                "jaw": jaw if timed_out else min(1.0, 0.1 * number),
                "cut_phase": "stopped" if timed_out else "closing",
                "stopped_reason": "ros2_loop_timeout" if timed_out else None,
                "gate_passed": None if timed_out else True,
                "command": {
                    "from_the_gate": not timed_out,
                    "pose_wxyz": pose,
                    "equals_measured_pose": timed_out,
                    "offset_from_measured_m": 0.0 if timed_out else 0.004,
                    "phase": "stopped_failure" if timed_out else "vision_approach",
                    "state": "hold" if timed_out else "move",
                    "reason": "ros2_loop_timeout" if timed_out else None,
                },
            }
        )
    return rows


def _scenarios():
    control = {
        "graph": {"connected": True},
        "timed_out": None,
        "bundles_published": 10,
        "rows": _rows(10),
        "bringup": {"decisions_logged": 10, "gate_returncode": 0},
    }
    killed = {
        "graph": {"connected": True},
        "timed_out": "No command, jaw, decision for stamp 600000000 within 60.0 s",
        "bundles_published": 7,
        "rows": _rows(10, unanswered_from=6, jaw=0.5),
        "bringup": {
            "decisions_logged": 6,
            "gate_returncode": -9,
            "gate_kill": {"after_decisions": 6, "decisions_logged_at_kill": 6, "signal": "SIGKILL"},
        },
    }
    no_gate = {
        "graph": {"connected": False, "error": "ROS 2 controller and safety gate did not connect"},
        "bundles_published": 0,
        "rows": [],
        "bringup": {"gate_returncode": 1, "controller_cycles": 0},
    }
    return control, killed, no_gate


def test_the_rehearsal_judges_the_three_scenarios(rehearsal):
    checks = rehearsal.judge(*_scenarios())
    assert [name[:2] for name in checks] == ["C1", "C2", "K1", "K2", "K3", "K4", "K5", "K6", "N1"]
    assert all(item["holds"] for item in checks.values()), {k: v for k, v in checks.items() if not v["holds"]}
    first = checks["K2_the_arm_side_stops_on_the_first_bundle_the_gate_does_not_answer"]
    assert (first["first_unanswered_index"], first["bundles_answered"], first["waited_s"]) == (5, 6, 60.0)
    assert checks["K6_until_the_kill_the_gate_answers_as_it_does_with_the_switch_off"]["bundles_compared"] == 6

    def failing(change):
        control, killed, no_gate = _scenarios()
        change(control, killed, no_gate)
        return sorted(name[:2] for name, item in rehearsal.judge(control, killed, no_gate).items() if not item["holds"])

    # A bundle published after the timeout.
    assert failing(lambda c, k, n: k["rows"][8].update(bundles_published=8)) == ["K3"]
    # A command after the timeout that is not the measured pose, or that comes from the gate.
    assert failing(lambda c, k, n: k["rows"][7]["command"].update(equals_measured_pose=False)) == ["K4"]
    assert failing(lambda c, k, n: k["rows"][9]["command"].update(from_the_gate=True)) == ["K4"]
    # A jaw that keeps closing with no gate.
    assert failing(lambda c, k, n: k["rows"][9].update(jaw=0.9)) == ["K5"]
    # A gate that was not killed by the switch, or that died another way.
    assert failing(lambda c, k, n: k["bringup"].pop("gate_kill")) == ["K1"]
    assert failing(lambda c, k, n: k["bringup"].update(gate_returncode=-11)) == ["K1"]
    # A kill switch that fired in the control, or a bundle the control did not get answered.
    assert failing(lambda c, k, n: c["bringup"].update(gate_kill={"after_decisions": 3})) == ["C2"]
    assert failing(lambda c, k, n: c["rows"][4]["command"].update(from_the_gate=False)) == ["C1", "K6"]
    # A gate that answered differently before the kill.
    assert failing(lambda c, k, n: k["rows"][2]["command"].update(pose_wxyz=[0.4, 0.5, 0.8, 1, 0, 0, 0])) == ["K6"]
    # A graph that connected without a gate, or a bundle published into it.
    assert failing(lambda c, k, n: n["graph"].update(connected=True)) == ["N1"]
    assert failing(lambda c, k, n: n.update(bundles_published=1)) == ["N1"]


def test_the_rehearsal_drives_the_classes_the_simulator_uses(rehearsal, loop):
    assert issubclass(rehearsal.CountingBridge, rehearsal.RosLoopBridge)
    assert rehearsal.RosControllerProxy.__name__ == loop.RosControllerProxy.__name__
    source = (ROOT / "tools/rehearse_gate_loss.py").read_text()
    assert "proxy.command(measured, stamp_s)" in source and "proxy.observe(" in source
    assert rehearsal.SCENARIOS == ("control", "gate_killed", "no_gate")
