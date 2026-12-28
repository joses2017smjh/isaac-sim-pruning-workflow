"""The share of a commanded step the tool should cover, from the controller's settings, against the recorded one."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import predict_step_ratio as tool  # noqa: E402

EVIDENCE = ROOT / "docs/evidence/step_response_2026-12-27.json"


def _dictionaries(value):
    """Every mapping inside a parsed YAML document."""
    if isinstance(value, dict):
        yield value
        value = list(value.values())
    if isinstance(value, list):
        for item in value:
            yield from _dictionaries(item)


def _one_joint(gain, steps=400):
    """One massless drive, two updates per control step, each target what is left of the step from where it is."""
    position, previous = 0.0, 0.0
    for _ in range(steps):
        previous, goal = position, position + 1.0
        for _ in range(2):
            target = position + gain * (goal - position)
            # K (target - next) = D (next - position) / h
            rate = tool.DRIVE_DAMPING / tool.PHYSICS_DT_S
            position = (tool.STIFFNESS * target + rate * position) / (tool.STIFFNESS + rate)
    return position - previous


@pytest.mark.parametrize("gain", [0.2, 0.7, 1.0])
def test_the_formula_is_what_a_drive_without_inertia_does(gain):
    assert tool.steady_ratio(gain) == pytest.approx(_one_joint(gain), rel=0.02)
    assert tool.steady_ratio(1.0) == pytest.approx(0.267, abs=1e-3)


def test_the_damped_gain_is_one_where_the_arm_is_free_and_small_where_it_is_not():
    gains = tool.damped_gain(np.diag([2.0, 0.05, 0.001]))
    assert np.diag(gains) == pytest.approx([1.0, 0.5, 0.0], abs=1e-3)


def test_the_settings_are_the_environments_own():
    text = (ROOT / "source/isaaclab_pruning/isaaclab_pruning/sim/pruning_env_cfg.py").read_text()
    assert "dt=1 / 120" in text and "decimation = 2" in text and "ik_damping: float = 0.05" in text
    assert (tool.PHYSICS_DT_S, tool.UPDATES_PER_CONTROL_STEP, tool.IK_DAMPING) == (1 / 120, 2, 0.05)
    arm = yaml.safe_load((ROOT / "source/isaaclab_pruning/isaaclab_pruning/config/robot/ur5e_pruner.yaml").read_text())
    found = [value for value in _dictionaries(arm) if value.get("stiffness") == tool.STIFFNESS]
    assert [value["damping"] for value in found] == [tool.DRIVE_DAMPING]


def test_the_recorded_response_settles_where_the_settings_say():
    document = json.loads(EVIDENCE.read_text())
    predicted = document["predicted_steady_ratio"]["along"]
    patterns = document["one_copy"]["step_response"]["patterns"]
    for name in ("+x", "-x", "-y", "-z"):  # +y and +z began while the tool still coasted the other way
        last = patterns[name]["ratio_per_step_median_copy"][29]
        assert last == pytest.approx(predicted[name[1]]["steady_ratio"], rel=0.06), name
    assert document["one_copy"]["step_response"]["applied_in_every_copy"] is False
