"""What the arm weighs in the simulator, read back from torques that finished runs recorded."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import model_step_response as model  # noqa: E402
import weigh_arm_from_records as weigh  # noqa: E402

EVIDENCE = json.loads((ROOT / "docs/evidence/arm_mass_from_records_2026-12-27.json").read_text())
#: The generated robot description is an artifact of the machine that runs the simulator, not a file of the repository.
needs_robot = pytest.mark.skipif(not Path(model.planner.URDF_DEFAULT).is_file(), reason="needs the generated URDF")


@needs_robot
@pytest.mark.parametrize("name", weigh.KEPT)
def test_the_kept_reports_weigh_one_kilogram_on_each_empty_frame(name):
    _, found = weigh.weigh(ROOT / name)
    assert len(found) == 4
    for row in found:
        assert row["kg_per_frame"] == pytest.approx(1.0, abs=1e-4)
        assert row["largest_left_with_1_kg_nm"] < 1e-3 < 30 < row["largest_left_with_none_nm"]


@needs_robot
def test_a_mass_that_is_put_in_comes_back_out():
    text = Path(model.planner.URDF_DEFAULT).read_text()
    kinematics = model.planner.Kinematics(model.planner.parse_urdf(text))
    joints = np.array([0.1, -0.6, 1.2, -0.5, -0.7, 0.2])
    for mass in (0.0, 0.25, 1.7):
        torque = weigh.gravity_torque(kinematics, model.link_inertials(text, mass), joints)
        assert weigh.fit(kinematics, text, joints, torque)["kg_per_frame"] == pytest.approx(mass, abs=1e-6)


def test_the_committed_figures_are_the_ones_the_finding_quotes():
    fit, start = EVIDENCE["fit"], EVIDENCE["start_pose"]
    assert (fit["reports_with_a_torque"], fit["batches"], fit["torques"]) == (249, 73, 996)
    assert fit["kg_per_frame"]["min"] > 0.9999 and fit["kg_per_frame"]["max"] < 1.0001
    assert fit["largest_left_with_1_kg_nm"]["max"] < 0.00025
    assert start["recorded_tool_drop_mm"] == pytest.approx(63.4, abs=0.1)
    assert start["rest_with_1_kg"]["tool_drop_mm"] == pytest.approx(62.7, abs=0.1)
    assert start["rest_with_none"]["tool_drop_mm"] == pytest.approx(32.7, abs=0.1)
    # The frames named are links of the robot description that carry no mass there.
    assert EVIDENCE["frames"] == list(model.MASSLESS_FRAMES)
    # At most one refused start-up is explained: it overlaps where the arm rested and is clear half way down.
    spurs = json.loads((ROOT / "docs/evidence/start_pose_clearance_2026-12-27.json").read_text())["spurs"].values()
    refused = [spur["clearance_m"] for spur in spurs if spur["outcome"] == "refused"]
    assert (len(refused), sum(row[4] < 0 <= row[2] for row in refused)) == (65, 1)


@needs_robot
def test_the_sag_is_computed_again_as_committed():
    start = EVIDENCE["start_pose"]
    for key, kg in (("1_kg", 1.0), ("none", 0.0)):
        rest = weigh.sag(kg, start["commanded_joints_rad"])
        assert rest["tool_drop_mm"] == pytest.approx(start[f"rest_with_{key}"]["tool_drop_mm"], abs=0.01)
