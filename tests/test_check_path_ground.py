"""tools/check_path_ground.py on a hand-built ground and a robot that slides: where along a path it goes beneath."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
TOOL_ABOVE_JOINTS = np.array([0.0, 0.0, 0.1])
MOUNT = np.array([0.0, -0.14, -0.025])
ALL_PARTS = ["arm", "tool_point", "mouth", "camera"]


@pytest.fixture(scope="module")
def check():
    sys.path.insert(0, str(TOOLS))
    spec = importlib.util.spec_from_file_location("check_path_ground", TOOLS / "check_path_ground.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _SlideKinematics:
    """Three sliding joints: the joints are the base of a 10 cm stick, and the tool point is its top."""

    arm_joints = ("x", "y", "z")

    def __init__(self):
        self.started_from = []

    def fk(self, joints):
        T = np.eye(4)
        T[:3, 3] = joints
        return {"arm": T}

    def tool_pose(self, joints):
        return np.asarray(joints, float) + TOOL_ABOVE_JOINTS, np.eye(3)

    def ik(self, q0, p_des, R_des, iters=0):
        self.started_from.append(np.array(q0, float))
        return np.asarray(p_des, float) - TOOL_ABOVE_JOINTS, 0.001 * len(self.started_from)


class _Slider:
    links = ["arm"]

    def __init__(self):
        self.kin = _SlideKinematics()

    def local_points(self, link, count):
        return np.array([[0.0, 0.0, z] for z in np.linspace(0.0, 0.1, 5)])


def _sheet(x0, x1, y0, y1, z):
    return np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], float), np.array([[0, 1, 2], [0, 2, 3]])


def _tool_at(*xs):
    """Path poses with the stick's base at these x positions (y = z = 0)."""
    return [(np.array([x, 0.0, 0.0]) + TOOL_ABOVE_JOINTS, np.eye(3)) for x in xs]


def _run(check, ground, home, approach, retreat):
    robot = _Slider()
    joints, errors = check.path_joints(robot.kin, home, approach + retreat, ik_updates=7)
    names, frames = check.path_geometry(robot, joints)
    index = check.kmp.NumpyMeshIndex([ground])
    return check.check_path(index, names, frames, len(approach), MOUNT, np.zeros(3), np.eye(3)), joints, errors, robot


# A ledge two metres up over x in [1, 3]: anything under it has ground above it and none below it.
LEDGE = _sheet(1.0, 3.0, -1.0, 1.0, 2.0)


def test_the_path_is_solved_from_home_one_pose_after_another(check):
    _row, joints, errors, robot = _run(check, LEDGE, [0.0, 0.0, 0.0], _tool_at(0.4, 0.8), _tool_at(0.4, 0.0))
    assert [q.tolist() for q in joints] == [[0, 0, 0], [0.4, 0, 0], [0.8, 0, 0], [0.4, 0, 0], [0, 0, 0]]
    # Each solve starts from the joints the one before it reached, as the planner's replay does.
    assert [q.tolist() for q in robot.kin.started_from] == [[0, 0, 0], [0.4, 0, 0], [0.8, 0, 0], [0.4, 0, 0]]
    assert errors == pytest.approx([0.0, 0.001, 0.002, 0.003, 0.004])


def test_a_path_that_stays_out_from_under_the_ground_is_clear(check):
    row, *_ = _run(check, LEDGE, [0.0, 0.0, 0.0], _tool_at(0.4, 0.8), _tool_at(0.4, 0.0))
    assert row["class"] == "clear" and row["frames"] == 5 and row["approach_frames"] == 2
    assert row["beneath_frames"] == 0 and row["beneath_parts"] == [] and row["beneath_at_home"] == []
    assert row["first_beneath_frame"] is None and row["first_beneath_phase"] is None
    assert row["beneath_by_phase"] == {} and row["least_height_above_ground_mm"] is None


def test_a_path_that_goes_beneath_on_the_way_in_is_caught_at_that_frame(check):
    row, *_ = _run(check, LEDGE, [0.0, 0.0, 0.0], _tool_at(0.4, 0.8, 1.2, 1.6), _tool_at(1.2, 0.8, 0.4, 0.0))
    assert row["class"] == "beneath_along_path" and row["beneath_at_home"] == []
    assert row["first_beneath_frame"] == 3 and row["first_beneath_phase"] == "approach"
    assert row["first_beneath_parts"] == ALL_PARTS and row["beneath_parts"] == ALL_PARTS
    assert row["beneath_frames"] == 3 and row["beneath_by_phase"] == {"approach": 2, "retreat": 1}


def test_a_path_that_goes_beneath_only_on_the_way_back_is_caught(check):
    row, *_ = _run(check, LEDGE, [0.0, 0.0, 0.0], _tool_at(0.4, 0.8), _tool_at(1.6, 0.0))
    assert row["class"] == "beneath_along_path"
    assert row["first_beneath_frame"] == 3 and row["first_beneath_phase"] == "retreat"
    assert row["beneath_frames"] == 1 and row["beneath_by_phase"] == {"retreat": 1}


def test_a_robot_beneath_the_ground_at_home_is_its_own_class(check):
    row, *_ = _run(check, LEDGE, [1.5, 0.0, 0.0], _tool_at(1.6), _tool_at(1.5))
    assert row["class"] == "beneath_from_home" and row["beneath_at_home"] == ALL_PARTS
    assert row["first_beneath_frame"] == 0 and row["first_beneath_phase"] == "home"
    assert row["beneath_by_phase"] == {"home": 1, "approach": 1, "retreat": 1}


def test_one_part_beneath_is_enough_and_is_named(check):
    # Only the camera, 14 cm to the side of the tool, is under a narrow ledge.
    ledge = _sheet(0.3, 0.5, -0.2, -0.1, 2.0)
    row, *_ = _run(check, ledge, [0.0, 0.0, 0.0], _tool_at(0.4), _tool_at(0.0))
    assert row["class"] == "beneath_along_path" and row["beneath_parts"] == ["camera"]


def test_a_clear_path_reports_how_close_it_came_to_the_ground(check):
    floor = _sheet(-9.0, 9.0, -9.0, 9.0, -0.5)
    low = [(np.array([0.2, 0.0, -0.3]) + TOOL_ABOVE_JOINTS, np.eye(3))]
    row, *_ = _run(check, floor, [0.0, 0.0, 0.0], low, _tool_at(0.0))
    assert row["class"] == "clear"
    # The stick's base is its lowest point: 0.5 m above the floor at home, 0.2 m at the lowered frame.
    assert row["least_height_above_ground_mm"] == pytest.approx(200.0)
    assert row["least_height_part"] == "arm" and row["least_height_frame"] == 1
    assert row["least_height_phase"] == "approach"


def test_the_straight_path_is_checked_against_every_spurs_own_ground(check):
    kmp = check.kmp
    # In the export's frame: a ledge one metre above the origin, 10 cm to each side.
    index = kmp.NumpyMeshIndex([_sheet(-0.1, 0.1, -0.1, 0.1, 1.0)])
    target = np.array([0.4, 0.0, 0.17])
    pool = [
        # Its centre is the origin, so the ledge lands above the target point: the last stretch is beneath it.
        {"tree": 0, "first_vertex": 7, "center": [0.0, 0.0, 0.0], "axis": [1.0, 0.0, 0.0]},
        # Its centre is far from the ledge, so the ledge lands far from the path.
        {"tree": 1, "first_vertex": 9, "center": [5.0, 5.0, 0.0], "axis": [1.0, 0.0, 0.0]},
    ]
    rows, path = check.straight_rows(index, _Slider(), [0.0, 0.0, 0.0], pool, ik_updates=3, target=target)
    # The mouth travels 0.4 m in 4 mm steps, then back: home, 100 frames in, 100 frames out.
    assert path == {"frames": 201, "approach_frames": 100, "max_ik_error_m": pytest.approx(0.2)}
    under, clear = rows
    assert (under["tree"], under["first_vertex"]) == (0, 7) and (clear["tree"], clear["first_vertex"]) == (1, 9)
    assert under["class"] == "beneath_along_path" and under["first_beneath_phase"] == "approach"
    assert under["beneath_at_home"] == [] and "arm" in under["beneath_parts"]
    # The yawed ledge reaches at most 14.2 cm from the target point and the camera rides 14 cm from the tool axis,
    # so nothing can be beneath it before the stick is within 28.2 cm. The stick itself is beneath it within 10 cm.
    assert 100 - 71 <= under["first_beneath_frame"] <= 100 - 25
    assert clear["class"] == "clear" and clear["beneath_parts"] == []
    summary = check.summarise(rows)
    assert summary["paths"] == 2 and summary["clear"] == 1 and summary["beneath_along_path"] == 1
    assert summary["beneath_from_home"] == 0 and summary["beneath_along_path_targets"] == ["tree0_7"]
    assert summary["beneath_along_path_first_phase"] == {"approach": 1} and summary["clear_with_ground_below"] == 0
    assert summary["clear_least_height_under_mm"] == {"10": 0, "50": 0, "100": 0}


def test_the_home_frame_is_compared_with_the_committed_screen(check):
    rows = [
        {"tree": 0, "first_vertex": 7, "beneath_at_home": ["arm"]},
        {"tree": 1, "first_vertex": 9, "beneath_at_home": []},
        {"tree": 1, "first_vertex": 11, "beneath_at_home": []},
    ]
    screen = {
        "rows": [
            {"tree": 0, "first_vertex": 7, "beneath": ["arm"]},
            {"tree": 1, "first_vertex": 9, "beneath": ["arm"]},
        ]
    }
    result = check.against_home_screen(rows, screen)
    assert result["spurs"] == 3 and result["screen_spurs"] == 2 and result["identical"] == 1
    assert result["differ"] == [
        {"target": "tree1_9", "here": [], "screen": ["arm"]},
        {"target": "tree1_11", "here": [], "screen": None},
    ]


def test_the_modelled_path_is_compared_with_the_recordings_per_target(check):
    rows = [
        {"tree": 0, "first_vertex": 530, "class": "beneath_from_home", "beneath_parts": ["arm"]},
        {"tree": 1, "first_vertex": 14944, "class": "clear", "beneath_parts": []},
        {"tree": 1, "first_vertex": 9, "class": "beneath_along_path", "beneath_parts": ["camera"]},
    ]
    audit = {
        "rows": [
            {"target": "tree0_SPUR_component_530", "class": "tool"},
            {"target": "tree1_SPUR_component_14944", "class": "above"},
            {"target": "tree1_SPUR_component_9", "class": "above"},
        ]
    }
    result = check.against_recorded(rows, audit)
    assert result["recorded_targets"] == 3 and result["agree"] == 2 and result["agree_beneath"] == 1
    assert result["differ"] == [{"target": "tree1_9", "recorded_beneath": [False], "screen": ["camera"]}]


def test_a_planned_path_is_rebuilt_and_checked_against_the_search(check):
    kmp = check.kmp
    index = kmp.NumpyMeshIndex([_sheet(-0.1, 0.1, -0.1, 0.1, 1.0)])
    entry = {"tree": 0, "first_vertex": 7, "center": [0.0, 0.0, 0.0], "axis": [1.0, 0.0, 0.0]}
    candidate = {"target": "tree0_7", "pose_index": 1, "standoff_m": 0.06, "short_m": 0.0, "quat_wxyz": [1, 0, 0, 0]}
    # No rotation: one leg to the standoff below the target, then 6 cm up the tool axis in 4 mm steps.
    standoff_tool = kmp.TARGET_W - np.array([0.0, 0.0, 0.06]) - kmp.MOUTH_IN_TOOL
    leg1 = math.ceil(np.linalg.norm(standoff_tool - TOOL_ABOVE_JOINTS) / kmp.STEP_M)
    stored = {"pose_index": 1, "standoff_m": 0.06, "frames_leg1": leg1, "frames_leg2": 15, "total_rotation_deg": 0.0}
    unit = {"paths": [{"pose_index": 0, "standoff_m": 0.06}, {"pose_index": 1, "standoff_m": 0.1}, stored]}
    assert check.stored_path(unit, candidate) is stored
    assert check.stored_path({"paths": unit["paths"][:2]}, candidate) is None

    row = check.planned_row(index, _Slider(), [0.0, 0.0, 0.0], entry, candidate, stored, ik_updates=3)
    assert row["target"] == "tree0_7" and row["frames_leg1"] == leg1 and row["frames_leg2"] == 15
    assert row["rebuilt_as_stored"] is True and row["total_rotation_deg"] == 0.0
    assert row["frames"] == 1 + 2 * (leg1 + 15) and row["approach_frames"] == leg1 + 15
    # The ledge lands above the target point, so the end of the approach is beneath it and home is not.
    assert row["class"] == "beneath_along_path" and row["first_beneath_phase"] == "approach"
    assert row["beneath_at_home"] == []

    other = {**stored, "frames_leg2": 25}
    assert check.planned_row(index, _Slider(), [0.0, 0.0, 0.0], entry, candidate, other)["rebuilt_as_stored"] is False
    assert check.planned_row(index, _Slider(), [0.0, 0.0, 0.0], entry, candidate, None)["rebuilt_as_stored"] is None


def test_the_summary_names_the_clear_path_closest_to_the_ground(check):
    def clear(vertex, height, part):
        row = {"tree": 0, "first_vertex": vertex, "class": "clear"}
        return {**row, "least_height_above_ground_mm": height, "least_height_part": part}

    rows = [
        clear(1, 80.0, "a"),
        clear(2, 12.5, "b"),
        clear(3, None, None),
        {
            "tree": 1,
            "first_vertex": 4,
            "class": "beneath_from_home",
            "first_beneath_phase": "home",
            "least_height_above_ground_mm": 1.0,
            "least_height_part": "c",
        },
    ]
    summary = check.summarise(rows)
    assert summary["paths"] == 4 and summary["clear"] == 3 and summary["beneath_from_home"] == 1
    assert summary["beneath_along_path"] == 0 and summary["beneath_along_path_targets"] == []
    assert summary["clear_with_ground_below"] == 2
    # The path beneath the ground is not counted, however close to it one of its points is.
    assert summary["clear_least_height_under_mm"] == {"10": 0, "50": 1, "100": 2}
    assert summary["clear_least_height_above_ground_mm"] == 12.5
    assert summary["clear_least_height_target"] == "tree0_2" and summary["clear_least_height_part"] == "b"
