"""The way of a planned approach through the recorder's own controller, without a camera and without the simulator."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "source/isaaclab_pruning")]
import check_ways  # noqa: E402
import plan_from_start as pfs  # noqa: E402

from isaaclab_pruning.sim.point_tracker import PointTracker, follow_a_point  # noqa: E402
from isaaclab_pruning.sim.vision_demo_controller import (  # noqa: E402
    ApproachStrategy,
    VisionPruningDemo,
    closing_axis_tool_at,
    quat_to_matrix,
)

GOAL, AXIS = np.array([0.25, 0.63, 0.81]), np.array([0.2, 0.1, 0.97]) / np.linalg.norm([0.2, 0.1, 0.97])


def turned(axis, degrees):
    half = np.radians(degrees) / 2
    return np.r_[np.cos(half), np.sin(half) * np.asarray(axis, float) / np.linalg.norm(axis)]


def drive(start, quat, standoff=0.06, frames=200, hazard_at=None):
    """The controller with an arm that is always where it was sent: what the simulator adds is then missing."""
    demo = follow_a_point(
        VisionPruningDemo(
            "spur",
            AXIS,
            0.005,
            start,
            closing_axis_tool=closing_axis_tool_at(tuple(quat), AXIS),
            approach=ApproachStrategy("planned_pose_standoff", standoff, planned_tool_quat_wxyz=tuple(quat)),
        ),
        GOAL,
    )
    pose, poses, phases = np.asarray(start, float), [], []
    demo.observe(None, None, None, None, 0.0, pose)
    for k in range(frames):
        pose, phase, _ = demo.command(pose, k / 10)
        demo.observe(None, None, None, None, (k + 1) / 10, pose, hazard_contact=k == hazard_at)
        poses.append(pose)
        phases.append(phase)
        if phase in ("complete", "stopped_failure"):
            break
    return demo, np.array(poses), phases


def start_of(quat, back=0.33):
    facing = quat_to_matrix(quat)
    return np.r_[GOAL - back * facing[:, 2], quat]


@pytest.mark.parametrize("degrees", [0.0, 25.0])
def test_the_controller_goes_the_way_the_plan_followed(degrees):
    planned = turned([1.0, 0.2, 0.1], -80.0)
    start = start_of(planned)
    start[3:] = turned([1.0, 0.2, 0.1], -80.0 + degrees)
    demo, poses, phases = drive(start, planned)
    facing = quat_to_matrix(planned)
    said = pfs.commands(start[:3], quat_to_matrix(start[3:]), GOAL, facing, 0.06)
    in_ = [k for k, phase in enumerate(phases) if phase == "vision_approach"]
    # The controller stops as soon as the cut check agrees, a picture or two before the plan's last one.
    assert len(said) - 3 <= len(in_) <= len(said)
    assert np.abs(poses[in_, :3] - np.array([one[0] for one in said[: len(in_)]])).max() < 1e-9
    assert phases[-1] == "complete" and demo.cut_step.detached
    assert np.linalg.norm(poses[-1, :3] - start[:3]) < 0.004


def test_a_contact_stops_the_controller():
    planned = turned([1.0, 0.2, 0.1], -80.0)
    demo, _, phases = drive(start_of(planned), planned, hazard_at=20)
    assert phases[-1] == "stopped_failure" and len(phases) == 22 and not demo.cut_step.detached


def test_the_stand_in_wants_a_point_and_keeps_the_config():
    with pytest.raises(ValueError):
        PointTracker([0.0, float("nan"), 0.0], None)
    with pytest.raises(ValueError):
        PointTracker([0.0, 1.0], None)
    config = object()
    one = PointTracker([1, 2, 3], config)
    assert one.config is config and one.update("rgb", "depth", exclusion_mask=None)["target_position_world_m"] == [
        1,
        2,
        3,
    ]


GOOD = {"arm_mm": 9.0, "self_mm": 20.0, "under_ground": False, "contact_n": 0.0, "cut_at": 70, "simulator": "complete",
        "mouth_to_shoot_mm": 1.0, "square_deg": 2.0, "jaws_mm": 20.0}  # fmt: skip


@pytest.mark.parametrize(
    "change, word",
    [
        ({}, "cut"),
        ({"arm_mm": 0.2}, "touched"),
        ({"self_mm": -3.0}, "touched"),
        ({"under_ground": True}, "touched"),
        ({"contact_n": 5.1}, "touched"),
        ({"jaws_mm": -1.0}, "touched"),
        ({"cut_at": None, "simulator": "stopped_failure"}, "stopped"),
        ({"simulator": "retreat"}, "stopped"),
        ({"mouth_to_shoot_mm": 9.0}, "wrong"),
        ({"square_deg": 16.0}, "wrong"),
    ],
)
def test_what_a_way_came_to(change, word):
    assert check_ways.ending({**GOOD, **change}) == word


def test_a_run_that_never_cut_has_no_jaw_numbers():
    row = {key: value for key, value in GOOD.items() if key not in ("mouth_to_shoot_mm", "square_deg", "jaws_mm")}
    assert check_ways.ending({**row, "cut_at": None, "simulator": "stopped_failure"}) == "stopped"


def test_the_sum_counts_shoots_once_and_a_failed_trial_as_no_cut():
    def row(target, shoot, start, ends):
        return {
            "target": target,
            "shoot": shoot,
            "start": start,
            "geometry": "cut",
            "ends": ends,
            "stopped_reason": None,
        }

    ends = {
        ("a", "s"): ["cut", "cut", "cut", "cut"],  # passes, both draws cut
        ("b", "s"): ["cut", "cut", "touched"],  # passes, one draw touches and the other was refused at the picture
        ("c", "t"): ["cut", "stopped", "cut", "cut"],  # fails its trial: its two cuts do not count
    }
    names = ("rehearsal0", "rehearsal1", "draw0", "draw1")
    rows = [row(*key, name, end) for key, some in ends.items() for name, end in zip(names, some)]
    listed = [{"target": key[0], "start": name} for key in ends for name in names]
    out = check_ways.summary(rows, listed)
    assert (out["ways"], out["shoots"], out["passed_the_trial"]) == (3, 2, 2)
    assert out["failed_the_trial"] == {"c": ["cut", "stopped"]}
    assert out["draws_of_those_that_passed"] == {"cut": 2, "refused": 1, "touched": 1}
    assert out["of_those_that_passed"]["cut"]["mean"] == pytest.approx(0.5)
    assert out["cut_with_the_trial_in_front"]["mean"] == pytest.approx(0.25)


def test_a_cut_counts_only_where_the_planning_study_had_one_too():
    row = {"target": "a", "shoot": "s", "stopped_reason": None, "ends": "cut"}
    rows = [
        {**row, "start": "rehearsal0", "geometry": "cut"},
        {**row, "start": "draw0", "geometry": "stopped"},
        {**row, "start": "draw1", "geometry": "cut"},
    ]
    out = check_ways.summary(rows, [{"target": "a", "start": one["start"]} for one in rows])
    assert out["draws_of_those_that_passed"] == {"cut": 1, "stopped": 1}


def test_every_picture_is_looked_at_where_the_arm_is_close():
    looked = []

    def room_at(k):
        looked.append(k)
        return {10: 0.002}.get(k, 0.008 if k in (9, 12) else 0.03), 0.02, False

    room = check_ways.look_closely(22, room_at, {4})
    assert sorted(looked) == [0, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 18, 21]
    assert len(looked) == len(set(looked)) == len(room)
    assert min(one[0] for one in room) == 0.002  # at a picture that a look at every third would have left out


@pytest.mark.parametrize(
    "draw, word",
    [
        ({"end": "no seed"}, "refused"),
        ({"end": "touches the spur", "off_the_map_deg": 1}, "touched"),
        ({"end": "jaws in other wood", "off_the_map_deg": 1}, "touched"),
        ({"end": "sight", "off_the_map_deg": 1}, "stopped"),
        ({"end": "there and back", "off_the_map_deg": 1, "on": "right", "square_deg": 16}, "wrong"),
        ({"end": "there and back", "off_the_map_deg": 1, "on": "other", "square_deg": 1}, "wrong"),
        ({"end": "there and back", "off_the_map_deg": 1, "on": "right", "square_deg": 1}, "cut"),
    ],
)
def test_every_word_of_the_planning_study_is_counted(draw, word):
    assert pfs.outcome(draw) == word and word in check_ways.WORDS


def test_a_word_nobody_counts_is_an_error():
    row = {"target": "a", "shoot": "s", "start": "draw0", "geometry": "cut", "ends": "lost", "stopped_reason": None}
    with pytest.raises(ValueError, match="lost"):
        check_ways.summary([row], [{"target": "a", "start": "draw0"}])


def test_spurs_for_whole_runs_are_drawn_without_looking_at_the_judged_draws():
    def plan_row(target, shoot, home=None, plan=True):
        way = {"quat_wxyz": [1.0, 0.0, 0.0, 0.0], "standoff_m": 0.06}
        return {
            "target": target,
            "shoot": shoot,
            **({"home": {"plan": home}} if home else {}),
            "open": {"joints_rad": [0.0] * 6, "plan": way if plan else None},
        }

    plans = [
        plan_row("tree0_1", "a"),
        plan_row("tree0_2", "a"),  # the same shoot
        plan_row("tree0_3", "b", home={"standoff_m": 0.06}),  # home can do it
        plan_row("tree0_4", "c"),  # fails its trial
        plan_row("tree0_5", "d", plan=False),
        plan_row("tree1_6", "e"),
    ]
    names = ("rehearsal0", "rehearsal1", "draw0")
    ends = {row["target"]: ["cut", "cut", "cut"] for row in plans if row["open"]["plan"]}
    ends["tree0_4"][1] = "stopped"

    def rows():
        return [
            {"target": key, "start": name, "ends": end} for key, some in ends.items() for name, end in zip(names, some)
        ]

    listed = [{"target": key, "start": name, "map_error_m": [0.0, 0.0, 0.01]} for key in ends for name in names]
    chosen, of = check_ways.pick(plans, rows(), listed, 5)
    drawn = [(one["target_tree_index"], one["component_first_vertex"]) for one in chosen]
    assert (
        of == 2
        and len(drawn) == 2
        and (1, 6) in drawn
        and drawn != []
        and {one["shoot"] for one in chosen} == {"a", "e"}
    )
    assert len(check_ways.pick(plans, rows(), listed, 1)[0]) == 1
    for key in ends:
        ends[key][2] = "touched"
    again = check_ways.pick(plans, rows(), listed, 5)[0]
    assert [one["component_first_vertex"] for one in again] == [vertex for _, vertex in drawn]
    assert {one["without_a_camera"] for one in again} == {"touched"}


def test_a_slow_drive_needs_more_pictures_for_the_same_way():
    """An arm that moves its tool freely, in place of the robot: only the share of a step decides the time."""

    class Arm:
        def tool_pose(self, q):
            return np.asarray(q[:3], float), quat_to_matrix(QUAT)

        def ik_step(self, q, position, rotation):
            return np.r_[position, q[3:]], 0.0, 0.0

    class Place:
        robot = type("Robot", (), {"kin": Arm()})
        kmp = type("Planner", (), {"R_to_quat_wxyz": staticmethod(lambda rotation: np.asarray(QUAT, float))})
        axis, radius = AXIS, 0.005

    # The tool's own axis across the shoot, so that the cut is square from the start.
    forward = np.cross(AXIS, [0.0, 0.0, 1.0])
    half = np.arccos(forward[2] / np.linalg.norm(forward)) / 2
    turn = np.cross([0.0, 0.0, 1.0], forward)
    QUAT = np.r_[np.cos(half), np.sin(half) * turn / np.linalg.norm(turn)]
    begin = np.r_[GOAL - 0.33 * quat_to_matrix(QUAT)[:, 2], 0.0, 0.0, 0.0]
    sent = {
        "target": "t",
        "start": "draw0",
        "joints_rad": begin.tolist(),
        "quat_wxyz": QUAT.tolist(),
        "standoff_m": 0.06,
        "seed_w_m": GOAL.tolist(),
    }
    quick, slow = check_ways.pace(Place, sent, share=1.0), check_ways.pace(Place, sent, share=0.1)
    assert quick["ended"] == slow["ended"] == "complete"
    # 1 - 0.9**6 = 0.47 of every commanded step is covered.
    assert 1.8 < slow["cut_at"] / quick["cut_at"] < 2.3 and 1.8 < slow["pictures"] / quick["pictures"] < 2.3
