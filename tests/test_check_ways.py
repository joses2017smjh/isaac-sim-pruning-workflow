"""The way of a planned approach through the recorder's own controller, without a camera and without the simulator."""

import json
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


def test_the_smoke_spur_is_the_next_by_lot_after_those_left_out():
    way = {"quat_wxyz": [1.0, 0, 0, 0], "standoff_m": 0.06}
    plans = [
        {"target": f"tree0_{k}", "shoot": f"s{k}", "open": {"joints_rad": [0.0] * 6, "plan": way}} for k in range(6)
    ]
    tried = [
        {"target": row["target"], "start": name, "ends": "cut"} for row in plans for name in ("rehearsal0", "draw0")
    ]
    listed = [{"target": row["target"], "start": "draw0", "map_error_m": [0.0, 0.0, 0.0]} for row in plans]
    every = [one["component_first_vertex"] for one in check_ways.pick(plans, tried, listed, 6)[0]]
    after = check_ways.pick(plans, tried, listed, 1, skip=4)[0]
    assert [one["component_first_vertex"] for one in after] == every[4:5]


def a_recording(tmp_path, name, frames):
    run = tmp_path / name
    run.mkdir()
    (run / "report.json").write_text(json.dumps({"stopped_reason": None}))
    (run / "frames.json").write_text(json.dumps(frames))
    return run


def test_a_recording_is_found_by_its_spur_and_a_missing_one_is_not_run(tmp_path):
    row = {"target_tree_index": 1, "component_first_vertex": 42, "chosen_start": {"map_error_m": [0.0] * 3}}
    row["without_a_camera"] = "cut"
    way = type("Way", (), {"shoot": "tree1_40"})()
    assert check_ways.read_recording(tmp_path, row) == (None, None, None)
    assert check_ways.recorded(row, None, None, way)["ends"] == "not run"
    a_recording(tmp_path, "run_03_source_tree1_v421_planned", [{"index": 0}])  # another spur
    assert check_ways.read_recording(tmp_path, row)[0] is None
    a_recording(tmp_path, "run_00_source_tree1_v42_planned", {"frames": [{"index": 0}]})
    report, frames, result = check_ways.read_recording(tmp_path, row)
    assert report == {"stopped_reason": None} and frames == [{"index": 0}] and result == {}


def test_the_first_point_of_a_recording_is_the_trackers_first():
    frames = [
        {"live_vision": {"measurement": {"target_position_world_m": None}}},
        {"live_vision": {"measurement": {"target_position_world_m": [0.1, 0.2, 0.3]}}},
        {"live_vision": {"measurement": {"target_position_world_m": [9.0, 9.0, 9.0]}}},
    ]
    assert check_ways.first_point(frames) == [0.1, 0.2, 0.3]
    assert check_ways.first_point(frames[:1]) is None and check_ways.first_point([{}]) is None


def a_smoke(**change):
    row = {"chosen_start": {"joints_rad": [0.1] * 6, "map_error_m": [0.01, 0.0, 0.0]}}
    report = {
        "chosen_start": {"joints_at_rest_rad": [0.101] * 6},
        "map_seed": {"pixel_xy": [1, 2]},
        "vision_initialization": {"source": "The map's point, matched once to the wood in the first picture"},
    }
    frames = [{"target_distance_m": far} for far in (0.33, 0.30, 0.09, 0.20)]
    found = {"seed": {"to_wood_mm": 1.2}}
    parts = {"row": row, "report": report, "frames": frames, "result": {"configuration_matches": True}, "found": found}
    parts.update(change)
    return check_ways.smoke_list(**parts)


def test_a_good_first_run_passes_its_list():
    assert all(a_smoke().values()) and len(a_smoke()) == 5


@pytest.mark.parametrize(
    "change",
    [
        {"result": {"configuration_matches": False}},
        {"report": {"chosen_start": {"joints_at_rest_rad": [0.2] * 6}, "map_seed": {}, "vision_initialization": {}}},
        {"report": {"chosen_start": {"joints_at_rest_rad": [0.1] * 6}, "map_seed": {"refused": "no wood"}}},
        {"found": {"seed": {"to_wood_mm": 38.0}}},  # a map error taken the wrong way round
        {"found": {}},
        {"frames": [{"target_distance_m": 0.33}, {"target_distance_m": 0.31}]},
    ],
)
def test_a_first_run_fails_its_list(change):
    assert not all(a_smoke(**change).values())


def test_runs_are_counted_and_what_the_budget_did_not_reach_is_named():
    def row(target, ends, simulator="complete", right=True, **more):
        seed = {"seed": {"right_shoot": right}, "simulator": simulator} if ends != "not run" else {}
        return {"target": target, "ends": ends, "without_a_camera": "cut", **seed, **more}

    rows = [
        row("a", "cut"),
        row("b", "stopped", "retreat", stopped_reason=None),
        row("c", "stopped", "stopped_failure", right=False, stopped_reason="vision_invalid"),
        row("d", "not run"),
    ]
    found = check_ways.live_summary(rows)
    assert (found["registered"], found["ran"], found["not_run"]) == (4, 3, ["d"])
    assert found["ends"]["cut"] == 1 and found["ends"]["stopped"] == 2 and sum(found["ends"].values()) == 3
    assert found["began_on_the_right_shoot"] == 2 and found["out_of_pictures"] == ["b"]
    assert found["stopped_because"] == {"None": 1, "vision_invalid": 1}
    assert found["without_and_with_a_camera"] == {"cut, cut": 1, "cut, stopped": 2}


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
