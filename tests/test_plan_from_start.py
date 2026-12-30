"""tools/plan_from_start.py: the controller's law, the turns that are tried, and what stops an arm."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "source/isaaclab_pruning")]

pytest.importorskip("cv2")
import choose_start_view as view  # noqa: E402
import known_map_planner as kmp  # noqa: E402
import plan_from_start as pfs  # noqa: E402

from isaaclab_pruning.sim.start_pose import HOME_TOOL_POSE_WXYZ  # noqa: E402
from isaaclab_pruning.sim.vision_demo_controller import (  # noqa: E402
    ApproachStrategy,
    VisionPruningDemo,
    demo_cut_config,
)


def about(axis, degrees):
    return view.about(np.asarray(axis) / np.linalg.norm(axis), degrees)


START = (np.array([0.05, 0.25, 0.8]), about([1.0, 0.2, 0.1], -80.0))
PLANNED = about([0.2, 0.4, 1.0], 25.0) @ START[1]
GOAL = np.array([0.1, 0.5, 0.82])


def controller(standoff_m):
    home = np.r_[START[0], kmp.R_to_quat_wxyz(START[1])]
    approach = ApproachStrategy(
        mode="planned_pose_standoff", standoff_m=standoff_m, planned_tool_quat_wxyz=tuple(kmp.R_to_quat_wxyz(PLANNED))
    )
    demo = VisionPruningDemo("spur", (0, 0, 1), 0.005, home, approach=approach)
    demo.measurement = {"state": "tracking", "target_position_world_m": GOAL.tolist(), "confidence": 1.0}
    demo.measurement_time = 0.0
    return demo, home


@pytest.mark.parametrize("standoff_m", pfs.STANDOFFS_M)
def test_the_way_in_and_back_is_the_controllers_own(standoff_m):
    demo, pose = controller(standoff_m)
    way = pfs.commands(*START, GOAL, PLANNED, standoff_m)
    for position, rotation in way:
        pose, phase, _ = demo._planned_command(pose, 0.0)
        assert phase == "vision_approach"
        assert np.allclose(pose[:3], position, atol=1e-6)
        assert pfs.turn_deg(kmp.quat_wxyz_to_R(pose[3:]), rotation) < 1e-3
    assert np.allclose(pose[:3] + PLANNED @ kmp.MOUTH_IN_TOOL, GOAL, atol=1e-6)
    back = pfs.commands(*way[-1], GOAL, PLANNED, standoff_m, home=START)
    for position, rotation in back:
        pose, phase, _ = demo._planned_retreat(pose)
        if demo.retreat_phase == "to_standoff" or phase == "retreat":
            assert np.allclose(pose[:3], position, atol=1e-6)
            assert pfs.turn_deg(kmp.quat_wxyz_to_R(pose[3:]), rotation) < 1e-3
    assert demo._planned_retreat(pose)[1] == "complete"


def test_every_turn_lays_the_jaws_across_the_shoot_and_the_nearest_comes_first():
    way = pfs.Way.__new__(pfs.Way)
    way.kmp, way.closing = kmp, np.array([np.cos(0.3), np.sin(0.3), 0.0])
    axis = np.array([0.1, 0.2, 1.0]) / np.linalg.norm([0.1, 0.2, 1.0])
    turns = way.turns(START[1], axis)
    assert len(turns) > pfs.DIRECTIONS
    for one in turns:
        assert np.allclose(one.T @ one, np.eye(3), atol=1e-9) and np.linalg.det(one) > 0
        assert abs(axis @ one @ way.closing) < 1e-9
        assert np.degrees(np.arccos(abs(one[:, 2] @ axis))) >= kmp.AXIS_EXCLUSION_DEG - 1e-6
    sizes = [pfs.turn_deg(START[1], one) for one in turns]
    assert sizes == sorted(sizes)


NOW = {
    "arm_m": 0.05, "arm_on": "", "spur_m": 0.02, "self_m": 0.05, "under_ground": False,
    "range_m": 0.1, "in_picture": True, "hidden": False,
}  # fmt: skip


@pytest.mark.parametrize(
    "change, planned, true",
    [
        ({}, None, None),
        ({"arm_m": 0.009}, "room", None),
        ({"arm_m": 0.0004}, "room", "touches"),
        ({"spur_m": 0.0}, "touches the spur", "touches"),
        ({"self_m": 0.004}, "room to itself", None),
        ({"self_m": -0.045}, "room to itself", "touches itself"),
        ({"range_m": 0.069}, "range", None),
        ({"range_m": 0.05}, "range", "range stop"),
        ({"under_ground": True}, "ground", "ground"),
        ({"in_picture": False}, "out of the picture", "out of the picture"),
        ({"hidden": True}, "hidden", "hidden"),
    ],
)
def test_what_stops_the_arm(change, planned, true):
    assert pfs.as_planned({**NOW, **change}) == planned
    assert pfs.in_truth({**NOW, **change}) == true


def test_on_the_way_back_the_goal_may_be_out_of_sight_and_the_piece_is_gone():
    now = {**NOW, "in_picture": False, "hidden": True, "spur_m": 0.0}
    assert pfs.back_as_planned(now) is None and pfs.back_in_truth(now) is None
    assert pfs.back_in_truth({**now, "arm_m": 0.0}) == "touches"


CUT = {"end": "there and back", "on": "right", "off_the_map_deg": 3.0, "square_deg": 2.0}


@pytest.mark.parametrize(
    "draw, word",
    [
        (CUT, "cut"),
        ({"end": "no seed"}, "refused"),
        ({**CUT, "off_the_map_deg": 40.0, "on": "branch"}, "refused"),
        ({**CUT, "on": "branch"}, "wrong"),
        ({**CUT, "square_deg": 20.0}, "wrong"),
        ({**CUT, "end": "touches at the start"}, "touched"),
        ({**CUT, "end": "touches on the way back"}, "touched"),
        ({**CUT, "end": "touches itself"}, "touched"),
        ({**CUT, "end": "jaws in other wood"}, "touched"),
        ({**CUT, "end": "range stop"}, "stopped"),
        ({**CUT, "end": "hidden"}, "stopped"),
    ],
)
def test_one_word_for_every_end(draw, word):
    assert pfs.outcome(draw) == word


def test_the_reason_that_counts_is_the_one_that_stopped_the_direction_that_got_furthest():
    assert pfs.furthest({"range at the cut": 900, "hidden on the way": 1, "room at the cut": 5}) == "hidden on the way"
    assert pfs.furthest({"tool at the cut": 9, "room at the cut": 2, "reach at the cut": 4}) == "room at the cut"
    assert pfs.furthest({"room on the way": 3, "room on the way back": 1}) == "room on the way back"
    assert pfs.furthest({}) == "no direction"


def test_a_shoot_counts_once_and_a_spur_without_a_plan_is_not_cut():
    plan = {"plan": {"turn_deg": 0}, "no": {}, "draws": [CUT, {**CUT, "end": "range stop"}]}
    rows = [
        {"target": "a", "shoot": "one", "open": plan},
        {"target": "b", "shoot": "one", "no_cut": {}, "open": {"plan": None, "no": {"room at the cut": 2}}},
        {"target": "c", "shoot": "two", "open": {**plan, "draws": [CUT, CUT]}, "home": {"plan": None, "no": {}}},
    ]
    rows[2]["no_cut"] = {"jaws at the cut": 1}
    found = pfs.summary(rows)
    assert found["open"]["cut"]["mean"] == pytest.approx((0.25 + 1.0) / 2)
    assert found["home"]["cut"]["mean"] == 0 and found["open_minus_home"]["mean"] == pytest.approx(0.625)
    assert found["open"]["of_the_planned"]["cut"]["mean"] == pytest.approx(0.75)
    assert found["home"]["no_plan_because"] == {"jaws at the cut": 1}


def test_one_ray_that_answers_wrongly_does_not_put_the_arm_into_wood():
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * 0.05
    hull = kmp.brute_force_hull(corners)

    class OneRay:
        """Says that the far point is inside and that the point in the middle is not."""

        def signed_distance(self, points):
            assert len(points) == 3
            return np.array([-0.139, 0.012, 0.004])

        def distance(self, points):
            return "as before"

    index = pfs.SureSign(OneRay(), kmp.convex_planes(*hull), kmp.halfspace_depth)
    found = index.signed_distance(np.array([[0.189, 0, 0], [0.062, 0, 0], [0.046, 0, 0]]))
    assert found == pytest.approx([0.139, 0.012, -0.004])
    assert index.distance(None) == "as before"


def test_a_way_is_not_rehearsed_with_the_errors_it_is_judged_with():
    tried, judged = pfs.rehearsals("tree1_530"), view.errors("tree1_530")
    assert len(tried) == pfs.REHEARSALS and len(judged) == view.DRAWS
    assert not any(np.allclose(one, other) for one in tried for other in judged)
    assert np.std([pfs.rehearsals(f"tree1_{k}") for k in range(200)]) == pytest.approx(view.MAP_ERROR_M, rel=0.05)


def test_wood_that_runs_further_from_the_map_than_the_cut_check_allows_is_refused():
    assert pfs.MAP_DEG == pfs.SQUARE_DEG == demo_limit()
    assert pfs.outcome({**CUT, "off_the_map_deg": 15.5}) == "refused"


def demo_limit():
    """The cut check's own limit, from the controller."""
    return demo_cut_config("one").alignment_tolerance_deg


def tube(points, radius=0.004, sides=8):
    """A closed tube along ``points``, all in the plane x = 0, with its corners and triangles."""
    points = np.asarray(points, float)
    along = np.gradient(points, axis=0)
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    angles = np.arange(sides) * 2 * np.pi / sides
    across = np.cross(along, [1.0, 0.0, 0.0])
    rings = [
        p + radius * (np.cos(a) * np.array([1.0, 0, 0]) + np.sin(a) * n) for p, n in zip(points, across) for a in angles
    ]
    corners = np.vstack([rings, points[0], points[-1]])
    faces, last = [], (len(points) - 1) * sides
    for k in range(len(points) - 1):
        for i in range(sides):
            a, b = k * sides + i, k * sides + (i + 1) % sides
            faces += [[a, b, a + sides], [b, b + sides, a + sides]]
    for i in range(sides):
        faces += [[i, (i + 1) % sides, len(corners) - 2], [last + i, last + (i + 1) % sides, len(corners) - 1]]
    return corners, np.array(faces)


def test_the_picture_shows_a_bent_spur_and_not_the_hull_over_its_bend():
    pytest.importorskip("open3d")
    angles = np.linspace(0, np.pi / 2, 9)
    bent, faces = tube(np.c_[np.zeros(9), 0.05 * np.cos(angles), 0.05 * np.sin(angles)])
    far, more = tube([[5.0, 0, 0], [5.0, 0.1, 0]])
    export = {
        "names": np.array(["tree1:/World/tree1_SPUR"]),
        "v0": np.vstack([bent, far]),
        "t0": np.vstack([faces, more + len(bent)]),
    }
    export["c0"] = np.r_[np.zeros(len(bent), int), np.ones(len(far), int)]
    home = np.zeros(6)
    pose = np.array(HOME_TOOL_POSE_WXYZ[:3]), kmp.quat_wxyz_to_R(np.array(HOME_TOOL_POSE_WXYZ[3:]))
    still = SimpleNamespace(kin=SimpleNamespace(tool_pose=lambda q: pose))
    place = pfs.SeenPlace(kmp, still, export, 1, 0, home)
    seen = place.depth(home)
    assert (seen > 0).any()
    hull = view.Place.depth(place, home)
    assert ((hull > 0) & (seen == 0)).sum() > 20, "the hull fills the bend"
    both = (hull > 0) & (seen > 0)
    assert (seen[both] >= hull[both] - 1e-4).all()


def test_the_arm_waits_with_the_tool_as_at_the_cut_and_the_spur_before_it_as_at_home():
    way = object.__new__(pfs.Way)
    home = np.array(HOME_TOOL_POSE_WXYZ[:3]), kmp.quat_wxyz_to_R(np.array(HOME_TOOL_POSE_WXYZ[3:]))
    way.home, way.target, way.q_home = home, np.asarray(kmp.TARGET_W, float), np.array([0, -0.5, 1.2, -0.5, -0.7, 0])
    asked = []
    kin = SimpleNamespace(
        tool_pose=lambda q: asked[-1], fk=lambda q: {}, ik=lambda q, p, r: (asked.append((p, r)) or q, 0.0)
    )
    way.robot, way.seen_share, way.pairs = SimpleNamespace(kin=kin, sphere={}), lambda q: 0.6, []
    way.room = lambda q: 0.040
    cut = view.about([0.0, -0.6, 0.8], 70) @ home[1]
    joints, back = way.start_for(cut)
    assert back == 0 and np.array_equal(joints, way.q_home) and np.array_equal(asked[-1][1], cut)
    before_it = [rotation.T @ (way.target - position) for position, rotation in (home, asked[-1])]
    assert np.allclose(*before_it)
    # Without room nearer than 8 cm further back, it waits there, and without room at all nowhere.
    way.room = lambda q: (
        0.040 if np.linalg.norm(asked[-1][0] - way.target) > np.linalg.norm(before_it[0]) + 0.07 else 0.034
    )
    assert way.start_for(cut)[1] == 0.08
    way.room = lambda q: 0.034
    asked.clear()
    assert way.start_for(cut) is None and len(asked) == 2 * len(view.BACKS_M)


def test_an_arm_that_reaches_into_itself_is_seen_and_neighbours_that_always_touch_are_not():
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * 0.05
    hull = kmp.brute_force_hull(corners)
    cube = kmp.NumpyMeshIndex([hull])
    robot = SimpleNamespace(
        links=["one", "two", "three"],
        sphere={link: (np.zeros(3), 0.05 * 3**0.5) for link in ("one", "two", "three")},
        hull_index={link: cube for link in ("one", "two", "three")},
        local_points=lambda link, count: corners,
    )

    def at(x):
        out = {link: np.eye(4) for link in robot.links}
        out["two"][0, 3], out["three"][:3, 3] = 0.09, (x, 0.02, 0.02)
        return out

    robot.kin = SimpleNamespace(fk=lambda q: at(0.30))
    pairs = pfs.apart_at_home(robot, None)
    assert pairs == [("one", "three"), ("two", "three")]
    assert pfs.self_room(robot, at(0.30), pairs) == 0.05
    assert pfs.self_room(robot, at(0.212), pairs) == pytest.approx(0.022)
    assert pfs.self_room(robot, at(0.16), pairs) == pytest.approx(-0.020, abs=1e-6)


def test_the_judge_wants_every_spur_of_the_group_once(tmp_path):
    row = {"target": "a", "shoot": "one", "no_cut": {}, "open": {"plan": None, "no": {"jaws at the cut": 1}}}

    def part(name, *targets, of=("a", "b")):
        path = tmp_path / name
        path.write_text(json.dumps({"group": "unseen", "of": of, "rows": [{**row, "target": one} for one in targets]}))
        return str(path)

    out = tmp_path / "out.json"
    for parts in ([part("1", "a")], [part("1", "a"), part("2", "a", "b")], [part("1", "a"), part("2", "b", of=("b",))]):
        with pytest.raises(SystemExit):
            pfs.main(["judge", *parts, "--output", str(out)])
    assert not out.exists()
    pfs.main(["judge", part("1", "a"), part("2", "b"), "--output", str(out)])
    assert json.loads(out.read_text())["summary"]["spurs"] == 2
