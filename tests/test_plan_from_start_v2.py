"""tools/plan_from_start_v2.py: the three refusals and the first point, without an orchard."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "source/isaaclab_pruning")]

import known_map_planner as kmp  # noqa: E402
import plan_from_start as pfs  # noqa: E402
import plan_from_start_v2 as v2  # noqa: E402

from isaaclab_pruning.sim import start_pose  # noqa: E402

TARGET = np.asarray(kmp.TARGET_W, float)
UP, DOWN = np.eye(3), np.diag([1.0, -1.0, -1.0])


def a_way(**more):
    way = object.__new__(v2.Way)
    way.kmp, way.target = kmp, TARGET
    for name, value in more.items():
        setattr(way, name, value)
    return way


def test_a_range_sensor_under_the_piece_is_refused_and_one_over_it_is_not():
    # A piece of 50 mm that lies level, along the line on which the two sensors sit beside the tool.
    piece = TARGET + np.outer(np.linspace(-0.025, 0.025, 26), [1.0, 0, 0])
    way = a_way(surface=piece)
    assert way.sensor_under_the_piece(UP), "the tool comes from below: the piece falls past the sensors"
    assert not way.sensor_under_the_piece(DOWN), "the tool comes from above"
    # The sensors look along the tool. From the side and with the piece far to one side, nothing of it is above them.
    side = np.column_stack(([0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]))
    assert not a_way(surface=piece + [0, 0.2, 0]).sensor_under_the_piece(side)


def test_the_near_field_ends_where_the_gate_no_longer_stops():
    assert (kmp.TOF_RANGE_M[0], kmp.MIN_CLEAR_TOF_M) == v2.NEAR_FIELD_M


def part(start, along, long=0.05):
    start, along = np.asarray(start, float), np.asarray(along, float) / np.linalg.norm(along)
    return start, start + long * along, along, 0.004


@pytest.mark.parametrize(
    "next_one, off",
    [
        ((TARGET + [0, 0, 0.025], [0, np.sin(0.4), np.cos(0.4)]), 0.0),  # bends, but not towards the jaws
        ((TARGET + [0, 0, 0.025], [np.sin(0.4), 0, np.cos(0.4)]), np.degrees(0.4)),
        ((TARGET + [0, 0, 0.060], [np.sin(0.4), 0, np.cos(0.4)]), 0.0),  # too far along to be found instead
    ],
)
def test_the_jaws_are_square_to_every_cylinder_the_camera_may_find(next_one, off):
    here = part(TARGET - [0, 0, 0.025], [0, 0, 1.0])
    way = a_way(parts=[here, part(*next_one)], closing=np.array([1.0, 0, 0]))
    assert way.off_square_nearby(np.eye(3)) == pytest.approx(off, abs=1e-6)
    assert (off > pfs.SQUARE_DEG) == (way.off_square_nearby(np.eye(3)) > pfs.SQUARE_DEG)


def test_a_direction_is_kept_only_if_no_refusal_of_this_version_meets_it(monkeypatch):
    fit = [np.eye(3), DOWN, UP @ np.diag([-1.0, -1.0, 1.0])]
    monkeypatch.setattr(pfs.Way, "cuts", lambda self: (list(fit), {"tool at the cut": 7}))
    way = a_way()
    way.sensor_under_the_piece = lambda rotation: rotation is fit[0]
    way.off_square_nearby = lambda rotation: 20.0 if rotation is fit[1] else 3.0
    kept, why = way.cuts()
    assert len(kept) == 1 and kept[0] is fit[2]
    assert [one is other for one, other in zip(way.passed_over, fit[:2], strict=True)] == [True, True]
    assert why == {
        "tool at the cut": 7,
        "a range sensor under the piece": 1,
        "not square to a neighbouring piece": 1,
    }


def test_a_way_on_which_the_arm_would_be_home_late_is_passed_over(monkeypatch):
    turns = [kmp.quat_wxyz_to_R(np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)])) for a in (0.1, 0.3, 0.6)]
    offered = []

    def first_version(self, q_start, cuts, paths=pfs.PATHS):
        offered.append(len(cuts))
        quat = [float(v) for v in kmp.R_to_quat_wxyz(cuts[0])]
        return {"quat_wxyz": quat, "standoff_m": 0.06}, {"room on the way": 1}

    monkeypatch.setattr(pfs.Way, "plan", first_version)
    way = a_way(robot=SimpleNamespace(kin=SimpleNamespace(tool_pose=lambda q: (TARGET, np.eye(3)))))
    late = [None, None, 171]
    way.pictures = lambda q, plan: late[len(offered) - 1]
    plan, why = way.plan(np.zeros(6), [turns[2], turns[0], turns[1]])
    assert offered == [3, 2, 1], "the least turn first, and never one that was passed over"
    assert (
        plan["pictures_foretold"] == 171
        and pfs.turn_deg(kmp.quat_wxyz_to_R(np.array(plan["quat_wxyz"])), turns[2]) < 1e-3
    )
    assert why == {"room on the way": 3, "home late": 2}
    late[:] = [None, None, None]
    offered.clear()
    assert way.plan(np.zeros(6), turns)[0] is None


def test_the_reason_that_counts_is_the_one_that_stopped_the_direction_that_got_furthest():
    assert v2.furthest({}) == "no direction"
    assert v2.furthest({"tool at the cut": 9, "a range sensor under the piece": 2}) == "a range sensor under the piece"
    assert v2.furthest({"no start": 5, "not square to a neighbouring piece": 40}) == "no start"
    assert v2.furthest({"room on the way": 4, "cut in rehearsal": 1, "home late": 1}) == "home late"
    # Whatever the first version knows, this one knows in the same order.
    first = ("range at the cut", "tool at the cut", "jaws at the cut", "no start", "reach at the cut", "at the cut")
    first += ("on the way", "on the way back", "in rehearsal")
    assert [one for one in v2.STAGES if one in first] == list(first)
    for one, other in zip(first, first[1:]):
        assert v2.furthest({one: 3, other: 1}) == pfs.furthest({one: 3, other: 1}) == other


def test_a_run_begins_where_the_repaired_recorder_begins():
    # A bar of wood 9 pixels wide at 0.3 m, nothing behind it. The map's point lies beside the bar's left edge.
    depth = np.zeros((kmp.IMAGE_H, kmp.IMAGE_W), np.float32)
    depth[:, 236:245] = 0.30
    beside = np.linalg.inv(kmp.K_CAM) @ [233.0, 160.0, 1.0] * 0.30
    way = a_way(axis=np.array([0, 1.0, 0]), tracker=v2.tracker_numbers())
    way.camera = lambda q, shift=0.0: (np.zeros(3), np.eye(3))
    way.depth = lambda q, shift=0.0: depth
    way.target = beside
    found = way.seen(np.zeros(6), np.zeros(3))
    pixel = np.rint((kmp.K_CAM @ found["point"])[:2] / found["point"][2]).astype(int)
    drawn = np.where(depth > 0, depth, v2.NOTHING_M)
    assert not start_pose.tracker_begins(drawn, (236, 160), way.tracker), "the edge: the tracker's window holds both"
    assert start_pose.tracker_begins(drawn, tuple(pixel), way.tracker)
    assert 238 <= pixel[0] <= 242 and found["point"][2] == pytest.approx(0.30)
    # Nothing near the map's point: there is no run.
    way.target = beside + [0.5, 0, 0]
    assert way.seen(np.zeros(6), np.zeros(3)) is None


def test_another_yaw_turns_the_orchard_for_this_way_only(monkeypatch):
    seen = []

    def first_version(self, kmp_, *rest):
        seen.append(kmp_.placement_from_component(np.array([1.0, 2.0, 0.5])))

    monkeypatch.setattr(pfs.Way, "__init__", first_version)
    monkeypatch.setattr(v2.sms, "segments", lambda *_: [])
    stub = SimpleNamespace(pieces={}, shoot="", turn=np.eye(3), move=np.zeros(3))
    monkeypatch.setattr(v2.Way, "__getattr__", lambda self, name: getattr(stub, name), raising=False)
    placed = kmp.placement_from_component
    v2.Way(kmp)
    monkeypatch.setattr(v2, "YAW_DEG", 120.0)
    v2.Way(kmp)
    assert kmp.placement_from_component is placed
    for (move, turn), yaw in zip(seen, (kmp.ORCHARD_YAW_DEG, 120.0)):
        assert np.allclose(turn, kmp.yaw_R(yaw)) and np.allclose(move + turn @ [1.0, 2.0, 0.5], kmp.TARGET_W)


def test_without_the_refusals_it_is_the_first_versions_plan_from_the_repaired_point():
    assert v2.FirstRules.cuts is pfs.Way.cuts and v2.FirstRules.plan is pfs.Way.plan
    assert v2.FirstRules.start_and_plan is pfs.Way.start_and_plan, "nothing is passed over, so nothing to go back to"
    assert v2.FirstRules.go is v2.Way.go and v2.FirstRules.seen is v2.Way.seen
    assert v2.FirstRules.go is not pfs.Way.go


def test_the_lot_takes_one_spur_of_every_shoot_and_is_the_same_every_time(monkeypatch):
    import preview_chosen_starts

    pieces = {f"tree0_{k}": (f"tree0_{k - k % 4}", []) for k in range(40)}
    monkeypatch.setattr(preview_chosen_starts, "study", lambda: [{"target": f"tree0_{k}"} for k in range(0, 22)])
    monkeypatch.setattr(v2.view, "pool", lambda group, some: {f"tree0_{k}": None for k in range(20, 40, 3)})
    picked = v2.one_of_every_shoot(pieces)
    assert picked == v2.one_of_every_shoot(pieces)
    assert sorted(pieces[key][0] for key in picked) == sorted({f"tree0_{k}" for k in range(0, 40, 4)})
    offered = {f"tree0_{k}" for k in (*range(22), *range(20, 40, 3))}
    assert set(picked) <= offered
    assert len({int(key.split("_")[1]) % 4 for key in picked}) > 1, "not always the first of a shoot"


@pytest.mark.parametrize("first_try, second_try", [(True, None), (False, True), (False, False)])
def test_a_direction_that_was_passed_over_is_taken_only_if_no_other_gives_a_way(monkeypatch, first_try, second_try):
    asked = []

    def first_version(self, cuts):
        asked.append(cuts)
        found = first_try if len(asked) == 1 else second_try
        return (
            ([0.0] * 6, {"turn_deg": 1.0}, {"standoff_m": 0.06}, {"no start": 1})
            if found
            else (None, None, None, {"no start": 2})
        )

    monkeypatch.setattr(pfs.Way, "start_and_plan", first_version)
    way = a_way(passed_over=["passed over"])
    q, turned, plan, why = way.start_and_plan(["kept"])
    assert asked == ([["kept"]] if first_try else [["kept"], ["passed over"]])
    assert (plan is not None) == bool(first_try or second_try)
    assert bool(plan and plan.get("a_refusal_set_aside")) == bool(not first_try and second_try)
    assert why == {"no start": 1 if first_try else 3 if second_try else 4}
    # Nothing was passed over: there is nothing to go back to.
    asked.clear()
    way.passed_over = []
    assert first_try or (way.start_and_plan(["kept"])[2] is None and len(asked) == 1)


def test_what_physics_is_given_is_the_way_from_the_repaired_point_in_the_simulators_world():
    where, facing = np.array([0.1, 0.2, 0.9]), kmp.quat_wxyz_to_R(np.array([np.cos(0.2), np.sin(0.2), 0, 0]))
    shifts = []

    def seen(q, shift):
        shifts.append(tuple(shift))
        if len(shifts) == 2:
            return None  # the first picture shows no wood near the map's point
        along = [0, 1.0, 0] if len(shifts) != 4 else [np.sin(0.5), np.cos(0.5), 0]  # once the wood runs another way
        return {"point": np.array([0.01, -0.02, 0.3]), "axis": np.asarray(along), "radius_m": 0.004}

    way = SimpleNamespace(seen=seen, camera=lambda q: (where, facing), axis=facing @ [0, 1.0, 0])
    good = {"on": "right", "off_the_map_deg": 2.0, "square_deg": 3.0, "end": "there and back"}
    plan = {"quat_wxyz": [1.0, 0, 0, 0], "standoff_m": 0.06, "pictures_foretold": 170}
    row = {"target": "tree0_7", "open": {"joints_rad": [0.1] * 6, "plan": plan, "draws": [good] * 8}}
    none = {"target": "tree0_9", "open": {"plan": None, "no": {"no start": 3}}}
    sent = v2.ways_to_send([none, row], lambda key: way, draws=[0, 1], trials=2)
    assert [one["start"] for one in sent] == ["rehearsal0", "rehearsal1", "draw0", "draw1"]
    assert {one["target"] for one in sent} == {"tree0_7"}
    errors = [*pfs.rehearsals("tree0_7")[:2], *v2.view.errors("tree0_7")[:2]]
    assert np.allclose([one["map_error_m"] for one in sent], np.round(errors, 5)) and np.allclose(
        shifts, np.round(errors, 5)
    )
    assert sent[1]["refused"] == "no seed" and sent[3]["refused"].endswith("degrees off the map")
    for one in (sent[0], sent[2]):
        assert one["joints_rad"] == [0.1] * 6 and one["quat_wxyz"] == plan["quat_wxyz"] and one["standoff_m"] == 0.06
        # The camera where the arm really stands, and the point where the picture shows it.
        assert np.allclose(one["seed_w_m"], where + facing @ [0.01, -0.02, 0.3], atol=1e-6)
    assert [one["geometry"] for one in sent] == ["cut"] * 4


def test_a_spur_without_a_way_or_with_a_failed_trial_counts_as_not_cut(tmp_path, capsys):
    import json

    def plans(ways):
        rows = [
            {"target": f"tree0_{k}", "shoot": f"tree0_{k // 2 * 2}", "open": {"plan": way}}
            for k, way in enumerate(ways)
        ]
        return {"rows": rows}

    def runs(target, trials, draws, geometry="cut"):
        # A trial is a map error of the plan's own rehearsals, which all ended in a cut on the map.
        rows = [{"start": f"rehearsal{k}", "ends": end, "geometry": "cut"} for k, end in enumerate(trials)]
        rows += [{"start": f"draw{k}", "ends": end, "geometry": geometry} for k, end in enumerate(draws)]
        return [{"target": target, **row} for row in rows]

    way, aside = {"standoff_m": 0.06}, {"standoff_m": 0.06, "a_refusal_set_aside": True}
    first = runs("tree0_0", ["cut", "stopped"], ["cut"] * 4) + runs(
        "tree0_1", ["cut", "cut"], ["cut", "cut", "wrong", "cut"]
    )
    second = runs("tree0_0", ["cut", "cut"], ["cut"] * 4) + runs(
        "tree0_1", ["cut", "cut"], ["cut"] * 4, geometry="touched"
    )
    second += runs("tree0_2", ["cut"], ["cut"] * 4)  # one trial was refused: not both are cuts
    files = {}
    for name, content in {
        "p1": plans([way, way, None, None]),
        "p2": plans([way, way, aside, None]),
        "s1": {"rows": first},
        "s2": {"rows": second},
    }.items():
        files[name] = tmp_path / f"{name}.json"
        files[name].write_text(json.dumps(content))
    argv = ["compare", "--plans", str(files["p1"]), str(files["p2"]), "--sums", str(files["s1"]), str(files["s2"])]
    assert v2.main([*argv, "--output", str(tmp_path / "both.json")]) == 0
    capsys.readouterr()
    both = json.loads((tmp_path / "both.json").read_text())
    assert (both["spurs"], both["shoots"]) == (4, 2)
    assert both["first"]["ways"] == 2 and both["first"]["passed_the_trial"] == 1
    assert both["first"]["failed_the_trial"] == {"cut and stopped": 1}
    assert both["second"]["ways"] == 3 and both["second"]["a_refusal_set_aside"] == 1
    assert both["second"]["passed_the_trial"] == 2 and both["second"]["failed_the_trial"] == {"cut": 1}
    # Shoot tree0_0: first (0 + 3/4) / 2, second (1 + 0) / 2, as geometry says those cuts touched. Shoot tree0_2: 0.
    assert both["first"]["cut"]["mean"] == pytest.approx(0.1875) and both["second"]["cut"]["mean"] == pytest.approx(
        0.25
    )
    assert both["second_minus_first"]["mean"] == pytest.approx(0.0625)
    assert both["only_second"] == ["tree0_0"] and both["only_first"] == [] and both["passed_in_both"] == 1
    assert both["second"]["draws_of_those_that_passed"] == {"cut": 4, "touched": 4}


def test_a_list_is_planned_only_on_the_side_it_was_drawn_for(tmp_path):
    import json

    listed = tmp_path / "register.json"
    listed.write_text(json.dumps({"orchard_yaw_deg": 120.0, "targets": ["tree0_1"]}))
    argv = ["run", "--targets", str(listed), "--export", "x.npz", "--ground", "y.npz", "--output", str(tmp_path / "o")]
    for yaw in ([], ["--yaw", "150"]):
        with pytest.raises(SystemExit, match="turned by 120.0 degrees"):
            v2.main([*yaw, *argv])
    assert v2.YAW_DEG is None, "a command leaves the module as it found it"
