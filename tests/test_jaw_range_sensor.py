"""The simulated jaw-range sensor on hand-built scenes: the caster, the reading, the moving spur, the export split."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from isaaclab_pruning.perception import jaw_self_mask as jsm
from isaaclab_pruning.sensors import jaw_beam_grid as jbg
from isaaclab_pruning.sensors import jaw_range_sensor as jrs
from isaaclab_pruning.task import jaw_reading

TOOLS = Path(__file__).resolve().parents[1] / "tools"
IDENTITY = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
GAP_M = jsm.JAW_OPEN_GAP_M
RADIUS_M = 0.005


def _quad(a, b, c, d):
    return np.array([a, b, c, d], float), np.array([[0, 1, 2], [0, 2, 3]])


# Jaw frame = world. The target is a sheet across the gap at the jaw tips; a twig sits 4 mm off centre at the root.
TARGET = _quad([0, -0.02, 0.075], [0, 0.02, 0.075], [0, 0.02, 0.09], [0, -0.02, 0.09])
TWIG = _quad([0.004, 0.006, 0.055], [0.004, 0.01, 0.055], [0.004, 0.01, 0.065], [0.004, 0.006, 0.065])


def _sensor(static=TWIG, target=TARGET, **kwargs):
    return jrs.JawRangeSensor(jrs.TriangleSoup(*static), jrs.TriangleSoup(*target), 0.0, RADIUS_M, **kwargs)


def _box(centre, half):
    """A closed box as twelve triangles."""
    c, h = np.asarray(centre, float), np.asarray(half, float)
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * h + c
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return corners, np.array([[q[0], q[1], q[2]] for q in quads] + [[q[0], q[2], q[3]] for q in quads])


def test_first_hit_is_the_nearest_triangle_within_the_segment():
    soup = jrs.TriangleSoup(*_quad([0.01, -1, -1], [0.01, 1, -1], [0.01, 1, 1], [0.01, -1, 1]))
    origins = np.array([[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.0, 2.0, 0.0], [0.02, 0.0, 0.0]])
    hits = soup.first_hit(origins, [1.0, 0.0, 0.0], 0.032)
    assert hits[:2] == pytest.approx([0.01, 0.01]) and np.isinf(hits[2]) and np.isinf(hits[3])
    # The far side of the same sheet counts too, and a segment that ends before the sheet sees nothing.
    assert soup.first_hit([[0.02, 0.0, 0.0]], [-1.0, 0.0, 0.0], 0.032) == pytest.approx([0.01])
    assert np.isinf(soup.first_hit([[0.0, 0.0, 0.0]], [1.0, 0.0, 0.0], 0.01)).all()  # the far end is excluded
    assert np.isinf(jrs.TriangleSoup(np.zeros((0, 3)), np.zeros((0, 3), int)).first_hit(origins, [1, 0, 0], 1)).all()


def test_the_reading_matches_the_offline_cast_on_the_same_scene():
    gap_mm, pairs = _sensor().read_mm(IDENTITY, 0.0)
    assert gap_mm == 32.0 and len(pairs) == jbg.BEAM_COUNT and pairs[0] == [-1.0, -1.0]
    # The target sheet is in the plane x = 0: every tip-row beam meets it in the middle of the 32 mm gap.
    assert pairs[6] == pairs[7] == pairs[8] == [16.0, 16.0]
    # The twig sits at x = +4 mm: 20 mm from the first jaw face and 12 mm from the second.
    assert pairs[2] == [20.0, 12.0]

    sys.path.insert(0, str(TOOLS))
    spec = importlib.util.spec_from_file_location("cast_jaw_beams", TOOLS / "cast_jaw_beams.py")
    cast = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cast)
    scene = cast.study.Scene([("tree0_BRANCH", *TWIG), ("TARGET", *TARGET)], index_cls=cast.kmp.NumpyMeshIndex)
    rig = cast.study.Rig(IDENTITY, 0.0, np.zeros(3), np.eye(3))
    assert cast.read_ranges(rig, GAP_M, scene) == pairs
    back = [0.0, 0.0, -0.02, 1.0, 0.0, 0.0, 0.0]
    assert cast.read_ranges(rig.shifted([0, 0, -0.02]), GAP_M, scene) == _sensor().read_mm(back, 0.0)[1]


def test_the_published_reading_is_the_tenth_of_a_millimetre_value_in_metres():
    sensor = _sensor(static=_quad([0.00437, -1, 0], [0.00437, 1, 0], [0.00437, 1, 0.2], [0.00437, -1, 0.2]))
    reading = sensor.read(IDENTITY, 0.0)
    assert reading.gap_m == 0.032 and len(reading.near_m) == len(reading.far_m) == jbg.BEAM_COUNT
    # 16 + 4.37 = 20.37 mm from the first face: reported as 20.4 mm; 11.63 from the second: 11.6 mm.
    assert reading.near_m[0] == 20.4 / 1000.0 and reading.far_m[0] == 11.6 / 1000.0
    assert reading.as_dict() == {"gap_m": 0.032, "near_m": list(reading.near_m), "far_m": list(reading.far_m)}
    empty = _sensor(static=(np.zeros((0, 3)), np.zeros((0, 3), int)), target=_box([0, 0, 1.0], [0.004] * 3))
    clear = empty.read(IDENTITY, 0.0)
    assert set(clear.near_m) == set(clear.far_m) == {jrs.NO_RETURN_M} == {jaw_reading.NO_RETURN_M}
    assert jrs.quantise_mm(float("inf"), 0.032) == -1.0 and jrs.quantise_mm(0.032, 0.032) == -1.0


def test_a_centred_spur_is_accepted_by_the_gate_rule_and_an_off_centre_one_is_not():
    half = [RADIUS_M, 0.03, 0.03]
    centred = _sensor(static=(np.zeros((0, 3)), np.zeros((0, 3), int)), target=_box([0, 0, jsm.JAW_HEIGHT_M], half))
    reading = centred.read(IDENTITY, 0.0)
    ranges = jaw_reading.JawRanges(reading.gap_m, reading.near_m, reading.far_m)
    assert jaw_reading.usable(ranges)
    assert jaw_reading.read(ranges, RADIUS_M, jaw_reading.JawReadingConfig()) == {
        "accept": True,
        "spur_beams": jbg.BEAM_COUNT,
        "foreign_beams": 0,
    }
    assert reading.near_m[4] == reading.far_m[4] == 0.011  # (32 - 10) / 2 mm either side
    shifted = _sensor(
        static=(np.zeros((0, 3)), np.zeros((0, 3), int)), target=_box([0.009, 0, jsm.JAW_HEIGHT_M], half)
    ).read(IDENTITY, 0.0)
    off = jaw_reading.JawRanges(shifted.gap_m, shifted.near_m, shifted.far_m)
    assert not jaw_reading.accepts(off, RADIUS_M, jaw_reading.JawReadingConfig())


def test_the_gap_follows_the_drawn_jaw_closure():
    sensor = _sensor()
    assert sensor.read_mm(IDENTITY, 0.0)[0] == 32.0
    assert sensor.read_mm(IDENTITY, 1.0)[0] == 10.0  # twice the 5 mm radius
    assert sensor.read(IDENTITY, 0.5).gap_m == jrs.expected_gap_m(0.5, RADIUS_M) == 0.021
    # With the jaws at 10 mm the twig, 4 mm off centre, is 1 mm inside the second face.
    assert sensor.read_mm(IDENTITY, 1.0)[1][2] == [9.0, 1.0]


def test_the_spur_follows_the_simulated_piece():
    start = [0.0, 0.0, 0.08, 1.0, 0.0, 0.0, 0.0]
    sensor = _sensor(target_start_pose_wxyz=start)
    still = sensor.read_mm(IDENTITY, 0.0)[1]
    assert sensor.read_mm(IDENTITY, 0.0, start)[1] == still
    assert still[6] == [16.0, 16.0]
    # The piece moves 3 mm along the closing axis: the sheet is now 19 mm from the first face.
    assert sensor.read_mm(IDENTITY, 0.0, [0.003, 0.0, 0.08, 1.0, 0.0, 0.0, 0.0])[1][6] == [19.0, 13.0]
    # It falls away: the tip row is clear, and the twig is still there.
    fallen = sensor.read_mm(IDENTITY, 0.0, [0.0, 0.0, -0.5, 1.0, 0.0, 0.0, 0.0])[1]
    assert fallen[6] == fallen[7] == fallen[8] == [-1.0, -1.0] and fallen[2] == [20.0, 12.0]
    # A quarter turn about the tool axis lays the sheet along the gap: the beams run in its plane and miss it.
    s = math.sqrt(0.5)
    turned = sensor.read_mm(IDENTITY, 0.0, [0.0, 0.0, 0.08, s, 0.0, 0.0, s])[1]
    assert turned[6] == turned[8] == [-1.0, -1.0]
    # Without a starting pose the spur never moves.
    assert _sensor().read_mm(IDENTITY, 0.0, [0.0, 0.0, -0.5, 1.0, 0.0, 0.0, 0.0])[1] == still


def test_from_export_places_the_orchard_and_splits_the_selected_spur():
    # Two spurs in one mesh, written in the export's frame; the orchard is turned 90 degrees and moved.
    spur_a = _quad([0, -0.02, 0.075], [0, 0.02, 0.075], [0, 0.02, 0.09], [0, -0.02, 0.09])
    spur_b = _quad([0.004, 0.006, 0.055], [0.004, 0.01, 0.055], [0.004, 0.01, 0.065], [0.004, 0.006, 0.065])
    vertices = np.concatenate((spur_a[0], spur_b[0]))
    triangles = np.concatenate((spur_a[1], spur_b[1] + 4))
    ground = _quad([-1, -1, 0.3], [1, -1, 0.3], [1, 1, 0.3], [-1, 1, 0.3])
    kwargs = dict(
        translation_w_m=[1.0, 2.0, 0.5],
        yaw_degrees=90.0,
        target_tree_index=0,
        target_vertex_ids=[0, 1, 2, 3],
        roll_rad=0.0,
        radius_m=RADIUS_M,
    )
    names = ["tree0:/root/tree0_SPUR/mesh", "tree1:/root/tree1_SPUR/mesh", "environment:/root/post0/mesh"]
    far = _quad([5, 5, 5], [6, 5, 5], [6, 6, 5], [5, 6, 5])
    sensor = jrs.JawRangeSensor.from_export(
        names, [vertices, far[0], far[0]], [triangles, far[1], far[1]], ground=ground, **kwargs
    )
    assert len(sensor.target) == 2 and len(sensor.static) == 2 + 2 + 2 + 2
    # A tool turned with the orchard reads what the identity pose reads in the export's frame.
    s = math.sqrt(0.5)
    pose = [1.0, 2.0, 0.5, s, 0.0, 0.0, s]
    pairs = sensor.read_mm(pose, 0.0)[1]
    assert pairs[6] == pairs[7] == pairs[8] == [16.0, 16.0] and pairs[2] == [20.0, 12.0]
    assert jrs.mesh_label(names[0]) == "tree0_SPUR" and jrs.mesh_label("environment:/root/post2/mesh") == "post2"
    with pytest.raises(ValueError, match="no tree1_SPUR"):
        jrs.JawRangeSensor.from_export(names[:1], [vertices], [triangles], **{**kwargs, "target_tree_index": 1})
    with pytest.raises(ValueError, match="no triangles"):
        jrs.JawRangeSensor.from_export(names[:1], [vertices], [triangles], **{**kwargs, "target_vertex_ids": [0]})


def test_bad_inputs_are_refused():
    with pytest.raises(ValueError, match="does not exist"):
        jrs.TriangleSoup(np.zeros((2, 3)), [[0, 1, 2]])
    with pytest.raises(ValueError, match="finite"):
        jrs.TriangleSoup([[0, 0, np.nan], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    with pytest.raises(ValueError, match="TriangleSoup"):
        jrs.JawRangeSensor(TWIG, TARGET, 0.0, RADIUS_M)
    with pytest.raises(ValueError, match="radius"):
        jrs.JawRangeSensor(jrs.TriangleSoup(*TWIG), jrs.TriangleSoup(*TARGET), 0.0, 0.0)
    with pytest.raises(ValueError, match="seven finite"):
        _sensor(target_start_pose_wxyz=[0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        _sensor().read_mm([0.0, 0.0, 0.0, 1.0, 0.0, 0.0], 0.0)


def test_the_check_tool_never_shares_a_sensor_between_captures_that_differ_in_roll_or_radius(monkeypatch):
    """The first full comparison shared one sensor per placed scene and read 400 wrong answers into the sensor.

    The offline cast takes the jaw's roll and the spur's radius with every cast; the sensor is built with them."""
    monkeypatch.syspath_prepend(str(TOOLS))
    spec = importlib.util.spec_from_file_location("check_jaw_range_sensor", TOOLS / "check_jaw_range_sensor.py")
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)

    def report(roll, radius=0.005):
        return {
            "blender_scene": {
                "translation_w_m": [0.25, 0.63, 0.7],
                "yaw_degrees": 0.0,
                "target_tree_index": 1,
                "visual_proxy_roll_rad": roll,
                "target": {"radius_m": radius, "source_component": {"source_vertex_indices": [3, 4, 5]}},
            }
        }

    same_scene = check.cjb.scene_key(report(0.7)) == check.cjb.scene_key(report(-0.5))
    assert same_scene, "the offline tool's scene key does not include the roll"
    assert check.sensor_key(report(0.7)) != check.sensor_key(report(-0.5))
    assert check.sensor_key(report(0.7)) != check.sensor_key(report(0.7, 0.0050000001))
    assert check.sensor_key(report(0.7)) == check.sensor_key(report(0.7))
