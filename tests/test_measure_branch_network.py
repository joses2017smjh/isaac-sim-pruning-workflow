"""The scoring of the sibling project's branch network on wrist previews. The network itself is not needed here."""

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CAMERA = np.array([[320.0, 0.0, 240.0], [0.0, 320.0, 160.0], [0.0, 0.0, 1.0]])


@pytest.fixture(scope="module")
def tool():
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        yield importlib.import_module("measure_branch_network")
    finally:
        sys.path.remove(str(ROOT / "tools"))


def part(tool, start, end, kind=None, radius=0.005):
    points = np.linspace(start, end, 5)
    axis = np.subtract(end, start) / np.linalg.norm(np.subtract(end, start))
    return {"class": tool.SPUR if kind is None else kind, "points": points, "radius": np.full(5, radius), "axis": axis}


def truth():
    return {
        "centre": np.array([0.0, 0.0, 0.4]),
        "axis": np.array([0.0, 1.0, 0.0]),
        "radius": 0.006,
        "seed_xy": np.array([240.0, 160.0]),
    }


def measured(tool, parts, usual=(240.0, 160.0)):
    return tool.measure(parts, truth(), CAMERA, np.full((320, 480), 0.4), np.array(usual))


def test_a_spur_in_the_right_place_is_found_and_hit(tool):
    out = measured(tool, [part(tool, [0.001, -0.03, 0.4], [0.001, 0.03, 0.4])])
    assert out["nearest"]["found"] and out["nearest"]["found_and_square"] and out["nearest"]["found_and_called_spur"]
    assert out["nearest"]["axis_to_centre_m"] == pytest.approx(0.001)
    assert out["nearest"]["radius_error_m"] == pytest.approx(-0.001)
    assert out["picked"]["hit"] and out["picked"]["seed_error_px"] == pytest.approx(0.8)
    assert out["picked"]["position_error_m"] == pytest.approx(0.001)


def test_found_with_the_truth_is_not_a_hit_without_it(tool):
    # A long part runs through the spur's centre, and its middle is 60 mm further on.
    long = part(tool, [0.0, -0.01, 0.4], [0.0, 0.13, 0.4])
    out = measured(tool, [long])
    assert out["nearest"]["found"] and not out["picked"]["hit"]
    # Another spur is nearer to where the target usually is, so that one is picked.
    out = measured(
        tool, [part(tool, [0.0, -0.03, 0.4], [0.0, 0.03, 0.4]), part(tool, [0.05, 0, 0.4], [0.06, 0, 0.4])], (284, 160)
    )
    assert out["nearest"]["found"] and out["picked"]["seed_error_px"] == pytest.approx(44.0)


def test_the_trunk_is_not_a_spur_and_the_wrong_name_or_angle_shows(tool):
    here = ([0.0, -0.03, 0.4], [0.0, 0.03, 0.4])
    assert "nearest" not in measured(tool, [part(tool, *here, kind=tool.TRUNK)])
    out = measured(tool, [part(tool, *here, kind=2)])
    assert out["nearest"]["found"] and not out["nearest"]["found_and_called_spur"] and "picked" not in out
    out = measured(tool, [part(tool, [-0.03, -0.03, 0.4], [0.03, 0.03, 0.4])])
    assert out["nearest"]["angle_deg"] == pytest.approx(45.0) and not out["nearest"]["found_and_square"]
    assert tool.angle([0, 1, 0], [0, -1, 0]) == pytest.approx(0.0)


def test_the_depth_the_training_camera_would_have(tool):
    depth = np.array([[0.4]])
    assert tool.fed_depth(depth, "none", 1.0, 320.0) is None
    assert tool.fed_depth(depth, "true", 0.5, 320.0) is depth
    # A spur has the same width in pixels: diameter * 320 * scale / 0.4 there and diameter * 1493.33 / z here.
    for scale in (0.5, 1.0, 2.0):
        z = tool.fed_depth(depth, "as_trained", scale, 320.0)[0, 0]
        assert tool.TRAINING_FOCAL_PX / z == pytest.approx(320.0 * scale / 0.4)


def rows(tool, found, hits, scale=1.0, depth="true"):
    return [
        {
            "run": f"b/run_{index}", "spur": f"s{index}", "scale": scale, "depth": depth,
            "baselines": {"usual_pixel": False, "nearest_surface": index == 0},
            "nearest": {
                "axis_to_centre_m": 0.004 if yes else 0.02, "found": yes, "found_and_square": False,
                "found_and_called_spur": yes, "angle_deg": 20.0, "radius_error_m": 0.001,
            },
            "picked": {"hit": index < hits, "seed_error_px": 5.0, "position_error_m": 0.01, "angle_deg": 20.0,
                       "radius_error_m": 0.0},
        }
        for index, yes in enumerate(found)
    ]  # fmt: skip


def test_the_choice_and_its_ties(tool):
    some = rows(tool, [1, 0, 0], 0) + rows(tool, [1, 1, 0], 0, 2.0) + rows(tool, [1, 1, 0], 1, 0.5, "none")
    assert (tool.choose(some)["scale"], tool.choose(some)["depth"]) == (0.5, "none")  # as many found, one more hit
    tie = rows(tool, [1], 0, 2.0) + rows(tool, [1], 0, 1.0, "as_trained") + rows(tool, [1], 0, 1.0, "true")
    assert (tool.choose(tie)["scale"], tool.choose(tie)["depth"]) == (1.0, "true")


def test_a_spur_counts_when_more_than_half_of_its_previews_do(tool):
    some = rows(tool, [1, 1, 0, 0], 0)
    for row, spur in zip(some, "aabb", strict=True):
        row["spur"] = spur
    some[1]["nearest"]["found"] = False
    assert tool.per_spur(some, "nearest", "found") == ([], 2)
    del some[1]["nearest"]
    assert tool.per_spur(some, "nearest", "found") == ([], 2)


def test_the_verdict(tool):
    some = rows(tool, [1, 0, 0, 0, 0], 1) + rows(tool, [1, 1, 1, 0, 0], 4, 2.0, "none")
    out = tool.judge(some, {"scale": 2.0, "depth": "none"})
    assert out["D1_unchanged_misses_the_closed_loop_bar"] and out["D2_chosen_finds_more_than_unchanged"]
    assert out["chosen_meets_the_closed_loop_bar"] and out["chosen"]["found"] == ["s0", "s1", "s2"]
    assert out["unchanged"]["baseline_hits"] == {"usual_pixel": [], "nearest_surface": ["s0"]}
    assert out["unchanged"]["of_the_found"] == {
        "axis_to_centre_m": 0.004, "spurs": 1, "angle_deg": 20.0, "radius_error_m": 0.001,
    }  # fmt: skip
    same = tool.judge(some, {"scale": 1.0, "depth": "true"})
    assert not same["D2_chosen_finds_more_than_unchanged"]


def test_parts_that_do_not_belong_together_are_refused(tool, tmp_path):
    def write(name, **change):
        document = {"network": {"sha256": "a"}, "half": "development", "rows": rows(tool, [1], 0), **change}
        (tmp_path / name).write_text(json.dumps(document))
        return tmp_path / name

    first = write("one.json")
    assert len(tool.joined([first])[1]) == 1
    for other in ({}, {"network": {"sha256": "b"}}, {"half": "held_out"}):
        with pytest.raises(ValueError):
            tool.joined([first, write("two.json", **other)])
    with pytest.raises(SystemExit):
        tool.main(["choose", str(write("held.json", half="held_out")), "--output", str(tmp_path / "out.json")])
    with pytest.raises(SystemExit):  # the held-back half cannot be run without the choice
        tool.main(["run", "--half", "held_out", "--network-src", "x", "--checkpoint", "y", "--output", "z"])


def test_a_turned_picture_is_seen_upright_and_the_answer_is_turned_back(tool):
    seen = []

    class Infer:
        @staticmethod
        def predict(model, picture, given, *_, **__):
            seen.append((picture, given))
            wood = given < 1.0  # what is near is a spur
            return {"prob": np.stack([~wood, 0 * wood, 0 * wood, 0 * wood, wood]).astype(np.float32)}

    class Assemble:
        @staticmethod
        def assemble(labels, depth, camera, conf, cfg):
            return type("Graph", (), {"parts": {}})()

    network = tool.Network.__new__(tool.Network)
    network.infer, network.assemble, network.model, network.config, network.turn = Infer, Assemble, None, None, True
    depth = np.full((4, 6), 2.0, np.float32)
    depth[0, 1] = 0.4
    rgb = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
    _, labels = network.parts(rgb, depth, CAMERA, 1.0, "true")
    picture, given = seen[0]
    assert given[3, 4] == np.float32(0.4) and (picture[3, 4] == rgb[0, 1]).all()
    assert labels[0, 1] == tool.SPUR and (labels > 0).sum() == 1


def test_the_held_back_half_is_not_given_turned_pictures(tool, tmp_path):
    chosen = tmp_path / "chosen.json"
    chosen.write_text("{}")
    asked = ["run", "--half", "held_out", "--network-src", "x", "--checkpoint", "y", "--chosen", str(chosen)]
    with pytest.raises(SystemExit):
        tool.main([*asked, "--turn", "--output", str(tmp_path / "out.json")])
