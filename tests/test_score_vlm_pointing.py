"""What counts as pointing at the right wood, on a small made-up picture."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "source/isaaclab_pruning"), str(ROOT / "tools")]
pytest.importorskip("cv2")


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("score_vlm_pointing", ROOT / "tools/score_vlm_pointing.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def picture(tool):
    """100 by 60: a branch across the middle, one shoot left of it and higher, one right of the middle and lower."""
    on = np.full((60, 100), -1)
    on[28:34, 5:95] = 0
    on[8:27, 20:23] = 1
    on[36:55, 60:63] = 2
    return np.where(on < 0, tool.OTHER, np.where(on == 0, tool.THICK, tool.THIN)), on


def say(x, y, width=100, height=60):
    return f'```json\n[{{"point_2d": [{round(1000 * x / width)}, {round(1000 * y / height)}], "label": "wood"}}]\n```'


def test_an_answer_is_read_on_the_scale_of_a_thousand(tool):
    assert tool.place(say(30, 15), 480, 320) == pytest.approx([144.0, 80.0])
    assert tool.place("I see a tree.", 480, 320) is None
    assert tool.place('[{"point_2d": [1200, 10]}]', 480, 320) is None


def test_each_question_has_its_own_right_wood(tool, picture):
    found = tool.judge(*picture, {"middle": say(61, 45), "left": say(21, 15), "thick": say(50, 30)})
    assert found["shoots"] == 2
    assert all(found["questions"][name]["right"] and found["questions"][name]["wood"] for name in tool.QUESTIONS)
    assert [found["questions"][name]["thin"] for name in tool.QUESTIONS] == [True, True, False]
    swapped = tool.judge(*picture, {"middle": say(21, 15), "left": say(61, 45), "thick": say(21, 12)})
    assert not any(swapped["questions"][name]["right"] for name in tool.QUESTIONS)
    nothing = tool.judge(*picture, {"middle": say(90, 5), "left": "no", "thick": say(1, 1)})["questions"]
    assert not any(row["wood"] or row["right"] for row in nothing.values()) and not nothing["left"]["answered"]


def test_two_controls_answer_without_the_model(tool, picture):
    kind, on = picture
    found = tool.judge(kind, on, {name: say(50, 30) for name in tool.QUESTIONS})["questions"]
    # The wood nearest to the middle and the wood furthest left are both the branch, so only "thick" is right.
    assert [found[name]["still_right"] for name in tool.QUESTIONS] == [False, False, True]
    assert [found[name]["rule_right"] for name in tool.QUESTIONS] == [False, False, True]
    assert found["left"]["chance_right"] == pytest.approx(57 / (540 + 57 + 57), abs=1e-3)


def test_a_shoot_almost_as_far_left_is_right_too_and_a_fragment_is_not_asked_for(tool, picture):
    kind, on = (layer.copy() for layer in picture)
    on[40:56, 30:34], kind[40:56, 30:34] = 3, tool.THIN
    on[0:3, 0:3], kind[0:3, 0:3] = 4, tool.THIN
    near = tool.judge(kind, on, {"left": say(31, 50)})
    assert near["shoots"] == 3 and near["questions"]["left"]["right"]
    assert not tool.judge(kind, on, {"left": say(1, 1)})["questions"]["left"]["right"]
    assert not tool.judge(kind, on, {"left": say(61, 45)})["questions"]["left"]["right"]


def test_the_background_is_blanked_and_the_picture_turned_upright(tool):
    rgb = np.zeros((20, 30, 3), np.uint8)
    rgb[:10] = 255
    depth = np.full((20, 30), 1.0)
    depth[:, :10], depth[:, 10:12] = 3.0, 0.0
    seen = np.asarray(tool.shown(rgb, depth))
    # Checked away from the edges, where making the picture larger mixes neighbours.
    assert seen.shape == (40, 60, 3)
    assert (seen[:, 46:] == tool.GREY).all() and (seen[:12, :28] == 0).all() and (seen[28:, :28] == 255).all()


def test_a_picture_without_a_thin_shoot_is_left_out(tool, picture):
    kind, on = picture
    assert tool.judge(np.where(kind == tool.THIN, tool.OTHER, kind), np.where(on > 0, -1, on), {}) is None


def test_the_statements_follow_from_the_shares(tool, picture):
    good = {"middle": say(61, 45), "left": say(21, 15), "thick": say(50, 30)}
    rows = [{"shoot": f"s{k % 4}", **tool.judge(*picture, good)} for k in range(8)]
    assert all(tool.summary(rows)["statements"].values())
    rows = [{"shoot": f"s{k % 4}", **tool.judge(*picture, {n: say(50, 30) for n in good})} for k in range(8)]
    statements = tool.summary(rows)["statements"]
    assert list(statements.values()) == [True, False, False, False, False, False]


def test_the_recorded_result_repeats_from_its_own_rows(tool):
    path = ROOT / "docs/evidence/vlm_pointing_2026-12-28.json"
    if not path.is_file():
        pytest.skip("not run yet")
    document = json.loads(path.read_text())
    assert tool.summary(document["rows"]) == document["summary"]
