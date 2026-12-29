"""The scorer of the map seed study: who counts as right, and what is averaged over what."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "source/isaaclab_pruning")]

import score_map_seed as score  # noqa: E402


def test_samples_cover_a_long_triangle():
    """A cylinder's mesh has points only at its ends; the middle of its surface has to be found too."""
    vertices = np.array([[0, 0, 0], [0.05, 0, 0], [0, 0.002, 0]])
    points, owner = score.sample(vertices, np.array([[0, 1, 2]]))
    assert set(owner) == {0}
    for x in np.linspace(0, 0.05, 30):
        assert np.linalg.norm(points - [x, 0, 0], axis=1).min() <= score.SAMPLE_M


def scorer():
    x = np.linspace(-0.05, 0.05, 101)
    points = np.concatenate(
        [np.c_[x, 0 * x, 0 * x + 0.4], np.c_[x, 0 * x + 0.03, 0 * x + 0.4], np.c_[x, 0 * x - 0.03, 0 * x + 0.4]]
    )
    names = np.repeat(["tree0_7", "tree0_9", "tree0_BRANCH"], 101)
    parts = [
        (np.array([-0.05, 0, 0.4]), np.array([0.0, 0, 0.4]), np.array([1.0, 0, 0]), 0.004),
        (np.array([0.0, 0, 0.4]), np.array([0.05, 0, 0.4]), np.array([0.0, 1, 0]), 0.006),
    ]
    return score.Scorer(points, names, parts, "tree0_7", np.array([0.0, 0, 0.4]))


def test_a_point_is_judged_by_the_wood_it_lies_on():
    judge = scorer()
    right = judge(np.array([-0.02, 0.001, 0.4]), np.array([1.0, 0, 0]), 0.005)
    assert right == {"on": "right", "angle_deg": 0.0, "radius_error_mm": 1.0, "along_mm": 20.0}
    assert judge(np.array([0.02, 0.001, 0.4]), np.array([1.0, 0, 0]), 0.005)["angle_deg"] == 90.0
    assert judge(np.array([0.0, 0.029, 0.4]), np.array([1.0, 0, 0]), 0.005) == {"on": "another shoot"}
    assert judge(np.array([0.0, -0.029, 0.4]), np.array([1.0, 0, 0]), 0.005) == {"on": "branch"}
    assert judge(np.array([0.0, 0.015, 0.4]), np.array([1.0, 0, 0]), 0.005) == {"on": "not wood"}


def rows(shoot, run, letters):
    kinds = {"G": ("right", 3.0), "r": ("right", 40.0), "b": ("branch", None), "-": ("refused", None)}
    out = []
    for error in score.MAP_ERRORS_M:
        for way, kind in (
            ("geometry", "exact"),
            ("geometry", "errors"),
            ("nearest", "exact"),
            ("nearest", "errors"),
            ("network", "exact"),
        ):
            for draw, letter in enumerate(letters):
                on, angle = kinds[letter]
                more = (
                    {"angle_deg": angle, "radius_error_mm": 0.5 if letter == "G" else -4.0, "along_mm": 5.0}
                    if angle is not None
                    else {}
                )
                out.append({"error_m": error, "draw": draw, "depth": kind, "way": way, "on": on, **more})
    return {"run": run, "target": run, "shoot": shoot, "draws": out, "visible": True}


def test_a_shoot_counts_once_however_many_pieces_were_previewed():
    previews = [rows("a", "1", "GGGG"), rows("a", "2", "GG--"), rows("b", "3", "bbbb")]
    shares = score.by_shoot(previews, score.is_good, way="geometry", depth="exact", error_m=0.012)
    assert shares == {"a": 0.75, "b": 0.0}


def test_refused_is_neither_good_nor_wrong():
    found = score.judge([rows("a", "1", "G--r"), rows("b", "2", "GGbG")])
    main = next(r for r in found["table"] if (r["way"], r["depth"], r["error_m"]) == ("geometry", "errors", 0.012))
    assert main["good"]["mean"] == pytest.approx(0.5)
    assert main["wrong"]["mean"] == pytest.approx(0.125)
    assert main["landed"] == {"right": 5, "refused": 2, "branch": 1}
    assert main["too_thin"]["mean"] == pytest.approx(0.125)
    assert found["verdict"]["a_map_point_can_stand_in_for_the_truth"] is False


def test_a_radius_that_is_too_small_fails_on_its_own():
    letters = "G" * 18 + "rr"
    verdict = score.judge([rows("a", "1", letters), rows("b", "2", letters)])["verdict"]
    assert verdict["M1_good_in_at_least_80_percent"] and verdict["M2_wrong_in_at_most_5_percent"]
    assert not verdict["M3_radius_over_3_mm_too_small_in_at_most_5_percent"]
    assert verdict["a_map_point_can_stand_in_for_the_truth"] is False


def preview(folder, target):
    run = folder / "sweep/run_1"
    run.mkdir(parents=True)
    (run / "report.json").write_text(json.dumps({"blender_scene": {"target": {"id": target}}}))
    return folder, "sweep/run_1"


def test_a_shoot_with_a_recorded_run_is_left_out(tmp_path, monkeypatch):
    """By shoot, not by piece: another piece of a recorded shoot is out as well."""
    pieces = {"tree0_7": ("tree0_7", None), "tree0_8": ("tree0_7", None), "tree0_9": ("tree0_9", None)}
    for number, kept in ((8, 0), (9, 1)):
        root, run = preview(tmp_path / str(number), f"tree0_SPUR_component_{number}")
        monkeypatch.setattr(score, "group", lambda _, root=root, run=run: [(root, run, {"tree0_7"}, True)])
        assert len(score.members("unseen", pieces)) == kept
    monkeypatch.setattr(score, "group", lambda _: [(root, run, {("tree0", 7)}, True)])
    with pytest.raises(ValueError, match="does not have"):
        score.members("unseen", pieces)


def test_the_evidence_keeps_one_letter_a_draw():
    kept = score.brief(rows("a", "1", "Grb-"))
    assert kept["draws"]["geometry|errors|12mm"] == "Grb-"
    assert "visible" in kept
