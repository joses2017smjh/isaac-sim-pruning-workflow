"""The judge of the depth-around test, on made-up recordings (docs/EVAL_PROTOCOL_DEPTH_AROUND_2026-12-29.md)."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "source/isaaclab_pruning")]
pytest.importorskip("cv2")
import score_depth_around as score  # noqa: E402

GOOD = {"good": True, "wrong": 0, "hidden": 0, "stopped": None}
STOPPED = {"good": False, "wrong": 0, "hidden": 0, "stopped": {"why": "x", "hidden": False}}
WRONG = {"good": False, "wrong": 3, "hidden": 0, "stopped": None}


def rows(confirmed, around, spurs=6, clean=GOOD):
    """``confirmed`` and ``around``: what each does at every step but the clean one."""
    out = []
    for k in range(spurs):
        table = {rung: [{"confirmed": confirmed, "bridged": confirmed, "around": around}] * 3 for rung in score.RUNGS}
        table["clean"] = [{"confirmed": clean, "bridged": clean, "around": clean}]
        out.append({"run": f"run{k}", "spur": f"tree0_SPUR_component_{k}", "rungs": table})
    return out


def test_each_statement_can_fail_by_itself():
    held = score.verdict(rows(STOPPED, GOOD))
    assert all(held["statements"].values()) and held["kept_with_2_percent_missing"] == 1.0

    def failed(some):
        return {name[:2] for name, holds in score.verdict(some)["statements"].items() if not holds}

    assert failed(rows(GOOD, GOOD)) == {"D1"}
    assert failed(rows(GOOD, STOPPED)) == {"D1", "D2", "D3"}
    assert failed(rows(STOPPED, WRONG)) == {"D1", "D3", "D4"}
    other = rows(STOPPED, GOOD)
    other[0]["rungs"]["clean"] = [{**other[0]["rungs"]["clean"][0], "around": {**GOOD, "accepted": 1}}]
    assert failed(other) == {"D5"}


def test_only_spurs_on_unseen_shoots_are_judged_and_every_recording_is_needed(tmp_path, monkeypatch):
    listed = rows(STOPPED, GOOD, spurs=4)
    split, pieces, part = (tmp_path / name for name in ("split.json", "pieces.json", "part.json"))
    split.write_text(json.dumps({"runs": {"held_out": [row["run"] for row in listed]}}))
    shared = {"held_back_targets_on_a_shoot_with_a_development_target": ["tree0_1"]}
    pieces.write_text(json.dumps({"benchmark": shared}))
    monkeypatch.setattr(score, "SPLIT", split)
    monkeypatch.setattr(score, "PIECES", pieces)
    part.write_text(json.dumps([*listed[:3], {"run": "run3", "skipped": "the spur was hidden"}]))
    assert score.main(["verdict", str(part), "--output", str(tmp_path / "out.json")]) == 0
    out = json.loads((tmp_path / "out.json").read_text())
    assert (out["summary"]["spurs"], out["all_held_back_spurs_not_judged"]["spurs"]) == (2, 3)
    assert [row["judged"] for row in out["rows"]] == [True, False, True]
    assert out["rows"][0]["holes_2"] == {"confirmed": "SSS", "bridged": "SSS", "around": "GGG"}
    part.write_text(json.dumps(listed[:3]))
    with pytest.raises(SystemExit, match="every held-back recording once"):
        score.main(["verdict", str(part), "--output", str(tmp_path / "out.json")])


def test_pieces_of_one_shoot_count_once():
    spurs = {"tree1_SPUR_component_3433": 1.0, "tree1_SPUR_component_3493": 0.0, "tree0_SPUR_component_7049": 1.0}
    assert sorted(score.by_shoot(spurs)) == [0.5, 1.0]
