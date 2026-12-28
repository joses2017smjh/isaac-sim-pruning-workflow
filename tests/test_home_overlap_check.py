"""The reader of the known-map planner's home-pose clearance: what it predicts, and how it is compared with runs."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def home(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    spec = importlib.util.spec_from_file_location("home_overlap_check", ROOT / "tools/home_overlap_check.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "home_overlap_check", module)
    spec.loader.exec_module(module)
    return module


def _unit(clear, in_fov=True, blocked=False):
    unit = {"home_min_clear_m": clear, "home_min_link": "link", "home_min_obj": "wire1_6:0"}
    if clear < 0:
        return {**unit, "excluded": "home_overlap"}
    return {**unit, "seed_in_fov_home": in_fov, "seed_los_blocked_home": blocked}


def _search(units, inputs=None):
    return {"kind": "search", "units": units, "inputs_sha256": inputs or {}}


def _report(tree, vertex, force, yaw=150.0):
    return {
        "startup_contact_force_n": force,
        "blender_scene": {
            "yaw_degrees": yaw,
            "robot_base_height_m": 0.70,
            "target_tree_index": tree,
            "target": {"source_component": {"component_first_vertex": vertex}},
        },
    }


def test_an_overlap_predicts_a_refusal_and_the_band_above_zero_is_named(home):
    said = home.predictions(
        _search(
            {
                "tree0_10": _unit(-0.012),
                "tree1_20": _unit(0.0),
                "tree1_21": _unit(0.0049),
                "tree0_11": _unit(0.005),
                "tree0_12": _unit(0.2, blocked=True),
                "tree0_13": _unit(0.2, in_fov=False),
            }
        )
    )
    assert said[(0, 10)]["predicted"] == "refused" and said[(0, 10)]["clearance_class"] == "overlap"
    # The model looks for the seed only from a home it finds free of overlap.
    assert said[(0, 10)]["visible_at_home"] is None
    assert said[(1, 20)]["predicted"] == "starts" and said[(1, 20)]["clearance_class"] == "near_zero"
    assert said[(1, 21)]["clearance_class"] == "near_zero" and said[(0, 11)]["clearance_class"] == "clear"
    assert said[(0, 11)]["visible_at_home"] is True
    assert said[(0, 12)]["visible_at_home"] is False and said[(0, 13)]["visible_at_home"] is False
    assert home.NEAR_ZERO_M == 0.005 and home.clearance_class(-1e-9) == "overlap"
    with pytest.raises(ValueError, match="unexpected unit"):
        home.predictions(_search({"pool": {}}))
    with pytest.raises(ValueError, match="not the known-map planner"):
        home.load_search(ROOT / "docs/evidence/ground_screen_2026-11-25.json")


def test_changed_geometry_is_refused_and_an_appended_document_is_only_listed(tmp_path, home):
    (tmp_path / "artifacts/blender_scene").mkdir(parents=True)
    (tmp_path / "artifacts/vision_robustness/batch/run_00").mkdir(parents=True)
    (tmp_path / "docs").mkdir()
    (tmp_path / "artifacts/blender_scene/tree0.usdc").write_bytes(b"tree")
    (tmp_path / "artifacts/vision_robustness/batch/run_00/report.json").write_bytes(b"home")
    (tmp_path / "docs/scope.md").write_bytes(b"scope, with a later addendum")

    def digest(data):
        return hashlib.sha256(data).hexdigest()

    inputs = {
        "/another/machine/checkout/artifacts/blender_scene/tree0.usdc": digest(b"tree"),
        "runs/batch/run_00/report.json": digest(b"home"),
        "docs/scope.md": digest(b"scope"),
    }
    report = home.verify_inputs(_search({}, inputs), tmp_path)
    assert report["geometry_unchanged"] is True and report["document"]["differs"] == ["docs/scope.md"]
    assert len(report["geometry"]["matched"]) == 1 and len(report["home_pose"]["matched"]) == 1
    home.require_unchanged_geometry(_search({}, inputs), tmp_path)
    (tmp_path / "artifacts/blender_scene/tree0.usdc").write_bytes(b"another tree")
    with pytest.raises(ValueError, match="not the geometry here"):
        home.require_unchanged_geometry(_search({}, inputs), tmp_path)
    (tmp_path / "artifacts/blender_scene/tree0.usdc").unlink()
    assert home.verify_inputs(_search({}, inputs), tmp_path)["geometry_unchanged"] is False
    # Nothing to compare is not a match.
    assert home.verify_inputs(_search({}, {}), tmp_path)["geometry_unchanged"] is False


def test_a_run_counts_only_if_it_reached_the_start_up_check_in_the_standard_layout(home):
    assert home.run_outcome({"stage": "launch"}) is None
    assert home.run_outcome(_report(0, 10, 80.0, yaw=0.0)) is None
    assert home.run_outcome(_report(1, 20, 5.0)) == {"spur": (1, 20), "force_n": 5.0, "refused": False}
    assert home.run_outcome(_report(1, 20, 5.01))["refused"] is True
    # A report older than the two-tree export names its tree by path.
    older = _report(0, 30, 0.0)
    del older["blender_scene"]["target_tree_index"]
    older["blender_scene"]["tree_path"] = "/World/Orchard/Tree1"
    assert home.run_outcome(older)["spur"] == (1, 30)


def test_the_comparison_counts_spurs_not_runs_and_names_what_disagrees(tmp_path, home):
    search = _search(
        {"tree0_10": _unit(-0.02), "tree0_11": _unit(-0.001), "tree1_20": _unit(0.002), "tree1_21": _unit(0.05)}
    )
    runs = [
        (0, 10, 90.0), (0, 10, 120.0),  # refused twice: one spur
        (0, 11, 0.0),  # an overlap that started
        (1, 20, 60.0),  # clear by 2 mm, refused
        (1, 21, 0.0), (1, 21, 0.0), (1, 21, 0.0),
        (1, 99, 0.0),  # not in the search file
    ]  # fmt: skip
    paths = []
    for index, (tree, vertex, force) in enumerate(runs):
        path = tmp_path / f"batch/run_{index:02d}/report.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(_report(tree, vertex, force)))
        paths.append(path)
    (tmp_path / "batch/run_98").mkdir()
    (tmp_path / "batch/run_98/report.json").write_text("not json")
    (tmp_path / "batch/run_99").mkdir()
    (tmp_path / "batch/run_99/report.json").write_text(json.dumps({"stage": "launch"}))
    paths += [tmp_path / "batch/run_98/report.json", tmp_path / "batch/run_99/report.json"]
    by_spur, read, reached = home.collect_runs(paths)
    assert (read, reached, len(by_spur)) == (9, 8, 5)
    result = home.cross(search, by_spur, in_acceptance={10}, groups={"sweep": {(1, 20), (1, 21)}})
    table = result["counts"]["all"]
    assert table["spurs"] == 5 and table["agree"] == 2 and table["disagree"] == 2 and table["not_in_the_search"] == 1
    assert table["predicted_refused_observed_started"] == 1 and table["predicted_starts_observed_refused"] == 1
    assert table["by_clearance_class"] == {
        "overlap": {"refused": 1, "started": 1},
        "near_zero": {"refused": 1, "started": 0},
        "clear": {"refused": 0, "started": 1},
    }
    assert result["counts"]["outside_the_models_acceptance_test"]["predicted_refused_observed_refused"] == 0
    assert result["counts"]["sweep"]["spurs"] == 2 and result["counts"]["sweep"]["agree"] == 1
    assert [(row["tree"], row["first_vertex"]) for row in result["disagreements"]] == [(0, 11), (1, 20)]
    assert result["clearance_nearest_zero_m"] == {"largest_among_refused": 0.002, "smallest_among_started": -0.001}
    # A spur refused in one run and started in another is neither.
    by_spur[(1, 21)].append({"run": "x", "force_n": 30.0, "refused": True})
    assert home.cross(search, by_spur)["counts"]["all"]["observed_both"] == 1


def test_the_committed_figures_are_the_ones_the_planner_was_accepted_on(home):
    search = home.load_search()
    said = home.predictions(search)
    assert len(said) == 442 and sum(entry["predicted"] == "refused" for entry in said.values()) == 233
    # The four refused layouts the model had to reproduce before it was accepted.
    assert home.acceptance_refusals() == {10001, 10061, 23167, 19145}
    assert all(said[key]["predicted"] == "refused" for key in ((0, 10001), (0, 10061), (0, 23167), (1, 19145)))
