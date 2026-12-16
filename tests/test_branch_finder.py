"""The learned seed: labels, decoding, the hit test, the baselines, the index, the training loop and the scorer."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from isaaclab_pruning.perception import branch_finder as bf

TOOLS = Path(__file__).resolve().parents[1] / "tools"
K = [[320.0, 0.0, 240.0], [0.0, 320.0, 160.0], [0.0, 0.0, 1.0]]


def _tool(name):
    sys.path.insert(0, str(TOOLS))
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _depth(spur_x=205, spur_z=0.4, background=1.0):
    """A wall 1 m away with a vertical spur 11 px wide in front of it."""
    depth = np.full((320, 480), background, np.float32)
    depth[:, spur_x - 5 : spur_x + 6] = spur_z
    return depth


def test_projection_and_back_projection_agree_with_the_recorder():
    position, rotation = np.array([0.1, -0.2, 0.3]), np.eye(3)
    pixel, z = bf.project_point(K, position, rotation, position + np.array([0.05, -0.025, 0.4]))
    assert np.allclose(pixel, [280.0, 140.0]) and z == pytest.approx(0.4)
    assert np.allclose(bf.back_project(K, pixel, z), [0.05, -0.025, 0.4])
    behind, z = bf.project_point(K, position, rotation, position - np.array([0.0, 0.0, 0.4]))
    assert behind is None and z == pytest.approx(-0.4)


def test_depth_is_read_under_the_rounded_pixel_only():
    depth = _depth()
    assert bf.depth_at(depth, [205.4, 100.0]) == pytest.approx(0.4)
    assert bf.depth_at(depth, [211.0, 100.0]) == pytest.approx(1.0)
    assert bf.depth_at(depth, [480.0, 100.0]) is None and bf.depth_at(depth, [np.nan, 1.0]) is None
    depth[10, 10] = np.inf
    assert bf.depth_at(depth, [10, 10]) is None


def test_a_seed_is_a_hit_on_the_same_surface_within_the_mouth_tolerance():
    depth, oracle = _depth(), [205.0, 100.0]
    # 6 px along the spur at 0.4 m is 7.5 mm: a hit. 8 px is 10 mm: on the spur, but not the cut point.
    assert bf.seed_hit(depth, K, [205.0, 106.0], oracle)["hit"]
    far = bf.seed_hit(depth, K, [205.0, 108.0], oracle)
    assert not far["hit"] and far["error_m"] == pytest.approx(0.010)
    # One pixel past the spur's edge lands on the wall, 0.6 m behind.
    off = bf.seed_hit(depth, K, [211.0, 100.0], oracle)
    assert not off["hit"] and off["error_px"] == pytest.approx(6.0) and off["error_m"] > 0.5
    assert bf.seed_hit(depth, K, None, oracle)["reason"] == "no_prediction"
    assert bf.seed_hit(depth, K, [500.0, 100.0], oracle)["reason"] == "no_depth_under_the_predicted_seed"
    assert bf.seed_hit(depth, K, [205.0, 100.0], [-5.0, 100.0])["reason"] == "no_depth_under_the_oracle_seed"


def test_the_label_is_a_gaussian_and_decoding_recovers_its_peak():
    label = bf.heatmap_label([301.3, 77.8])
    assert label.shape == (320, 480) and label.max() <= 1.0 and label[78, 301] > 0.95
    pixel, peak = bf.decode_heatmap(label)
    assert np.allclose(pixel, [301.3, 77.8], atol=0.5) and peak == pytest.approx(float(label[78, 301]))
    assert bf.decode_heatmap(np.full((4, 4), np.nan))[0] is None
    flat, _ = bf.decode_heatmap(np.zeros((4, 4)))
    assert np.allclose(flat, [0.0, 0.0])


def test_the_network_input_scales_colour_and_clips_depth():
    rgb = np.zeros((320, 480, 3), np.uint8)
    rgb[..., 0] = 255
    depth = _depth()
    depth[0, 0], depth[0, 1], depth[0, 2] = np.inf, 0.0, 5.0
    x = bf.network_input(rgb, depth)
    assert x.shape == (4, 320, 480) and x.dtype == np.float32
    assert x[0].max() == 1.0 and x[1].max() == 0.0
    assert x[3, 100, 205] == pytest.approx(0.2) and x[3, 100, 0] == pytest.approx(0.5)
    assert x[3, 0, 0] == x[3, 0, 1] == x[3, 0, 2] == 1.0  # no depth, zero depth and far depth all read as far


def test_the_two_baselines_learn_nothing_but_a_place():
    assert np.allclose(bf.constant_pixel([[200.0, 100.0], [210.0, 120.0]]), [205.0, 110.0])
    with pytest.raises(ValueError):
        bf.constant_pixel([])
    depth = _depth()
    # The nearest surface in the box is the spur; among its pixels the one closest to the centre is chosen.
    assert np.allclose(bf.nearest_depth_pixel(depth, [220.0, 100.0], [30.0, 10.0]), [210.0, 100.0])
    # A box that misses the spur returns the wall under the centre.
    assert np.allclose(bf.nearest_depth_pixel(depth, [300.0, 100.0], [20.0, 10.0]), [300.0, 100.0])
    assert bf.nearest_depth_pixel(np.full((320, 480), np.nan), [10.0, 10.0], [5.0, 5.0]) is None
    assert bf.nearest_depth_pixel(depth, [900.0, 100.0], [5.0, 5.0]) is None


def test_the_network_maps_an_rgbd_image_to_one_heatmap_of_the_same_size():
    torch = pytest.importorskip("torch")
    model = bf.build_model()
    weights = sum(parameter.numel() for parameter in model.parameters())
    assert 1.0e6 < weights < 1.2e6
    with torch.no_grad():
        out = model(torch.zeros((2, 4, 64, 96)))
    assert tuple(out.shape) == (2, 1, 64, 96)
    # Before training the heatmap is near zero everywhere: no target anywhere.
    assert float(torch.sigmoid(out).max()) < 0.05


def _frame(index, phase="vision_approach", cut="approach", camera_z=0.0):
    return {
        "index": index,
        "phase": phase,
        "live_vision": {"cut": {"phase": cut}},
        "wrist_position_w_m": [0.0, 0.0, camera_z],
        "wrist_rotation_w_ros": np.eye(3).tolist(),
        "target_position_m": [0.05, -0.025, 0.4],
    }


def test_the_index_keeps_approach_frames_and_projects_the_known_target_into_each():
    builder = _tool("build_branch_finder_index")
    frames = [_frame(i, camera_z=0.01 * i) for i in range(6)]
    frames += [_frame(6, cut="closing"), _frame(7, cut="retreat")]
    assert [f["index"] for f in builder.usable_frames(frames)] == [0, 1, 2, 3, 4, 5]
    stopped = [_frame(0), _frame(1, phase="stopped_failure"), _frame(2)]
    assert [f["index"] for f in builder.usable_frames(stopped)] == [0]
    report = {
        "camera": {"wrist_intrinsics": K},
        "vision_initialization": {
            "pixel_xy": [280.0, 140.0],
            "visibility": {"visible": True, "expected_optical_z_m": 0.4},
        },
    }
    preview, samples = builder.capture_samples(report, frames, 2)
    assert preview == {"pixel_xy": [280.0, 140.0], "z_m": 0.4, "oracle_visible": True, "inside": True}
    assert [s["index"] for s in samples] == [0, 2, 4]
    # As the camera moves 40 mm closer the target moves away from the image centre.
    assert samples[0]["pixel_xy"] == [280.0, 140.0] and samples[2]["z_m"] == pytest.approx(0.36)
    assert samples[2]["pixel_xy"][0] > 280.0 and samples[2]["pixel_xy"][1] < 140.0
    assert not builder.inside([5.0, 100.0]) and not builder.inside(None) and builder.inside([8.0, 8.0])
    assert builder.tree_of("tree1_SPUR_component_14944") == 1
    hidden = {**report, "vision_initialization": {"pixel_xy": [2.0, 3.0], "visibility": {"visible": False}}}
    assert builder.capture_samples(hidden, [], 2)[0]["oracle_visible"] is False


def test_training_pieces_shift_labels_with_images_and_weigh_the_peak():
    torch = pytest.importorskip("torch")
    trainer = _tool("train_branch_finder")
    targets = [f"tree0_SPUR_component_{n}" for n in (900, 100, 500, 300, 700)]
    assert trainer.validation_targets(targets) == {"tree0_SPUR_component_700"}
    # One target with many images does not outweigh a target with one.
    assert trainer.balanced_error([2.0, 2.0, 2.0, 8.0], ["a", "a", "a", "b"]) == pytest.approx(5.0)
    assert trainer.balanced_error([], []) is None
    rgb = np.random.default_rng(0).integers(0, 255, (2, 320, 480, 3), dtype=np.uint8)
    depth = np.stack([_depth(), _depth(spur_x=300)]).astype(np.float16)
    device = torch.device("cpu")
    x = trainer.to_input(torch, rgb, depth, device)
    assert np.allclose(x[1].numpy(), bf.network_input(rgb[1], depth[1].astype(np.float32)), atol=1.0e-6)
    pixels = torch.tensor([[205.0, 100.0], [300.0, 200.0]])
    plain = {"shift_px": [32, 24], "brightness": 0.0, "channel_gain": 0.0, "noise": 0.0}
    moved_x, moved = trainer.augment(torch, x, pixels, torch.Generator().manual_seed(3), plain)
    for row in range(2):
        px, py = (int(v) for v in moved[row])
        # The spur (depth 0.2 after scaling) is still under the label after the shift.
        assert float(moved_x[row, 3, py, px]) == pytest.approx(0.2, abs=1.0e-3)
        ox, oy = (int(v) for v in pixels[row])
        assert torch.allclose(moved_x[row, :3, py, px], x[row, :3, oy, ox])
    label = trainer.labels(torch, moved, 320, 480, bf.LABEL_SIGMA_PX)
    assert tuple(label.shape) == (2, 1, 320, 480)
    assert float(label[0, 0, int(moved[0, 1]), int(moved[0, 0])]) == 1.0 and float(label.max()) == 1.0
    good = torch.full((2, 1, 320, 480), -9.0)
    bad = good.clone()
    for row in range(2):
        good[row, 0, int(moved[row, 1]), int(moved[row, 0])] = 6.0
        bad[row, 0, 5, 5] = 6.0
    assert float(trainer.focal_loss(torch, good, label)) < 0.1 * float(trainer.focal_loss(torch, bad, label))


def _write_capture(root, name, target, spur_x, frames=3):
    from PIL import Image

    run = root / name
    (run / "frames").mkdir(parents=True)
    depth = _depth(spur_x=spur_x)
    rgb = np.zeros((320, 480, 3), np.uint8)
    rgb[:, spur_x - 5 : spur_x + 6] = 200
    Image.fromarray(rgb).save(run / "preview_wrist.png")
    np.save(run / "preview_depth.npy", depth)
    samples = []
    for index in range(frames):
        Image.fromarray(rgb).save(run / "frames" / f"wrist_{index:05d}.png")
        np.save(run / "frames" / f"depth_{index:05d}.npy", depth)
        samples.append({"index": index, "pixel_xy": [float(spur_x), 100.0 + index], "z_m": 0.4})
    return {
        "capture": str(run),
        "target": target,
        "tree": int(target[4]),
        "camera_matrix": K,
        "preview": {"pixel_xy": [float(spur_x), 100.0], "z_m": 0.4, "oracle_visible": True, "inside": True},
        "frames": samples,
    }


def test_a_smoke_run_trains_on_cpu_and_reads_nothing_from_the_test_tree(tmp_path):
    pytest.importorskip("torch")
    trainer = _tool("train_branch_finder")
    captures = [
        _write_capture(tmp_path / "data", f"t0_{n}", f"tree0_SPUR_component_{n}", 150 + 20 * n) for n in range(1, 7)
    ]
    # A test-tree recording whose files do not exist: reading it would fail.
    captures.append(
        {**captures[0], "capture": str(tmp_path / "missing"), "target": "tree1_SPUR_component_9", "tree": 1}
    )
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"captures": captures}))
    out = tmp_path / "out"
    argv = ["--index", str(index), "--fold", "tree0_to_tree1", "--output-dir", str(out), "--smoke", "--allow-cpu"]
    assert trainer.main(argv) == 0
    document = json.loads((out / "predictions_smoke_tree0_to_tree1.json").read_text())
    assert document["smoke"] is True and document["test_tree"] is None and document["epochs_run"] == 2
    assert document["validation"]["targets"] == ["tree0_SPUR_component_4"]
    assert [row["target"] for row in document["predictions"]] == ["tree0_SPUR_component_4"]
    assert document["training"]["images"] == 20 and (out / "model_smoke_tree0_to_tree1.pt").is_file()
    with pytest.raises(SystemExit):
        trainer.main(argv)  # never overwrites


REVISION = "f" * 40


def _scoring_index():
    captures = []
    for tree, vertex, spur_x, runs in ((0, 10, 200, 1), (0, 20, 210, 1), (1, 30, 205, 3), (1, 40, 260, 1)):
        for run in range(runs):
            captures.append(
                {
                    "capture": f"artifacts/x/tree{tree}_{vertex}_{run}",
                    "target": f"tree{tree}_SPUR_component_{vertex}",
                    "tree": tree,
                    "camera_matrix": K,
                    "preview": {"pixel_xy": [float(spur_x), 100.0], "oracle_visible": True, "inside": True},
                    "frames": [],
                }
            )
    captures.append(
        {
            **captures[-1],
            "capture": "artifacts/x/hidden",
            "preview": {"pixel_xy": [9.0, 9.0], "oracle_visible": False, "inside": True},
        }
    )
    return {
        "tool": "tools/build_branch_finder_index.py",
        "step": 2,
        "provenance": {"code_revision": REVISION, "tracked_tree_clean": True},
        "captures": captures,
    }


def _predictions(index, fold, sha, pixel_of, smoke=False):
    train_tree, test_tree = {"tree0_to_tree1": (0, 1), "tree1_to_tree0": (1, 0)}[fold]
    test = [c for c in index["captures"] if c["tree"] == test_tree and c["preview"]["oracle_visible"]]
    return {
        "tool": "tools/train_branch_finder.py",
        "fold": fold,
        "smoke": smoke,
        "train_tree": train_tree,
        "test_tree": test_tree,
        "inputs_sha256": {"index": sha},
        "provenance": {"code_revision": REVISION, "tracked_tree_clean": True},
        "config": dict(_tool("train_branch_finder").CONFIG),
        "epochs_run": 30,
        "training": {"targets": sorted({c["target"] for c in index["captures"] if c["tree"] == train_tree})},
        "validation": {"targets": []},
        "selected_epoch": 7,
        "predictions": [{"capture": c["capture"], "target": c["target"], "pixel_xy": pixel_of(c)} for c in test],
    }


def test_the_scorer_counts_targets_once_and_compares_the_network_with_both_baselines():
    scorer = _tool("score_branch_finder")
    index = _scoring_index()
    spur = {c["capture"]: int(c["preview"]["pixel_xy"][0]) for c in index["captures"]}

    def load_depth(capture):
        return _depth(spur_x=spur[capture])

    def on_target(capture):
        return [capture["preview"]["pixel_xy"][0] + 2.0, 103.0]

    documents = [_predictions(index, fold, "abc", on_target) for fold in ("tree0_to_tree1", "tree1_to_tree0")]
    result = scorer.score(index, documents, "abc", REVISION, load_depth)
    by_fold = {fold["fold"]: fold for fold in result["folds"]}
    first = by_fold["tree0_to_tree1"]
    # Trained on tree0 (seeds at x = 200 and 210): the fixed pixel is x = 205, which is the spur of target 30
    # and misses target 40 at x = 260. The network hits both. The hidden preview is left out.
    assert first["fixed_pixel_xy"] == [205.0, 100.0] and first["previews_left_out_oracle_not_visible"] == 1
    assert first["summary"]["model"]["targets_hit"] == 2 and first["summary"]["model"]["captures_hit"] == 4
    assert first["summary"]["fixed_pixel"]["targets_hit"] == 1
    assert first["summary"]["fixed_pixel"]["targets_missed"] == ["tree1_SPUR_component_40"]
    verdicts = {name: item["verdict"] for name, item in result["verdicts"].items()}
    assert verdicts["L0_both_folds_scored"] == "supported" and verdicts["L3_bar_for_a_closed_loop_run"] == "met"
    assert verdicts["L1_beats_the_fixed_pixel"] == "supported"
    assert result["verdicts"]["L3_bar_for_a_closed_loop_run"]["share_of_targets_hit"]["tree0_to_tree1"] == 1.0

    # A network that hits one of three previews of target 30 has not hit that target.
    def mostly_off(capture):
        hit = capture["capture"].endswith("_0")
        return [capture["preview"]["pixel_xy"][0] + (0.0 if hit else 40.0), 100.0]

    worse = [_predictions(index, "tree0_to_tree1", "abc", mostly_off), documents[1]]
    result = scorer.score(index, worse, "abc", REVISION, load_depth)
    first = next(fold for fold in result["folds"] if fold["fold"] == "tree0_to_tree1")
    assert first["summary"]["model"]["targets_missed"] == ["tree1_SPUR_component_30"]
    assert result["verdicts"]["L3_bar_for_a_closed_loop_run"]["verdict"] == "not met"
    assert result["verdicts"]["L1_beats_the_fixed_pixel"]["verdict"] == "refuted"


def test_the_scorer_refuses_smoke_runs_other_indexes_and_missing_previews():
    scorer = _tool("score_branch_finder")
    index = _scoring_index()

    def load_depth(capture):
        return _depth()

    def centre(capture):
        return capture["preview"]["pixel_xy"]

    good = _predictions(index, "tree1_to_tree0", "abc", centre)
    smoke = _predictions(index, "tree0_to_tree1", "abc", centre, smoke=True)
    result = scorer.score(index, [smoke, good], "abc", REVISION, load_depth)
    assert result["verdicts"]["L0_both_folds_scored"]["problems"] == {
        "tree0_to_tree1": ["not_a_registered_training_run"]
    }
    assert result["verdicts"]["L1_beats_the_fixed_pixel"]["verdict"] == "not supported: unscored fold"
    other = _predictions(index, "tree0_to_tree1", "another", centre)
    other["predictions"] = other["predictions"][:-1]
    other["training"]["targets"].append("tree1_SPUR_component_30")
    problems = scorer.score(index, [other, good], "abc", REVISION, load_depth)["verdicts"]["L0_both_folds_scored"][
        "problems"
    ]
    assert problems["tree0_to_tree1"] == [
        "trained_on_another_index",
        "a_target_outside_the_training_tree_was_trained_on",
        "predictions_do_not_cover_exactly_the_held_out_previews",
    ]
    # A run from a modified tree, with other settings, or on an index built elsewhere is not a registered run.
    edited = _predictions(index, "tree0_to_tree1", "abc", centre)
    edited["provenance"]["tracked_tree_clean"] = False
    edited["config"]["epochs"] = 60
    stale = {**index, "provenance": {"code_revision": "0" * 40, "tracked_tree_clean": True}}
    refused = scorer.score(stale, [edited, good], "abc", REVISION, load_depth)["verdicts"]
    assert refused["L0_both_folds_scored"]["verdict"] == "refuted"
    assert refused["L0_both_folds_scored"]["problems"] == {
        "index": ["index_not_built_from_a_clean_tree_at_the_scored_revision"],
        "tree0_to_tree1": ["not_trained_from_a_clean_tree_at_the_scored_revision", "not_the_registered_settings"],
    }
    assert refused["L3_bar_for_a_closed_loop_run"]["verdict"] == "not supported: unscored fold"
    # A run the time limit cut short is scored, and the verdict file says so.
    short = _predictions(index, "tree0_to_tree1", "abc", centre)
    short["epochs_run"] = 22
    cut = scorer.score(index, [short, good], "abc", REVISION, load_depth)["verdicts"]["L0_both_folds_scored"]
    assert cut["verdict"] == "supported"
    assert cut["deviations"] == {"tree0_to_tree1": ["training_stopped_by_the_time_limit_after_22_of_30_epochs"]}
    with pytest.raises(ValueError, match="scored together"):
        scorer.score(index, [good, good], "abc", REVISION, load_depth)
