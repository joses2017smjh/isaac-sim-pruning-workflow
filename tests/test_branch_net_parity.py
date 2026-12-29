"""The comparison of the branch network in C++ and in Python: what it feeds, and when it says "the same"."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tool():
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        yield importlib.import_module("branch_net_parity")
    finally:
        sys.path.remove(str(ROOT / "tools"))


def test_the_input_has_five_planes_and_no_depth_where_there_is_none(tool):
    rgb = np.full((33, 40, 3), 255, np.uint8)
    depth = np.full((33, 40), 0.4, np.float32)
    depth[0, :4] = (0.0, 0.05, np.nan, np.inf)
    out = tool.prepare_input(rgb, depth)
    assert out.shape == (5, 64, 64) and out.dtype == np.float32
    assert out[0, 0, 0] == pytest.approx((1 - 0.485) / 0.229) and out[3, 1, 0] == pytest.approx(2.5)
    assert not out[3:, 0, :4].any() and out[4, 0, 4] == 1.0
    assert not out[:, 33:].any() and not out[:, :, 40:].any()
    assert not tool.prepare_input(rgb, None)[3:].any()


def row(**changes):
    same = {"same_input": True, "largest_logit_difference": 5e-4, "same_label_share": 1.0, "wood_share": 0.1}
    return {**same, **changes}


def test_what_counts_as_the_same_network(tool):
    assert tool.verdict([row(), row(wood_share=0.0)])["same"]
    for change in ({"same_input": False}, {"largest_logit_difference": 2e-3}, {"same_label_share": 0.9998}):
        assert not tool.verdict([row(), row(**change)])["same"]
    assert not tool.verdict([])["same"]
    assert not tool.verdict([row(wood_share=0.0)])["same"]  # all background: nothing was compared


def test_the_made_up_pictures_cover_padding_and_missing_depth(tool):
    pictures = list(tool.made_up_pictures())
    assert {(rgb.shape[0] % 32, rgb.shape[1] % 32) == (0, 0) for _, rgb, _ in pictures} == {True, False}
    for _, rgb, depth in pictures:
        assert rgb.dtype == np.uint8 and depth.dtype == np.float32 and rgb.shape[:2] == depth.shape
        assert (depth == 0).any() and np.isnan(depth).any() and np.isinf(depth).any()


def test_the_small_model_runs_and_gives_more_than_one_label(tool):
    onnxruntime = pytest.importorskip("onnxruntime")
    model = onnxruntime.InferenceSession(str(ROOT / "ros2/pruning_branch_net_cpp/test/tiny_branch_net.onnx"))
    for _, rgb, depth in tool.made_up_pictures():
        given = tool.prepare_input(rgb, depth)
        out = model.run([tool.OUTPUT], {tool.INPUT: given[None]})[0]
        assert out.shape == (1, *given.shape) and len(np.unique(out[0].argmax(0))) > 1
