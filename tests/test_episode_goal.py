"""What the policy is told about its target: a map point per copy and episode, from the copy's own origin."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source/isaaclab_pruning"))

from isaaclab_pruning.task.goal import EpisodeGoal  # noqa: E402

ORIGINS = torch.tensor([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 5.0, 0.0]])
TRUE = torch.tensor([0.4, 1.4, 0.5]) + ORIGINS


def goal(error_m, copies=3, seed=0):
    return EpisodeGoal(copies, error_m, "cpu", torch.Generator().manual_seed(seed))


def test_without_an_error_every_copy_is_told_the_same_true_place():
    told = goal(0.0).told(TRUE, ORIGINS)
    torch.testing.assert_close(told, torch.tensor([[0.4, 1.4, 0.5]]).expand(3, 3))


def test_the_error_is_as_large_as_asked_and_differs_between_copies():
    many = goal(0.012, copies=20000)
    assert many.offset.std(dim=0).tolist() == pytest.approx([0.012] * 3, rel=0.03)
    assert many.offset.mean(dim=0).abs().max() < 0.0004
    # The protocol calls this 19 mm on average.
    assert float(many.offset.norm(dim=1).mean()) == pytest.approx(0.0191, abs=0.0003)


def test_the_error_stays_for_the_episode_and_only_a_new_one_draws_again():
    one = goal(0.012)
    before = one.offset.clone()
    assert torch.equal(one.told(TRUE, ORIGINS), one.told(TRUE, ORIGINS))
    one.redraw(torch.tensor([1]))
    assert torch.equal(one.offset[[0, 2]], before[[0, 2]])
    assert not torch.equal(one.offset[1], before[1])


def test_the_critic_can_find_the_true_place_from_both_parts():
    one = goal(0.012)
    torch.testing.assert_close(one.told(TRUE, ORIGINS) + one.hidden() + ORIGINS, TRUE)


@pytest.mark.parametrize("error_m", [-0.001, float("nan"), float("inf")])
def test_an_error_that_is_no_length_is_refused(error_m):
    with pytest.raises(ValueError):
        goal(error_m)
