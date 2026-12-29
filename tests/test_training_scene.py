"""The scene a policy is trained in: the same cut rule as the recorded runs, and targets of whole shoots."""

from __future__ import annotations

import hashlib
import importlib.util
import math
import re
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source/isaaclab_pruning"))

from isaaclab_pruning.geometry.cutter import cutter_boxes_from_spec  # noqa: E402
from isaaclab_pruning.geometry.cylinders import Cylinder  # noqa: E402
from isaaclab_pruning.robot import load_ur5e_pruner_spec  # noqa: E402
from isaaclab_pruning.sim.training_scene import (  # noqa: E402
    TargetTable,
    TrainingScene,
    enable_training_scene,
    load_training_scene,
)
from isaaclab_pruning.task.cut_ready import LIMITS, CutReady  # noqa: E402
from isaaclab_pruning.task.simulated_cut import CutObservation, SimulatedCutController  # noqa: E402
from isaaclab_pruning.task.success import evaluate_cut_success  # noqa: E402
from isaaclab_pruning.usd.ascii_tree import read_cylinder_tree_usda, write_cylinder_tree_usda  # noqa: E402

DT = 1.0 / 60.0


def walks(copies=60, steps=80, seed=0):
    """Tools that come near a branch at different speeds, some of which touch something."""
    draw = np.random.default_rng(seed)
    speed = draw.choice([0.0, 0.005, 0.02, 0.0249, 0.0251, 0.04], copies)[:, None]
    start = draw.normal(0.0, 0.008, (copies, 3))
    way = draw.normal(size=(copies, 3))
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    time = np.arange(steps)[:, None, None] * DT
    axis = np.stack([np.sin(tilt := np.radians(draw.uniform(0, 20, copies))), np.cos(tilt), 0 * tilt], -1)
    return start + way * speed * (time - 0.5), axis, draw.random((steps, copies)) < 0.004


def first_closing_step(mouth, axis, touched):
    """Of one tool, by the recorded runs' own controller. None if it never closes; a touch ends the run there."""
    controller = SimulatedCutController(replace(LIMITS, selected_target_id="spur"))
    for step, place in enumerate(mouth):
        state = controller.update(
            CutObservation(
                time_s=1.0 + step * DT,
                vision_timestamp_s=1.0 + step * DT,
                target_id="spur",
                target_semantic="spur",
                vision_valid=True,
                target_position_w=(0.0, 0.0, 0.0),
                target_axis_w=tuple(axis),
                target_radius_m=0.003,
                mouth_position_w=tuple(place),
                cutter_closing_axis_w=(1.0, 0.0, 0.0),
                hazard_contact=bool(touched[step]),
            )
        )
        if state.phase == "closing":
            return step
        if state.phase == "stopped":
            return None
    return None


def test_the_jaws_would_close_at_the_same_step_as_in_a_recorded_run():
    mouth, axis, touched = walks()
    steps, copies = touched.shape
    rule = CutReady(copies, DT, "cpu")
    first = [None] * copies
    alive = np.ones(copies, dtype=bool)
    for step in range(steps):
        state = rule.update(
            torch.tensor(mouth[step]),
            torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64).expand(copies, 3),
            torch.zeros((copies, 3), dtype=torch.float64),
            torch.tensor(axis),
            torch.zeros(copies),  # the recorded runs measure to one point
            torch.tensor(touched[step]),
        )
        alive &= ~touched[step]  # a recorded run ends at a touch; an episode here only starts to count again
        for copy in np.flatnonzero(state.success.numpy() & alive):
            first[copy] = step if first[copy] is None else first[copy]
    expected = [first_closing_step(mouth[:, copy], axis[copy], touched[:, copy]) for copy in range(copies)]
    assert first == expected
    assert sum(one is not None for one in expected) > 10 and sum(one is None for one in expected) > 10


def test_the_first_success_test_of_the_environment_calls_almost_no_cut_a_success():
    """Why the scene has a rule of its own (docs/MEASUREMENT_TRAINING_ENV_2026-12-28.md)."""
    spec, copies = load_ur5e_pruner_spec(), 200_000
    draw = torch.Generator().manual_seed(0)
    axis = torch.nn.functional.normalize(torch.randn((copies, 3), generator=draw), dim=-1)
    place = (torch.rand((copies, 3), generator=draw) - 0.5) * torch.tensor([0.06, 0.12, 0.16])
    place += torch.tensor([0.0, 0.0, 0.02])
    pose = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]).expand(copies, 7)
    mouth, failure = cutter_boxes_from_spec(
        eef_pose_w=pose,
        mouth_half_extents=spec.mouth_half_extents_m,
        failure_half_extents=spec.failure_half_extents_m,
        failure_offset_eef=spec.failure_offset_m,
        mouth_offset_eef=spec.mouth_offset_m,
    )
    across = torch.tensor([[1.0, 0.0, 0.0]]).expand(copies, 3)
    old = evaluate_cut_success(
        branch_centroid_w=place,
        branch_axis_w=axis,
        branch_length_m=torch.full((copies,), 0.05),
        cutter_closing_axis_w=across,
        mouth_box=mouth,
        failure_box=failure,
    ).success
    none = torch.zeros(copies)  # no length: to the point the recorded runs measure to
    new = CutReady(copies, DT, "cpu").update(torch.zeros_like(place), across, place, axis, none, none)
    accepted = new.near & new.perpendicular
    assert accepted.sum() > 200 and old.sum() > 200
    assert float(old[accepted].float().mean()) < 0.02
    assert 0.05 < float(new.distance_m[old].median()) < 0.07


def test_a_new_episode_starts_to_count_again_only_where_it_begins():
    rule, still = CutReady(2, DT, "cpu"), torch.zeros((2, 3))
    across, along = torch.tensor([[1.0, 0.0, 0.0]] * 2), torch.tensor([[0.0, 1.0, 0.0]] * 2)
    contact, length = torch.zeros(2, dtype=torch.bool), torch.full((2,), 0.05)
    for _ in range(LIMITS.stable_frames - 1):
        assert not rule.update(still, across, still, along, length, contact).success.any()
    rule.restart(torch.tensor([1]))
    assert rule.update(still, across, still, along, length, contact).success.tolist() == [True, False]


def test_a_cut_anywhere_on_the_piece_is_the_right_one():
    along = torch.tensor([[0.0, 1.0, 0.0]] * 4)
    mouth = torch.tensor([[0.0, 0.024, 0.0], [0.011, 0.02, 0.0], [0.013, 0.0, 0.0], [0.0, 0.038, 0.0]])
    state = CutReady(4, DT, "cpu").update(
        mouth, torch.tensor([[1.0, 0.0, 0.0]] * 4), torch.zeros((4, 3)), along, torch.full((4,), 0.05), torch.zeros(4)
    )
    torch.testing.assert_close(state.distance_m, torch.tensor([0.0, 0.011, 0.013, 0.013]))
    assert state.near.tolist() == [True, True, False, False]


@pytest.fixture
def tree(tmp_path):
    def spur(record, name, x, direction):
        return Cylinder(record, name, np.array([x, 0.1, 1.0]), np.array(direction), 0.003, 0.05)

    records = [
        Cylinder("(0, 0, 0)", "trunk_1", np.array([0.0, 0.0, 0.5]), np.array([0.1, -0.2, 1.0]), 0.05, 1.0),
        spur("(1, 0, 0)", "spur_1", 0.2, [0.0, 0.0, -1.0]),
        spur("(1, 0, 1)", "spur_1", 0.3, [1.0, 2.0, 3.0]),
        spur("(2, 0, 0)", "spur_2", 0.4, [0.0, 1.0, 0.0]),
    ]
    path = tmp_path / "tree.usda"
    write_cylinder_tree_usda(records, path, tree_id="tree")
    return path, records


def test_the_reader_gives_back_what_was_written(tree):
    path, records = tree
    for read, written in zip(read_cylinder_tree_usda(path), records, strict=True):
        assert (read.record_id, read.part_name) == (written.record_id, written.part_name)
        assert read.radius == pytest.approx(written.radius) and read.length == pytest.approx(written.length)
        np.testing.assert_allclose(read.centroid, written.centroid, atol=1e-9)
        np.testing.assert_allclose(read.orientation, written.orientation, atol=1e-6)


def test_targets_stand_at_their_place_in_every_copy(tree):
    path, records = tree
    scene = TrainingScene(
        tree="tree",
        tree_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        tree_position_m=(0.0, 0.5, 0.0),
        base_position_m=(0.0, 0.0, 0.7),
        start_joints_rad={},
        train={"spur_1": ["(1, 0, 0)", "(1, 0, 1)"]},
        held_out={"spur_2": ["(2, 0, 0)"]},
    )
    table = TargetTable(scene, "train", "cpu", path)
    assert table.names == ["spur_1 (1, 0, 0)", "spur_1 (1, 0, 1)"]
    assert set(table.draw(200, torch.Generator().manual_seed(0)).tolist()) == {0, 1}
    origins = torch.tensor([[0.0, 0.0, 0.0], [5.0, -5.0, 0.0]])
    target = table.targets(torch.tensor([1, 0]), origins)
    torch.testing.assert_close(target.position_w, torch.tensor([[0.3, 0.6, 1.0], [5.2, -4.4, 1.0]]))
    assert target.length_m.tolist() == pytest.approx([0.05, 0.05])
    with pytest.raises(ValueError, match="not all in"):
        TargetTable(replace(scene, train={"spur_9": ["(9, 0, 0)"]}), "train", "cpu", path)
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="not the tree"):
        TargetTable(scene, "train", "cpu", path)


def test_the_written_scene_holds_whole_shoots_apart_and_stands_the_arm_as_the_recorded_runs_do():
    scene = load_training_scene()
    assert len(scene.train) >= 6 and len(scene.held_out) >= 2
    assert not set(scene.train) & set(scene.held_out)
    source = (ROOT / "hpc/inner/render_pruning_workflow.py").read_text()
    recorded = re.search(r"^INITIAL_JOINT_POSITION_RAD = \((.*)\)$", source, re.M)[1].split(",")
    # All but the first joint, which turns the arm at its base until the tool faces the tree.
    assert list(scene.start_joints_rad.values())[1:] == [float(one) for one in recorded[1:]]
    assert "base_height = 0.70" in source and scene.base_position_m == (0.0, 0.0, 0.7)


def test_the_configuration_is_put_into_the_scene():
    joints = {f"ur5e__{name}_joint": 0.0 for name in load_training_scene().start_joints_rad}
    cfg = SimpleNamespace(
        training_split="",
        robot_cfg=SimpleNamespace(init_state=SimpleNamespace(pos=(0.0, 0.0, 0.0), joint_pos=joints)),
    )
    enable_training_scene(cfg, "held_out")
    assert cfg.training_split == "held_out" and cfg.robot_cfg.init_state.pos == (0.0, 0.0, 0.7)
    assert joints["ur5e__elbow_joint"] == pytest.approx(1.2)
    with pytest.raises(ValueError):
        enable_training_scene(cfg, "test")


def test_every_fourth_shoot_is_held_out():
    spec = importlib.util.spec_from_file_location("chooser", ROOT / "tools/choose_training_targets.py")
    chooser = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chooser)
    pieces = [SimpleNamespace(part_name=f"spur_{n}", record_id=f"({n}, {k})") for n in (10, 2, 7, 5, 1) for k in (0, 1)]
    train, held_out = chooser.split(chooser.by_shoot(pieces))
    assert list(train) == ["spur_1", "spur_2", "spur_5", "spur_10"] and list(held_out) == ["spur_7"]
    assert all(len(ids) == 2 for ids in (*train.values(), *held_out.values()))
    # A distance is measured to the surface, past the end too.
    line = [np.array([[0.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 1.0]]), np.array([1.0]), np.array([0.1])]
    assert chooser.distance_to_cylinders(np.array([[0.3, 0.0, 0.2]]), *line)[0] == pytest.approx(0.2)
    assert chooser.distance_to_cylinders(np.array([[0.0, 0.0, 0.9]]), *line)[0] == pytest.approx(
        math.hypot(0.4, 0) - 0.1
    )
