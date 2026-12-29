"""A tree in reach of the arm, and which of its spurs are targets.

Without this the environment keeps its first smoke scene: the arm stands on the ground with all joints at zero, and the
target is a point in the air that the arm cannot reach. The scene here stands the arm as the recorded runs do, turned
at its base to face the tree. Its targets are named in ``config/training/scene.yaml``, written by
``tools/choose_training_targets.py``. The file holds names only. Where they are is read from the tree file that the
simulator loads.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np
import torch
import yaml

from isaaclab_pruning.robot import repository_root
from isaaclab_pruning.task.loop import EpisodeTarget
from isaaclab_pruning.usd.ascii_tree import read_cylinder_tree_usda

SPLITS = ("train", "held_out")


@dataclass(frozen=True)
class TrainingScene:
    tree: str
    tree_sha256: str
    tree_position_m: tuple[float, float, float]
    base_position_m: tuple[float, float, float]
    start_joints_rad: dict[str, float]
    train: dict[str, list[str]]
    held_out: dict[str, list[str]]

    @property
    def tree_file(self) -> Path:
        return repository_root() / "artifacts/trees" / f"{self.tree}.usda"


def load_training_scene() -> TrainingScene:
    text = resources.files("isaaclab_pruning.config.training").joinpath("scene.yaml").read_text(encoding="utf-8")
    fields = yaml.safe_load(text)
    for name in ("tree_position_m", "base_position_m"):
        fields[name] = tuple(float(value) for value in fields[name])
    return TrainingScene(**fields)


def enable_training_scene(cfg, split="train") -> None:
    """Put an environment configuration into this scene, with the targets of one split."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, not {split!r}")
    scene = load_training_scene()
    joints = cfg.robot_cfg.init_state.joint_pos
    for joint, angle in scene.start_joints_rad.items():
        names = [name for name in joints if name.endswith(f"{joint}_joint")]
        if len(names) != 1:
            raise ValueError(f"the robot has {len(names)} joints called {joint}")
        joints[names[0]] = float(angle)
    cfg.robot_cfg.init_state.pos = scene.base_position_m
    cfg.training_split = split


class TargetTable:
    """The targets of one split, from the copy's own origin. Every whole shoot is in one split only."""

    def __init__(self, scene, split, device, tree_file=None):
        path = Path(tree_file or scene.tree_file)
        found = hashlib.sha256(path.read_bytes()).hexdigest()
        if found != scene.tree_sha256:
            raise ValueError(f"{path} is not the tree the targets were chosen on")
        wanted = getattr(scene, split)
        rows = [one for one in read_cylinder_tree_usda(path) if one.record_id in wanted.get(one.part_name, ())]
        if len(rows) != sum(len(pieces) for pieces in wanted.values()) or not rows:
            raise ValueError(f"the {split} targets are not all in {path}")

        def table(values):
            return torch.as_tensor(np.array(values), device=device, dtype=torch.float32)

        self.names = [f"{one.part_name} {one.record_id}" for one in rows]
        self.position = table([one.centroid for one in rows]) + table(scene.tree_position_m)
        self.axis = table([one.orientation for one in rows])
        self.radius, self.length = table([one.radius for one in rows]), table([one.length for one in rows])

    def draw(self, count, generator=None):
        return torch.randint(len(self.names), (int(count),), device=self.position.device, generator=generator)

    def targets(self, index, origins_w) -> EpisodeTarget:
        return EpisodeTarget(
            position_w=self.position[index] + origins_w,
            axis_w=self.axis[index],
            radius_m=self.radius[index],
            length_m=self.length[index],
            confidence=torch.ones_like(self.radius[index]),
            source="training_scene",
        )
