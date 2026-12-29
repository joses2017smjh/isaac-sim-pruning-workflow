"""A preview from another start than the recorder's one home pose. Off unless both variables below ask for it.

The recorder places the tree so that the target is always at one point, and the arm always waits in one pose in front
of it. ``tools/choose_start_view.py`` chooses that pose from a map instead. This is what the recorder needs to start
there: the joints to wait in, and how far the true tree is from the map the pose was chosen from.

  PRUNING_START_JOINTS_RAD   six angles, shoulder pan to wrist 3: where the arm waits; if absent, at home as ever
  PRUNING_MAP_ERROR_M        x,y,z: the tree stands this far from where the arm was told it is; 0,0,0 if absent

Only for a preview (``PRUNING_PREVIEW_ONLY=1``). A run that goes on from such a start needs an approach planned from
there, and there is none yet.

At home the arm sags seven degrees under its own weight before it is still. A chosen start is where the arm shall be,
not where it is sent, so its weight is carried from the first step on, as the environment's own control does it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

JOINTS = 6
#: The tool at rest at home, x y z w qx qy qz in the world. Every recorded run began here to within 5 mm. The camera and
#: the jaws are fixed to the tool as they are at home: a tool does not change when the arm waits elsewhere.
HOME_TOOL_POSE_WXYZ = (0.456810, 0.366885, 0.751828, -0.290633, -0.192608, 0.644367, 0.680607)
#: The UR5e's joints turn a whole turn both ways. An error on the map larger than this is no longer one.
FURTHEST_RAD, FURTHEST_ERROR_M = 2 * math.pi, 0.10


def _numbers(name, text, count, most):
    try:
        values = tuple(float(part) for part in text.split(","))
    except ValueError:
        raise ValueError(f"{name} must be {count} numbers separated by commas") from None
    if len(values) != count or not all(math.isfinite(value) and abs(value) <= most for value in values):
        raise ValueError(f"{name} must be {count} finite numbers of at most {most:g}")
    return values


@dataclass(frozen=True)
class ChosenStart:
    joints_rad: tuple[float, ...] | None = None
    map_error_m: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @classmethod
    def from_environment(cls, environ, preview_only):
        """What was asked for, or ``None`` if neither variable is there: a recording as it always was."""
        joints, error = environ.get("PRUNING_START_JOINTS_RAD"), environ.get("PRUNING_MAP_ERROR_M")
        if joints is None and error is None:
            return None
        if not preview_only:
            raise ValueError("another start or a map error is for previews only (PRUNING_PREVIEW_ONLY=1)")
        return cls(
            _numbers("PRUNING_START_JOINTS_RAD", joints, JOINTS, FURTHEST_RAD) if joints is not None else None,
            _numbers("PRUNING_MAP_ERROR_M", error, 3, FURTHEST_ERROR_M) if error is not None else (0.0, 0.0, 0.0),
        )


def carry_the_weight(robot, joint_ids, as_torch):
    """Give the drives the torque that holds the arm up where it is, so that it does not sag. Once per physics step."""
    # Here and not above: it loads torch, and the recorder reads this module before the simulator is up.
    from isaaclab_pruning.sim.control_diagnostics import jacobian_joint_columns

    columns = jacobian_joint_columns(joint_ids, joint_count=robot.num_joints, base_dofs=int(robot.num_base_dofs))
    torque = as_torch(robot.data.gravity_compensation_forces)[:, columns]
    robot.set_joint_effort_target(torque, joint_ids=joint_ids)
