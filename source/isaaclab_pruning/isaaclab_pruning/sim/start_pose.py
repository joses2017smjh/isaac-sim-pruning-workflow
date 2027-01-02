"""Another start than the recorder's one home pose. Off unless one of the two variables below asks for it.

The recorder places the tree so that the target is always at one point, and the arm always waits in one pose in front
of it. ``tools/choose_start_view.py`` chooses that pose from a map instead. This is what the recorder needs to start
there: the joints to wait in, and how far the true tree is from the map the pose was chosen from.

  PRUNING_START_JOINTS_RAD   six angles, shoulder pan to wrist 3: where the arm waits; if absent, at home as ever
  PRUNING_MAP_ERROR_M        x,y,z: the tree stands this far from where the arm was told it is; 0,0,0 if absent

For a preview (``PRUNING_PREVIEW_ONLY=1``), or for a run whose approach was planned from there
(``tools/plan_from_start.py``: ``PRUNING_APPROACH_MODE=planned_pose_standoff`` and ``PRUNING_PLANNED_TOOL_QUAT``).
Such a run does not begin at the target's true place. ``first_seed`` looks for it in the first picture, from the map.

At home the arm sags seven degrees under its own weight before it is still. A chosen start is where the arm shall be,
not where it is sent, so its weight is carried from the first step on, as the environment's own control does it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from isaaclab_pruning.perception.map_seed import seed_from_map, surface_points

JOINTS = 6
#: Wood in the first picture that runs further than this from the map's direction would not be cut square, or is not the
#: wood the map meant. It is the cut check's own limit.
SEED_OFF_MAP_DEG = 15.0
#: The wood nearest to the map's point is the edge of the shoot whenever the map is off to the side. The tracker begins
#: on a small window of depth around its first pixel, and refuses a window that holds the shoot and what is behind it.
#: So the first pixel is moved towards the middle of that wood, by no more than the radius measured for it.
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
    def from_environment(cls, environ, preview_only, planned=False):
        """What was asked for, or ``None`` if neither variable is there: a recording as it always was.

        ``planned``: this run has an approach planned to a tool orientation of its own."""
        joints, error = environ.get("PRUNING_START_JOINTS_RAD"), environ.get("PRUNING_MAP_ERROR_M")
        if joints is None and error is None:
            return None
        if not (preview_only or planned):
            raise ValueError(
                "another start or a map error needs PRUNING_PREVIEW_ONLY=1, or a planned approach with its orientation"
            )
        return cls(
            _numbers("PRUNING_START_JOINTS_RAD", joints, JOINTS, FURTHEST_RAD) if joints is not None else None,
            _numbers("PRUNING_MAP_ERROR_M", error, 3, FURTHEST_ERROR_M) if error is not None else (0.0, 0.0, 0.0),
        )


def tracker_begins(depth, pixel_xy, tracker):
    """Whether the tracker can begin at a pixel: its own test of the depth around it, with its own numbers.

    ``tracker`` is its configuration as a report has it. A test holds this to the tracker's ``_depth_sample``."""
    (x, y), reach = pixel_xy, int(tracker["depth_radius_px"])
    if x - reach < 0 or y - reach < 0 or x + reach >= depth.shape[1] or y + reach >= depth.shape[0]:
        return False
    values = depth[y - reach : y + reach + 1, x - reach : x + reach + 1]
    valid = np.isfinite(values) & (values >= tracker["min_depth_m"]) & (values <= tracker["max_depth_m"])
    if valid.mean() < tracker["min_depth_valid_fraction"]:
        return False
    low, middle, high = np.percentile(values[valid], [10, 50, 90])
    if high - low > tracker["max_depth_spread_m"]:
        return False
    return bool(valid[reach, reach]) and abs(values[reach, reach] - middle) <= tracker["max_depth_spread_m"]


def into_the_wood(depth, points, pixel_xy, radius_m, tracker):
    """From the pixel nearest to the map's point towards the middle of the wood it lies on, or None.

    Of the pixels no further than ``radius_m`` from it across the view on which the tracker can begin, the one furthest
    from the edge of that wood in the picture, and of those the nearest. Across the view and not in space: at the edge
    of a round shoot the surface falls away, and a radius in space reaches one pixel."""
    x, y = pixel_xy
    with np.errstate(invalid="ignore"):
        wood = np.abs(depth - depth[y, x]) <= tracker["max_depth_spread_m"]
        near = np.linalg.norm(points[..., :2] - points[y, x, :2], axis=-1)
    from_edge = cv2.distanceTransform(np.pad(wood, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1]
    rows, columns = np.nonzero(wood & (near <= radius_m))
    order = np.lexsort((near[rows, columns], -np.round(from_edge[rows, columns])))
    for row, column in zip(rows[order], columns[order], strict=True):
        if tracker_begins(depth, (int(column), int(row)), tracker):
            return int(column), int(row)
    return None


def first_seed(depth_m, camera_matrix, map_point, map_axis, tracker):
    """Where the tracker shall begin, from the first picture and the map, both in the camera's frame.

    ``pixel_xy``, ``point_optical_m``, ``axis_optical``, ``radius_m`` and ``off_the_map_deg``, with ``refused`` when
    there is no wood to begin on or it runs another way than the map says. Ready for a report.

    ``tracker`` is the tracker's configuration as a report has it. ``nearest_pixel_xy`` is the wood nearest to the map's
    point, and ``pixel_xy`` the middle of that wood, where the tracker can begin."""
    seed = seed_from_map(depth_m, camera_matrix, map_point)
    if "refused" in seed:
        return {"refused": seed["refused"]}
    nearest = [int(value) for value in seed["pixel_xy"]]
    points = surface_points(depth_m, camera_matrix)
    pixel = into_the_wood(points[..., 2], points, nearest, seed["radius_m"], tracker)
    if pixel is None:
        return {"refused": "the tracker cannot begin on the wood near the map point", "nearest_pixel_xy": nearest}
    point = points[pixel[1], pixel[0]]
    axis, told = np.asarray(seed["axis"], float), np.asarray(map_axis, float)
    along = abs(float(axis @ told)) / (np.linalg.norm(axis) * np.linalg.norm(told))
    off = math.degrees(math.acos(min(1.0, along)))
    found = {
        "pixel_xy": list(pixel),
        "point_optical_m": [float(value) for value in point],
        "axis_optical": axis.tolist(),
        "radius_m": float(seed["radius_m"]),
        "gap_to_map_m": float(seed["gap_m"]),
        "off_the_map_deg": off,
        "nearest_pixel_xy": nearest,
        "moved_into_the_wood_m": float(np.linalg.norm(point - np.asarray(seed["point"], float))),
    }
    if off > SEED_OFF_MAP_DEG:
        found["refused"] = "the wood near the map point runs another way than the map says"
    return found


def carry_the_weight(robot, joint_ids, as_torch):
    """Give the drives the torque that holds the arm up where it is, so that it does not sag. Once per physics step."""
    # Here and not above: it loads torch, and the recorder reads this module before the simulator is up.
    from isaaclab_pruning.sim.control_diagnostics import jacobian_joint_columns

    columns = jacobian_joint_columns(joint_ids, joint_count=robot.num_joints, base_dofs=int(robot.num_base_dofs))
    torque = as_torch(robot.data.gravity_compensation_forces)[:, columns]
    robot.set_joint_effort_target(torque, joint_ids=joint_ids)
