"""A simulated jaw-range sensor: the beam grid of ``jaw_beam_grid``, cast against the orchard's triangles.

The mock pruner has no sensor in its jaws. ``sensors.jaw_beam_grid`` defines the geometry of one, and until
December 2026 its reading existed only after the fact, cast offline at recorded tool poses
(``tools/cast_jaw_beams.py``). This module produces the same reading inside a running simulation: at the tool's
measured pose and the jaw closure drawn in that frame, each of the nine beams is cast from both jaw faces against
the orchard's meshes, and the distance to the first obstruction on each side is reported. The recorder publishes
it for the safety gate's optional jaw-reading input (``task.jaw_reading``).

What it is, and what it is not:

* It reads geometry only: the exported orchard (trees, posts, wires and the ground relief) placed as the
  renderer places it, and the selected spur, which follows the simulated piece once it is cut. It never reads
  the controller's tracker, which is the point of the input.
* It has no noise, no beam width and no dead zone, and the jaws themselves are not obstructions. Ranges are
  reported to 0.1 mm, the resolution of the offline readings the gate's rule was designed and scored on.
* The caster is plain numpy in double precision, so the recorder needs nothing it does not already import. The
  offline readings were cast with Open3D in single precision; ``tools/check_jaw_range_sensor.py`` measures how
  far the two are apart at recorded poses.

Nothing here imports the simulator. ``read_export_meshes`` needs ``pxr`` and is the only function that does.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from isaaclab_pruning.perception.jaw_self_mask import _quat_matrix, jaw_gap_m
from isaaclab_pruning.sensors import jaw_beam_grid as jbg

#: A side of a beam that sees no obstruction reports this (``task.jaw_reading.NO_RETURN_M``).
NO_RETURN_M = -1.0
#: Ranges are reported to this resolution, like the offline readings (0.1 mm).
RANGE_RESOLUTION_MM = 0.1
GROUND = "GROUND"
TARGET = "TARGET"
EXPORT_FILES = ("tree0.usdc", "tree1.usdc", "environment.usdc")


class TriangleSoup:
    """Triangles with an exact first-hit query for short segments that share one direction.

    Each query culls by bounding box first (one vectorised pass over every triangle) and then tests the few
    triangles left with the Moller-Trumbore intersection, both faces counted. There is no acceleration
    structure: nine short beams per control cycle do not need one."""

    def __init__(self, vertices, triangles):
        vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
        triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
        if len(triangles) and (triangles.min() < 0 or triangles.max() >= len(vertices)):
            raise ValueError("a triangle names a vertex that does not exist")
        if not np.isfinite(vertices).all():
            raise ValueError("mesh vertices must be finite")
        corners = vertices[triangles]  # (n, 3, 3)
        self.v0 = corners[:, 0].copy()
        self.e1 = corners[:, 1] - corners[:, 0]
        self.e2 = corners[:, 2] - corners[:, 0]
        self.lo = corners.min(axis=1)
        self.hi = corners.max(axis=1)

    def __len__(self):
        return len(self.v0)

    def near(self, lo, hi):
        """Indices of the triangles whose bounding box overlaps the box ``lo`` to ``hi``."""
        if not len(self.v0):
            return np.zeros(0, dtype=np.int64)
        return np.flatnonzero((self.lo <= hi).all(axis=1) & (self.hi >= lo).all(axis=1))

    def first_hit(self, origins, direction, length, candidates=None):
        """Distance along ``direction`` from each origin to its first triangle, ``inf`` if none in ``[0, length)``."""
        origins = np.asarray(origins, dtype=np.float64).reshape(-1, 3)
        direction = np.asarray(direction, dtype=np.float64).reshape(3)
        out = np.full(len(origins), np.inf)
        if candidates is None:
            ends = origins + length * direction
            candidates = self.near(np.minimum(origins, ends).min(axis=0), np.maximum(origins, ends).max(axis=0))
        if not len(candidates):
            return out
        v0, e1, e2 = self.v0[candidates], self.e1[candidates], self.e2[candidates]
        p = np.cross(direction, e2)  # (m, 3)
        det = np.einsum("ij,ij->i", e1, p)
        ok = np.abs(det) > 1e-300
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        for k, origin in enumerate(origins):
            s = origin - v0
            u = np.einsum("ij,ij->i", s, p) * inv
            q = np.cross(s, e1)
            v = (q @ direction) * inv
            t = np.einsum("ij,ij->i", e2, q) * inv
            hit = ok & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t >= 0.0) & (t < length)
            if hit.any():
                out[k] = t[hit].min()
        return out


@dataclass(frozen=True)
class JawRangeReading:
    """One reading: the gap and, per beam, the range from each jaw face (metres, ``NO_RETURN_M`` for none)."""

    gap_m: float
    near_m: tuple
    far_m: tuple

    def as_dict(self):
        return {"gap_m": self.gap_m, "near_m": list(self.near_m), "far_m": list(self.far_m)}


def _yaw(degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def mesh_label(name):
    """Short label of an export mesh key, ``<file>:<prim path>``: the prim under the root (tree0_SPUR, post2)."""
    return name.split(":")[1].split("/")[2] if name.startswith("tree") else name.split("/")[2]


def quantise_mm(distance_m, gap_m):
    """One side of a beam as the offline cast records it: millimetres to 0.1 mm, -1 when nothing is in the gap."""
    if np.isfinite(distance_m) and 0.0 <= distance_m < gap_m:
        return round(1000.0 * float(distance_m), 1)
    return -1.0


class JawRangeSensor:
    """The nine-beam grid across the jaw gap, read against a placed orchard.

    ``static`` holds everything that does not move (other wood, posts, wires, ground) and ``target`` the selected
    spur's own triangles at its starting pose. ``target_start_pose_wxyz`` is the simulated piece's pose at that
    start; give ``read`` the piece's current pose and the spur's triangles move with it."""

    def __init__(self, static, target, roll_rad, radius_m, target_start_pose_wxyz=None):
        if not isinstance(static, TriangleSoup) or not isinstance(target, TriangleSoup):
            raise ValueError("static and target must be TriangleSoup instances")
        if not len(target):
            raise ValueError("the target has no triangles")
        if not math.isfinite(roll_rad) or not math.isfinite(radius_m) or radius_m <= 0.0:
            raise ValueError("roll must be finite and the radius finite and positive")
        self.static, self.target = static, target
        self.roll_rad, self.radius_m = float(roll_rad), float(radius_m)
        self.target_start = None if target_start_pose_wxyz is None else _pose(target_start_pose_wxyz)

    @classmethod
    def from_export(
        cls,
        names,
        vertices,
        triangles,
        *,
        translation_w_m,
        yaw_degrees,
        target_tree_index,
        target_vertex_ids,
        roll_rad,
        radius_m,
        ground=None,
        target_start_pose_wxyz=None,
    ):
        """Build the sensor from the export's meshes (file-local frame), placed as the renderer places them.

        ``names[i]`` labels mesh ``i`` (``vertices[i]``, ``triangles[i]``). The selected spur is the triangles of
        ``tree<target_tree_index>_SPUR`` whose three vertices are all in ``target_vertex_ids``, as
        ``tools/study_mouth_evidence.build_scene`` splits it. ``ground`` is the relief's ``(vertices, triangles)``
        and gets the same rigid transform."""
        rotation, translation = _yaw(float(yaw_degrees)), np.asarray(translation_w_m, dtype=np.float64).reshape(3)
        spur = f"tree{int(target_tree_index)}_SPUR"
        static_v, static_t, offset = [], [], 0
        target = None
        for name, mesh_v, mesh_t in zip(names, vertices, triangles):
            placed = np.asarray(mesh_v, dtype=np.float64) @ rotation.T + translation
            faces = np.asarray(mesh_t, dtype=np.int64).reshape(-1, 3)
            if mesh_label(str(name)) == spur:
                if target is not None:
                    raise ValueError(f"the export has more than one {spur} mesh")
                selected = np.zeros(len(placed), dtype=bool)
                selected[np.asarray(target_vertex_ids, dtype=np.int64)] = True
                on_target = selected[faces].all(axis=1)
                target = TriangleSoup(placed, faces[on_target])
                faces = faces[~on_target]
            static_v.append(placed)
            static_t.append(faces + offset)
            offset += len(placed)
        if target is None:
            raise ValueError(f"the export has no {spur} mesh")
        if ground is not None:
            static_v.append(np.asarray(ground[0], dtype=np.float64) @ rotation.T + translation)
            static_t.append(np.asarray(ground[1], dtype=np.int64).reshape(-1, 3) + offset)
        static = TriangleSoup(np.concatenate(static_v), np.concatenate(static_t))
        return cls(static, target, roll_rad, radius_m, target_start_pose_wxyz)

    def _target_at(self, target_pose_wxyz):
        """The spur's triangles at the piece's current pose; the stored ones when it has not moved."""
        if target_pose_wxyz is None or self.target_start is None:
            return self.target
        now = _pose(target_pose_wxyz)
        if np.array_equal(now, self.target_start):
            return self.target
        r0, r1 = _quat_matrix(self.target_start[3:]), _quat_matrix(now[3:])
        move = r1 @ r0.T
        moved = TriangleSoup.__new__(TriangleSoup)
        moved.v0 = (self.target.v0 - self.target_start[:3]) @ move.T + now[:3]
        moved.e1, moved.e2 = self.target.e1 @ move.T, self.target.e2 @ move.T
        corners = np.stack((moved.v0, moved.v0 + moved.e1, moved.v0 + moved.e2), axis=1)
        moved.lo, moved.hi = corners.min(axis=1), corners.max(axis=1)
        return moved

    def cast(self, tool_pose_wxyz, closure_progress, target_pose_wxyz=None):
        """``(gap_m, forward, backward)``: unrounded first-hit distances from the first and the second jaw face."""
        tool = _pose(tool_pose_wxyz)  # double precision whatever the caller holds
        origins, axis, gap = jbg.beam_segments(tool, self.roll_rad, closure_progress, self.radius_m)
        ends = origins + gap * axis
        lo, hi = np.minimum(origins, ends).min(axis=0), np.maximum(origins, ends).max(axis=0)
        target = self._target_at(target_pose_wxyz)
        forward = np.full(len(origins), np.inf)
        backward = np.full(len(origins), np.inf)
        for soup in (self.static, target):
            candidates = soup.near(lo, hi)
            if len(candidates):
                forward = np.minimum(forward, soup.first_hit(origins, axis, gap, candidates))
                backward = np.minimum(backward, soup.first_hit(ends, -axis, gap, candidates))
        return gap, forward, backward

    def read_mm(self, tool_pose_wxyz, closure_progress, target_pose_wxyz=None):
        """The reading as the offline cast records it: ``(gap_mm, [[near_mm, far_mm] per beam])``."""
        gap, forward, backward = self.cast(tool_pose_wxyz, closure_progress, target_pose_wxyz)
        pairs = [[quantise_mm(near, gap), quantise_mm(far, gap)] for near, far in zip(forward, backward)]
        return round(1000.0 * gap, 3), pairs

    def read(self, tool_pose_wxyz, closure_progress, target_pose_wxyz=None):
        """The published reading, in metres: each range is the 0.1 mm value divided by 1000."""
        gap_mm, pairs = self.read_mm(tool_pose_wxyz, closure_progress, target_pose_wxyz)
        return JawRangeReading(
            gap_m=gap_mm / 1000.0,
            near_m=tuple(NO_RETURN_M if near < 0.0 else near / 1000.0 for near, _ in pairs),
            far_m=tuple(NO_RETURN_M if far < 0.0 else far / 1000.0 for _, far in pairs),
        )


def _pose(pose_wxyz):
    pose = np.asarray(pose_wxyz, dtype=np.float64)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("a pose must be seven finite values: x y z w qx qy qz")
    return pose


def expected_gap_m(closure_progress, radius_m):
    """The gap ``JawRangeSensor`` reports for a jaw closure, rounded as it is published."""
    return round(1000.0 * jaw_gap_m(closure_progress, radius_m), 3) / 1000.0


def read_export_meshes(export_dir):
    """``(names, vertices, triangles, ground)`` of an orchard export, read in this process. Needs ``pxr``.

    The same meshes ``tools/known_map_planner.stream_export`` and ``tools/orchard_ground.stream_ground`` stream to
    the offline tools: every mesh of the three USD files in the file's world frame, fan triangulated, with the
    ground relief (``environment.usdc``, prims under ``/ground/``) returned separately as one mesh."""
    from pxr import Usd, UsdGeom

    names, vertices, triangles = [], [], []
    ground_v, ground_t, ground_offset = [], [], 0
    for file_name in EXPORT_FILES:
        stage = Usd.Stage.Open(f"{export_dir}/{file_name}")
        if not stage:
            raise RuntimeError(f"could not open {export_dir}/{file_name}")
        cache = UsdGeom.XformCache()
        for prim in stage.Traverse():
            if not prim.IsA(UsdGeom.Mesh):
                continue
            path = str(prim.GetPath())
            mesh = UsdGeom.Mesh(prim)
            points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
            counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
            matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
            world = (np.c_[points, np.ones(len(points))] @ matrix)[:, :3]
            faces, start = [], 0
            for count in counts:
                face = indices[start : start + count]
                for k in range(1, count - 1):
                    faces.append((face[0], face[k], face[k + 1]))
                start += count
            faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
            if "/ground/" in path:
                if file_name == "environment.usdc":
                    ground_v.append(world)
                    ground_t.append(faces + ground_offset)
                    ground_offset += len(world)
                continue
            names.append(file_name.split(".")[0] + ":" + path)
            vertices.append(world)
            triangles.append(faces)
    ground = (np.concatenate(ground_v), np.concatenate(ground_t)) if ground_v else None
    return names, vertices, triangles, ground
