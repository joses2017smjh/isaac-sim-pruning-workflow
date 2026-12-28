"""CPU seconds to load one copy's tree the way the ray-cast ToF sensor loads it, and the same tree as one mesh.

Isaac Lab's multi-mesh ray caster keeps the meshes it has loaded by prim path (BaseMultiMeshRayCaster, in
``_load_target_prim_warp_mesh``). Every copy of the environment has its own path, so for a target that does not move
it converts every copy's tree again, although the trees are identical. This repeats that function's steps with the
library's own helpers on a stage of ``--copies`` references to the task's tree, and times each copy. It leaves out
the last step, handing the vertices to the GPU.

Runs in the simulator's container, on a CPU, without starting the simulator. Set WARP_CACHE_PATH to a writable
directory: the library makes its cache folder when it is imported.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TREE = ROOT / "artifacts/trees/lpy_envy_00000.usda"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--copies", type=int, default=4)
    parser.add_argument("--tree", type=Path, default=TREE)
    parser.add_argument("--output", type=Path, help="Also write the report here; never overwritten")
    args = parser.parse_args(argv)
    if args.output is not None and args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")

    import numpy as np
    import trimesh

    from pxr import Usd, UsdGeom

    from isaaclab.sim.utils import get_all_matching_child_prims, resolve_prim_pose, resolve_prim_scale
    from isaaclab.utils.mesh import PRIMITIVE_MESH_TYPES, create_trimesh_from_geom_mesh, create_trimesh_from_geom_shape

    kinds = [*PRIMITIVE_MESH_TYPES, "Mesh"]
    stage = Usd.Stage.CreateInMemory()
    for index in range(args.copies):
        tree = stage.DefinePrim(f"/World/envs/env_{index}/Tree", "Xform")
        tree.GetReferences().AddReference(str(args.tree.resolve()))
        UsdGeom.XformCommonAPI(tree).SetTranslate((5.0 * index, 0.0, 0.0))

    def load(root):
        clock = {"find": 0.0, "convert": 0.0, "scale_and_pose": 0.0, "join": 0.0}
        mark = time.perf_counter()
        prims = get_all_matching_child_prims(root.GetPath(), lambda prim: prim.GetTypeName() in kinds, stage=stage)
        clock["find"] = time.perf_counter() - mark
        parts = []
        for prim in prims:
            mark = time.perf_counter()
            is_mesh = prim.GetTypeName() == "Mesh"
            part = create_trimesh_from_geom_mesh(prim) if is_mesh else create_trimesh_from_geom_shape(prim)
            clock["convert"] += time.perf_counter() - mark
            mark = time.perf_counter()
            part.apply_scale(resolve_prim_scale(prim))
            position, quaternion = resolve_prim_pose(prim, root)
            x, y, z, w = (float(value) for value in quaternion)
            transform = np.eye(4)
            transform[:3, :3] = trimesh.transformations.quaternion_matrix([w, x, y, z])[:3, :3]
            transform[:3, 3] = np.asarray(position, dtype=np.float64)
            part.apply_transform(transform)
            clock["scale_and_pose"] += time.perf_counter() - mark
            parts.append(part)
        mark = time.perf_counter()
        whole = trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]
        clock["join"] = time.perf_counter() - mark
        return prims, whole, {**clock, "total": sum(clock.values())}

    copies = []
    for index in range(args.copies):
        prims, whole, clock = load(stage.GetPrimAtPath(f"/World/envs/env_{index}/Tree"))
        copies.append(clock)
    single = UsdGeom.Mesh.Define(stage, "/World/single/Tree/mesh")
    faces = np.asarray(whole.faces, dtype=np.int32)
    single.CreatePointsAttr(np.asarray(whole.vertices, dtype=np.float32))
    single.CreateFaceVertexIndicesAttr(faces.reshape(-1))
    single.CreateFaceVertexCountsAttr(np.full(len(faces), 3, dtype=np.int32))
    _, again, one_mesh = load(stage.GetPrimAtPath("/World/single/Tree"))
    report = {
        "what": "CPU seconds to load one copy's tree as the ray-cast sensor does, with the library's own helpers",
        "copies": args.copies,
        "prims_per_tree": len(prims),
        "prim_types": dict(Counter(str(prim.GetTypeName()) for prim in prims)),
        "vertices": len(whole.vertices),
        "faces": len(whole.faces),
        "seconds_per_copy": copies,
        "median_seconds_per_copy": statistics.median(item["total"] for item in copies),
        "as_one_mesh": {"faces": len(again.faces), **one_mesh},
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.output is not None:
        args.output.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
