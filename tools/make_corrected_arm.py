#!/usr/bin/env python3
"""Write a second robot asset in which eight empty frames weigh 1 g each, not the simulator's default 1 kg.

The imported robot has eight frames after the wrist that are rigid bodies without a mass
(docs/FINDING_EXTRA_ARM_MASS_2026-12-27.md). This tool leaves that robot alone. It copies its files byte for byte
under a new name and adds a mass to the eight frames in the copy's top layer. A top layer wins over the files below
it, so nothing else about the robot can change, and the tool checks that: it opens both robots and compares every
prim and every attribute.

It writes the evidence file the robot loader asks for (``PRUNING_USD_EVIDENCE``), so a run can choose the corrected
robot by name. The default robot is not changed. Needs ``pxr``: run it with the simulator's Python. CPU only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT / "hpc/inner", ROOT / "source/isaaclab_pruning"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

ASSET_ID = "ur5e_mock_pruner_light_frames_v1"
IMPORT_EVIDENCE = "docs/evidence/urdf_import_21136450.json"
EVIDENCE = "docs/evidence/corrected_arm_asset_2026-12-27.json"
#: tools/model_step_response.py lists the same frames; a test holds the two lists together.
FRAMES = (
    "ur5e__flange",
    "ur5e__tool0",
    "rotation_correction_plate__base",
    "rotation_correction_plate__tool0",
    "dovetail_male_mount__base",
    "dovetail_male_mount__tool0",
    "dovetail_female_mount__base",
    "dovetail_female_mount__tool0",
)
#: The simulator reads a mass of zero as "not given", so a frame needs some. 8 g in all, beside 374 g of tool.
FRAME_MASS_KG = 0.001
#: A 1 g ball of 5 cm radius. Zero would again mean "not given".
FRAME_INERTIA_KG_M2 = 1.0e-6
CHANGED = ("physics:centerOfMass", "physics:diagonalInertia", "physics:mass", "physics:principalAxes")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verified_source(root):
    """The imported robot's directory and top layer, after every file matches the import's own record."""
    evidence = json.loads((root / IMPORT_EVIDENCE).read_text())
    output = evidence["output"]
    for item in output["files"]:
        if sha256(root / item["path"]) != item["sha256"]:
            raise ValueError(f"not the file that was imported: {item['path']}")
    return evidence, root / output["root_layer"]


def add_masses(layer_path, frames=FRAMES, mass=FRAME_MASS_KG, inertia=FRAME_INERTIA_KG_M2):
    """Author the mass of each frame in ``layer_path``, which must compose the whole robot. Returns their paths."""
    from pxr import Gf, Usd, UsdPhysics

    stage = Usd.Stage.Open(str(layer_path), load=Usd.Stage.LoadAll)
    stage.SetEditTarget(stage.GetRootLayer())
    found = {}
    for prim in stage.Traverse():
        if prim.GetName() in frames and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            if prim.GetName() in found:
                raise ValueError(f"two bodies are called {prim.GetName()}")
            if UsdPhysics.MassAPI(prim).GetMassAttr().HasAuthoredValue():
                raise ValueError(f"{prim.GetName()} has a mass already")
            found[prim.GetName()] = prim
    if set(found) != set(frames):
        raise ValueError(f"bodies not found: {sorted(set(frames) - set(found))}")
    for prim in found.values():
        api = UsdPhysics.MassAPI.Apply(prim)
        api.CreateMassAttr(float(mass))
        api.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.0))
        api.CreateDiagonalInertiaAttr(Gf.Vec3f(float(inertia)))
        api.CreatePrincipalAxesAttr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    stage.GetRootLayer().Save()
    return {name: str(prim.GetPath()) for name, prim in found.items()}


def composed(path):
    """Every prim of a robot: its type, applied schemas, relationships and attribute values, all layers combined."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(path), load=Usd.Stage.LoadAll)
    out = {}
    for prim in stage.Traverse(Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
        values = {}
        for attribute in prim.GetAttributes():
            if attribute.HasAuthoredValue():
                values[attribute.GetName()] = repr(attribute.Get())
        for relation in prim.GetRelationships():
            values[relation.GetName()] = repr([str(target) for target in relation.GetTargets()])
        out[str(prim.GetPath())] = (str(prim.GetTypeName()), tuple(sorted(prim.GetAppliedSchemas())), values)
    return out


def difference(before, after):
    """What changed between two robots, per prim: attribute names and applied schemas."""
    if set(before) != set(after):
        raise ValueError(f"prims differ: {sorted(set(before) ^ set(after))[:5]}")
    changed = {}
    for path, (kind, schemas, values) in before.items():
        kind_after, schemas_after, values_after = after[path]
        names = {name for name in set(values) | set(values_after) if values.get(name) != values_after.get(name)}
        if kind != kind_after:
            names.add("(type)")
        if schemas != schemas_after:
            names.add(f"(schemas) {sorted(set(schemas) ^ set(schemas_after))}")
        if names:
            changed[path] = sorted(names)
    return changed


def link_masses(path):
    """The mass each rigid body carries, or None where the file gives none."""
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(path), load=Usd.Stage.LoadAll)
    out = {}
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            mass = UsdPhysics.MassAPI(prim).GetMassAttr()
            out[prim.GetName()] = float(mass.Get()) if mass.HasAuthoredValue() else None
    return out


def make(root=ROOT, asset_id=ASSET_ID):
    from import_urdf import inspect_stage

    evidence, source = verified_source(root)
    target_dir = root / "artifacts/usd" / asset_id
    if target_dir.exists():
        raise FileExistsError(f"refusing to change an asset that exists: {target_dir}")
    target = target_dir / f"{asset_id}.usda"
    try:
        shutil.copytree(source.parent / "payloads", target_dir / "payloads")
        shutil.copyfile(source, target)
        paths = add_masses(target)
        changed = difference(composed(source), composed(target))
        expected = {path: sorted([*CHANGED, "(schemas) ['PhysicsMassAPI']"]) for path in paths.values()}
        if changed != expected:
            raise ValueError(f"more than the eight masses changed: {changed}")
        provenance = json.loads((root / evidence["input"]["provenance"]).read_text())
        validation = inspect_stage(target, provenance)
    except BaseException:
        shutil.rmtree(target_dir, ignore_errors=True)
        raise

    def record(path):
        return {"path": str(path.relative_to(root)), "bytes": path.stat().st_size, "sha256": sha256(path)}

    copied = {item["path"]: item["sha256"] for item in evidence["output"]["files"]}
    files = [record(path) for path in sorted(target_dir.rglob("*")) if path.is_file()]
    for item in files:
        name = Path(item["path"]).relative_to(target_dir.relative_to(root))
        original = str(source.parent.relative_to(root) / name)
        item["unchanged_copy_of"] = original if copied.get(original) == item["sha256"] else None
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "asset_id": asset_id,
        "label": "The imported robot with a mass of 1 g on eight frames that had none. Everything else is unchanged.",
        "status": "complete",
        "ok": True,
        # The loader asks whether the robot came through the importer. It did, under the name below.
        "imported": True,
        "derived_from": {
            "asset_id": evidence["asset_id"],
            "import_evidence": {"path": IMPORT_EVIDENCE, "sha256": sha256(root / IMPORT_EVIDENCE)},
            "tool": {"path": "tools/make_corrected_arm.py", "sha256": sha256(Path(__file__))},
        },
        "frame_mass_kg": FRAME_MASS_KG,
        "frame_inertia_kg_m2": FRAME_INERTIA_KG_M2,
        "frames": paths,
        "changed_attributes_per_frame": sorted(CHANGED),
        "prims_compared": len(composed(target)),
        "masses_kg": {"before": link_masses(source), "after": link_masses(target)},
        "output": {
            "directory": str(target_dir.relative_to(root)),
            "root_layer": str(target.relative_to(root)),
            "files": files,
        },
        "stage_validation": validation,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--evidence", type=Path, default=ROOT / EVIDENCE, help="New JSON file; never overwritten")
    args = parser.parse_args(argv)
    if args.evidence.exists():
        parser.error(f"refusing to overwrite {args.evidence}")
    report = make()
    args.evidence.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: report[key] for key in ("asset_id", "prims_compared", "masses_kg")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
