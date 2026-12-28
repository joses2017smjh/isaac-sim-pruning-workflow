#!/usr/bin/env python3
"""Set the second step-response job beside what was written down before it ran. CPU only; standard library only.

Reads the job's rung reports, the predictions of tools/model_step_response.py that were committed before the job, and
says for each expectation of docs/MEASUREMENT_STEP_VERSIONS_2026-12-27.md whether it held, did not, or was not
measured. An expectation with a copy count that did not run is not measured at that count, and never counted as held.
Nothing about a policy is read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = "docs/evidence/step_version_predictions_2026-12-27.json"
NOTE = "docs/MEASUREMENT_STEP_VERSIONS_2026-12-27.md"
#: Report key of each version, by the name the predictions use.
VERSIONS = {"measured": "step_response", "held": "step_response_held"}
#: The counts at which a different command reaches several copies at once. One copy cannot show it.
MANY = (16, 64, 256)
#: How far a figure may be from the model's and still be called predicted. Shares are of the commanded step.
SHARE_TOLERANCE = {"measured": 0.03, "held": 0.10}
AFTER_ZERO_TOLERANCE_MM = {"measured": 0.7, "held": 1.5}
MASS_TOLERANCE_KG = 0.01


def reports(batch):
    """``{copies: report}`` for every rung that left one."""
    found = {}
    for path in sorted((Path(batch) / "rungs").glob("*/report.json")):
        report = json.loads(path.read_text())
        found[int(report["copies"])] = report
    return found


def verdict(rows):
    """``held`` when every measured row is, ``not_held`` when one is not, ``not_measured`` with no row."""
    if not rows:
        return "not_measured"
    return "held" if all(row["ok"] for row in rows) else "not_held"


def follows(found, version):
    rows = [
        {
            "copies": count,
            "ok": bool(entry["applied_in_every_copy"] and entry["orientation_held"]),
            "followed": entry["commanded_and_followed_their_own_command"],
            "commanded": entry["commanded"],
            "left_alone": entry["uncommanded_and_left_alone"],
            "uncommanded": entry["uncommanded"],
            "smallest_direction_cosine": entry["smallest_direction_cosine"],
        }
        for count in MANY
        if (entry := (found.get(count) or {}).get(VERSIONS[version])) is not None
    ]
    return rows


def near_the_model(found, predicted, version, key, field, scale, tolerance):
    """One row per count and commanded pattern: the median copy's figure against the model's."""
    rows = []
    for count in MANY:
        entry = (found.get(count) or {}).get(VERSIONS[version])
        if entry is None:
            continue
        for name, said in predicted[version]["patterns"].items():
            if key not in said:
                continue
            got = scale * entry["patterns"][name][field]["median"]
            miss = got - said[key]
            row = {"copies": count, "pattern": name, "measured": got, "predicted": said[key]}
            rows.append({**row, "ok": bool(abs(miss) <= tolerance)})
    return rows


def stops(found, stop_steps):
    """The held version comes to a stop within the stop leg, in every copy it was measured in."""
    rows = []
    for count in MANY:
        entry = (found.get(count) or {}).get(VERSIONS["held"])
        if entry is None:
            continue
        slowest = max(p["steps_to_stop"]["max"] for p in entry["patterns"].values() if p.get("steps_to_stop"))
        rows.append({"copies": count, "slowest_copy_steps": slowest, "ok": bool(slowest <= stop_steps)})
    return rows


def frame_masses(found, frames, expected_kg):
    rows = []
    for count, report in sorted(found.items()):
        masses = (report.get("body_mass") or {}).get("kg_first_copy")
        if masses is None:
            continue
        got = {name: masses.get(name) for name in frames}
        ok = all(value is not None and abs(value - expected_kg) <= MASS_TOLERANCE_KG for value in got.values())
        rows.append({"copies": count, "kg": got, "ok": bool(ok)})
    return rows


def compare(found, predictions):
    predicted = predictions["predicted"]
    expectations = {}

    def add(name, text, rows):
        measured_at = sorted({row["copies"] for row in rows})
        expectations[name] = {"text": text, "outcome": verdict(rows), "measured_at_copies": measured_at, "rows": rows}

    for number, version in enumerate(VERSIONS, 1):
        add(f"E{number}_{version}", f"{version}: every copy follows its own command", follows(found, version))
    for number, version in enumerate(VERSIONS, 3):
        rows = near_the_model(
            found, predicted, version, "share_last_third_out", "ratio_steady_out", 1.0, SHARE_TOLERANCE[version]
        )
        add(f"E{number}_{version}", f"{version}: the share covered in the last third of the out leg", rows)
    for number, version in enumerate(VERSIONS, 5):
        tolerance = AFTER_ZERO_TOLERANCE_MM[version]
        rows = near_the_model(found, predicted, version, "after_zero_mm", "after_zero_m", 1e3, tolerance)
        add(f"E{number}_{version}", f"{version}: how far the tool goes after its command is zero", rows)
    add("E7_held", "held: every copy has stopped by the end of the stop leg", stops(found, predictions["stop_steps"]))
    add(
        "E8_masses",
        "the eight frames without a mass are given 1 kg each",
        frame_masses(found, predictions["massless_frames"], predictions["frame_mass_kg"]),
    )
    return expectations


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="Also write the comparison here; never overwritten")
    args = parser.parse_args(argv)
    if args.output is not None and args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    data = (ROOT / PREDICTIONS).read_bytes()
    found = reports(args.batch_dir)
    results = json.loads((args.batch_dir / "env_speed_results.json").read_text())
    document = {
        "schema_version": 1,
        "label": "Two step versions through the PPO runner's interface. A measurement; nothing about a policy.",
        "protocol": NOTE,
        "predictions": {"path": PREDICTIONS, "sha256": hashlib.sha256(data).hexdigest()},
        "job": results,
        "copies_with_a_report": sorted(found),
        "expectations": compare(found, json.loads(data)),
        "rung_reports": {str(count): report for count, report in sorted(found.items())},
    }
    text = json.dumps(document, indent=2, allow_nan=False)
    if args.output is not None:
        args.output.write_text(text + "\n")
    print(json.dumps({name: entry["outcome"] for name, entry in document["expectations"].items()}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
