#!/usr/bin/env python3
"""The Python reference gate replayed over rebuilt cycle records, with the node's own jaw rule. No ROS.

``tools/export_gate_parity.py`` rebuilds one record per recorded control cycle. ``replay`` runs
``SafetyGateReference`` over such records exactly as ``tools/validate_safety_gate.py`` feeds the C++ node, so the
harness (inside the ROS container) and the scorers (outside it) share one definition of what the gate should say.

``node_rules=True`` adds the one rule the node applies on top of the reference: the jaw output may advance only
on a passing cycle that authorizes closure; otherwise the node latches ``closure_without_ready_gate``. A node
latch is written into the reference, as the node's ``gate_->latch`` writes it into the C++ gate.

Jaw presence: a record may carry ``jaw_beams``, nine characters, one per beam of
``isaaclab_pruning.sensors.jaw_beam_grid`` ('.' clear, anything else blocked). ``jaw_min_beams`` above 0 switches
the reference's jaw-presence rule on and feeds it the count of blocked beams.

Jaw reading (December 16, 2026): a record may carry ``jaw_ranges``, ``{"gap_mm": ..., "ranges": [[near_mm,
far_mm], ...]}`` from the same casts. ``jaw_reading`` (a ``JawReadingConfig``) switches the reference's ranged
rule on. ``ranges_m`` is the one conversion to metres, used here and by the harness for the node's messages.
A record may instead carry the reading in metres, as a live loop publishes it; ``ranges_m`` passes it through.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "source/isaaclab_pruning") not in sys.path:
    sys.path.insert(0, str(REPO / "source/isaaclab_pruning"))

from isaaclab_pruning.task.jaw_reading import JawRanges  # noqa: E402
from isaaclab_pruning.task.safety_gate import (  # noqa: E402
    TOF_SENSOR_MISSING_FRAMES_DEFAULT,
    GateCycle,
    SafetyGateReference,
)
from isaaclab_pruning.task.simulated_cut import CutConfig, CutObservation, tool_mouth_geometry  # noqa: E402

CLOSURE_WITHOUT_READY_GATE = "closure_without_ready_gate"
CLEAR = "."


def stamp_seconds(ns):
    """Seconds exactly as the C++ node computes them from a stamp: sec + nanosec * 1e-9."""
    return float(ns // 1_000_000_000) + float(ns % 1_000_000_000) * 1e-9


def demo_config(target_id):
    # Must equal isaaclab_pruning.sim.vision_demo_controller.demo_cut_config (checked in tests).
    return CutConfig(
        selected_target_id=target_id,
        max_branch_radius_m=0.012,
        mouth_position_tolerance_m=0.008,
        stable_frames=4,
        closure_duration_s=0.6,
    )


def seeded_missing(first):
    python = first["python"]
    return python["tof_missing_frames"] - 1 if python["tof_min_range_m"] is None else 0


def pose_digest(pose):
    """A short digest of a tool pose, to check that a beam reading and a record are the same cycle."""
    return hashlib.sha256(json.dumps([float(v) for v in pose]).encode()).hexdigest()[:16]


def attach_beams(records, reading, key="beams", jaw_key="jaw_beams"):
    """Copies of ``records`` carrying one capture's beam reading (a line of jaw_beams.jsonl.gz) under ``jaw_key``.

    ``key`` is the reading to attach, or a nine-character string to use in every cycle. The join is checked on
    the cycle index, the stamp and the tool pose."""
    if len(reading["index"]) != len(records):
        raise ValueError("the beam reading and the records have different lengths")
    out = []
    for i, record in enumerate(records):
        same = (
            reading["index"][i] == record["index"]
            and reading["stamp_ns"][i] == record["stamp_ns"]
            and reading["pose_digest"][i] == pose_digest(record["tool_pose_wxyz"])
        )
        if not same:
            raise ValueError(f"cycle {record['index']}: the beam reading belongs to a different cycle")
        out.append({**record, jaw_key: reading[key][i] if key in reading else key})
    return out


def attach_ranges(records, reading, key="ranges", jaw_key="jaw_ranges"):
    """Copies of ``records`` carrying one capture's ranged reading for each cycle, checked like ``attach_beams``.

    ``key`` is ``ranges`` (the recorded pose) or ``back_ranges`` (the tool 20 mm short)."""
    joined = attach_beams(records, reading, "gap_mm", "_gap_mm")  # checks the join; returns copies
    out = []
    for record, ranges in zip(joined, reading[key]):
        gap_mm = record.pop("_gap_mm")
        out.append({**record, jaw_key: {"gap_mm": gap_mm, "ranges": ranges}})
    return out


def ranges_m(value):
    """A record's ``jaw_ranges`` as the gate's ``JawRanges`` in metres; None when the record has none.

    Casts give millimetres and -1 for a side that sees nothing; a negative range stays negative. A reading that
    is already in metres (``gap_m``, ``near_m``, ``far_m``: what the simulated sensor publishes in a live loop and
    the recorder writes down) is used exactly as it is."""
    if value is None:
        return None
    if "gap_m" in value:
        return JawRanges(
            gap_m=float(value["gap_m"]),
            near_m=tuple(float(v) for v in value["near_m"]),
            far_m=tuple(float(v) for v in value["far_m"]),
        )
    pairs = value["ranges"]
    return JawRanges(
        gap_m=float(value["gap_mm"]) / 1000.0,
        near_m=tuple(near / 1000.0 if near >= 0 else -1.0 for near, _ in pairs),
        far_m=tuple(far / 1000.0 if far >= 0 else -1.0 for _, far in pairs),
    )


def tool_above_the_ground(reading):
    """False when the tool point is beneath the ground relief in any cycle: not a physical scene."""
    return not any(flags[0] == "1" for flags in reading["beneath"])


def blocked_count(codes):
    """Blocked beams in a reading; None when the record has no reading."""
    return None if codes is None else sum(1 for code in codes if code != CLEAR)


def cycle_of(record, jaw_key=None, ranges_key=None):
    """One record as the gate sees it."""
    target = record["target"]
    mouth, closing = tool_mouth_geometry(
        tuple(record["tool_pose_wxyz"]), tuple(record["mouth_offset_tool_m"]), tuple(record["closing_axis_tool"])
    )
    observation = CutObservation(
        time_s=stamp_seconds(record["stamp_ns"]),
        vision_timestamp_s=stamp_seconds(int(round(target["vision_time_s"] * 1e9))),
        target_id=target["id"],
        target_semantic=target["semantic"],
        vision_valid=bool(target["valid"]),
        target_position_w=tuple(math.nan if v is None else v for v in target["position"]),
        target_axis_w=tuple(target["axis"]),
        target_radius_m=float(target["radius_m"]),
        mouth_position_w=mouth,
        cutter_closing_axis_w=closing,
        hazard_contact=float(record["contact_force_n"]) > 5.0,
        vision_source=target["source"],
        held_target_timestamp_s=None
        if target["held_time_s"] is None
        else stamp_seconds(int(round(target["held_time_s"] * 1e9))),
    )
    ranges = np.asarray([math.nan if v is None else v for v in record["tof_left"] + record["tof_right"]], dtype=float)
    return GateCycle(
        tof_ranges=ranges,
        tof_valid=np.isfinite(ranges),
        observation=observation,
        prior_cut_phase=record["prior_cut_phase"],
        prior_detached=record["prior_detached"],
        jaw_beams_blocked=blocked_count(record.get(jaw_key)) if jaw_key else None,
        jaw_ranges=ranges_m(record.get(ranges_key)) if ranges_key else None,
    )


def replay(
    records,
    *,
    jaw_min_beams=0,
    jaw_key=None,
    node_rules=False,
    jaw_reading=None,
    ranges_key=None,
    tof_sensor_missing_frames=0,
):
    """Verdict dicts, one per record. With ``node_rules`` each also carries the node's ``gated_jaw``.

    ``tof_sensor_missing_frames`` is the per-sensor ToF limit the replayed gate has. It defaults to 0, the rule
    off, and not to the gate's own default: the recordings this replays were made by a gate without the rule,
    and a score of a recorded run must not change when the gate's default does. Pass ``None`` for the gate's
    own default, or the limit a run recorded in its decisions (``tof_sensor_missing_limit``).
    """
    first = records[0]
    limit = TOF_SENSOR_MISSING_FRAMES_DEFAULT if tof_sensor_missing_frames is None else int(tof_sensor_missing_frames)
    reference = SafetyGateReference(
        demo_config(first["target"]["id"]),
        jaw_presence_min_beams=int(jaw_min_beams),
        jaw_reading=jaw_reading,
        tof_sensor_missing_frames=limit,
    )
    reference.missing = seeded_missing(first)
    gated_jaw = 0.0
    out = []
    for record in records:
        verdict = reference.step(cycle_of(record, jaw_key, ranges_key))
        passed, reason, latched = verdict.passed, verdict.reason, verdict.latched_reason
        authorized = verdict.closure_authorized
        if node_rules and passed:
            proposed = float(record["proposal"]["closure_progress"])
            if proposed > gated_jaw and not authorized:
                reference.latched_reason = CLOSURE_WITHOUT_READY_GATE
                passed, reason, latched, authorized = (
                    False,
                    CLOSURE_WITHOUT_READY_GATE,
                    CLOSURE_WITHOUT_READY_GATE,
                    False,
                )
            else:
                gated_jaw = proposed
        certificate = verdict.certificate
        row = {
            "passed": passed,
            "reason": reason,
            "latched_reason": latched,
            "tof_reason": verdict.tof_reason,
            "tof_missing_frames": verdict.tof_missing_frames,
            "tof_min_range_m": verdict.tof_min_range_m,
            "closure_authorized": authorized,
            "jaw_presence_ok": verdict.jaw_presence_ok,
            "jaw_reading_ok": verdict.jaw_reading_ok,
            "tof_sensor_missing_frames": None
            if verdict.tof_sensor_missing_frames is None
            else list(verdict.tof_sensor_missing_frames),
            "certificate": {
                "safe_to_approach": certificate.safe_to_approach,
                "ready_to_close": certificate.ready_to_close,
                "reasons": list(certificate.reasons),
                "mouth_distance_m": certificate.mouth_distance_m,
                "perpendicularity_error_deg": certificate.perpendicularity_error_deg,
                "vision_age_s": certificate.vision_age_s,
                "vision_source": certificate.vision_source,
                "waived_checks": list(certificate.waived_checks),
            },
        }
        if node_rules:
            row["gated_jaw"] = gated_jaw
        out.append(row)
    return out


def first_hold(verdicts, records):
    """``(record index, reason)`` of the first held cycle, or ``(None, None)``."""
    for record, verdict in zip(records, verdicts):
        if not verdict["passed"]:
            return record["index"], verdict["reason"]
    return None, None


def jaw_advances(records):
    """Indices of the cycles in which the recorded controller advanced the jaw."""
    high, out = 0.0, []
    for record in records:
        progress = float(record["proposal"]["closure_progress"])
        if progress > high:
            out.append(record["index"])
            high = progress
    return out
