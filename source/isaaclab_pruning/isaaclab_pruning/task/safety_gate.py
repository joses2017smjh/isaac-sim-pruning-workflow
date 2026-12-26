"""The two stop-or-go checks, and the rules that combine them into one gate call.

``sensor_guard`` is the time-of-flight check the Isaac recorder runs on every fresh
sample (moved here unchanged from ``hpc/inner/render_pruning_workflow.py``).
``evaluate_cut_gate`` lives in ``simulated_cut``. ``SafetyGateReference`` combines
them the way the recorder and ``SimulatedCutController`` do, so a separate
implementation (the C++ ROS 2 node in ``ros2/pruning_sil_cpp``) can be checked
against Python call for call.

The reference covers only the stops these two checks cause. The cutter's own
temporal stops (instability or a reused frame during closure, timestamp
regression, closure-hold source checks) stay in the Python controller; the gate
never turns a controller hold into motion, and it does not need to repeat them.

Jaw presence (optional, off by default). Everything above takes the target's
position from the controller it gates, so a tracker that is confidently wrong
passes. ``jaw_presence_min_beams`` adds one input the controller does not
produce: how many beams of a grid across the jaw gap are blocked
(``sensors.jaw_beam_grid``). With it on, closure is authorized only while at
least that many beams are blocked, and a closure that continues with fewer
stops. The rule lives here and not in ``evaluate_cut_gate``, which stays a
mirror of the controller's own check. With it off, every verdict is the same as
before the rule existed.

Jaw reading (optional, off by default; December 16, 2026). Counting blocked
beams cannot tell the target from neighbouring wood, and that rule was refuted
on November 25. ``jaw_reading`` asks more of the same grid: each beam's range
from both jaw faces (``task.jaw_reading``). With it on, closure is authorized
only while the reading shows one centred spur of the claimed thickness and
nothing else between the jaws, and a closure that continues without that stops.
The claimed radius is the target estimate's. The two jaw channels are
independent; with both on, both must agree. With it off, every verdict is the
same as before this rule existed.

Per-sensor ToF (December 26, 2026; on by default at 4 cycles since later
that day). ``sensor_guard`` pools both sensors, so a sensor that reports nothing
is invisible for as long as the other one sees anything.
``tof_sensor_missing_frames`` counts each sensor's consecutive cycles without a
usable zone and stops when either count reaches the limit. It adds a stop and
removes none: the pooled rule still runs first. A gate built without a limit
gets ``TOF_SENSOR_MISSING_FRAMES_DEFAULT``. With it off (an explicit 0), every
verdict is the same as before this rule existed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import jaw_reading as jaw_reading_rule
from .jaw_reading import JawRanges, JawReadingConfig
from .simulated_cut import CutCertificate, CutConfig, CutObservation, evaluate_cut_gate

#: Below this measured ToF range the arm stops. A demo limit, not a hardware rating.
MINIMUM_CLEARANCE_M = 0.06
#: Consecutive cycles with no usable zone on either sensor before the arm stops.
MISSING_FRAMES_LIMIT = 4
TOF_REASONS = ("tof_minimum_clearance", "both_tof_missing_4_frames")
#: The per-sensor rule's limit for a gate built without one: consecutive cycles in which one sensor has no usable
#: zone before the arm stops. The pooled rule's limit. The C++ gate has the same constant
#: (``kTofSensorMissingFramesDefault``). 0 switches the rule off and has to be stated.
TOF_SENSOR_MISSING_FRAMES_DEFAULT = 4
#: One sensor had no usable zone for the configured number of consecutive cycles (left, right).
TOF_SENSOR_MISSING = ("tof_left_missing", "tof_right_missing")
OPERATOR_HOLD = "operator_hold"
GATE_LOST_DURING_CLOSURE = "gate_lost_during_closure"
#: The jaw-presence channel is required and this cycle has no usable reading.
JAW_PRESENCE_MISSING = "jaw_presence_missing"
#: The cutter is closing and fewer beams than required are blocked.
JAW_EMPTY_DURING_CLOSURE = "jaw_empty_during_closure"
JAW_PRESENCE_REASONS = (JAW_PRESENCE_MISSING, JAW_EMPTY_DURING_CLOSURE)
#: The jaw-reading channel is required and this cycle has no usable ranges.
JAW_READING_MISSING = "jaw_reading_missing"
#: The cutter is closing and the ranges do not show one centred spur and nothing else.
JAW_READING_REFUSED_DURING_CLOSURE = "jaw_reading_refused_during_closure"
JAW_READING_REASONS = (JAW_READING_MISSING, JAW_READING_REFUSED_DURING_CLOSURE)


def sensor_guard(ranges, valid, consecutive_missing, *, minimum_clearance_m=MINIMUM_CLEARANCE_M):
    """Safety gate on measured live ToF; the scripted goal is still geometry-derived.

    Returns ``(reason or None, consecutive_missing)``. A zone counts only when it is
    flagged valid, finite and positive. Both sensors' zones are pooled.
    """
    ranges, valid = np.asarray(ranges, dtype=float), np.asarray(valid, dtype=bool)
    samples = ranges[valid & np.isfinite(ranges) & (ranges > 0.0)]
    missing = consecutive_missing + 1 if not samples.size else 0
    if samples.size and samples.min() < minimum_clearance_m:
        return "tof_minimum_clearance", missing
    if missing >= MISSING_FRAMES_LIMIT:
        return "both_tof_missing_4_frames", missing
    return None, missing


def sensor_missing_guard(ranges, valid, consecutive_missing, limit):
    """The missing-frames rule for each sensor on its own.

    ``ranges`` and ``valid`` hold the left sensor's zones and then the right's, in equal halves, as the gate
    receives them. A zone counts as in ``sensor_guard``. Returns ``(reason or None, (left, right))``, the
    counts being each sensor's consecutive cycles without a usable zone. The left sensor is named first when
    both reach the limit in the same cycle.
    """
    ranges, valid = np.asarray(ranges, dtype=float).reshape(-1), np.asarray(valid, dtype=bool).reshape(-1)
    if ranges.size != valid.size or ranges.size % 2:
        raise ValueError("the per-sensor rule needs the two sensors' zones in equal halves")
    usable = (valid & np.isfinite(ranges) & (ranges > 0.0)).reshape(2, -1)
    missing = tuple(0 if usable[side].any() else int(consecutive_missing[side]) + 1 for side in (0, 1))
    for side in (0, 1):
        if missing[side] >= limit:
            return TOF_SENSOR_MISSING[side], missing
    return None, missing


@dataclass(frozen=True)
class GateCycle:
    """Everything the gate sees in one control cycle.

    ``prior_cut_phase`` and ``prior_detached`` are the cutter's state *before* this
    cycle's observation, as the controller reported it on the previous cycle.
    """

    tof_ranges: np.ndarray
    tof_valid: np.ndarray
    observation: CutObservation
    prior_cut_phase: str = "approach"
    prior_detached: bool = False
    operator_hold: bool = False
    #: Blocked beams of the jaw-gap grid in this cycle; None when there is no reading.
    jaw_beams_blocked: int | None = None
    #: Each beam's range from both jaw faces in this cycle; None when there is no reading.
    jaw_ranges: JawRanges | None = None


@dataclass(frozen=True)
class GateVerdict:
    passed: bool
    reason: str | None
    latched_reason: str | None
    tof_reason: str | None
    tof_missing_frames: int
    tof_min_range_m: float | None
    certificate: CutCertificate
    closure_authorized: bool
    #: None when the jaw-presence channel is off; otherwise whether enough beams were blocked.
    jaw_presence_ok: bool | None = None
    #: None when the jaw-reading channel is off; otherwise whether the ranges show one centred spur and no more.
    jaw_reading_ok: bool | None = None
    #: None when the per-sensor ToF rule is off; otherwise (left, right) consecutive cycles without a usable zone.
    tof_sensor_missing_frames: tuple[int, int] | None = None


class SafetyGateReference:
    """Python reference for the gate call. Latches the first stop, as the recorder does."""

    def __init__(
        self,
        config: CutConfig,
        *,
        minimum_clearance_m: float = MINIMUM_CLEARANCE_M,
        jaw_presence_min_beams: int = 0,
        jaw_reading: JawReadingConfig | None = None,
        tof_sensor_missing_frames: int = TOF_SENSOR_MISSING_FRAMES_DEFAULT,
    ):
        if isinstance(tof_sensor_missing_frames, bool) or not isinstance(tof_sensor_missing_frames, int):
            raise ValueError("tof_sensor_missing_frames must be an integer")
        if tof_sensor_missing_frames < 0:
            raise ValueError("tof_sensor_missing_frames must be non-negative")
        if isinstance(jaw_presence_min_beams, bool) or not isinstance(jaw_presence_min_beams, int):
            raise ValueError("jaw_presence_min_beams must be an integer")
        if jaw_presence_min_beams < 0:
            raise ValueError("jaw_presence_min_beams must be non-negative")
        self.config = config
        self.minimum_clearance_m = float(minimum_clearance_m)
        #: 0 switches the jaw-presence channel off.
        self.jaw_presence_min_beams = jaw_presence_min_beams
        if jaw_reading is not None:
            if not isinstance(jaw_reading, JawReadingConfig):
                raise ValueError("jaw_reading must be a JawReadingConfig or None")
            jaw_reading.validate()
        #: None switches the jaw-reading channel off.
        self.jaw_reading = jaw_reading
        #: 0 switches the per-sensor ToF rule off.
        self.tof_sensor_missing_frames = tof_sensor_missing_frames
        self.missing = 0
        self.sensor_missing = (0, 0)
        self.latched_reason: str | None = None

    def step(self, cycle: GateCycle) -> GateVerdict:
        tof_reason, self.missing = sensor_guard(
            cycle.tof_ranges, cycle.tof_valid, self.missing, minimum_clearance_m=self.minimum_clearance_m
        )
        per_sensor = self.tof_sensor_missing_frames > 0
        sensor_reason = None
        if per_sensor:
            sensor_reason, self.sensor_missing = sensor_missing_guard(
                cycle.tof_ranges, cycle.tof_valid, self.sensor_missing, self.tof_sensor_missing_frames
            )
        ranges = np.asarray(cycle.tof_ranges, dtype=float)
        usable = ranges[np.asarray(cycle.tof_valid, dtype=bool) & np.isfinite(ranges) & (ranges > 0.0)]
        certificate = evaluate_cut_gate(cycle.observation, self.config)
        required = self.jaw_presence_min_beams > 0
        blocked = cycle.jaw_beams_blocked
        reading = blocked is not None and blocked >= 0
        present = (reading and blocked >= self.jaw_presence_min_beams) if required else None
        ranged = self.jaw_reading is not None
        ranges_usable = ranged and jaw_reading_rule.usable(cycle.jaw_ranges)
        accepted = None
        if ranged:
            accepted = ranges_usable and jaw_reading_rule.accepts(
                cycle.jaw_ranges, cycle.observation.target_radius_m, self.jaw_reading
            )

        # Precedence follows the recorder: the operator, then ToF (checked before the
        # observation), then the cut gate inside SimulatedCutController.update.
        reason = None
        if cycle.operator_hold:
            reason = OPERATOR_HOLD
        elif tof_reason is not None:
            reason = tof_reason
        elif sensor_reason is not None:
            reason = sensor_reason
        elif cycle.prior_detached:
            # After detachment the target may leave view; only contact still stops.
            if cycle.observation.hazard_contact:
                reason = "hazard_contact"
        elif not certificate.safe_to_approach:
            reason = certificate.reasons[0]
        elif required and not reading:
            reason = JAW_PRESENCE_MISSING
        elif ranged and not ranges_usable:
            reason = JAW_READING_MISSING
        elif cycle.prior_cut_phase == "closing" and not certificate.ready_to_close:
            reason = GATE_LOST_DURING_CLOSURE
        elif cycle.prior_cut_phase == "closing" and required and not present:
            reason = JAW_EMPTY_DURING_CLOSURE
        elif cycle.prior_cut_phase == "closing" and ranged and not accepted:
            reason = JAW_READING_REFUSED_DURING_CLOSURE
        if reason is not None and self.latched_reason is None:
            self.latched_reason = reason
        passed = self.latched_reason is None
        return GateVerdict(
            passed=passed,
            reason=None if passed else (reason or self.latched_reason),
            latched_reason=self.latched_reason,
            tof_reason=tof_reason,
            tof_missing_frames=self.missing,
            tof_min_range_m=float(usable.min()) if usable.size else None,
            certificate=certificate,
            closure_authorized=passed
            and (
                cycle.prior_detached
                or (certificate.ready_to_close and (not required or bool(present)) and (not ranged or bool(accepted)))
            ),
            jaw_presence_ok=present,
            jaw_reading_ok=accepted,
            tof_sensor_missing_frames=self.sensor_missing if per_sensor else None,
        )
