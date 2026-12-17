"""A ranged reading of the jaw gap: one centred spur of the claimed thickness, and nothing else between the jaws.

This is the gate's copy of the rule registered in ``tools/jaw_reading_rules.py`` on November 25, 2026 and scored
on held-out recordings (docs/EVAL_PROTOCOL_JAW_READING_2026-11-25.md). That file works in millimetres on readings
cast offline and is left as it was registered; this one works in metres, the unit of every gate input, and is
what ``SafetyGateReference`` and the C++ gate call. ``tests/test_jaw_reading_gate.py`` holds the two to the same
answers.

Every beam of a grid across the jaw gap (``sensors.jaw_beam_grid``) reports how far from each jaw face its first
obstruction is. So an obstruction has a thickness along the closing axis and a centre relative to the middle of
the gap. A beam is *spur-like* when its obstruction is centred within ``centre_max_m`` of the middle of the gap
and is no thicker than the claimed spur's diameter plus ``thickness_slack_m``. The reading is accepted when at
least ``min_spur_beams`` beams are spur-like and no beam sees anything else.

On December 16, 2026 the user decided that refusing a cut with other wood between the jaws is the intended
behaviour. It blocks every recorded cut on tree0 8235, whose spur has a neighbour in the gap.

No sensor produces this reading yet. The numbers are demo limits, not hardware ratings.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

CLEAR, SPUR, FOREIGN = "clear", "spur", "foreign"
#: A side of a beam that sees no obstruction reports a negative range.
NO_RETURN_M = -1.0
#: Limits are inclusive, with this allowance for floating-point rounding. Casts quantise ranges to 0.1 mm, so many
#: recorded beams sit exactly on the 6 mm limit, and in metres the arithmetic can land a few attometres either
#: side of it. With the allowance the rule gives the exact decimal answer on every recorded reading; without it,
#: 131 readings at recorded poses flip (tools/build_jaw_reading_fixture.py checks this). A nanometre is far below
#: anything a sensor resolves. Near + far can also exceed the gap by a little on a beam that grazes the spur; like
#: the registered rule, this rule does not treat that as an error.
LIMIT_ROUNDING_ALLOWANCE_M = 1.0e-9


@dataclass(frozen=True)
class JawReadingConfig:
    #: An obstruction's centre may be this far from the middle of the gap. 8 mm, the gate's mouth tolerance, since
    #: December 16, 2026, as the fresh-closure protocol registered once W1 to W3 held; 6 mm was the November limit.
    centre_max_m: float = 0.008
    #: An obstruction may be this much thicker than the claimed spur's diameter.
    thickness_slack_m: float = 0.002
    #: Spur-like beams needed to accept.
    min_spur_beams: int = 2

    def validate(self) -> None:
        for name in ("centre_max_m", "thickness_slack_m"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if self.centre_max_m <= 0.0 or self.thickness_slack_m < 0.0:
            raise ValueError("centre_max_m must be positive and thickness_slack_m non-negative")
        if isinstance(self.min_spur_beams, bool) or not isinstance(self.min_spur_beams, int):
            raise ValueError("min_spur_beams must be an integer")
        if self.min_spur_beams < 1:
            raise ValueError("min_spur_beams must be at least 1")


@dataclass(frozen=True)
class JawRanges:
    """One reading of the grid. ``near_m[i]`` and ``far_m[i]`` are beam ``i``'s distances from the first and the
    second jaw face to its first obstruction, negative when that side sees none. ``gap_m`` is the distance
    between the two faces."""

    gap_m: float
    near_m: tuple[float, ...]
    far_m: tuple[float, ...]


def usable(ranges: JawRanges | None) -> bool:
    """Whether the rule can be applied: a finite positive gap and one finite pair of ranges per beam."""
    if ranges is None:
        return False
    near, far = tuple(ranges.near_m), tuple(ranges.far_m)
    if not near or len(near) != len(far):
        return False
    if not math.isfinite(ranges.gap_m) or ranges.gap_m <= 0.0:
        return False
    return all(math.isfinite(value) for value in near + far)


def beam_kind(near_m: float, far_m: float, gap_m: float, radius_m: float, config: JawReadingConfig) -> str:
    """What one beam's two ranges say: clear, a spur-like obstruction, or something else.

    A beam that one side sees blocked and the other does not is not explained by a spur and counts as foreign.
    The arithmetic is the registered rule's, in metres, with the limits compared inclusively up to
    ``LIMIT_ROUNDING_ALLOWANCE_M``."""
    if near_m < 0.0 and far_m < 0.0:
        return CLEAR
    if near_m < 0.0 or far_m < 0.0:
        return FOREIGN
    thickness = gap_m - near_m - far_m
    centre = near_m + thickness / 2.0 - gap_m / 2.0
    allowance = LIMIT_ROUNDING_ALLOWANCE_M
    if (
        abs(centre) <= config.centre_max_m + allowance
        and thickness <= 2.0 * radius_m + config.thickness_slack_m + allowance
    ):
        return SPUR
    return FOREIGN


def read(ranges: JawRanges, radius_m: float, config: JawReadingConfig) -> dict:
    """``{"accept", "spur_beams", "foreign_beams"}`` for one usable reading of the grid."""
    kinds = [beam_kind(near, far, ranges.gap_m, radius_m, config) for near, far in zip(ranges.near_m, ranges.far_m)]
    spur, foreign = kinds.count(SPUR), kinds.count(FOREIGN)
    return {"accept": spur >= config.min_spur_beams and foreign == 0, "spur_beams": spur, "foreign_beams": foreign}


def accepts(ranges: JawRanges, radius_m: float, config: JawReadingConfig) -> bool:
    return bool(read(ranges, radius_m, config)["accept"])
