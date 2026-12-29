"""Named sets of tracker repairs that a run can ask for. A run without a name keeps the default tracker.

Each value is written out, so a later change of a default in ``RepairConfig`` cannot change what a name means. A set is
never edited once a run has used it: a new choice gets a new name.
"""

from __future__ import annotations

from dataclasses import asdict

from .tracker_repairs import RepairConfig

REPAIR_SETS = {
    # For the first simulator runs. Two parts were confirmed on held-back spurs: the tracker
    # (docs/EVAL_PROTOCOL_TRACKING_BENCHMARK_2026-12-28.md) and the jaw rule
    # (docs/EVAL_PROTOCOL_JAW_RULE_2026-12-28.md).
    # Two were not. A pixel's ray through its centre changed no stop on recordings
    # (docs/evidence/pixel_centre_replay_2026-12-28.json). exclude_jaw_pixels was added after a replay of whole
    # closures: the checks above end where the jaw starts to close, and past that the point could follow the jaw.
    "live_v1": RepairConfig(
        motion_prior=True,
        lk_window_px=15,
        dense_points=True,
        dense_spacing_px=4,
        depth_rule="nearest_cluster",
        cluster_radius_px=2,
        cluster_gap_m=0.010,
        pixel_centre=0.5,
        jaw_rule="count_and_match",
        jaw_match_min_elements=30,
        jaw_match_min_correlation=0.86,
        exclude_jaw_pixels=True,
    ),
}


def registered_repairs(name):
    """The set's constants, JSON-native; a capture's report must show exactly these."""
    return {"name": name, **asdict(REPAIR_SETS[name])}
