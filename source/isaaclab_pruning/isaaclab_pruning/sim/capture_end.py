"""When a recording may end before its planned length: some frames after a state that is never left again.

A run is final when it has stopped, or when it is home again after the cut. Over the recorded runs neither state was
ever left (tests/test_capture_end.py says how that was checked), so what is not recorded would show an arm at rest.
"""

from __future__ import annotations

FINAL_PHASES = ("stopped_failure", "complete")
#: The bundle check (tools/validate_isaac_render.py) refuses a shorter recording.
FEWEST_FRAMES = 30


def final_since(final_frame, phase, index):
    """The frame from which the run has been final without a break, or None. Leaving the state starts it again."""
    if phase not in FINAL_PHASES:
        return None
    return index if final_frame is None else final_frame


def last_frame_to_record(final_frame, frames_after, planned_frames):
    """Index of the last frame of the recording; ``final_frame`` is None while the run is still going on."""
    if final_frame is None:
        return planned_frames - 1
    return min(max(final_frame + frames_after, FEWEST_FRAMES - 1), planned_frames - 1)


def capture_end(final_frame, frames_after, planned_frames, recorded_frames, phase):
    """What the report says about how the recording ended."""
    return {
        "frames_after_final": frames_after,
        "planned_frames": planned_frames,
        "recorded_frames": recorded_frames,
        "final_frame": final_frame,
        "last_phase": phase,
        "scope": "The state was final; the frames that are missing were not recorded and are not evidence",
    }


def ended_as_planned(block, frames_after, planned_frames, recorded_frames):
    """Whether a report's block is what the option would have written for a recording of this length."""
    return block == capture_end(
        block.get("final_frame"), frames_after, planned_frames, recorded_frames, block.get("last_phase")
    ) and recorded_frames == 1 + last_frame_to_record(block.get("final_frame"), frames_after, planned_frames)
