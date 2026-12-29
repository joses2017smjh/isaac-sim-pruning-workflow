"""A recording that may end early, and the checks that accept only the end that was asked for.

That a final state is never left was checked on the recordings themselves, not here: over the 245 recorded runs that
reached one by December 28, 2026, cutting each off by this rule 10 frames later changed no check of its grade.
"""

import json

import pytest

from isaaclab_pruning.sim.capture_end import capture_end, ended_as_planned, final_since, last_frame_to_record


@pytest.mark.parametrize(
    "final_frame,after,planned,last",
    [
        (None, 10, 200, 199),  # never final: the whole recording
        (60, 10, 200, 70),
        (3, 10, 200, 29),  # the bundle check wants 30 frames
        (195, 10, 200, 199),
        (3, 10, 20, 19),
    ],
)
def test_the_last_frame(final_frame, after, planned, last):
    assert last_frame_to_record(final_frame, after, planned) == last


def test_a_state_that_is_left_does_not_end_the_recording():
    # One frame of contact makes a stop that the next frame may lift again.
    phases = ["vision_approach", "stopped_failure", "vision_approach", "stopped_failure", "stopped_failure"]
    since, seen = None, []
    for index, phase in enumerate(phases):
        since = final_since(since, phase, index)
        seen.append(since)
    assert seen == [None, 1, None, 3, 3]


def test_only_the_recording_the_option_would_write_is_accepted():
    good = json.loads(json.dumps(capture_end(60, 10, 200, 71, "stopped_failure")))
    assert ended_as_planned(good, 10, 200, 71)
    assert ended_as_planned(capture_end(None, 10, 200, 200, "retreat"), 10, 200, 200)
    assert not ended_as_planned(good, 10, 200, 70)  # frames are missing
    assert not ended_as_planned(good, 12, 200, 71)  # another option
    assert not ended_as_planned({**good, "final_frame": None}, 10, 200, 71)  # ended although nothing was final
    assert not ended_as_planned({**good, "planned_frames": 300}, 10, 200, 71)
    assert not ended_as_planned({}, 10, 200, 71)
