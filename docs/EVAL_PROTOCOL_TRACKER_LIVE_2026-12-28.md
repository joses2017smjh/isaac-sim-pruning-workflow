# The repaired tracker in the simulator (written December 28, 2026)

## The question

On recordings the repaired tracker keeps the point far longer than the default one
([benchmark](EVAL_PROTOCOL_TRACKING_BENCHMARK_2026-12-28.md)). A recording cannot say what
happens next, because the arm in it does what it did then. **Does the arm make more cuts
with it?** That needs simulator runs.

There are two parts. Part A uses recordings and no GPU, and has to pass first. Part B is the
simulator comparison. Its targets, its analysis and its cost are added below, dated, after
Part A and before any run of it.

## What is compared

Both arms are the planned approach with the jaw mask, the closure hold and the ground in the
distance sensors' mesh list (`planned_pose_jaw_hold_ground`). The second arm also has
`tracker_repairs: live_v1` ([constants](../source/isaaclab_pruning/isaaclab_pruning/perception/repair_sets.py)).
Nothing else differs.

What stands behind each part of `live_v1`:

| Part | What it rests on |
|---|---|
| Camera motion as a prior, points on a grid, depth from the nearest surface | Confirmed on held-back spurs |
| Jaw rule: go on with 30 visible elements that match at 0.86 | Confirmed on held-back spurs |
| A pixel's ray through its centre | A replay in which no stop changed |
| `exclude_jaw_pixels` | **Two closures of one development spur.** Part A tests it |

### Why the last part exists

The benchmark ends where the jaw starts to close. `tools/replay_through_controller.py` goes
further: it drives the recorder's own controller over the recorded images, through the
closure. On one of the two recorded closures of tree1 36786 (a development spur) the tracked
point went with the closing jaw. The tracker then read the jaw's distance, 140 mm instead of
166 mm, and still said it had a good track. The gate stopped the closure. The default tracker
had finished that cut.

`exclude_jaw_pixels` does two things, and both use the jaw mask the controller already has:

- pixels on the robot's own jaw are never read as depth;
- a tracked pixel that lies under the jaw counts as covered by the jaw. The tracker then
  stops with the state it already had for that, `jaw_mask_occluded`.

**The second one widens the closure hold.** That hold goes on without vision when the jaw
mask explains the loss. Until now this state meant that too little of the patch was visible.
With the switch it also means that the point itself is covered, even when much of the patch
is not. The recorded reason string is the same in both cases;
`jaw_mask_patch_unmasked_measured` tells them apart.

## Part A: whole closures on held-back spurs

**Runs.** Every run with the jaw mask and the closure hold on a spur in the held-back half
of the benchmark's split (35 runs), except those with no seed or a hidden spur at the start.

**What is known before this is run.** The bare tracker, without `exclude_jaw_pixels` and
without the half pixel, has been over these runs up to the start of the closure. It stops at
frame 67 in every run of tree0 21386, once in two on tree0 8175, and in two of the six runs
of tree0 530. **What it does in the closures of held-back spurs has not been looked at.**

**Rules.** `live_v1` is frozen. The replay is run once.

- **A1, the wiring.** With the option off, every run gives the recorded measurement and the
  recorded state of the cut on every frame.
- **A2, the closure.** Every run in which the controller with `live_v1` starts to close goes
  on to its cut. A run whose jaw does not close in step with the recording cannot be
  followed and is left out of A2. At least eight runs on at least three spurs have to be left.
- **A3, no wrong point.** While the jaw is closing, no measurement that says "tracking" is
  more than 10 mm from the true point. That is the distance the benchmark called wrong.

**Part A passes if all three hold.** If it does not, the result is reported here, and no
simulator time is asked for with this set. The switch is not changed and tried again on
these runs.
