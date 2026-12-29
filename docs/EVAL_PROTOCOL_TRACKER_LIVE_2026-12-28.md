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

## Result of part A (December 28, 2026)

**Part A fails.** A3 holds, A1 and A2 do not, each because of one run
([all runs](evidence/closures_held_back_2026-12-28.json), code `6026d29`).

| Rule | Result |
|---|---|
| A1, the option off gives the recording | **Fails:** 31 of 32 runs |
| A2, every closure that starts is finished | **Fails:** 13 of 14 closures, on six spurs |
| A3, no wrong point while closing | Holds |

Both runs are on tree0 530, and in both the fault is in the rule:

- **A1.** In `ground-stop-530-20261216` the distance sensors stopped the run at its first
  frame. The replay gives the controller pictures and no distance sensors, so its cut state
  is "approach" where the recording says "stopped". The tracker's measurement is the same.
- **A2.** In `hold-sweep-ctl-20261006` the recorded run failed: with the default tracker the
  closure was stopped at frame 76. The recording says nothing after that. The controller with
  `live_v1` was half closed by then and still closing, with its point 0.4 mm off. The rule
  counted "not finished" and did not ask whether the recording went on.

The rule should have asked only for runs whose recording goes on to its cut. That is said
after seeing the result, so it does not change the result.

**What else it shows.**

- `live_v1` never starts to close on tree0 21386 (all five runs on the default arm) nor on
  tree0 8175 (both runs). It stops at frame 67 or 68 because the jaw covers the point. The
  default tracker cuts there, with its point 12 to 16 mm off on 21386 and 7.5 to 8.4 mm off
  on 8175. **Two spurs that are cut today are therefore expected to be lost.**
- On tree0 530 it stops before the closure in two of the five runs that get that far.
- In eight runs the default tracker stopped the arm on the way. `live_v1` is still tracking
  at the recorded stop in all eight.

**A slip, for the record.** The replay ran twice. The first time the clone was one commit
behind (`da8ef4e`), where the tool did not yet write two of the fields the verdict reads. Its
output was set aside unread and the replay repeated at `6026d29`. The two agree in every
field they share.

## A second test of the closures (registered December 28, 2026, before it is run)

Part A leaves one thing open: does the point stay on the branch through a closure, on
recordings that did not lead to the switch? There are 31 closures that have not been used for
this: the runs that made their cut with the plain default tracker, in one process and
**without** the jaw mask, on four spurs
([list](evidence/closures_without_the_mask_runs_2026-12-28.json), from
`tools/replay_through_controller.py --list-closures`). For the default they are replayed as
they were recorded. With `live_v1` the jaw mask and the closure hold are on as well, because
the set needs them.

`live_v1` is unchanged. Every recording on the list goes on to its cut, which mends both
faults of the first rule. Otherwise the rules are the same:

- **S1.** With the option off, every run gives the recording.
- **S2.** Every run in which the controller with `live_v1` starts to close, in step with the
  recorded jaw, goes on to its cut. At least eight runs on at least three spurs.
- **S3.** No measurement that says "tracking" while the jaw closes is more than 10 mm off.

The bare tracker has been over these runs up to the start of the closure, for the benchmark.
Their closures have not been looked at with the repaired tracker, nor has what the jaw mask
does to these runs.

**What it can and cannot change.** Part A stays failed. Its rule says that no simulator time
is asked for with this set after that. If the second test passes, the person who decides
about GPU time is given both results and that sentence, and decides.

## Result of the second test (December 28, 2026)

**The second test passes** ([all runs](evidence/closures_second_test_2026-12-28.json), code
`a5b5c30`, run once).

| Rule | Result |
|---|---|
| S1, the option off gives the recording | Holds: 31 of 31 runs |
| S2, every closure that starts in step is finished | Holds: 30 of 30, on four spurs (needed 8 on 3) |
| S3, no wrong point while closing | Holds: the largest error is 3.6 mm (default tracker: 6.9 mm) |

In the remaining run (`tree1-listed-repeat-r3-20260926`, tree1 14884) the controller with
`live_v1` was still approaching when the recorded jaw began to close. The recorded arm was
steered by the default tracker, so from there the replay cannot say what would have happened.

**What this is worth.** The point stays on the branch through a closure on these four spurs.
Three of them (14884, 14944, 15004) have been cut in most of this project's runs, so they are
easy ones. The test says nothing about whether an arm steered by `live_v1` reaches a
closure. Part A stays failed, and tree0 21386 and tree0 8175 are still expected to be lost.

**A field with the wrong name.** In both evidence files `mouth_to_true_point_m` is measured
from the tool's origin, which is 70 mm behind the mouth. No rule reads it. The tool now
writes it as `tool_to_true_point_m`. The files are left as they were produced.
