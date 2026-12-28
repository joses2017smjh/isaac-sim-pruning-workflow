# Measurement: a second preview sweep, with the home check written down first (December 27, 2026)

**A measurement, not an experiment.** Nothing is graded, and no network is
trained or tested. It answers the question the
[first sweep](MEASUREMENT_PREVIEW_SWEEP_2026-12-26.md) was run for and did not
answer, and it counts how often a CPU check agrees with the simulator:

1. What does one preview-only spur cost on the GPU?
2. Does the recorder's start-up check go the way the known-map planner's
   home-pose clearance says it will?

This note, the list and each spur's expected outcome were committed before
the job was submitted.

## Why

The first sweep started 23 spurs. The recorder refused 14 of them at
start-up, the first two among them, and the sweep's fallback rule read two
failures in a row as a broken preview-only mode. The mode never ran.

Two things were wrong, and both are changed here:

- **The fallback rule could not tell a refused layout from a broken mode.**
  A refusal comes before the two modes differ.
- **The list ignored a check that was already committed.** The planner's
  [search file](evidence/search_known_map_planner_2026-10-04.json) of October
  4 holds a home-pose clearance for every spur on the list. It puts all 14
  refused spurs in overlap and none of the 9 that started. The first note's
  correction of December 27 has the detail.

## What is expected, per spur

`tools/home_overlap_check.py` reads the October file and computes no
geometry. The list builder refuses to use it if the orchard export, the
robot description or its collision meshes differ from the ones the file was
computed from. Each spur gets:

- **its clearance** at the settled home pose, in metres;
- **the expected start-up outcome:** refused below zero, started otherwise.
  This is the October rule and the one the agreement count uses;
- **a class:** `overlap` below zero, `near_zero` from zero up to 5 mm,
  `clear` from there. Over every earlier run, 7 of the 9 spurs in the middle
  class were refused, each nearest a trellis wire, and none of 59 in the
  clear class ([comparison](evidence/home_overlap_cross_2026-12-27.json)).
  The 5 mm line was drawn from those runs on December 27;
- **whether the model sees the seed from home.** The recorder's own verdict
  on the seed is what makes a preview usable.

## Which spurs

`docs/evidence/eval_targets_preview_sweep_2026-12-27.json`, built by
`tools/select_preview_targets.py --continue-from`. 86 spurs in three parts,
run in this order:

| Part | Spurs | What the check says |
|---|---|---|
| `carried_over` | 37 | 13 overlap, 1 near zero, 23 clear |
| `near_zero` | 9 | all from 0.4 mm to 4.1 mm |
| `fresh` | 40 | all clear, from 6.7 mm to 245 mm |

- **`carried_over`** is every spur of the first list that was never started,
  in that list's order. That order was fixed on December 26, before I had
  looked at the check, and the part keeps its 13 overlapping spurs. It is
  the part that can show the check wrong in either direction.
- **`near_zero`** is every other never-recorded spur in the middle class.
  With the one in the first part, that is all 10 of them.
- **`fresh`** is 20 spurs per tree from the never-recorded spurs with 5 mm
  or more, shuffled with the seed `20261227:preview:tree<N>` and alternating
  trees. No overlapping spur is added.

The model does not see the seed from home for 13 of the 73 spurs it expects
to start: 5, 3 and 5 by part.

The launcher's own checks pass on all 86: none is beneath the ground at
home, and none on the modelled straight path.

## What runs

As the first sweep: one allocation of 35 GPU-minutes, one job, one recorder
process per spur in list order, the same picture settings. Three changes in
the loop (`tools/run_preview_sweep.py`):

- **The fallback counts only spurs that say something about the mode.** A
  spur whose layout the recorder refused does not count. If neither of the
  first two that do count leaves a complete preview in time, the rest run as
  30-frame recordings, as before.
- **A spur that runs out of time counts against the mode,** whatever files
  it left. A preview that is written and followed by a simulator that never
  exits is a mode that does not work.
- **A preview-only spur gets 180 s,** not 420 s. The first sweep's previews
  were on disk 29 to 32 s after launch.

The refusal is read from the report: the recorder writes the start-up
contact force before it decides, and all 23 reports of the first sweep carry
it.

## What is recorded

- **Per spur:** wall time, exit code, whether the layout was refused and at
  what force, the clock readings that split a preview-only run into start-up,
  scene build, render warm-up and shutdown, and the expected outcome beside
  the real one.
- **Over the sweep** (`tools/summarize_preview_sweep.py`): spurs started,
  refused, complete and usable, by list part and by mode; the time of a
  refused spur and of a complete one; how many start-up checks went as
  expected, by class; and how often the model's view of the seed matched the
  recorder's.

The shutdown is the part of the new mode that has never run. It is timed
apart from the time to the preview files.

## How long it should take

A refused spur took 25 to 29 s in the first sweep. A preview-only spur has no
measured time: about 30 s to the preview files, and a shutdown of unknown
length. At 40 s each the first part takes about 22 minutes and the second
about 5, which leaves a few minutes for the third. The time decides where the
sweep stops, as before.

## What this will not show

- **That the check is right.** It counts agreement on the spurs that run. A
  miss is a finding. A clean count is one more sample: the check has already
  missed 9 of 109 earlier spurs.
- **Whether more spurs help a finder.** Nothing is trained.
- **A rate for the orchard.** The third part is chosen by the check, so the
  share of usable previews there is not the share among all spurs.
- **A stable cost.** One allocation on one node.
- **Anything about the arm.** It never moves.

## Budget

The user approved this on December 27: one job of up to 35 GPU-minutes, no
resubmission, nothing scored. Minutes it does not use are approved for
nothing else. None of the changed code has run in the simulator. The loop's
rules are tested on a CPU with a stand-in recorder.
