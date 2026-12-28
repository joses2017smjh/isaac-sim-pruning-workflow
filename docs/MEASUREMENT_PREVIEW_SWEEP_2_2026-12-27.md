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

## Result — December 27, 2026

Job `22541543` ran on one A40 (`cn-r-1`) from the frozen `25e3107` snapshot,
from 16:07 to 16:39 (32 min 12 s of the 35 reserved). CPU job `22541544`,
chained behind it, wrote the
[summary](evidence/preview_sweep_summary_2026-12-27.json) (sha256
`8a7f9435…`). Nothing was trained. The job is not resubmitted.

**The preview-only mode works, and a spur costs about 31 s.** The fallback
was never used.

| | Count |
|---|---|
| Spurs started | 66 of the 86 listed: all of the first two parts, 20 of the third |
| Refused at start-up, robot contact above 5 N | 19 |
| Complete previews | 47 |
| Usable: the seed visible and at least 8 px inside the image | 36; in the other 11 the seed was hidden |
| Timed out, or failed for another reason | 0 |

| | Seconds |
|---|---|
| A complete spur, launch to exit | 29.7 to 33.0, median 31.2; the first of the job took 60 |
| of which: launch to the preview files | 26.9 to 30.2, median 28.0; 57 for the first |
| of which: the shutdown after the preview | 2.7 to 3.6, median 3.1 |
| A refused spur | 22 to 25, median 23 |
| GPU time per usable preview, as run | 54: the loop's 1,931 s over 36 previews |

The first sweep paid 200 s per usable preview. The shutdown, the part that
had never run, is 3 s, and every complete spur exited 0.

**The home check agreed with the simulator on 60 of 66 spurs.** Each
expectation was in the plan before the job.

| Committed clearance | Refused | Started |
|---|---|---|
| Below zero | 13 | 0 |
| From zero up to 5 mm | 5 | 5 |
| 5 mm and more | 1 | 42 |

- **All six misses are refusals it did not expect.** Five are in the middle
  class, each within 1.4 mm of a trellis wire. That class came out even:
  half started.
- **The sixth is the first miss in the clear class.** tree1 spur 33710 has
  29 mm of clearance and was refused at 49,860 N. The next section says why.
- **With every earlier run added** the check agrees on 160 of 175 spurs
  ([comparison](evidence/home_overlap_cross_2026-12-27_second.json)): 52
  refused and 2 started below zero, 12 and 7 in the middle class, 1 and 101
  in the clear class.

**The model's view of the seed matched the recorder's on 44 of 47.** It
expected all 36 usable ones. Of the 11 hidden seeds it expected 8. The other
three are tree1 32360, tree1 18562 and tree0 11074.

### Why the check missed a clear spur

The check measures clearance where the arm comes to rest. The simulator
starts the arm at the commanded pose, and the shoulder then sags by 0.12 rad,
which lowers the tool by 63 mm. At the commanded pose, spur 33710's layout
puts the pruner's base 28 mm inside the same side spur that it clears by
29 mm at rest. By the model, the arm started inside the wood.

That suggested a better rule: refuse a layout that overlaps anywhere between
the two poses. I computed it on the CPU for all 177 spurs the simulator has
judged (`tools/start_pose_clearance.py`,
[comparison](evidence/start_pose_clearance_2026-12-27.json)). **It is worse:**

| Refused when the clearance is below zero | Agrees | Refusals missed | False alarms |
|---|---|---|---|
| at the settled pose, the October rule | 162 of 177 | 13 | 2 |
| at the commanded pose | 149 of 177 | 17 | 11 |
| at any of five poses between them | 155 of 177 | 11 | 11 |

Eleven spurs overlap on the way and are clear at rest. Two were refused and
nine started, one of them from 47 mm inside. So an overlap at the start pose
explains this refusal and does not predict the next one. The October rule
stays. All of these outcomes were known when the rules were compared, so the
table chooses between them and tests none.

### What it means for a second finder

- **45 usable previews of never-recorded spurs exist:** 9 from the first
  sweep and 36 from this one.
- **216 of the 305 spurs are left.** By the committed clearances 148 overlap
  and 68 have 5 mm or more. The middle class is used up. For 57 of the 68
  the model also sees the seed from home.
- **Those 57 would take about half an hour.** In this sweep 34 of the 36
  spurs that were clear and visible in the model gave a usable preview. At
  31 s each that is about 33 s per usable preview. It is arithmetic on this
  sweep, not a measurement of the next, and it needs a new approval.

**What it does not show** is unchanged from the section above. In
particular, 34 of 36 is a rate among spurs the check chose, not among the
orchard's.

**Notes on this record.**

1. *The loop stopped with 92 s left.* It starts a spur only if twice the
   slowest complete one still fits. The slowest was the job's first, 60 s on
   a cold cache, so the rule asked for 120 s where a spur needed 31. It cost
   two or three spurs.
2. *Two of the 177 spurs in the last table are not in the October file,*
   which is why the table above it counts 175. At the settled pose the
   recomputed clearance matches that file to a micrometre on the other 175.
