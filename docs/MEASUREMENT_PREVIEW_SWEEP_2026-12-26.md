# Measurement: previews of never-recorded spurs (December 26, 2026)

**A measurement, not an experiment.** There is no prediction here, nothing is
graded, and no network is trained or tested. It answers two questions a second
branch finder cannot be sized without:

1. What does one preview of a new spur cost on the GPU?
2. How many of those previews could a branch finder use?

This note was committed before the job was submitted, so the rules below were
fixed before any of these spurs had been rendered.

## Why

The first branch finder ([protocol](EVAL_PROTOCOL_BRANCH_FINDER_2026-12-16.md))
found 1 of 25 and 1 of 23 held-out targets. It had 49 spurs to learn from, and
35 of them had one recording. A second attempt needs more spurs. A full
recording costs about 17 GPU-minutes, but the finder is tested on the
**preview** alone: the image the tracker is seeded on, taken at the start pose
before the arm moves. In the one run that was timed, the preview was written
63 s after the job started and the 200 frames took 16 minutes more. One run,
read from file times.

## What runs

- **One allocation of 35 GPU-minutes**, submitted once and never again. It is
  one job, not an array (`hpc/slurm/preview_sweep.sbatch`).
- **A new recorder switch**, `PRUNING_PREVIEW_ONLY=1`: the recorder stops once
  the preview images, the preview depth and its own verdict on the seed's
  visibility are written. No frame is recorded and the arm is never commanded.
  With the switch unset the recorder is unchanged.
- **One recorder process per spur**, in list order, until the list or the time
  runs out (`tools/run_preview_sweep.py`). A spur that fails or exceeds its
  7-minute limit is recorded and the next one starts. No spur starts when less
  than twice the slowest complete spur so far is left.
- **Same picture as most earlier previews:** the unchanged straight approach
  with the fixed camera mount, source daylight, raw images, path-traced at 64
  samples. Of the 204 recordings the first finder used, 138 had this mount,
  daylight and image handling, and 55 of those were this approach exactly.

## Which spurs

`docs/evidence/eval_targets_preview_sweep_2026-12-26.json`, built by
`tools/select_preview_targets.py`:

- the jaw-fit pool every earlier register was drawn from: 185 spurs on tree0
  and 259 on tree1;
- less the 63 the [ground screen](evidence/ground_screen_2026-11-25.json) puts
  beneath the ground at the home pose;
- less the 88 named in any earlier target register, which is every spur a
  recording was ever planned on.

That leaves **130 on tree0 and 175 on tree1**. Each tree's spurs are shuffled
with the seed `20261226:preview:tree<N>`, the first 30 of each are taken, and
the trees alternate, tree0 first. The list has 60 spurs, more than one
allocation is expected to reach, so the time decides where the sweep stops and
a sweep that stops early has seen both trees about equally. No spur was chosen
by hand and no image was looked at.

## What counts as usable

The test `tools/build_branch_finder_index.py` applies to a preview before a
finder may use it, unchanged:

- `preview_wrist.png` and `preview_depth.npy` exist;
- the recorder wrote the seed pixel, the known target point projected into the
  image;
- the recorder found that seed visible, by comparing the rendered depth at the
  pixel with the point's known depth;
- the pixel is at least 8 px inside the image.

`tools/summarize_preview_sweep.py` counts it. Nothing else is judged: not
whether the tracker would have held the spur, and not what the December 16
finder would have predicted. That finder is not run on these previews.

## What is recorded

Per spur: the wall time of its process, whether it timed out, and four clock
readings that split the time into the shell's preflight, the simulator's
start-up and scene build, the renderer's warm-up, and the shutdown. Over the
sweep: spurs started, previews complete, previews usable, by tree, and the
seconds per spur and per usable preview.

## If the new switch does not work

The switch cannot run on a CPU, so this job is its first run, and the job is
not repeated. If **neither of the first two spurs** leaves a complete preview,
the rest go through the unmodified recorder at its 30-frame minimum, which
writes the same preview before its first frame. Those are labelled
`short_recording`, cost several times more per spur, and are reported apart.
Two spurs, one per tree, because a single spur can fail for its own reasons:
the recorder rejects a layout that starts in contact.

## What this will not show

- **Whether more spurs help.** Nothing is trained. A finder trained on
  previews alone would also lose the approach frames the first one had.
- **A rate for the orchard.** The spurs are a seeded sample of those never
  recorded, on two trees, in one lighting, with a camera pose set from the
  known target.
- **A stable cost.** One allocation on one node. The first spur also pays for
  whatever the node has not cached.
- **Anything about the arm.** It never moves.

## Budget

The user approved this stage on December 26 at 35 GPU-minutes: one job, no
smoke run before it and no resubmission after it.

## Result — December 26, 2026

Job `22525766` ran on one A40 (`cn-r-6`) from the frozen `e4da4fd` snapshot,
from 17:48 to 18:18 (30 min 4 s of the 35 reserved). CPU job `22525858`,
chained behind it, wrote the summary from a clean clone of `e4da4fd`:
[summary](evidence/preview_sweep_summary_2026-12-26.json) (sha256
`0a495f08…`). Nothing was trained, and the December 16 finder was not run on
these previews.

**The job did not measure what a preview-only spur costs.** The first two
spurs were both refused at start-up: the recorder rejects a layout whose
start pose puts more than 5 N of contact on the robot. That check comes
before the only place the recorder uses the preview-only setting, so both
were refused before the point where the modes differ. By the fallback rule
above the sweep then used the unmodified recorder at 30 frames, from the
third spur on. The recorder's return after the preview, which is the new
mode, has still never run in the simulator.

Two parts of the new path did run, on those two refusals. The wrapper's
preview-only branch skips the frame validator and exits 0, and it did so for
both refused layouts. The simulator closes the recorder with exit 0 after an
error, which is why the ordinary path has the validator: there the same
refusal exits 1. The driver does not use the exit code. It read each report,
found the stage `settle_physical_joint_drives` and the error, and counted
neither spur as complete.

| | Count |
|---|---|
| Spurs started | 23 of the 60 listed: 12 on tree0, 11 on tree1 |
| Refused at start-up, robot contact above 5 N | 14: 7 on each tree |
| Complete previews | 9: 5 on tree0, 4 on tree1 |
| Usable by the first finder's test | 9 of 9: the seed visible and at least 8 px inside the image |
| Timed out | 0 |

| | Seconds |
|---|---|
| A refused spur | 25 to 29, median 26; the first of the job took 60 |
| A complete spur: the preview and 30 frames | 142 to 171, median 156 |
| From the recorder's launch to the preview files, in the 9 complete spurs | 29.0 to 32.2, median 29.7 |
| GPU time per usable preview, as run | 200: the loop's 1,800 s over 9 previews |

The third row was read from file times afterwards and is not in the summary.
The recorder writes its stage clock only in preview-only mode, so the
summary's stage split is empty.

**What it means for a second finder.**

- **About four in ten of these spurs gave a preview.** 9 of 23, and 14 were
  refused. With 23 spurs the rate is loose: a 95% interval (Wilson) runs from
  22% to 59%. Over the 305 never-recorded spurs that is 68 to 181 previews,
  and 119 at the rate seen. The 23 are the first of the register's seeded
  order, alternating trees, so the interval covers which spurs were drawn.
  It does not cover another approach, daylight or camera mount.
- **Every preview that was written is usable.** No seed was hidden or at the
  image border in these nine. Nine is few: an unusable rate of up to about
  30% is not ruled out.
- **As run, a usable preview cost 200 s of GPU time,** most of it the 30
  frames that were not wanted. The preview itself is on disk about 30 s after
  the launch, and a refusal costs about 26 s. At this refusal rate a
  preview-only mode that works would cost at least 70 s per usable preview:
  30 s, and 14 refusals for every 9 previews at 26 s each. That is arithmetic
  on file times. It leaves out the mode's own shutdown, and it is not a
  measurement of the mode.
- **The refusals are the larger cost,** in spurs and in time: 14 of 23
  starts. No check exists that predicts a refusal before the simulator
  starts, and none was tried. The contacts ran from 20 N to 2 × 10⁸ N.
  Values that large suggest a start pose with the arm inside wood, which a
  geometry check on CPU might catch.

**What it does not show** is unchanged from the section above: whether
previews without approach frames are enough to learn from, and anything
about a finder. A 30-frame recording stops in the middle of its approach by
design, so the nine recordings' outcomes are not results and are not graded.

**Notes on this record.**

1. *The fallback rule was too blunt, and it cost the measurement of the new
   mode.* I made it two spurs instead of one because a single spur can fail
   for its own reasons. With 14 of 23 refused, two refusals in a row are not
   rare. Both spurs' reports name the start-up stage and the contact error,
   so a rule that told a refused layout from a failure of the new mode would
   have kept the mode. The job is not resubmitted, and measuring the mode
   needs a new approval.
2. *The counts under "Which spurs" do not subtract.* 444 less 63 less 88 is
   293, not 305. Twelve spurs are both beneath the ground and in an earlier
   register (4 on tree0, 8 on tree1), and both counts were taken over the
   whole pool: 444 − (63 + 88 − 12) = 305.
3. *Start-up refusals are a known class,* recorded since September 23 as
   `rejected_layout_startup_contact`. A text search finds the same error in 57
   of the 324 earlier run directories under `artifacts/vision_robustness`.
   Those are runs, with repeats of the same spurs, so that is not a rate to
   set beside 14 of 23.
4. *Cost.* 30 min 4 s of the 35 minutes reserved. Not resubmitted.

## Correction — December 27, 2026

**"No check exists that predicts a refusal before the simulator starts, and
none was tried" is wrong.** A check has existed since October 4, and I wrote
both the sweep's selector and the Result above without looking for it.

**What exists.** The known-map planner measures, for a spur's layout, the
signed clearance between the robot's link hulls at the settled home pose and
the orchard as the recorder places it (`home_check` in
`tools/known_map_planner.py`). A clearance below zero is an overlap. The
planner was accepted only after it reproduced four refused layouts, and its
[search file](evidence/search_known_map_planner_2026-10-04.json) holds the
clearance for 442 of the 444 spurs in the pool. It marks 233 of them
`home_overlap`.

**What it says about this sweep.** Every one of the 23 started spurs is in
that file:

| | Refused at start-up | Started |
|---|---|---|
| Clearance below zero | 14, from −59 mm to −5 mm | 0 |
| Clearance above zero | 0 | 9, from 20 mm to 209 mm |

23 of 23. The figures were committed in October, so nothing about them could
have been fitted to these spurs. The comparison was made on December 27,
after the outcomes were known. Of the 60 listed spurs, the file puts 27 in
overlap.

**What not using it cost.** The 14 refused spurs took 401 s of the loop's
1,800 s. The first two of them triggered the fallback, which is why the
preview-only mode never ran.

**How far the check can be trusted.** `tools/home_overlap_check.py` reads the
committed figures and compares them with every recorder run that reached the
start-up check: 327 runs on 111 spurs
([comparison](evidence/home_overlap_cross_2026-12-27.json)). Two of the 111
are not in the search file. Of the other 109:

| Committed clearance | Refused | Started |
|---|---|---|
| Below zero | 39 | 2 |
| From zero up to 5 mm | 7 | 2 |
| 5 mm and more | 0 | 59 |

- **It agrees on 100 of 109 spurs,** counting below zero as a predicted
  refusal.
- **Seven spurs it expected to start were refused.** Their clearances run
  from 0.02 mm to 2.8 mm, and the nearest object is a trellis wire for all
  seven.
- **Two spurs it put in overlap started.** One by 0.6 mm. The other, tree0
  spur 18669, by 12.7 mm: it started in all seven of its runs.
- **The 5 mm line was drawn on December 27, from this table.** It is a
  reading of past runs, not a rule fixed before them.
- **This is not a clean test.** The 109 include the runs the model was built
  and accepted on. Without the four refused layouts of its acceptance test
  it agrees on 96 of 105. Spurs registered after October 4 were mostly drawn
  from the planner's own candidates, so they could only show that a spur
  expected to start does start.

**What changes above.**

- *"68 to 181 previews" over the 305 never-recorded spurs.* That interval
  came from 23 spurs. The search file has a figure for every one of the 305:
  175 in overlap, 10 from zero up to 5 mm, and 120 with 5 mm or more. For
  109 of the 130 that do not overlap, the model also sees the seed from the
  home pose. These are a model's counts. The 23 spurs here are the only ones
  of the 305 it has been compared with.
- *"At least 70 s per usable preview."* That assumed 14 refusals for every 9
  previews. With the overlapping spurs left out before the launch, most
  refusals would not be paid for.
- *Note 1.* A fallback rule that tells a refusal from a broken mode is now
  written (`tools/run_preview_sweep.py`). The larger miss
  was the list: 27 of its 60 spurs were ones a committed file already put in
  overlap.

The counts and times in the Result are unchanged.

**What follows.** A [second sweep](MEASUREMENT_PREVIEW_SWEEP_2_2026-12-27.md)
continues this list with each spur's clearance written into its plan before
the job.
