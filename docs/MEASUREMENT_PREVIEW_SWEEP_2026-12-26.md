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
