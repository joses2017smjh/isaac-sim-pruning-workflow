# Measurement: a third preview sweep, of the spurs left that should work (December 27, 2026)

**A measurement, not an experiment.** Nothing is graded, and no network is
trained or tested. Its purpose is to add usable previews for a second branch
finder. This note, the list and each spur's expected outcome were committed
before the job was submitted.

## Which spurs

`docs/evidence/eval_targets_preview_sweep_3_2026-12-27.json`, built by
`tools/select_preview_targets.py --rest-of`. After two sweeps, 216 of the 305
never-recorded spurs have not been started. By the October 4 search file:

| | Spurs |
|---|---|
| Overlap at the settled home | 148 |
| Clear by 5 mm or more, seed not visible from home | 11 |
| **Clear by 5 mm or more, seed visible from home** | **57** |

The list is the 57, shuffled per tree with a fixed seed and alternating the
trees until both are used up. No spur was picked by hand and no image was
looked at.

## What runs

The loop of the [second sweep](MEASUREMENT_PREVIEW_SWEEP_2_2026-12-27.md), with
no change to its code: one allocation, one recorder process per spur, the
preview-only mode, the same fallback rule and picture settings. Only the list
and the time limit differ. The limit is 30 minutes, not 35.

## What is expected

- **About 50 of the 57 will start.** A spur took 31 s last time and the first
  one 60 s. The loop keeps 75 s back at the end and starts a spur only if twice
  the slowest one still fits. The time decides where it stops, and the rest of
  the list is not run later under this approval.
- **Most should be usable.** In the second sweep 34 of the 36 spurs that were
  clear and visible in the model gave a usable preview. The same share here is
  about 47 of 50.
- **The start-up check should refuse few.** Of 102 earlier spurs in the clear
  class, 1 was refused.

These are expectations and have no pass mark.

## What this will not show

- **A rate for the orchard.** The check chose every spur on the list.
- **Whether more previews help a finder.** Nothing is trained.
- **Anything about the 148 overlapping spurs.** They stay out of any set built
  from these sweeps, which leans the set towards spurs in open space.

## Budget

The user approved this on December 27: about 30 more GPU-minutes. It is one
job with a 30-minute limit. It is not resubmitted, and minutes it does not use
are approved for nothing else.

## Result — December 27, 2026

Job `22543879` ran on one RTX 8000 (`cn-gpu6`) from the frozen `2fef302`
snapshot, from 18:56 to 19:23 (27 min 5 s of the 30 reserved). The
[summary](evidence/preview_sweep_summary_3_2026-12-27.json) (sha256
`2454f331…`) was written on the CPU from a clean clone of that commit.
Nothing was trained. The job is not resubmitted.

| | Count |
|---|---|
| Spurs started | 40 of the 57 listed, 20 per tree |
| Refused at start-up | 0 |
| Complete previews | 40 |
| Usable: the seed visible and at least 8 px inside the image | **36**, 18 per tree; in the other 4 the seed was hidden |
| Timed out, or failed for another reason | 0 |

**There are now 81 usable previews of never-recorded spurs:** 9 from the first
sweep, 36 from the second and 36 from this one.

**Against what was expected:**

- **Fewer spurs ran than I expected, 40 and not about 50.** A spur took 38.0 to
  42.8 s after the first, median 40.1, against 31 s in the second sweep. That
  sweep ran on an A40 and this one on an RTX 8000. The job script allows either,
  and I took the A40's time for both. One job on each card is not a comparison
  of the cards.
- **The usable share came out a little lower:** 36 of 40, where 34 of 36 in the
  second sweep suggested about 38.
- **The start-up check refused none**, as expected of spurs in the clear class.

**A usable preview cost 45 s of GPU time,** against 54 s in the second sweep and
200 s in the first. The list had no spur that was expected to be refused, which
more than made up for the slower card.

**The model said the seed would be visible in all 40, and it was in 36.** The
four hidden ones are tree0 21506, tree0 6454, tree1 17963 and tree1 17903.
Over the two preview-only sweeps the model expected 79 of the 87 seeds to be
visible, and 72 were.

**With every earlier run added,** the home check agrees with the simulator on
200 of 215 spurs
([comparison](evidence/home_overlap_cross_2026-12-27_third.json)). In the clear
class 1 of 142 was refused.

**Left:** 17 spurs of the list were not started, and 11 more are clear and not
visible in the model. Running them needs a new approval.
