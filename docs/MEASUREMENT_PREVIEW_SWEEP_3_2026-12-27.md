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
