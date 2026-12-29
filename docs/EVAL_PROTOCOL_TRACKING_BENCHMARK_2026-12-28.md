# Protocol: point trackers against exact ground truth, on recorded frames (December 28, 2026)

**Registered before any candidate was run on more than two recordings.** Offline and
on a CPU. No robot moves and no GPU is used.

## The question

Most approaches that stop before the cut stop because the tracker gives up. The
October audit read three causes from the recordings: the optical flow finds too few
points, the small depth window at the edge of a thin branch also sees the
background, and a fixed count stops the tracker when the jaw covers part of the spur.
**Can the first two be repaired without making the tracker wrong?** The third is a
separate study, because its rule reacts to where the tracker sits.

## The truth

The orchard stands still until a cut, and each recorded frame has its true depth and
camera pose. The seed pixel's 3D point is read once from the first image and projected
into every later frame. A run counts from its first image to its **horizon**: the frame
at which the recorded run stopped, or the last one before the jaw began to close.
After a stop the robot stands still, and surviving a still picture shows nothing.

For each tracker, in each run:

- **false stop:** it refused at a frame where the true point could be seen;
- **wrong:** it accepted a target more than 10 mm from the truth. The cut allows the
  target to shift by 10 mm;
- **accepted while hidden:** it accepted a frame in which something stands more than
  10 mm in front of the true point.

Runs whose spur was hidden at the start have no true seed and are left out. They are
milestone P1.5.

## The trackers

`tools/tracking_benchmark.py` holds them. The repairs live in
`perception/tracker_repairs.py`. The default tracker is not changed.

| Part | Candidates |
|---|---|
| points | a matching window of 21 or 31 pixels instead of 15, with a looser return error of 1.5 or 2.0 px; **the camera's own motion as the start of the search**, alone, with the 21-pixel window, with a grid of extra points, and with both |
| depth | the nearest surface in a window of 5 or 7 pixels, where two surfaces are separated by a gap of 5, 10 or 20 mm. The tracked pixel has to lie on it |

The camera's motion comes from the robot's joints, so a real robot has it too. In the
simulator it is exact, and on a real robot it would not be.

The rule on the jaw's count is switched off for all of them, and for the reference
they are compared with. The jaw's own pixels stay excluded where the recorded run
excluded them. The recorded tracker is also replayed as it was, and has to give the
recorded states and pixels. A run where it does not is reported.

## Two halves, by spur

`tools/score_tracking_benchmark.py split` puts each spur into a development or a
held-out half. Within each kind of recorded outcome the spurs alternate, in the order
of a hash of their name. All runs of a spur stay together
([split](evidence/tracking_benchmark_split_2026-12-28.json)). Two spurs used to try the
code, tree0 12261 and 8235, are in the development half.

**The held-out half is not untouched.** The three causes were read in October from all
recordings then on disk. So the kinds of repair were chosen with these spurs in view,
though no candidate was run on them. Today's four runs of the corrected arm are a third
set that no part of that reading saw. Their four spurs were recorded before with the old arm, so only the
pictures are new. They are reported apart.

## The rule

Everything is counted by spur. A spur counts once, as the share of its runs.

A candidate **qualifies** on the development half if, against the reference,

1. no spur has more false stops than before,
2. wrong acceptances do not increase, and
3. acceptances while hidden do not increase.

Among those with fewer false stops, the one with the fewest wins. A tie goes to the
smaller median of the largest error, then to the first in the list. If none qualifies,
the default stays. The two parts are chosen separately, then joined.

The joined tracker is run **once** on the held-out half and on the corrected arm's
runs, after the choice and my expectations are committed. It is **confirmed** if, on
the held-out half, it has fewer false stops than the reference and all three
conditions above hold. Otherwise it is not, and the result says which failed.

## What this can and cannot show

- **It cannot show that a run would have finished.** The images were made for a robot
  that stopped. Only new runs can show that (milestone P1.4), and they need GPU time.
- **Depth and camera pose are perfect here.** Both repairs lean on them. How much they
  lose with real sensors is milestone P2.4.
- **Learned trackers are not in this part.** They need their own registration.
- What I know from the two trial recordings: the reference had no false stop on either,
  and the camera-motion start had a smaller largest error on both.

## Commands

```bash
python tools/score_tracking_benchmark.py split --output docs/evidence/tracking_benchmark_split_2026-12-28.json
sbatch hpc/slurm/tracking_benchmark.sbatch <clean clone> <list of runs> <new directory>
python tools/score_tracking_benchmark.py choose --split <split> --parts <directory>/part_*.json --output <choice>
python tools/score_tracking_benchmark.py verdict --tracker combined --split <split> --parts <directory>/part_*.json --output <verdict>
```
