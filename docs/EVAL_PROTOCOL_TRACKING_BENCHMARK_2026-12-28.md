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

---

# Result of round 1 — December 28, 2026

**No candidate qualified. By the registered rule the default tracker stays.** The
replayed tracker gave the recorded states and pixels in every development run it could
be compared in. 122 of the 133 development runs, over 30 spurs, could be scored. The
other 11 had no visible spur at the start
([choice](evidence/tracking_benchmark_round1_2026-12-28.json)).

Every candidate had fewer false stops in total. Each also had more than before on at
least one spur, which the rule forbids:

| Candidate | False stops (reference 13.37) | Wrong (4.14) | Spurs with more false stops |
|---|---:|---:|---|
| 21-pixel window | 9.59 | 3.12 | tree0 21268, tree1 19444 |
| 31-pixel window | 6.42 | 3.74 | tree0 8235, tree1 34125 |
| camera motion | 6.35 | 2.00 | tree0 8235, tree1 19444 |
| camera motion, 21-pixel window | 6.79 | 1.00 | tree0 8235, tree1 19444 |
| camera motion, extra points | 5.60 | 2.00 | tree0 8235; tree1 19264, 19444, 34125 |
| camera motion, extra points, 21-pixel window | 5.53 | 3.00 | tree0 8235 |
| nearest surface, 5-pixel window (all three gaps) | 7.23–7.30 | 4.14 | tree1 19444 |
| nearest surface, 7-pixel window (all three gaps) | 8.10 | 4.14 | tree0 12142; tree1 19264, 19444 |

**One of these losses is real and some are a fault of my measure.**

- **Real:** in one of the eight runs on 8235, the camera-motion trackers stop at frame
  65 while they are 2 mm from the truth.
- **A fault of the measure:** in two runs on 19444 the reference had drifted 29 mm away
  for eight or nine frames and was scored as "kept" until the spur was hidden. The
  candidates stopped one or two frames earlier, 3 to 5 mm from the truth, and that was
  scored as a loss. "False stop" says nothing about whether the tracker that did not
  stop was right.

# Round 2 — registered before its joined trackers were run

This round was written **after** seeing round 1 on the development half. It cannot be
judged there. The held-out half has not been run, and it decides.

**A better measure.** A run is **good** when the tracker was never more than 10 mm
wrong, accepted no frame in which the spur was hidden, and did not stop unless the spur
was hidden. A spur counts once, as the share of its good runs. Under this measure the
reference has 13.5 good spurs of 30 on the development half.

**Candidates.** The camera's motion alone, the nearest surface alone (5-pixel window,
10 mm gap; the three gaps gave the same answers), and the nearest surface joined with
each of the four camera-motion trackers.

**The rule on the development half.** A candidate qualifies if it has more good spurs in
total, is wrong more often on **no** spur, and accepts hidden frames no more often in
total. The one with the most good spurs wins, then the smaller median error, then the
simpler one. A spur on which it has fewer good runs is reported and does not rule it
out. That is the condition I dropped, and 8235 is why it matters.

**The rule on the held-out half.** The chosen tracker is run once. It is **confirmed**
if all of these hold, and otherwise it is not:

1. more good spurs in total than the reference,
2. not wrong more often in total, and no more hidden frames accepted,
3. a one-sided exact sign test over the spurs, better against worse, gives
   p of 0.05 or less.

The four runs of the corrected arm are too few for a test and are reported as they are.

```bash
python tools/tracking_benchmark.py --trackers baseline reference prior depth_r2_g10 prior_depth \
    prior_window_21_depth prior_dense_depth prior_dense_window_21_depth ...
python tools/score_tracking_benchmark.py choose-2 --split <split> --parts <directory>/part_*.json --output <choice>
python tools/score_tracking_benchmark.py verdict --tracker <the choice> --split <split> --parts ... --output <verdict>
```

# The choice of round 2, and what I expect — December 28, 2026, before the held-out run

**The rule chose `prior_dense_depth`:** the camera's own motion as the start of the
search, a grid of extra points on the branch, and the depth of the nearest surface
([choice](evidence/tracking_benchmark_round2_choice_2026-12-28.json)). On the
development half:

| Tracker | Good spurs of 30 | Wrong | Hidden accepted | Better / worse | Qualifies |
|---|---:|---:|---:|---|---|
| reference (today's tracker) | 13.48 | 4.14 | 3.00 | | |
| camera motion | 20.65 | 2.00 | 3.00 | 9 / 1 | yes |
| nearest surface | 19.70 | 4.14 | 3.00 | 7 / 0 | yes |
| both | 20.58 | 1.50 | 2.00 | 9 / 2 | yes |
| both, 21-pixel window | 21.14 | 2.50 | 3.00 | 9 / 2 | no: wrong more often on tree0 11727 |
| **both, extra points** | **22.90** | **2.00** | **2.00** | **13 / 1** | **yes** |
| both, extra points, 21-pixel window | 22.47 | 4.00 | 3.00 | 12 / 1 | no: wrong more often on tree0 11727 |

- **The depth rule adds nothing here once the camera's motion and the extra points are
  in.** Without it the same tracker had the same 22.90 good spurs in round 1. The rule
  still picks the joined one, because only joined trackers were candidates.
- The trackers that were in both rounds made the same decision on every frame. Their
  errors differ by at most 0.0000000000000002 m.

**What I expect on the held-out half.** Conditions 1 and 2 should hold. Condition 3 may
fail even if the tracker is as good as it looks: with no spur worse, the test needs at
least 5 better, and with one worse it needs 7. The recorded stops leave about seven
spurs where a tracker could do better. On the corrected arm's runs I expect no loss on
the three that finished. Whether it holds tree1 14884 I cannot say.

---

# Result on the held-out half — December 28, 2026

**Confirmed.** The chosen tracker follows the spur correctly in almost twice as many
held-out cases as today's, and all three registered conditions hold
([verdict](evidence/tracking_benchmark_held_out_2026-12-28.json)). It was run once, after
the choice was committed (`564cf9e`): 111 runs over 21 spurs. Three more had no visible
spur at the start.

| Condition | Today's tracker | Chosen tracker | Holds |
|---|---:|---:|---|
| 1. good spurs of 21 | 9.57 | **18.51** | yes |
| 2. wrong by more than 10 mm, in spurs | 3.50 | 1.99 | yes |
| 2. accepted while hidden, in spurs | 0.40 | 0.20 | yes |
| 3. sign test: 11 spurs better, 2 worse | | p = 0.011 | yes |

In runs: 83 of 111 good against 67, and 12 false stops against 23. The largest error,
median over the spurs, is 2.4 mm against 5.1 mm.

**What speaks against it.**

- **tree0 530 is followed less well.** In 2 of 16 runs the chosen tracker stops two or
  three frames before the jaw closes, and today's tracker does not. The nearest-surface
  rule refuses there: the pixel is not on the nearest surface.
- **It is wrong more often on two spurs.** On tree0 8175 (1 of 2 runs) it is 10.3 mm off
  for 7 frames, where today's tracker reaches 8.5 mm. On tree1 30283 it accepts one frame
  at 11 mm, on which today's tracker stops. The condition is on the total, so this does
  not change the verdict. On the development half it would have ruled the tracker out.
- **It costs more time:** 3.4 ms a frame against 2.3 ms on a CPU.

**The parts on their own**, on the same runs and not judged by the rule: camera motion
alone 16.25 good spurs, nearest surface alone 14.32.

**Does it still stop when something is really in front?** The controls for this are in
the development half. On tree0 12142 a branch covers the spur in 8 of 9 runs, and both
trackers stop on that very frame in all 8. On tree1 19444 today's tracker had drifted 29
mm away in two runs before it stopped. The chosen one stops one frame earlier, at 2.5 mm.
tree0 3721 is covered from the start, so no tracker is started. It is not perfect: on
tree1 19264, in one of two runs, both trackers accept all 8 frames in which the spur is
hidden and follow something else.

**On the corrected arm's four runs** the chosen tracker is good in all four, today's in
three. The fourth is tree1 14884, which lost its spur at frame 67. The chosen tracker
accepts that frame, 5.3 mm at most from the truth. The recording ends there, so this does
not say that the run would have finished.

**Two recordings differ from their replay,** both from frame 39 on. In both the gate was
killed on purpose at that point: the recorded tracker got no more pictures, and the arm
stood still. Without them the numbers are 18.51 and 9.56, and p is the same.

**My expectations:** conditions 1 and 2 held, as I expected. I doubted condition 3,
because I counted about seven spurs with room to improve. Eleven improved.

**What changes now.** Nothing in the runs: the default tracker stays until new runs in
the simulator show that better following gives more finished cuts (P1.4). That needs GPU
time.

# Addendum (later on December 28, 2026): the spurs are pieces of shoots

A target here is one piece of a longer shoot ([audit](AUDIT_SPUR_PIECES_2026-12-28.md)). The 56 targets lie on 40 shoots, and 10 of the 24
held-back ones share a shoot with a development target. So the held-back half was not as independent as this protocol
says. Judged again with whole shoots as units, and only on the 11 held-back shoots without a development target, all
three conditions hold: 9.75 good against 4.67, 6 better and none worse, p = 0.016, in 20 recordings. The verdict stands.
