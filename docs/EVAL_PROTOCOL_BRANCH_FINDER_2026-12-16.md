# A learned seed for the cut point — protocol, December 16, 2026

Registered **before** any model is trained on a test fold. On December 16,
2026 the user asked for a learned policy that tells the robot where the branch
is, instead of relying on the coordinates, and chose this order: a branch
finder tested **offline** first, closed-loop runs only if the offline test
passes.

## What it replaces, and what it does not

The scripted demo is told once where the target is. The recorder projects the
known target point into the wrist camera and hands that pixel to the tracker
(`hpc/inner/render_pruning_workflow.py`, "Known selected component projected
once"). From there the tracker and the servo use images only.

The branch finder replaces **that one projection**: a network reads the first
wrist RGB-D image and returns the seed pixel.

It does not replace the map. The orchard is still placed so that the selected
spur sits at the same point in front of the robot, so the target is in much
the same part of the image in every recording, and "which spur" is answered by
that placement. The planned approach orientation and the gate's target
identity also still come from the map. Nothing in the recorder or the
controller uses the network today.

## Data

The recordings already hold the labels. Every frame has the wrist image, the
depth, the camera pose and the known target point; projecting the point into
the image gives the label. Labels are **privileged**: they come from the map
and are used to train and to score, never as an input.

- **Recordings:** the 204 the ground audit found with nothing beneath the
  ground ([audit](evidence/ground_audit_2026-11-25.json)). The 29 with the
  robot beneath the ground are left out. Recordings made today are not added.
- **Targets:** 49 spurs. Tree0 has 23 targets in 70 recordings, tree1 has 26
  in 134.
- **Images:** each recording's preview, the image the tracker was seeded on,
  and every second approach frame before the jaw starts to close or the run
  stops. A working-tree build of the index counted 1,329 frames on tree0 and
  4,093 on tree1; the registered index is rebuilt from a clean clone
  (`tools/build_branch_finder_index.py`).
- **Uneven:** target 14944 has 46 recordings and 15004 has 25, while 35 of the
  49 targets have one. Training draws every target equally often.

## Folds

Two, by tree, so that no test spur is on the tree the network was trained on.

| Fold | Trained on | Tested on |
|---|---|---|
| `tree0_to_tree1` | tree0: previews and approach frames | tree1: previews |
| `tree1_to_tree0` | tree1: previews and approach frames | tree0: previews |

Every fourth target of the training tree, by component number, is held back
as validation and picks the epoch: 5 of tree0's 23 targets and 6 of tree1's 26.
The rule was fixed before the list was looked at, and it puts tree1's
most-recorded target, 14944, in validation, so that fold trains without its
46 recordings. The epoch is picked on the mean error per validation target, so
14944 does not pick it alone. The test tree picks nothing.

## Model and training

`isaaclab_pruning.perception.branch_finder`: a small U-Net, about 1.1 million
weights, trained from scratch. Four input channels (RGB and depth clipped at
2 m), one output heatmap at full resolution, 480 by 320. The label is a
Gaussian 2.5 px wide; the loss is the penalty-reduced focal loss. The seed is
the heatmap's peak.

Settings are fixed in `tools/train_branch_finder.py` (`CONFIG`): 30 epochs of
80 steps, batch 16, AdamW at 2e-3 on a one-cycle schedule, shifts up to 32 by
24 px, brightness and colour jitter, seed 20261216. Images are drawn with
replacement, so both folds train for the same 2,400 steps whatever their size.
One training per fold. Changing a setting is a new experiment.

## What counts as a hit

The predicted seed and the oracle seed are both lifted to 3-D with the recorded
depth. The prediction is a **hit** when the two surface points are within
**8 mm**, the size of the gate's mouth tolerance. The target is 0.38 to 0.40 m
from the camera in every preview, where 8 mm is six and a half pixels. A seed
that falls past the spur's edge lands on the background and is a miss, as it
would be for the tracker.

A target with several recordings counts once: it is hit when more than half of
its previews are. Previews whose oracle seed the recorder itself found not
visible are left out (8 on tree1, none on tree0): there is nothing to land on.
That leaves 126 previews of 25 targets to test on tree1, and 70 previews of 23
targets on tree0.

## Baselines that learn nothing

Scored on the same images.

- **Fixed pixel.** The mean oracle seed pixel of the training tree's previews.
  It measures how much of the answer is the placement.
- **Nearest surface, narrow box.** The nearest depth inside a box around that
  pixel, two standard deviations of the training tree's seed pixels wide each
  way.
- **Nearest surface, wide box.** The same, with the box widened by the training
  shift (32 by 24 px), so it covers every place the network was shown a label.

The two trees put the seed in different places (below), so the fixed pixel and
the narrow box start with a handicap: with tree0's numbers the narrow box ends
near x = 273 px while tree1's seeds average 280. The wide box is the fairer
comparison, and L3 is the bar that does not depend on a baseline.

## What has already been seen

- The recordings, and where the oracle seed falls in the preview. On tree0 its
  mean is (222, 104) px with a standard deviation of (26, 21) px; on tree1,
  (280, 110) px and (21, 15) px. The two trees differ by 58 px across the
  image, more than two standard deviations, so the fixed pixel is expected to
  miss most held-out targets. It is kept because it says how much of the
  answer the placement alone gives.
- Which targets fall in validation (above).
- No network has been trained on a test fold and no test-fold prediction
  exists. The smoke run below predicted validation previews of the training
  tree only.

## Smoke run (not scored)

Before registration, `--smoke` trained two epochs on 16 tree0 recordings and
predicted the validation previews among them, on a GPU, to check that the
loader, the loop and the output work. It read no tree1 image, and the scorer
refuses its output.

- Job `22430891`, 24 s on an H100: 249 training images of 12 targets, no image
  dropped, four validation previews predicted. The loss fell from 4.28 to 3.15
  and the validation error from 37 to 29 px in thirty steps. That says the loop
  runs. It says nothing about L1 to L3.
- An earlier attempt, job `22430852`, aborted in 32 s inside cuDNN: the login
  shell's CUDA modules were ahead of the libraries the torch wheel ships. The
  job script now clears that path. Job `22430861` was cancelled while pending
  and used no GPU time.

## Pre-registered predictions

Scored by `tools/score_branch_finder.py`, committed with this protocol.

- **L0 — both folds are scored.** The index and each fold's training come from
  a clean clone at the commit the scorer runs from, with the registered
  settings; the predictions cover exactly the held-out previews; and no target
  of the test tree was trained or validated on. A training the time limit cut
  short is still scored, and the verdict file says how many epochs ran.
- **L1 — it beats the fixed pixel.** In each fold the network's seed hits more
  held-out targets than the fixed pixel. *Refuted* if it does not in either
  fold.
- **L2 — it beats the nearest surface.** In each fold the network's seed hits
  more held-out targets than the nearest-surface baseline, with the narrow box
  and with the wide one. *Refuted* if it does not, for either box in either
  fold.
- **L3 — the bar for a closed-loop run.** The network hits at least **80%** of
  held-out targets in each fold. Reported as met or not met.

L1 is expected to hold for the reason above and says little. I do not know
whether L2 or L3 will hold: forty-nine spurs is a small set to learn from, and
the hit region is at most thirteen pixels across. They are registered so that the
answer cannot be chosen afterwards.

Reported without a prediction: hits per preview, the median pixel error of each
method, and which targets were missed.

## What follows from the result

- **L3 met:** a closed-loop arm with the learned seed is proposed, with its own
  protocol and GPU budget, for the user to approve. It is not run under this
  protocol.
- **L3 not met:** no closed-loop run. The result says which targets were
  missed and what the baselines did on them.

## What this cannot show

- **It is offline.** A hit means the seed lands within 8 mm of the oracle's
  surface point in the first image. It does not show that the tracker locks or
  that a cut succeeds.
- **One orchard, one renderer, two trees.** It is not a field detector.
- **The map still places the robot.** The network is not asked which of the
  spurs in the image is the target.
- **One training per fold.** No estimate of how much the result moves with the
  seed.
- **Exact labels.** Depth and camera pose are exact in the simulator.

## Cost

The cap is 120 GPU-minutes of the day's 700. One job trains both folds, with a
25-minute limit on each fold's training and a 75-minute limit on the job.
Building the index and scoring are CPU work.

## Submission — December 16, 2026

Registered at `9067dd4`; CI was green there.

- **Index.** Built on a CPU from a clean clone of `9067dd4`: 204 recordings,
  1,329 approach frames on tree0 and 4,093 on tree1, 196 usable previews
  (sha256 `1bbae03c…`). A CPU check then loaded every preview through the
  trainer's own loader: 70 of 70 on tree0 and 126 of 126 on tree1, none
  dropped, the same set the scorer expects.
- **Training.** Job `22430959`, one GPU, both folds one after the other from
  the same clean clone, held until 16:00 as the user asked. It may run on any
  of `gpu`, `ampere`, `dgxh` or `share`, so the GPU model is not fixed; the
  predictions file records it. 75-minute limit.
- **Scoring.** CPU job `22430960` runs the registered scorer from the same
  clone if the training job succeeds.

With validation held out, the tree0 fold trains on 59 recordings of 18 targets
and the tree1 fold on 81 recordings of 20 targets.

**Changed before the start, December 16, about 10:10.** The training job was
restricted to the `dgxh` partition (`scontrol update jobid=22430959
partition=dgxh`). The aborted smoke run and the passing one differed in two
things at once, the library path and the GPU type, and only an H100 has run
this trainer and timed it. A fold cut short by its 25-minute limit cannot be
trained again under this protocol, so the job now waits for the GPU type it was
timed on. Nothing else about the job changed, and the sentence above about
"any of" four partitions no longer applies.

## Result — December 16, 2026

Training job `22430959` ran both folds on dgxh-1 (an H100 slice, MIG 3g.40gb)
from a clean clone of `9067dd4`, starting at 16:10: 30 of 30 epochs in each
fold, 4.2 and 6.7 minutes, 11 min 13 s for the job. Scoring job `22430960`
ran the registered scorer from the same clone, and the verdict file confirms
the revision and a clean tree. The files are copied unchanged:
[verdicts](evidence/branch_finder_verdicts_2026-12-16.json) (sha256
`3b1c495a…`), predictions for
[tree0 → tree1](evidence/branch_finder_predictions_tree0_to_tree1_2026-12-16.json)
(`3b0750f9…`) and
[tree1 → tree0](evidence/branch_finder_predictions_tree1_to_tree0_2026-12-16.json)
(`772b15f2…`).

| Prediction | Verdict | tree0 → tree1 | tree1 → tree0 |
|---|---|---|---|
| L0 — both folds scored | **supported** | no problem, no deviation | no problem, no deviation |
| L1 — beats the fixed pixel | **supported** | 1 of 25 targets against 0 | 1 of 23 against 0 |
| L2 — beats the nearest surface, both boxes | **refuted** | 1 against 0 (narrow) and 0 (wide) | 1 against 0 (narrow) and **2** (wide) |
| L3 — at least 80% of held-out targets in each fold | **not met** | 4.0% | 4.3% |

L1 is supported by one target in each fold. Every method, per fold:

| Method | Targets hit | Previews hit | Median error |
|---|---|---|---|
| tree0 → tree1, network | 1 of 25 | 34 of 126 | 58.3 px |
| tree0 → tree1, fixed pixel | 0 | 0 | 64.8 px |
| tree0 → tree1, nearest surface, narrow | 0 | 0 | 20.2 px |
| tree0 → tree1, nearest surface, wide | 0 | 0 | 155.1 px |
| tree1 → tree0, network | 1 of 23 | 2 of 70 | 78.7 px |
| tree1 → tree0, fixed pixel | 0 | 0 | 63.7 px |
| tree1 → tree0, nearest surface, narrow | 0 | 0 | 29.1 px |
| tree1 → tree0, nearest surface, wide | 2 of 23 | 2 of 70 | 33.5 px |

**Where the hits are.**

- **tree0 → tree1:** all 34 of the network's preview hits are on 14944, 34 of
  its 46 previews. That is the one target hit. 14944 has the most recordings
  of any spur; it counts once.
- **tree1 → tree0:** 12321, whose one preview was hit, and one of 12142's nine
  previews, which does not make the target a hit.
- **The wide box** hit 28493 and 28610, one preview each. The network missed
  both.
- **Every other target** was missed by every method. The lists are in the
  verdict file.

**What follows, as registered.** L3 is not met, so no closed-loop run is
proposed under this protocol.

**Details not stated above, frozen at `9067dd4`.**

- **The validation error is capped.** The per-image error that picks the epoch
  is capped at 50 px in `tools/train_branch_finder.py`. The validation median
  sat at that cap in 29 of 30 epochs in the tree0 fold and 25 of 30 in the
  tree1 fold: in those epochs at least half of the validation images were
  50 px or more off. Its lowest value was 24.5 px (tree0 fold, epoch 3).
- **The epochs picked.** The tree0 fold picked epoch 28 (balanced validation
  error 31.3 px) and the tree1 fold picked epoch 2 (30.1 px).
- **The tree1 fold trained on 19 targets, not 20.** 10737's one recording has
  no visible preview and no approach frame.

**A side check, not registered and not evidence for L0 to L3.** It separates
memorisation from a broken input or decoding path. The saved weights were run
on the previews of each fold's own training tree, and on every fourth approach
frame of the targets it was fitted on. It read no test-tree image. The tool is
`tools/check_branch_finder_training_tree.py`, which uses the trainer's own
loader. The file is from a clean clone of `1d69031`
([side check](evidence/branch_finder_training_tree_side_check_per_target_2026-12-16.json),
sha256 `f2a2fc66…`).

Each target counts once, as in the hit rule. A target's error is the median
over its previews.

| Fold | Spurs it was fitted on | Held-back spurs of the same tree |
|---|---|---|
| tree0 → tree1 (epoch 28) | 18 of 18 within 6.5 px; median over targets 0.5 px | 1 of 5 within 6.5 px; median over targets 33 px (1.4 to 186) |
| tree1 → tree0 (epoch 2) | 12 of 19 within 6.5 px; median over targets 2.1 px | 1 of 6 within 6.5 px; median over targets 29 px (0.8 to 115) |

**A correction, December 16, evening.** An earlier version of this section
pooled the previews. It reported 186 px and 115 px for the held-back spurs.
Those figures were set by 22988 (7 previews) and 14944 (46 of the tree1
fold's 53). The pooled numbers are unchanged in the first
[file](evidence/branch_finder_training_tree_side_check_2026-12-16.json). That
file ran from the working tree at `9dfa4a7`, before the tool was committed.
Both earlier runs and the clean one give the same pooled numbers.

**What it says.**

- **It fits the spurs it trained on far better than held-back ones, even on
  its own tree.** In the tree0 fold every fitted spur lands within 6.5 px,
  against one of five held-back spurs. The tree1 fold picked its second epoch.
  There 12 of 19 fitted spurs land within 6.5 px, against one of six held-back
  spurs.
- **The input and decoding path work.** On fitted spurs the network lands
  within a pixel or two, so the result is not a defect there.
- **A baseline that learns nothing came closer.** The narrow box (the nearest
  surface near the training tree's mean seed pixel) had the lowest median
  error in both folds, though it hit no target.
- **One spur behaves differently in the two networks.** The tree0-trained
  network hit 14944 on 34 of its 46 previews. The tree1-trained network, with
  14944 held back for validation, was a median 115 px off on it. This
  records the difference; it does not explain it.

**What a second attempt would need.** This is not registered.

- **Both trees have now been test folds.** A second network trained and tested
  on these two trees would be scored on images already seen, so its result
  could not stand as a held-out test.
- **A clean test needs spurs that have not been seen.** Whether more spurs
  would make the network generalise is not shown here.

Changing a setting and training again on these folds is not done.

## Addendum (December 28, 2026): what a hit asked for

The targets are single pieces, usually 50 mm long, of longer shoots ([audit](AUDIT_SPUR_PIECES_2026-12-28.md)). A hit asked for the middle of
such a piece within 8 mm. A picture hardly shows where a piece begins and ends. The numbers above stay as measured, and
the 80% bar was not met. But they do not show that a network cannot find spurs: the question was partly one that the
picture does not answer. The split was by tree, so no shoot was on both sides.
