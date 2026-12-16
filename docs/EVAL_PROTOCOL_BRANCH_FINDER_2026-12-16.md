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
