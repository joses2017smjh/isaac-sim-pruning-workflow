# Protocol: the planned ways in the simulator's physics (December 30, 2026)

Roadmap P1.5 and P4.3, on a CPU. Written before any way of the test group was sent through the simulator. The 125 test
**starts** were: the arm waited at each for 2 seconds and all were accepted
([note](EVAL_PROTOCOL_APPROACH_2026-12-29.md#added-on-december-30-the-simulator-accepts-all-125-starts)).

## The question

By geometry there is a whole way from a chosen start to the cut and back for 125 of 228 spurs, and 96% of the draws on those
end in a cut ([result](EVAL_PROTOCOL_APPROACH_2026-12-29.md#result)). There the arm is always exactly where it was sent.
**Does the simulated arm go these ways, and does it come back?**

## What is run

`hpc/inner/check_start_pose.py` waits at the start as before and then goes on. The simulator's physics, the orchard and
these parts are those of a recorded run: the controller with its approach law, the cut check, the range sensors with the
gate's rule on them, the limit of 5 N on a contact, ten pictures a second and 200 pictures. The arm is the corrected one,
without the extra 8 kg ([finding](FINDING_EXTRA_ARM_MASS_2026-12-27.md)). The simulator says it
weighs 23.1 kg, against 31.1 kg for the arm of the recorded runs. Every report of the test holds that figure.

One thing is missing: the camera. In the tracker's place stands one that always returns the point the first picture gave
(`isaaclab_pruning.sim.point_tracker`). That point comes from the ray-cast picture of the planning study. **So this says what
the arm does, and nothing about whether a branch can be followed.** It needs no GPU.

## How a way is judged

`tools/check_ways.py`, from the joints the simulator measured and not from what it calls a cut. The recorder lets go of the
piece as soon as the cut check agrees, wherever the jaws are, and it does not notice an arm that reaches into itself.

- **cut:** the arm let go of the piece, came back to its start, touched nothing, and at the moment of the cut the mouth was
  within 8 mm of the right shoot, square to it within 15 degrees, with the open and closing jaws free of other wood;
- **touched:** more than 5 N on a body, or by geometry at the measured joints the arm in wood, in the ground or in itself,
  or a jaw in other wood;
- **wrong:** the cut is not at the right shoot, or not square;
- **stopped:** the arm did not come back within the 200 pictures, or was stopped on the way.

The room is taken from every third picture, as in the plan, and from every picture around one with less than 10 mm. The tool
moves about 4 mm a picture at most. The force is that of the picture for the limit, as in the recorder.

There is no camera here that could lose the spur. So a cut counts only where the planning study has one for the same map error
too. Otherwise the study's word stands.

## Development

The 70 ways of the development group, each with two map errors from the plan's own rehearsal and with the first four it was
judged with: 416 runs of about 20 seconds
([every run](evidence/ways_in_physics_development_2026-12-30.json)). 386 come back. Most of what stopped the others is
nothing that the geometry looks at:

| | Runs | Ways |
|---|---|---|
| The second wrist joint passes near 0 degrees. There the arm can hardly move one way, crawls at a millimetre a picture and runs out of pictures | 18 | 3 |
| After the cut the piece falls past a range sensor, the reading drops below 60 mm, and the gate stops the arm in the tree | 6 | 3 |
| On the way back both range sensors see only sky for four pictures, and the gate stops | 3 | 1 |
| A contact, both times on a draw that the geometry has as a touch as well | 2 | 2 |
| A range sensor reads 58.9 mm near the end of the way back | 1 | 1 |

- **The three crawling ways crawl with every map error.** Below 6 degrees on that joint none of 18 runs came back, from 8
  degrees on all did or were stopped by something else.
- **That it is the piece was checked.** One or two pictures after the cut the sensor reads 30 to 55 mm. At the same measured
  joints the ray casts read 79 to 88 mm there without a falling piece. Before the cut the two agree to 0.3 mm.
- The arm is 3.7 mm behind its command at most where it crawls, and 3.0 mm elsewhere. In 77 recorded runs with a planned
  approach it was 3.4 mm at most.
- One more way comes back in the simulator and is a touch by the measured joints, with 0.1 mm of room.

## The rule

Before a way is used it is sent through the simulator **on the map**, with the first two of the map errors the plan was
rehearsed with. They are other draws than those a way is judged with, of the same size: 12 mm standard deviation in each
direction. A way passes if both end in a cut. This needs no knowledge of the true tree, so a robot could do it before it
moves.

In development 66 of 70 ways pass. The trial finds the three that crawl and the one that sees sky, and not the falling piece.
One way passes both rehearsals and then fails three of its four draws that way (`tree1_30046`).

## The test

The 125 ways of the test group, unchanged. Each is tried on the map first. Then **every** way, whether it passed or not, is
sent with the first four map errors it was judged with in geometry, once. A draw refused at the picture is not sent and is
no cut. A run lost with its node is run again unchanged.

| | Statement | Development |
|---|---|---|
| W1 | At least 85% of the ways pass the trial on the map | 66 of 70, 94% |
| W2 | On ways that pass, at least 90% of draws end in a cut | 95% [92, 98] |
| W3 | On ways that pass, at most 3% of draws touch something | 0.9% |
| W4 | On ways that pass, at most 2% of draws are a cut at the wrong place or not square | 0% |
| W5 | With the trial in front, at least 80% of the draws on all ways end in a cut. A way that fails its trial is not gone and counts as no cut | 89% [81, 95] |

W2 to W5 are shares in which every shoot counts once. **The share itself decides, not its interval.** The interval over
shoots is given beside it. For W5 it already begins at 81% in development, so a share close to the limit is no surprise.

## What follows

- **All five hold:** I ask for a recorded run, with camera and tracker, on ways that pass their trial.
- **W2, W3 or W4 fails:** no recorded run is asked for before that is explained. If it is the falling piece, the question is
  what the gate should do right after a cut, and that needs its own protocol.
- **W1 or W5 fails:** the wrist joint has to be looked at while planning and not after it. That is a new version of the plan
  and needs spurs it has not seen.

## What this cannot say

- Nothing about the tracker, the picture or the jaw's mask in it. A recorded run has to show those.
- The point to cut at stands still and is the right one from the start. A tracker's point moves a little.
- The simulator has the arm's own collisions off. The arm's room to itself is computed afterwards.
- Two trees, and a map that is moved and neither turned nor bent.

## Result

December 30, 2026. Run once from `6e48b91`, jobs `22595473` and `22595474`, no GPU. 745 runs, all of them finished
([every run](evidence/ways_in_physics_2026-12-30.json)). Five more draws were refused at the picture. Every report has the
corrected arm's 23.1 kg.

| | Statement | Test | |
|---|---|---|---|
| W1 | At least 85% of the ways pass the trial on the map | **100 of 125, 80%** | **fails** |
| W2 | On ways that pass, at least 90% of draws end in a cut | **94.0%** [91.5, 96.3] | holds |
| W3 | On ways that pass, at most 3% of draws touch something | 0.7% [0, 1.6] | holds |
| W4 | On ways that pass, at most 2% of draws are a cut at the wrong place or not square | 1.1% [0, 2.5] | holds |
| W5 | With the trial in front, at least 80% of the draws on all ways end in a cut | **76.3%** [68.7, 83.3] | **fails** |

**The trial does what it is for.** Without it 83% of all draws end in a cut (413 of 500). On the 100 ways that pass it is 378
of 400, and the 25 that fail would have given 35 of 100. **But too many ways fail it.** A recorded run was to be asked for if
all five hold, so none is asked for with this version of the plan.

### Why 25 ways fail

| | Ways |
|---|---|
| The arm is on its way back when the 200 pictures end | 15 |
| A range sensor reads less than 60 mm. In 8 of the 9 that is 3 to 7 pictures after the cut, as with the falling piece in development | 9 |
| The cut is 21 degrees off square | 1 |

One of the 15 also reaches into itself by up to 4 mm, `tree1_22474`. The plan had left it more than 5 mm.

### What the plan had left out (looked at after the result)

**The plan lets the arm arrive at every picture, and the real controller does not.** Between two pictures it has six small
steps. Each is held back near a pose in which the arm can hardly move one way, and the drives cover only a part of it. So the
plan gives nearly every way the same 69 pictures to the cut, and in physics it took 70 to 142.

In development I had seen this at the second wrist joint near 0 degrees and took it for the reason. It is one case of it. In
9 of the 16 ways that ran out of pictures in the test the joint is at 20 degrees or more, and a rule about that joint would
have passed them.

A calculation with the same controller and those held-back steps, without physics, has one number to fit: the share of a step
that the drives cover. It was fitted on development, 0.36, and then applied to the test
([each way](evidence/ways_in_physics_pace_2026-12-30.json), `tools/check_ways.py pace`). There it puts the
cut 3 pictures from where physics had it (median, 16 at most). For the first trial of each way it names 10 of the 14 that ran
out of pictures, and two that did not. The other four come out at 186 to 197.

**The 200 pictures are a limit of the recording and not of the arm.** They are 20 seconds. By the calculation the slowest way
of the test needs 228 pictures and the slowest of development 253. Physics is somewhat slower than that on slow ways. So 300
should be enough for all of them. That has not been run.

### Also seen

- **A blow between two pictures goes unnoticed.** On the way back from `tree1_892` one draw has 41 N for a moment, and 0 N at
  the next picture. The recorder looks at its limit of 5 N once a picture, so it went on. Among 1,161 runs this is the only
  one. It is no cut here, because the planning study has a touch for the same draw.
- In four runs a range sensor stopped the arm before the cut, once at the first picture. That is what it is for. The plan asks
  for 70 mm of range on the map and the gate for 60 mm in the true tree.

### What follows

- The next version of the plan has to reckon with the arm's real pace. The calculation above can do that before anything
  moves.
- **There are no unseen spurs left for it.** The development group and this test group are all the spurs of the two trees that
  this study can use. A test of the next version needs the arm at another place in front of them, or another tree.
- What the gate should do in the moments after a cut, when the piece falls past its sensors, is a question of its own.

## Correction, the same day: some spurs have never been looked at

Above it says that no unseen spurs are left. I had added up the groups of this study and not looked at what the pool leaves
out. The pool is the 442 pieces that October's search took for thin enough. The [audit](AUDIT_SPUR_PIECES_2026-12-28.md) had
already found that the exported radius of a bent piece holds its bend, so thin pieces were left out as well
([each one](evidence/spurs_never_offered_2026-12-30.json)):

| | Pieces |
|---|---|
| Never offered, of 709 | 267 |
| Of those, at most 12 mm in radius everywhere | 43 |
| Of those, with the spur and the arm above the ground | 37 |
| Of those, on a shoot that no development or test spur is on | **14**, on 14 shoots |

**They cannot be used today.** 36 of the 37 have more than 12 mm in the export, and the scene and the cut check refuse them.
The other one was left out of the search by name. With a corrected export they could be used, and that needs a protocol of
its own. They are also a special kind, since nearly all are bent, and with 14 shoots an interval is about 20 points wide to
each side. So a test as precise as this one still needs the arm at another place in front of the trees, or another tree.

## Three notes on the calculation of the pace

- **How 0.36 was chosen.** Four shares, 0.25, 0.32, 0.40 and 0.50, were tried on 18 of the 70 development ways. 0.36 lies
  between the two that came nearest and was not tried before it was used on all ways. Before that I had run the calculation
  with full steps on some ways of both groups, and saw that it was too fast. No other share was used on the test.
- **Where the summary comes from.** `tools/check_ways.py pace` writes the rows. The counts above them were made by a script
  that is not in the repository. They can be recounted from the rows.
- **14, 15 and 16 ways out of pictures.** 14 ways run out in their first trial, which is what the calculation covers.
  `tree1_31588` does so in its second trial, so 15 ways fail for it. `tree1_20338` passes and runs out in one judged draw.
