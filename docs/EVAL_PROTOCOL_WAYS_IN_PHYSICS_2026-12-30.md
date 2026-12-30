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
