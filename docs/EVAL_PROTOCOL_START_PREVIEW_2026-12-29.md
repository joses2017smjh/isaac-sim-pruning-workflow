# Protocol: starts chosen from a map, in the simulator (December 29, 2026)

Roadmap P1.5, second step. The user approved one preview job of **30 GPU-minutes** on December 29. Written before either
part ran.

## The question

By geometry alone, a start chosen from a map is good in 76% of draws and the one fixed start in 33%
([study](EVAL_PROTOCOL_START_VIEW_2026-12-28.md)). No simulator was in that. **Does the arm wait at such a start in the
simulator without touching the tree, and does its first picture show the spur well enough to begin?**

## What is new in the code

- `isaaclab_pruning/sim/start_pose.py`: the recorder takes six joint angles to wait in, and how far the tree stands from
  where the arm was told it is. Both are off by default and are refused for anything but a preview.
- At home the arm sags seven degrees before it is still. At a chosen start its weight is carried from the first step, as
  the environment's own control does it, so it waits where it was sent.
- The camera and the jaws stay fixed to the tool as they are at home. A tool does not change when the arm waits elsewhere.

## Which spurs

The study's test group without the spurs for which the arm is beneath the orchard's ground: **228 spurs of 118 shoots**,
197 with a chosen start. The study had overlooked the ground
([addendum](EVAL_PROTOCOL_START_VIEW_2026-12-28.md#added-on-december-29-the-ground)). Each spur gets one map error, the
first of the study's eight: 12 mm per axis. The starts are the study's own and were not chosen again.

## Part A: the arm, on a CPU

The recorder's first 120 steps for every spur, from home and from its chosen start, with the tree moved by the same map
error in both (`hpc/inner/check_start_pose.py`, [653 starts](evidence/starts_to_check_2026-12-29.json)). The recorder's own
limit decides: a start is refused if a contact force is above 5 N at the end.

A third start is run for every spur and **reported, not judged**: the place where the arm comes to rest at home, with its
weight carried. From home the arm passes the tree while it sags, and at a chosen start it does not. The third start tells
how much of A3 is the place and how much is the way down.

A start that leaves no result is run once more, and then counts as not started.

| | Statement |
|---|---|
| A1 | The simulator accepts at least 97% of the chosen starts |
| A2 | In all of those the arm rests within 0.5 degrees of the start |
| A3 | More spurs can be started than from home, interval above zero. A spur without a chosen start counts as not started. Every shoot counts once |

**Part B is submitted only after Part A is judged and committed, and only if A1 and A2 hold.**

## Part B: the picture, one job on a GPU

Spurs whose home pose has under 5 mm of room, one per shoot: **58**, the 17 the simulator has already refused at home
first ([list](evidence/eval_targets_start_preview_2026-12-29.json)). A spur took 30 to 40 s before, so the time will end the
job after about 40. The spurs that were started count, in the order of the list.

The seed is found in the rendered depth picture by the [map-seed geometry](EVAL_PROTOCOL_MAP_SEED_2026-12-28.md) from the
inexact map point, and is good if it lies on the right shoot within 15 degrees of its direction.

| | Statement | The model says, first 40 |
|---|---|---|
| B1 | A picture for at least 95% | |
| B2 | A good seed for at least 80% | 90% |
| B3 | On wrong wood in at most 15% | 7.5% |
| B4 | Good or not good as the model said for at least 85% | |
| B5 | The depth picture is the modelled one, within 2 mm in the median, for at least 95% | 0.4 to 1.3 mm in 8 older previews |

Reported and not judged: for how many of these spurs the recorder's own start-up check decides as Part A did.

B2 counts a spur without a picture as not good. With fewer than 25 pictures nothing is decided.

**Two smoke spurs come first**, from the development group, and are never scored. If one leaves no picture, or its tool or
camera is not where the list says, the job stops there. It is not repeated, and minutes it does not use are approved for
nothing else.

## What follows

- **All hold:** a chosen start may be used for a recorded run, once an approach from there is planned. That needs its own
  protocol and budget.
- **A1 or A2 fails:** the geometry or the way the arm is held is wrong. The GPU job does not run before that is found.
- **B2 or B3 fails while B5 holds:** the pictures are right and the seed's rule is not good enough from such places.
- **B5 fails:** the camera is not where the study had it, and Part B says nothing about the study.

## Tried beforehand

On three development spurs, on a CPU and never scored: from home two were refused with 125 N and 725 N. From the chosen
start all three rested where they were sent with no contact at any time. The trial also found a mistake in the new switch,
which would have ended every preview.

## What this cannot show

- **How the arm gets to the start**, and whether the cut can be reached from there.
- **A real map.** The whole tree is known, up to a shift.
- **A rate for an orchard.** Part B takes only spurs that home cannot start, from two trees.

## Added on December 29, before anything was judged

Part A was started from `2f41849` as job `22572066`. Three things happened that this page had not thought of.

- **Isaac crashed in 24 of 628 launches**, within about a second and before a tree was loaded. One more ended without a
  message. The trace is the same each
  time: a plugin reads an environment variable while another thread changes them. It has nothing to do with the start that
  was asked for. None of the 131 earlier previews on a GPU ended this way, so the smoke rule stays.
- **One start hung**, and `timeout` could not end it. It held 32 other starts back. I ended it by hand after 15 minutes, and
  it counts as a start without a result.
- **Each crash sent a report to Isaac's maker**, with a small dump and the command line. When I saw that, I stopped the shard.
  The scripts now switch the reports and the usage data off, and end a program that ignores its time limit.

The starts without a result were run once more, as registered (job `22572240`), on any node but the one with most crashes.
The starts that had not been run, and the one that was running when I stopped the shard, get their first run with the
changed script. The change touches neither the scene nor the arm.

## Result of Part A

Jobs `22572066`, `22572240` and `22572332`, no GPU, [every start](evidence/chosen_starts_arm_2026-12-29.json). Of 653 starts
651 have a result. Two crashed in both launches and count as not started.

| | Statement | Measured | |
|---|---|---|---|
| A1 | The simulator accepts at least 97% of the chosen starts | 196 of 197 | holds |
| A2 | In all of those the arm rests within 0.5 degrees of the start | 0.000 degrees off at most | holds |
| A3 | More spurs can be started than from home, every shoot counts once | 85% against 45%, +39 points [30, 48] | holds |

- The arm touched nothing at any time in the 196 accepted starts. The one that is missing is a crash, not a refusal.
- **It is the place, not the way down.** At home with its weight carried the arm can start for 46%, against 45% without.
- For 223 of 228 spurs the simulator decides at home as the study's geometry had said.

A start is set, not driven to. So A2 says that the arm stays where it is put, and nothing about how it gets there.

A1 and A2 hold, so Part B is submitted.

## Result of Part B

One job, `22572385` at `ac15667`, on an A40. It used 27 of its 30 minutes and stopped by itself when no further spur fitted. Both
smoke spurs were where the list said. Then **49** of the 58 spurs were started, each of another shoot, and
[all are judged](evidence/chosen_starts_pictures_2026-12-29.json). The simulator can start 4 of them from home.

| | Statement | Measured | |
|---|---|---|---|
| B1 | A picture for at least 95% | 49 of 49 | holds |
| B2 | A good seed for at least 80% | **45 of 49**, 92% [84, 98] | holds |
| B3 | On wrong wood in at most 15% | 2 of 49, 4% | holds |
| B4 | Good or not good as the model said for at least 85% | 49 of 49 | holds |
| B5 | The depth picture is the modelled one, within 2 mm in the median, for at least 95% | 48 of 49, the last one 3.1 mm | holds |

- The recorder's own start-up check decided as Part A did for all 49.
- Of the four that are not good, two seeds are on other wood: one on a branch, one on another shoot. For the other two the
  geometry found wood too thick for the jaw and refused.

**What it means.** A map that is off by 12 mm on each axis is enough to choose a start that the simulator accepts and from
which the first picture shows the right wood. For 45 of these 49 spurs there was no start at all before.

**What it does not mean.** That B4 is perfect is no second success. Rendered depth is exact, so it had to agree if the arm and
the camera are where the study had them. That is what Part B tested. A recorded run from such a start is allowed by the
line above, but no approach from there is planned yet.

### Added on December 29, after the result: five of the 45 have their exact spot covered

Reported and not judged. The recorder looks at one pixel, the one where the true target point must be, and calls the spur
visible if the depth there is right within 20 mm. For 44 of the 49 it is. The other five are all among the 45 good seeds:

| Spur | In front of the exact spot | Seed to the spot |
|---|---|---|
| tree1 23063 | a trellis wire, 197 mm nearer | 12 mm |
| tree1 28853 | other wood, 104 mm nearer | 10 mm |
| tree0 19145 | other wood, 178 mm nearer | 7 mm |
| tree0 23405, 23934 | the same piece of surface as the seed, 28 and 30 mm nearer | 5 and 8 mm |

The seed found the right shoot beside the spot, so B2 counts them rightly. But a recorded run as it is today begins at the
exact spot and refuses to start tracking when it is covered. It would begin for **40** of the 49 with a good seed as well. For
the other five the run has to begin at the seed.

### Added on December 29, after the result: the simulator does not notice an arm that reaches into itself

In this simulator the arm may pass through itself, so "accepted" says nothing about that. Three of the 197 chosen starts put
the last wrist part 25 mm into the upper arm
([start-view study](EVAL_PROTOCOL_START_VIEW_2026-12-28.md#added-on-december-29-three-of-the-starts-reach-into-the-arm-itself)):
tree0 5150, 5210 and 14404. Two of them, 5210 and 14404, are among the 49 pictures, and both pictures were good.

A real arm cannot wait there. With the three counted as not started, all statements still hold:

| | Statement | Registered | Without the three |
|---|---|---|---|
| A1 | The simulator accepts at least 97% of the chosen starts | 196 of 197 | 193 of 197, 98.0% |
| A3 | More spurs can be started than from home | 85% against 45%, +39 [30, 48] | 84% against 45%, +38 [29, 47] |
| B1 | A picture for at least 95% | 49 of 49 | 47 of 47 |
| B2 | A good seed for at least 80% | 45 of 49 | 43 of 47, 91% [83, 98] |
| B3 | On wrong wood in at most 15% | 2 of 49 | 2 of 47 |
| B4 | Good or not good as the model said | 49 of 49 | 47 of 47 |
| B5 | The depth picture within 2 mm | 48 of 49 | 46 of 47 |
