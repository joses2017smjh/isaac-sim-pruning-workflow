# Protocol: whole runs from a chosen start, with camera and tracker (January 2, 2027)

Written and pushed before any run of it.

## Why these runs are made now

[The ways in the simulator's physics](EVAL_PROTOCOL_WAYS_IN_PHYSICS_2026-12-30.md#result) failed two of their five
statements, and that protocol's rule was to ask for recorded runs only if all five hold. I did not ask. On January 2, 2027
the owner of the project decided to record runs anyway, on ways that passed their trial, within about 240 GPU-minutes. This
protocol is for those runs. The rule of December 30 stays as it was written, and this is a decision against it.

## The question

In every recorded run until now the arm began at one fixed pose and was told the exact place of the spur. By geometry and in
the simulator's physics a chosen start and a planned way work for many spurs
([ways](EVAL_PROTOCOL_APPROACH_2026-12-29.md#result)). In both, the point to cut stood still and was known.

**Does a whole run work: from a map that is off, over the first picture, along the planned way, to the cut and back, with the
rendered camera and the tracker of the recorded runs?**

## What is run

- **Start and way:** those of [the plan](evidence/approach_2026-12-29.json), unchanged. At the start the tool already has
  the direction of the cut, so the way is a straight approach without a turn.
- **Map error:** the first of the eight errors each spur was judged with (12 mm standard deviation per axis). The tree
  stands that far from where the arm is told. The first point comes from the map and the first picture
  (`sim/start_pose.py`), not from the true place.
- **Strategy:** `planned_pose_jaw_hold_ground`, as in the recorded runs of December 28. **Robot:** `light_frames_v1`, the
  corrected arm, with which the ways were tried. **Tracker:** the default one of all recorded runs. 200 pictures.
- **The trial carries over:** it ran with the same controller, step limit (4 mm), turn limit (1.5 degrees), cut check,
  range sensors and ground. It had no picture, so the jaw mask and the closure hold played no part in it.

## The spurs, by lot

`tools/check_ways.py pick` takes the spurs whose way passed its trial on the map and that have no way from the home pose,
one of each shoot, in an order fixed by lot. There are 55 such shoots.
[The first eight](evidence/chosen_start_live_register_2027-01-02.json) are scored, in that order:

| | Spur | Map error | Without a camera, same error | Pictures until home |
|---|---|---|---|---|
| 1 | `tree0_23405` | 20 mm | cut | 161 |
| 2 | `tree1_33475` | 22 mm | cut | 151 |
| 3 | `tree1_36316` | 24 mm | cut | 153 |
| 4 | `tree0_27966` | 17 mm | cut | 152 |
| 5 | `tree0_5270` | 5 mm | cut | 151 |
| 6 | `tree1_15956` | 37 mm | cut | 160 |
| 7 | `tree0_10598` | 17 mm | cut | 163 |
| 8 | `tree1_16187` | 23 mm | cut | 184 |

How each way did without a camera is written down and played no part in the lot. All eight happen to be cuts. So another end
here is the doing of the camera, the tracker or the renderer. The list of starts that `pick` reads is what
`tools/check_ways.py list` makes of the plan, with two rehearsals and draws 0 to 3.

## One run first, not scored

[`tree0_15002`](evidence/chosen_start_live_smoke_2027-01-02.json). The recorder's part for a chosen start has unit tests and
has never run in the simulator. The ninth spur by lot has a map error of 3 mm, and at that size an error taken the wrong way
round would not show. So the run is the tenth, the next with more than 15 mm (18 mm). The ninth is not used. Whatever this
run ends in is not counted.

It has to show all of this (`tools/check_ways.py recorded --smoke`), or no scored run is sent and I ask first:

1. The run has the row's start, map error, robot and strategy.
2. The arm rests within 0.02 rad of the joints it was asked for.
3. The first point is from the map and the first picture.
4. That point, taken into the tree's frame with the map error, lies within 5 mm of wood of the true tree.
5. The arm comes at least 5 cm nearer to the spur.

The recorder does not write the arm's mass into a recording. The robot is known by its asset, as in the runs of December 28.

## The budget, and what stops

**240 GPU-minutes in all, the first run included.** Recorded runs have taken 20 to 33 minutes.

- One run at a time, in the order of the lot. Every run has a limit of 38 minutes.
- A scored run starts only while at most 202 minutes are used. Spurs that no longer start are **not run**. They drop off the
  end of the order, so the lot is not disturbed, and the statements count the runs that ran.
- A run that its limit ends, or that ends without a recording, is not run either, and is named.
- No run is repeated.

## How a run is judged

By `tools/check_ways.py recorded`, which is the judge of the ways without a camera, fed with the recording: the joints
measured at every picture, the true shoot and the map error. The recorder lets go of the piece whenever its cut check agrees,
wherever the jaws are, so its own word is not taken.

- **cut:** the arm came back, the mouth was within 8 mm of the right shoot and within 15 degrees of square when it let go,
  and nothing was touched.
- **touched:** the arm or the drawn jaws in wood, in the ground or in the arm itself, or more than 5 N at a picture.
- **wrong:** it let go at another place or not square.
- **stopped:** no cut, or not back home when the 200 pictures end. Such a run is named as out of pictures.
- **refused:** the first picture gave no point to begin on.

Control: on the four recorded runs of December 28 it says cut, cut, touched and stopped, as
[found before](EVAL_PROTOCOL_WAYS_IN_PHYSICS_2026-12-30.md). Those began at home with an exact map. A run with a map error
has not been judged before the first run above.

## Forecast and statements

Eight runs give counts and no rate. My forecast is a cut in six of eight, and I cannot say which two: without a camera each
is a cut, and the tracker has so far lost the spur in many runs from the home pose, where the tool also turns on its
way. Here it does not turn.

| | Statement, over the runs that ran | Forecast for eight |
|---|---|---|
| L1 | In all but one at most, the first picture gives a point on the right shoot | 8 |
| L2 | At least half end in a cut | 6 |
| L3 | None touches anything | 0 |
| L4 | At most one lets go at a wrong place or not square | 0 |
| L5 | None is out of pictures on its way back | 0 |

## What follows

- **L2 and L3 hold:** on these spurs a chosen start and a planned way work with the camera too. A rate needs more spurs and
  the next version of the plan, and its own request.
- **L2 fails:** each lost run is looked at picture by picture. If the tracker lost the spur, the repaired tracker is the
  next thing to try from chosen starts, under a protocol of its own. No more runs with this setup.
- **L3 fails:** no further live run before the contact is understood by replay on a CPU.
- **L1 fails:** the point from a rendered picture differs from the one geometry gave, and that comes first.
- **L5 fails:** the time limit of a recording belongs to the next plan, as the physics check already said.

## The first run did not meet its list (January 2, 2027, 03:00)

Added after the first run. Nothing above is changed. No scored run has been sent.

The run on `tree0_15002` ([judged](evidence/chosen_start_live_first_run_2027-01-02.json)) took 24 GPU-minutes. Entries 1 to
3 of its list hold: the start, the map error and the arm are as asked, and the first point is from the map. Entries 4 and 5
fail. The tracker refused that point at the first picture, so it never gave a point of its own and the arm never moved.

**Why.** `first_seed` gave the tracker the pixel whose wood is nearest to the map's point. When the map is off to the side,
that is the edge of the shoot. The tracker begins on a window of 3 by 3 pixels of depth and refuses a window that holds two
surfaces. At the edge it holds the shoot and the ground 2 m behind it.

**Why nothing caught it.** The runs without a camera use a stand-in for the tracker that takes any point. The score of the
map's first point asked whether the point is on the right wood, and the preview of starts asked the same. None ran the
tracker's own test. The unit test drew a shoot with nothing behind it and did not ask the tracker either.

**How common.** Every test start, drawn on a CPU and put to the tracker's test
([evidence](evidence/first_point_tracker_window_2027-01-02.json)):

| | Starts of 745 | |
|---|---|---|
| The tracker can begin on the nearest pixel | 238 | 32% |
| The tracker can begin on the repaired pixel | 745 | 100% |
| The repaired pixel is on the right shoot | 745 | 100% |

Every one of the 125 ways has a start the tracker would have refused. **Of the eight registered starts it is six.** I drew
those eight pictures to find this out, so the repair was made knowing them. With it the tracker can begin on all eight.
No scored run has run, with or without it. These pictures are drawn from the orchard's shapes and not rendered.

**The repair** (`sim/start_pose.py`). The first pixel goes from the edge towards the middle of the wood, across the view by
no more than the radius measured for that wood. Of the pixels that near on which the tracker can begin, it takes the one
furthest from the edge. It took three tries. The first refused two starts that had worked, and the second could not reach
into a round shoot. The table is the third.

`tracker_begins` repeats the tracker's test with the tracker's own numbers, and a unit test holds the two together. If
there is no such pixel the run is **refused**, as before. The run's report names both pixels. `seed_from_map` is not
changed, so no number of an earlier page moves.

**Checked on the first run's own picture, on a CPU.** With the repaired pixel the tracker begins, with 12 features. Its
first point, taken into the tree's frame with the map error as the judge does it, is 1.0 mm from wood of the right shoot.
Taken the wrong way round it is 10 mm or 23 mm off, so entry 4 can tell. The judge's path for a tree that stands beside the
map has now run on a real recording.

**What stays.** The eight spurs, their order, the strategy, the judge, the statements and the forecasts. A run that is
refused at its first picture counts against L1, as it did.

**What is open.** The list says I ask before anything more is sent. That question goes to the owner with this page. A
second unscored run on `tree0_15002` with the repair would take about 24 more minutes, under the same list and the same
gate. Its minutes and the first run's count against the 240. Under the rule of 202 minutes five to seven of the eight
scored runs could then start.

### The next hand-off, also on a CPU (January 2, 2027, 04:00)

The first run's pictures went through the recorder's own controller (`VisionPruningDemo`), once with the pixel it had and
once with the repaired one. With the pixel it had, the controller stops with `vision_invalid` at the first picture, as the
run did. With the repaired pixel the tracker follows through the first four pictures, and the controller asks for a step of
4 mm, its largest, straight towards the spur, with the tool turned as planned. The arm in that recording never moved, so
this says nothing beyond the first step.

### The trials again, from the repaired point (January 2, 2027, 04:45)

The eight ways passed their trial, and were cuts without a camera, from the point of the nearest pixel. The repaired point is
0 to 12 mm from it. So the protocol's sentence that another end "is the doing of the camera, the tracker or the renderer"
did not hold for the repaired recorder until the ways were tried from its point. The eight ways and the first run's way went
through the physics check again on processors: all six starts each, from the point the repaired recorder would take, with
200 pictures and the gate as it is ([every run](evidence/chosen_start_live_retrial_2027-01-02.json)).

| | From the nearest point | From the repaired point |
|---|---|---|
| Ways of 9 that pass their trial | 9 | 9 |
| Runs of 54 that end in a cut | 52 | 53 |
| The eight registered runs and the first run | 9 cuts | 9 cuts |
| Most pictures until the arm is home | 194 | 194 |
| From the mouth to the shoot when it lets go: median, most | 3.8 mm, 6.7 mm | 5.0 mm, 7.2 mm |

**The room at the cut is smaller.** The judge calls a cut wrong beyond 8 mm. The nine registered runs let go at 4.6 to
7.2 mm from the repaired point, where they had 1.3 to 5.6 mm. `tree0_27966` has 0.8 mm left before a real tracker has moved
its point at all. The forecasts and L4 stay as written. A wrong cut there would not surprise me.

**Across the view, not in space.** The repaired pixel is at most 7 pixels from the nearest one on the 745 starts. In space
that is up to 19 mm, because the edge of a shoot lies deeper than its middle and a shoot may run away from the camera. Every
repaired point is within 1.6 mm of wood of the right shoot, so none has gone over to other wood.

## The owner's answer: a second first run, and 330 GPU-minutes (January 2, 2027, 10:00)

Added before anything more is sent. Nothing above is changed.

Asked as the list requires, the owner of the project said: "raise the cap for the GPU, run them."

- **One more unscored run** on `tree0_15002`, with the repaired recorder (`14cca51`), under the same list of five and the
  same gate. The first run is not counted and neither is this one. If it does not meet its list, nothing more is sent and I
  ask again.
- **330 GPU-minutes in all**, both unscored runs included. 24 are used. A scored run starts only while at most 292 are
  used, which is 330 less one run's limit of 38. With that all eight can start unless runs take longer than any has so far.
- "No run is repeated" stands for the scored runs. The unscored run goes a second time because the recorder has changed.
- The spurs, their order, the judge, the statements and the forecasts are as written.
- **The safety gate stays as it is.** The owner was asked whether the gate should go on after the cut when a range reading
  is too near, as the [check on processors](EVAL_PROTOCOL_WAYS_REPAIRED_2027-01-02.md#result) now can, and chose the
  cautious way. So a scored run may stop when the cut piece falls past a range sensor. It then counts as stopped.

## The second first run met its list and stopped before the cut (January 2, 2027, 12:35)

Added while the first scored run is still going. Nothing above is changed.

The second unscored run on `tree0_15002` (job 22647492, 16 GPU-minutes) met all five checks of its list. The first pixel
was as the check on processors had foretold: the nearest pixel at (232, 91), the repaired one at (229, 90), 4.6 mm into
the wood. The tracker began and held the shoot. So the gate sent the eight scored runs at 12:19 (array 22648855), and the
first began at 12:23. The two unscored runs used 40 of the 330 GPU-minutes.

The list does not ask for a cut, and this run did not cut. **It stopped at picture 80, on its last stretch, 12 mm before
the cut, with `vision_invalid`.**

**Checked.**

- At picture 80 the tracker's window of 3 by 3 depth pixels holds two surfaces, the shoot at 0.166 m and something at
  0.115 m. The tracker refuses such a window, and the controller stops at the first refused picture of an approach. One
  picture later the tracker was right again.
- That nearer surface is at the same pixels in every picture from the first: columns 245 to 289, from row 254 to the
  lower edge. In the wrist picture it is an orange block of the tool, between the two drawn jaws.
- It is not in the model of the jaws that the tracker leaves out of its pictures.
- As the arm nears, the spur moves down the picture towards the mouth of the jaws. From this run's camera the mouth is
  at pixel (258, 266), behind the block.

**Inferred, not checked.** The wrist camera is set at a right angle to the direction the jaws close along. A planned way
has the jaws square to the shoot, so they close nearly along the tool's x, and the camera then stands near the tool's -y,
where the block is. In the recorded run of December 28 on `tree0_21386` the jaws closed along another direction, and the
block stood 7 pixels beside the spur at the cut. From that run and this one I take it that the block hides the mouth
while the camera stands within about 5 degrees of one line around the tool. The rule rests on two runs.

By that rule, in the order in which the runs go (`tree0_15002` stood 1.7 degrees from the line):

| Run | Spur | Camera, degrees from that line | What I expect at this point |
|---|---|---|---|
| 1 | `tree0_23405` | 61.5 | passes |
| 2 | `tree1_33475` | 4.9 | undecided |
| 3 | `tree1_36316` | 6.6 | undecided |
| 4 | `tree0_27966` | 29.1 | passes |
| 5 | `tree0_5270` | 0.9 | stops as this run did |
| 6 | `tree1_15956` | 3.5 | stops as this run did |
| 7 | `tree0_10598` | 16.5 | passes |
| 8 | `tree1_16187` | 0.2 | stops as this run did |

To pass this point is not yet to cut.

**What stays.** The eight runs go as registered. None is held back, moved or changed, and the recorder is not touched.
The statements and the forecast of six cuts stay as written. With what is above I now expect three to five, so L2 may
fail. A tool that hides the spur from its own camera belongs to what these runs test, so such a stop is a result and
not a fault of the run.

**Why no earlier check saw it.** The check in physics has no camera. The pictures drawn on processors show the wood and
the ground, and not the tool.
