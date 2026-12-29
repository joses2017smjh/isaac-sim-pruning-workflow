# What survives a camera that is not perfect

**Registered December 28, 2026, before the run over the recordings.** In the simulator the depth is
exact in every pixel and the camera is exactly where the robot believes. This takes one of the two
away at a time and asks what the tracker still does. It is the offline part of milestone P2.4.

No arm moves. The images are the recorded ones, and only what the tracker is given is disturbed. The
true point, and whether it is hidden, come from the clean images.

## The steps

| Step | Level 1 | Level 2 | Level 3 |
|---|---|---|---|
| **noise**: the depth is off, the more the farther | 0.08 px | 0.16 px | 0.32 px |
| in millimetres at 0.38 m and at 0.16 m | 0.7 and 0.13 | 1.4 and 0.26 | 2.9 and 0.5 |
| **holes**: pixels without depth | what the second imager cannot see | also 2% of the wood | also 10% of the wood |
| **calibration**: shift and turn of the camera | 1 mm, 0.25° | 2 mm, 0.5° | 5 mm, 1° |
| its focal length and centre | 0.2%, 0.5 px | 0.5%, 1 px | 1%, 2 px |
| **ranges** (time of flight): below 0.2 m, beyond | 12 mm, 5% | 14 mm, 8% | 28 mm, 16% |

There is one more step, `all_1`: noise, holes and calibration together at level 1.

**Where the numbers come from.** None was measured on this robot (that is milestone P5.1).

- Noise: the usual formula for a stereo camera, z² · s / (f · b). Intel's
  [tuning guide](https://forums.intel.com/cipcp26785/attachments/cipcp26785/feeditem_no_topic/6364/1/BKMs_Tuning_RealSense_D4xx_Cam.pdf)
  uses s = 0.08 px and b = 50 mm for the D435, and asks for less than 0.1 px of a well calibrated camera.
  The robot's camera mount carries a RealSense name, but the exact model is not known.
- Holes at level 1 follow from the geometry of two imagers 50 mm apart. **The 2% and 10% are my assumptions.**
  I found no published number for thin wood.
- Calibration: published hand-eye errors are 0.4 to 0.6 mm
  ([ChArUco, eye in hand](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9147787/)) and 0.93 mm with 0.27°
  ([learned](https://arxiv.org/pdf/2311.01335)). Level 1 is about that.
- Ranges: the [data sheet of the VL53L8CX](https://www.st.com/resource/en/datasheet/vl53l8cx.pdf), table
  20, 8 x 8 zones, stated at 2.7 sigma. Level 3 is twice level 2.

## What is counted

**Three trackers.** Today's; the one the tracking benchmark confirmed; and that one with a bridge over
gaps (`perception/depth_bridge.py`). There a tracked pixel without depth takes, for two images in a row
at most, the depth its last accepted point has in the camera now. The image still has to match. No run can ask for it yet.

**Good.** A run is good when the tracker is never more than 10 mm wrong, accepts no image in which the
spur is hidden, and does not stop unless it is hidden. A spur counts once, as the share of its good
runs. This is the measure of round 2 of the benchmark.

**Two errors are kept apart.** With a wrong calibration even a perfect tracker names a wrong point.
That is the *bias*. The tracker is judged against the point the perfect one would name, not against
the true one. The bias is reported at the last image before the jaw closes, for the runs that get there.

**Draws.** Every recording with a spur in view at the start, three draws a step with seeds 0, 1 and 2.
Intervals are 95%, from drawing the spurs again. The tracker is started on an image that has depth at
the chosen pixel. For the ranges: 20 draws a level. *Each* means every reading is off by itself, *all*
means one error for the whole run.

**What I have seen.** Four recordings of three spurs with seeds 100 and 101. Noise and calibration
cost next to nothing, holes on the wood cost most runs. In the bridged tracker, holes at level 3 led to
wrong points in half of the draws. I chose the shares of holes after that: the first pilot had 10% and
30%, and at both every tracker lost every run.

## What I expect

There is no line to pass on the ladder. The effect of each step is the result.

- **S1** Noise costs little: at level 2 no tracker loses more than 5% of the spurs it follows with a
  clean image.
- **S2** Holes cost the most: at level 2 today's tracker loses at least half of them.
- **S3** Calibration costs the trackers little: at level 2 none loses more than 10%. The bias at the
  closure stays inside the open jaw in every draw of levels 1 and 2.
- **S4** The confirmed tracker stays ahead of today's under noise and calibration at level 2: the
  interval of the difference is above zero.
- **S5** The range check stops fewer than 5% of the runs at level 1.

**One decision hangs on this.** The bridge may go into a set of repairs for live runs if, with holes at level 2,
the interval of its gain over the confirmed tracker is above zero, and if at holes 1, holes 2 and `all_1` it
is wrong in no larger a share of the spurs than the confirmed tracker. Otherwise it stays a study.

```bash
sbatch hpc/slurm/sensor_error_ladder.sbatch <clean clone> <list of runs> <new directory>
python tools/sensor_error_ladder.py --parts <directory>/part_*.json --output docs/evidence/sensor_errors_2026-12-28.json
```

## What this cannot show

- How a run would go on. The arm goes where it went. A bias would move it, and one stop ends a run.
- Real sensors. Light, wet bark, leaves and a camera that shakes are in none of these numbers.
- Holes that stay in one place from image to image. Here they are drawn anew each time.
- Range sensors that see nothing at thin wood. The data sheet gives no number.

## Result (December 28, 2026)

Run once at `e2140ee`: 251 recordings, 14 without a spur in view at the start, so 237 recordings of 51
spurs. [Every draw](evidence/sensor_errors_2026-12-28.json), as one letter: G good, W wrong, H took an
image with the spur hidden, S stopped too early.

| Spurs followed well, of 51 | Today's | Confirmed | With the bridge |
|---|---|---|---|
| Clean image | 23.1 | **42.0** | 42.0 |
| Noise 1, 2, 3 | 23.3, 22.3, 23.1 | 42.0, 42.3, 42.1 | the same |
| Holes 1 | 19.2 | **33.9** | 34.1 |
| Holes 2 | 5.9 | **20.0** | 31.1 |
| Holes 3 | 1.2 | 9.0 | 23.6 |
| Calibration 1, 2, 3 | 23.9, 23.3, 23.8 | 41.1, 40.7, 40.6 | the same |
| `all_1` | 19.1 | 33.1 | 34.0 |

| | Clean | Calibration 1 | 2 | 3 |
|---|---|---|---|---|
| Bias before the closure, median | 0.4 mm | 1.1 mm | 2.3 mm | 5.5 mm |
| The largest of all draws | 0.4 mm | 2.2 mm | 4.0 mm | 9.4 mm |

| Expected | Found | |
|---|---|---|
| S1 noise costs at most 5% at level 2 | 3.5% at most | holds |
| S2 holes at level 2 cost today's tracker half | 74% | holds |
| S3 calibration costs at most 10% at level 2 | 2.9% at most | holds |
| S3 the bias stays inside the jaw at levels 1 and 2 | in every draw, at level 3 too | holds |
| S4 the confirmed tracker stays ahead | +0.39 [0.27, 0.52] and +0.34 [0.22, 0.48] | holds |
| **S5** the range check stops fewer than 5% at level 1 | **8.0% [0, 19.5]** | **fails** |

**The bridge stays a study.** It gains with holes at level 2 (+0.22 [0.15, 0.29]). But it is wrong in more
of the spurs than the confirmed tracker: 3.9% against 1.9% at holes 1, 7.2% against 1.8% at holes 2, and
4.6% against 1.9% at `all_1`. A stop leaves the branch alone and a wrong point does not, so the rule asked
for both.

**What it means.**

- **Missing depth is the danger, not noise or calibration.** The strip that a second imager cannot see
  costs the confirmed tracker 19% of its spurs, with no assumption about bad pixels. The bridge does not
  help there: the strip stays beside the same edge, longer than two images.
- **Why it stops.** The confirmed tracker wants a depth at the one pixel it follows. In 99 of its 171 early
  stops at holes 1, and 468 of 496 at holes 2, that pixel had none. A next version should read the depth
  from the wood around the pixel. That is an idea, not a result.
- **The range check stops good runs for two spurs only.** On tree0 8235 and 530 the nearest reading of a
  clean run is 65 to 75 mm, and the limit is 60 mm. They are stopped in 40% and 48% of the draws at
  level 1. The nine others are never stopped at levels 1 and 2. If the check asked for two readings in a
  row, level 1 would stop 0.7%. That was counted, not registered as a change, and it would cost a cycle.

The tool was changed after the run in one way: the evidence file keeps a letter for each draw instead of
every number of it. The summary is the same.

### Correction (later on December 28, 2026): why the bridge does not help at holes 1

The result says that the bridge does not help there because the strip stays beside the same edge for longer
than two images. That was not checked, and it is not the main reason. Of the 99 draws in which missing
depth stopped the confirmed tracker, the bridged one

- got over the gap and was then stopped by the appearance check within three images: **57**;
- still had no depth after two images: **36**;
- was never stopped: 6.

Why the appearance check refuses so soon after the gap was not tested. At holes 2 it is different: of 468
such draws the bridged one is never stopped in 303.

### Correction (December 29, 2026): the bridge had a mistake

Why the appearance check refused so soon after a gap is known now. The bridge gave the missing depth to one image and did not
keep it for the next. The tracker then predicted that its pixel does not move, and looked in the wrong place. So the bridge's
numbers on this page are those of a bridge with a mistake, and "the bridge does not help at holes 1" does not follow from
them. The verdict stays as recorded. The numbers of the two other trackers are not affected, and neither is any run.

On development recordings the corrected bridge still does not help at holes 1. A tracker that reads the depth beside the
pixel does, and has [its own test](EVAL_PROTOCOL_DEPTH_AROUND_2026-12-29.md).
