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
