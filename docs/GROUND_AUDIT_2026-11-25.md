# Ground audit — November 25, 2026

**In 29 of 233 recorded captures the robot is beneath the orchard's ground.**
The orchard's ground relief is drawn, and nothing collides with it. Every
selected spur is moved to one fixed point in the robot's workspace, and the
ground moves with the orchard. For a spur that grows near the ground, that puts
the ground surface above the robot. The simulated ToF sensors and the known-map
planner cast against the trees only, and the controller knows nothing about the
ground, so those runs proceeded like any other.

No registered verdict is edited by this audit. Each one stands as a record of
what the simulated system did in its scene. What it cannot be is evidence about
a physical approach to that spur: a real arm could not be where the simulated
one was.

## How it was checked

`tools/audit_ground.py`, run from a clean clone at `42194b2` (CPU job
`22151498`); [evidence](evidence/ground_audit_2026-11-25.json). It covers every capture that carries the
orchard's placement: 233 captures, 48,001 frames.

- **The test.** A point is beneath the ground when a vertical ray from it meets
  the ground above it and none below it. The relief is an open sheet, so a
  clearance test cannot see a robot that starts under it.
- **What was tested, in every frame.** The tool point, the jaw mouth, the wrist
  camera, and all eleven collision hulls of the robot, posed by forward
  kinematics from the recorded joint positions and sampled on their surfaces.
  Forward kinematics reproduced the recorded tool point within 0.008 mm in every
  capture.
- **Checked against the recordings.** At the first and last frame of each
  capture, a grid of 384 recorded depth pixels was compared with casts through
  the pixel centres. In the 29 affected captures (58 images) a median of 95% of
  the pixels agree within 1 mm once the ground is in the mesh set (lowest image
  89%), against a median of 7% with the trees alone (highest 25%). In the
  other 204 captures the median is 92% with the ground (lowest 80%); the rest are
  pixels on the robot, its jaws and the pedestal, which are in neither mesh set.

## What was found

| Target | Captures | What is beneath the ground | What the run did |
|---|---|---|---|
| tree0 530 | 15 | The robot's base link and the wrist camera in every frame of all 15. The tool point in every frame of 13; in the other two for 30 and 192 of 200 frames | 4 cut and detached, 4 reached closure and stopped, 7 stopped on the approach (6 hazard contact, 1 ToF clearance) |
| tree0 590 | 7 | Base link, camera, tool point and mouth, every frame | Stopped on the approach (5 vision invalid, 2 ToF clearance) |
| tree0 3721 | 3 | Base link, camera, tool point and mouth, every frame | Stopped at frame 0; the arm never moved |
| tree1 3433, 3673 | 1 each | Base link, camera, tool point and mouth, every frame | Stopped at frame 0 |
| tree1 3493 | 1 | Base link, camera, tool point and mouth, every frame | Stopped on the approach (ToF clearance) |
| tree0 4438 | 1 | The wrist camera and the tool body, every frame. The tool point, the mouth and the base link are above | Stopped at frame 0 |

In all 29 something is beneath the ground from the first frame to the last. In
28 of them that includes the robot's base link: the whole robot stands under
the surface.

In the other 204 captures nothing is beneath the ground in any frame, no arm
link included. That covers every capture on targets 14944, 15004, 8235 and
14884, and the four sweep targets that passed (8175, 21386, 28610, 36786).

## What was already known

An offline cast on October 5 included the ground
([evidence](evidence/home_visibility_check_2026-10-05.json)). It found the
ground 47 mm in front of target 3721's seed pixel, and the October 6 sweep
registered its prediction that 4438, 3433 and 3673 would not be visible from
home, which held. Nobody had checked whether the robot itself was beneath the
ground.

## Results that used an affected capture

Each document below carries a dated addendum.

| Result | Affected captures | What rested on them |
|---|---|---|
| [Population study, September 23](EVAL_PROTOCOL_2026-09-23.md) | 530 and 590 in both lights (4) | 4 of the 14 trials that recorded frames; the headline 0 of 40 does not change |
| [Approach strategies, September 24](EVAL_PROTOCOL_STRATEGIES_2026-09-23.md) | 530 and 590 under three strategies (6), and the baseline rows above | Two of seven rows of the tree0 table, and P1's reading of 530 |
| [Perception variants, September 28](EVAL_PROTOCOL_PERCEPTION_2026-09-26.md) | 530 and 590 under two variants (4); 3493 in the seeded draw (1) | P1's supporting observation is on 590 |
| [Planned approach, September 30](EVAL_PROTOCOL_PLANNED_APPROACH_2026-09-27.md) | 530, three repeats (3) | Everything the result says about 530 |
| [Jaw in view, October 2](EVAL_PROTOCOL_JAW_IN_VIEW_2026-10-01.md) | 530, three runs (3) | The 3 of 3 pass, and P4 to P8 |
| [Hold generalization, October 5](EVAL_PROTOCOL_HOLD_GENERALIZATION_2026-10-04.md) | 3721, three runs; control 530 (4) | 3721's frame-0 stops; one of the two controls |
| [Hold sweep, October 6](EVAL_PROTOCOL_HOLD_SWEEP_2026-10-06.md) | 4438, 3433, 3673; control 530 (4) | S1's three rejected targets; S7's failed control |
| [Depth-appearance replay register](EVAL_PROTOCOL_DEPTH_APPEARANCE_HELDOUT_2026-10-01.md) | 18 of its 129 regression runs | Inputs to offline replays |
| [Planner scope, October 2](SCOPE_CLOSURE_HOLD_GENERALIZATION_2026-10-02.md) | — | "Exactly 530 and 19444 have a clear path" came from a planner with no ground |

The November 25 [mouth study](ROS2_SIL.md#november-25-what-could-witness-the-target-in-the-mouth-exploratory)
and [jaw-presence replay](EVAL_PROTOCOL_JAW_PRESENCE_2026-11-25.md) set these
captures aside when they ran. The replay's criterion was the tool point alone,
which kept the 4438 capture; it stops at frame 0 and reaches no prediction about
closure.

## Ground in the mesh sets — added November 25, off by default

Three things were added so that this cannot happen unseen again. None changes
what an earlier recording would do. When this section was written none had been
run in the simulator; the switch has since had one run
([below](#after-the-audit-a-control-rerun-and-the-switchs-first-run)).

**A screen for the spur pool.** `tools/screen_ground.py` asks, for every spur of
the jaw-fit pool: with this spur at the target point, is any part of the robot
at its home pose beneath the ground? 63 of the 444 spurs fail it
(29 of 185 on tree0, 34 of 259 on tree1), and for 47 the robot's base
link is beneath the ground ([evidence](evidence/ground_screen_2026-11-25.json),
clean clone at `65c307d`, CPU job `22151776`). On the 56 targets that have
recorded captures the screen agrees with the audit on every one, 7 beneath and
49 above.

It is a separate tool, not an option inside `tools/known_map_planner.py`,
because the planner refuses acceptance evidence made by a different version of
its own file. Editing it would have invalidated the committed acceptance. The
screen uses the planner's own pool, placement, kinematics and home pose, and
tests the home pose only. It does not check a planned path.

**A switch for the ToF sensors.** `PRUNING_TOF_GROUND=1` adds the ground relief
to the simulated ToF sensors' mesh list
(`isaaclab_pruning.sim.tof_targets`). Without it the list is exactly the one
every earlier recording used. At the audit it had unit tests only. Later the
same day it had one simulator run, on a spur reached from above the ground
([below](#after-the-audit-a-control-rerun-and-the-switchs-first-run)).

**What the switch would have changed, measured offline.**
`tools/replay_tof_ground.py` re-cast both ToF grids at every recorded sensor
pose with and without the ground and replayed the reference gate on each
([evidence](evidence/tof_ground_replay_2026-11-25.json), CPU job `22151777`).
The trees-only cast reproduces the recorded first hold in all 233 captures.

| | Robot above the ground (204 captures) | Robot beneath the ground (29) |
|---|---|---|
| Captures with the ground in a ToF zone | 156 | 29 |
| Nearest usable ground return | 337 mm | 30 mm, the sensor's minimum range |
| Captures whose first hold changes | **0** | **19** |

- **Above the ground, nothing changes.** The ground gives 558,775 zone readings
  a return they did not have, and no capture's first hold moves.
- **On target 530, the existing clearance check would have refused every run.**
  With the ground in the mesh set all 15 captures on 530 hold at frame 0 with
  `tof_minimum_clearance`: at the home pose the nearest usable ground return is
  at the sensor's 30 mm minimum range, against a 60 mm limit, so the ground may
  be nearer still. That includes the four runs that cut and detached.
- **Elsewhere beneath the ground** the hold comes earlier in four captures (590
  twice, 3493 and 3433) and is unchanged in ten, where a vision stop comes first.

This is a replay: the controller's messages are the recorded ones, so only the
first difference in each capture means anything. Over whole captures the
trees-only cast agrees with the recorded grids on 99.8% of zones for validity;
the difference was not investigated and moves no first hold.

**Not done.** No simulator run with the switch on and the robot beneath the
ground. No ground check of a planned path for a spur that has not been
recorded. The planner's own file is unchanged.

## After the audit: a control rerun and the switch's first run

Registered before submission and scored the same day
([protocol and result](EVAL_PROTOCOL_CONTROL_RERUN_2026-11-25.md#result--november-25-2026),
[verdicts](evidence/control_rerun_verdicts_2026-11-25.json)). All six
predictions were supported.

- **A repeated control in a physical scene.** The labelled jaw-hold arm passed
  17/17 in 3 of 3 repeats on target 21386, with nothing beneath the ground in
  any frame and the hold engaging on the same frames each time. It is one spur
  that the arm had already passed on once, so it is not a success rate, and it
  does not restore the 530 control.
- **The switch's first simulator run.** On target 14944 with
  `PRUNING_TOF_GROUND=1` the recorded mesh list includes the ground, the offline
  cast with the ground reproduces the recorded ToF grids up to the cut, and the
  trees-only cast no longer does. The run passed 17/17 with no hold and no ToF
  stop, as the October 6 capture of the same spur did.
- **With the switch off the recorder is unchanged.** The three repeats list the
  October 6 meshes and no ground mesh.
- **Still a replay only:** that the switch would hold every run on 530 at
  frame 0. In the one simulator run the ground was in view and far away, so the
  switch had nothing to stop. It stays off by default.

## December 16: the switch becomes the default

On December 16, 2026 the user decided that the ToF sensors cast against the
ground by default. The sections above describe the switch as it was on
November 25 and are unchanged.

- **The recorder's default is on.** `PRUNING_TOF_GROUND` unset now means the
  ground is in the ToF mesh list. The runner sets the variable for every run,
  so no run depends on the default.
- **Earlier arms are frozen as trees-only.** The twenty arms registered before
  December 16 that do not name the ground run with it off, so a rerun of one
  still lists the meshes its protocol describes. The November 25 switch arm
  names the ground and keeps it. Two new arms add the ground to an earlier arm
  and change nothing else.
- **The launcher refuses a target the screen puts beneath the ground.** It
  reads the [screen](evidence/ground_screen_2026-11-25.json) and stops unless
  `--allow-beneath-ground` is given.

The first registered runs with the ground on by default, and one simulator run
on 530 that tests the replay's frame-0 stop, are in the
[fresh-closures protocol](EVAL_PROTOCOL_FRESH_CLOSURES_2026-12-16.md).

## December 26: a ground check for planned paths

The screen above tests the home pose only, and "Not done" lists a ground check
of a planned path. This section adds one. The sections above are as they were.

`tools/check_path_ground.py` follows the planner's model of a path frame by
frame and asks the screen's question at every frame: is any link hull, the
tool point, the jaw mouth or the wrist camera beneath the ground? It rebuilds
each path with the planner's own functions and inverse kinematics, and
`tools/known_map_planner.py` is unchanged. It covers the two kinds of path the
planner models.

| Path | Paths | Clear | Beneath from home | Beneath only along the path |
|---|---|---|---|---|
| Straight approach and retreat, one for every spur of the pool | 444 | 381 | 63 | **0** |
| Planned, re-oriented approach and retreat, one for every candidate of the [October 4 search](evidence/search_known_map_planner_2026-10-04.json) | 34 | 30 | 4 | **0** |

([Evidence](evidence/path_ground_2026-12-26.json), clean clone at `ab9eaaa`,
CPU job `22519959`.)

**None of these 478 modelled paths goes beneath the ground unless the robot
starts beneath it.** For them the home screen misses nothing, so the launcher's
refusal, which reads the screen, already covers them.

- **The 63 are the screen's 63.** At the home frame this tool names the same
  parts as the committed screen for all 444 spurs.
- **The four planned candidates are already known.** They are 3721 and 4438 on
  tree0 and 3433 and 3673 on tree1, beneath the ground at every frame of their
  planned path. The audit above found all four in recordings. The search kept
  them because the planner has no ground.
- **The straight path never comes nearer the ground than home does.** On all
  381 clear straight paths the point nearest the ground is at the home pose.
  One spur is clear by very little: with tree1 2183 at the target point, the
  home camera is 2.7 mm above the ground. 13 are clear by less than 50 mm and
  27 by less than 100 mm.
- **A planned path can come nearer.** On 9 of the 30 clear planned paths some
  part is nearer the ground on the way than at home. The nearest is the camera
  on tree0 7760, 24.3 mm above the ground during the approach; one path is
  under 50 mm and two are under 100 mm.

**Checks of the tool, all in the evidence file.** The home frame equals the
committed screen on 444 of 444 spurs, part for part. All 34 rebuilt planned
paths have the frame counts and the rotation the search stored. The planner's
file has the hash the search recorded. The inverse kinematics reached every
pose within 1.3 µm. And `tests/test_check_path_ground.py` runs the tool on a
hand-built ground that a path crosses on the way in, and on one it crosses only
on the way back, because a count of zero means little from a tool that has
never been seen to fire.

**What this does not show.**

- **It checks modelled paths, not recorded motion.** The recorded runs are
  closed loop and their joints differ from the model's. For a recorded run the
  audit above, on the recorded joints, stays the authority, and nothing here
  explains a recorded stop. The modelled straight path agrees with the audit
  on which of the 56 recorded targets have anything beneath the ground (7
  beneath, 49 above), but that agreement comes from the home frame.
- **"Clear" is clear at the sampled points.** Each link hull is tested at its
  vertices and 80 surface samples, and the camera is one point, not a body.
  A path that is clear by 2.7 mm is not shown to be clear.
- **Only these paths.** The 444 straight paths and the planned paths of the
  search's 34 candidates. The search leaves out 530 and 19444, whose planned
  poses were committed on September 27, so their planned paths are not among
  the 34. 530 is beneath the ground from home. The planned path to 19444 was
  not rebuilt here; its 14 recordings are all above the ground in the audit.
  A new kind of path, or a new home pose, needs the check run again.
- **For a spur with no recording, mostly the straight path.** 388 of the
  pool's 444 spurs have no recording. For them the new coverage is the
  straight path. Only 3 of the 34 candidates have no recording (tree1 22182,
  22242 and 34185), and their planned paths are clear.
- **The margins are descriptive.** 10, 50 and 100 mm were picked after a dry
  run had shown the heights. Nothing is accepted or refused by them.
- **Nothing is wired in.** The launcher still reads the home screen only, and
  the ground still collides with nothing. Whether a path that fails this check
  should be refused is the user's decision; none of the 478 paths would be.

**Decided later on December 26: the launcher refuses such a path.** The user
asked for it. `tools/queue_vision_robustness.py` now reads the check's file
next to the home screen (`refuse_path_beneath_ground`). A batch with a target
whose modelled path goes beneath the ground on the way is stopped, unless
`--allow-beneath-ground` says that is the point of the run.

- **It refuses nothing today.** None of the 478 checked paths fails.
- **The path depends on the strategy.** A straight approach is looked up by
  its spur. A planned approach is looked up by its spur and its standoff. The
  check stores one planned path per spur and not its orientation, so the
  orientation is not compared.
- **A path the check did not model is not refused.** The plan lists it as
  not checked, which is not the same as clear. The planned path to 19444 is
  one; so is every standoff strategy other than the planned one, and a
  planned approach at another standoff than the one checked.
- **The live-loop designs** (`tools/queue_ros2_live_loop.py`) name their spurs
  in the tool. A test checks that those three spurs' straight paths are
  checked and clear, and that none starts beneath the ground.
- **The ground still collides with nothing**, and the check is still the
  planner's model, not recorded motion.

**Corrected the same afternoon.** The first version (`0b7cb1b`) counted some
paths as checked when the check had followed a different one. It refused and
let through nothing wrongly, because no path fails the check, but its count of
"checked" was too high. Now:

- A strategy counts as the check's straight path only with the planner's 4 mm
  step, no standoff and no mirrored mount. `fine_step` and the mount-side
  strategies are not checked.
- A planned path counts only with the planner's step and rotation limit, at
  the standoff the check used, among the 31 planned paths it followed all the
  way to the target. The other 3 were modelled stopping 8 mm short, and a run
  cannot state that.
- The fields that leave the path alone (the tracker, the scene, the jaw
  rules, the ToF mesh list, the episode length) are listed by name. A new
  strategy field makes a path not checked until someone lists it.
- All four planned paths of the September 27 register (530, 19444, 14944 and
  15004) are not checked: the check's 34 planned paths are the search's
  candidates, and none of the four is among them.

## What this audit does not say

- **It does not explain any recorded stop.** No hazard contact, ToF stop or
  vision stop is re-attributed to the ground here. Whether the ground changed
  what the tracker or the sensors saw in these runs was not analysed.
- **It does not cover everything.** 81 captures recorded no frames and 8 early
  captures carry no orchard placement. The link test uses the collision hulls,
  not the drawn meshes.
- **It does not say what a physical run would do.** It says these were not
  physical scenes.
