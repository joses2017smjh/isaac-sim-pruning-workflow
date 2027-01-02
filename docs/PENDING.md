# Pending work and stretch goals

Updated December 28, 2026. Job details are in [SLURM_JOBS.md](../SLURM_JOBS.md)
and results in the [roadmap](ROADMAP.md).

## December 28, 2026, night: what a spur is, and sensors that are not perfect

- **Found: the targets are pieces of shoots** ([audit](AUDIT_SPUR_PIECES_2026-12-28.md)). 709 pieces, 239 shoots.
  Two confirmed results were judged again and hold. **Open:** new studies have to draw and split whole shoots, and
  a second branch finder needs a target that a picture shows: the axis of the shoot, and a cut rule on top.
- **Done, on CPU: [the training environment repaired](MEASUREMENT_TRAINING_ENV_2026-12-28.md).** A script that remembers
  its range readings cuts as often as one that knows the truth. **Open:** a scene worth training on, with targets that
  change place and more than a straight way in. No training is proposed before that.
- **Done, on CPU: [how long a stop takes when messages are late](EVAL_PROTOCOL_REAL_TIME_2026-12-28.md).** The gate has no
  word for "stop", so late messages make its hold up to a second late. **Decided on December 29:** the arm's own side obeys
  the hold button and the gate's decision directly (`stop_at_the_arm`), and that is now the default.
- **Done, on CPU: [a gate that passes over a bundle with a hole](EVAL_PROTOCOL_HOLES_2026-12-28.md#result--december-28-2026).**
  At one lost message in a thousand 20 of 20 runs finish, 11 without it. It stays off, because one of five statements
  failed: a stop took 42 ms longer at one level. **Open:** a second test with a limit the bench can resolve.
- **Done, on pictures: [a map point instead of the truth](EVAL_PROTOCOL_MAP_SEED_2026-12-28.md).** Geometry is enough to
  start from a map that is 2 cm off. **Open:** a closed-loop protocol (roll of the jaw without the true axis, camera placed
  from the map), then a GPU budget. Training a network for this is not proposed: the bar is 93.5%.
- **Done, by geometry: [where the arm should start](EVAL_PROTOCOL_START_VIEW_2026-12-28.md#result--december-28-2026).**
  A start chosen from the map is good in 76% of draws, from the fixed pose in 33%. **December 29, in the simulator:**
  [all eight statements held](EVAL_PROTOCOL_START_PREVIEW_2026-12-29.md#result-of-part-b). 196 of 197 chosen starts are
  accepted, 85% of the spurs can be started against 45% from home, and 45 of 49 first pictures find the right shoot.
  **Done, by geometry:** [the way from a start to the cut and back](EVAL_PROTOCOL_APPROACH_2026-12-29.md#result). There is one
  for 125 of 228 spurs, against 31 from the fixed pose, and 96% of draws on those end in a cut. Working on it showed [two faults](EVAL_PROTOCOL_START_VIEW_2026-12-28.md#added-on-december-29-two-faults-in-the-geometry-and-the-study-repeated-without-them)
  in the study's geometry. Without them its starts and its statements stay, and a seed is on wrong wood in 1.3% of draws and
  not in 3.3%. **And three of the 197 accepted starts reach into the arm itself**, which the simulator does not notice:
  [without them](EVAL_PROTOCOL_START_PREVIEW_2026-12-29.md#added-on-december-29-after-the-result-the-simulator-does-not-notice-an-arm-that-reaches-into-itself)
  it is 193 of 197 starts and 43 of 47 pictures.
  **Done, on CPU, two of five statements failed:** [the same ways in the simulator's
  physics](EVAL_PROTOCOL_WAYS_IN_PHYSICS_2026-12-30.md#result), with the recorder's controller and without a camera. 100 of 125
  ways pass a trial on the map, and 94% of draws on those end in a cut. 15 of the other 25 run out of the recording's 200
  pictures, because the arm is slow near some poses. **Open:** a version of the plan that reckons with the arm's pace, and
  unseen layouts to test it on. What the gate should do while the cut piece falls past its range sensors. A force limit that
  also sees what happens between two pictures. **After that:** a recorded run that begins at the point the picture found. The
  recorder's change for it and the launcher's check of each way are written and have unit tests, and have never run in the
  simulator. It needs its own protocol, without which the launcher refuses, and a GPU budget.
  **January 2, 2027, the first run:** it [did not meet its list](EVAL_PROTOCOL_CHOSEN_START_LIVE_2027-01-02.md). The
  tracker refused the first point, which lay on the edge of the shoot. That is repaired and checked on processors. No
  scored run has been sent. The owner said yes to a second unscored run and raised the budget to 330 GPU-minutes, so that
  all eight scored runs can start.
  **January 2, 2027, on processors:** [two repairs](EVAL_PROTOCOL_WAYS_REPAIRED_2027-01-02.md#result) for the ways that
  failed their trial: 300 pictures, and a near range reading no longer stops the arm once it has let go. With both, 121 of
  the 125 ways pass and 92% of all draws end in a cut. These are the ways the repairs were made for. The owner decided
  that the safety gate stays as it is. With the 300 pictures alone 113 of the 125 pass and 85% of draws end in a cut. **Open:** the same on a new layout.
  **January 2, 2027:** both are there. [The protocol](EVAL_PROTOCOL_CHOSEN_START_LIVE_2027-01-02.md) is registered: one
  unscored run and eight scored ones by lot, on ways that passed their trial, within 240 GPU-minutes.
- **Found: the drawn jaws went through other wood in 10 of 104 cuts**, all on tree0 8235 and 8175
  ([measurement](MEASUREMENT_JAW_CLEARANCE_2026-12-28.md)). On 8175 the jaw reading takes the other shoot for the spur.
  Since December 29 a batch is refused if the planned cut leaves the jaws less than 15 mm to other wood. **Open:** jaws
  that collide need a GPU budget.
- **Done, on pictures: [a vision-language model asked to point](EVAL_PROTOCOL_VLM_POINTING_2026-12-28.md#result--december-28-2026).**
  It finds wood but not reliably the shoot that was meant, and a simple rule is better. No live run is proposed.
- **Found: a bent piece is recorded as too thick** ([addendum](AUDIT_SPUR_PIECES_2026-12-28.md#added-later-the-same-evening-a-bent-piece-is-recorded-as-too-thick)).
  21 of 88 recorded targets. **Open:** whether to correct the export, which needs a protocol.
- **Done, on recordings: [images that arrive late](EVAL_PROTOCOL_LATE_IMAGES_2026-12-28.md).** A stalled camera is
  noticed by nothing. The rule against it exists and is off. Its live test is not proposed, by the protocol's own line.
- **Done, on recordings: [a camera that is not perfect](EVAL_PROTOCOL_SENSOR_ERRORS_2026-12-28.md).** Missing depth is
  what ends runs. **Open:** the live part, which needs a GPU budget. The appearance check refused right after a gap because
  of a mistake in the study's bridge, now corrected.
  On December 29 a tracker that [reads the depth beside its pixel](EVAL_PROTOCOL_DEPTH_AROUND_2026-12-29.md) followed 9.4 of 12
  held-back spurs with 2% of the wood missing, against 4.7. It kept 87.6% of what clean images allow, and the rule asked for
  90%, so it stays a study. **Open:** a circle that grows as the camera comes closer, on spurs nobody has looked at.
- **Done, geometry and replay: [closing on the middle of the jaws](EVAL_PROTOCOL_CLOSING_POINT_2026-12-28.md).** Mixed.
  Off by default, and no live run is proposed.
- **Done: [a trained branch network](EVAL_PROTOCOL_BRANCH_NETWORK_2026-12-28.md) on the wrist images**, and as a
  [C++ node](ROS2_SIL.md) with the same answers. It sees the wood, upside down as the pictures are.

## December 28, 2026, evening: the tracker, and bags for the gate

- **Done: a better tracker on recordings.** [Confirmed on held-back spurs](EVAL_PROTOCOL_TRACKING_BENCHMARK_2026-12-28.md#result-on-the-held-out-half--december-28-2026),
  18.5 of 21 against 9.6. **Open, needs a GPU budget:** new simulator runs with it. Only
  they can show whether more cuts are finished. The default stays until then.
- **Done: a limit for the jaw's cover, from data.** [Confirmed](EVAL_PROTOCOL_JAW_RULE_2026-12-28.md#result-on-the-held-out-half--december-28-2026) on
  held-back spurs: 0.7% of wrong places accepted, 92.8% of right ones kept. It should be
  switched on together with the new tracker, in the same runs.
- **Done: the tracker in C++**, with the [same answers as Python](ROS2_SIL.md#december-28-the-point-tracker-in-c)
  on 237 recordings. **Open:** a live run that uses it. The jaw's mask has to reach the node
  first, and both trackers have to get the camera's pose in the same form.
- **Done: a deadline on the arm's own side**, with a
  [controller that needs no other process](ROS2_SIL.md#december-28-the-arms-own-side-a-deadline-that-needs-nobody-else).
  100 of 100 registered runs with a gate that was killed, frozen, restarted or late. **Open:** an
  arm with mass, joint commands, and measured gaps between commands to set the 0.25 s from.
- **Open question:** with the whole patch in view the tracker's own match limit, 0.35,
  accepts 18 to 25% of wrong places. A higher limit refuses more right ones, and every
  refusal ends a run. It needs its own protocol.
- **Done: a switch for the pixel convention.** `RepairConfig(pixel_centre=0.5)` sends a
  pixel's ray through its centre, as everything else here does. On a rendered
  checkerboard the corner is then 0.1 mm off instead of 0.7. On 122 recordings no stop
  changes and the median error falls from 2.20 to 1.98 mm
  ([evidence](evidence/pixel_centre_replay_2026-12-28.json)). Off by default, so no
  recorded replay changes. It belongs in the next labelled run.
- **Done: recorded runs replayed through the gate in CI**
  ([section](ROS2_SIL.md#december-28-recorded-runs-as-regression-tests-for-the-gate)).
  **Open:** the first simulator run that records its own bag, along with the next
  approved run.

## December 28, 2026: repeats on the corrected arm

[Protocol and result](EVAL_PROTOCOL_ARM_REPEATS_2026-12-28.md#result--december-28-2026).
**Done, with 106 of the 190 approved GPU-minutes. Three of five ended as before.**
On tree1 14884 the tracker now loses the spur just before the cut, and tree1 19145
now starts. My forecast was right on one of its four clear expectations.

- **Open, not approved:** one run of 14884 with the old arm and today's code,
  about 27 GPU-minutes. It would tell the arm's effect from the code's.

What was planned before the runs:

- **Chosen by a rule registered first:** tree1 14884 and tree0 8235 straight,
  tree0 12261 and 21386 planned with the hold, and tree1 19145 as a preview.
- **The forecast:** 14884 should end as before and 8235 is too close to call.
  Both planned approaches should stop before the cut, because the jaw hides
  more of the spur from the new rest pose. 19145 should start this time.
- **Registered plans mostly do not suit the new arm:** 10 of 34 still pass the
  planner's own rule. A new search from the new rest pose found 25 spurs, 21 of
  them with the robot above the ground. Their jaw counts leave little margin.
- **Cost:** one job of up to 10 GPU-minutes for the previews, then four full
  runs. The runs of December 16 took 20 to 33 minutes each, 27 on average,
  not the "about 20" said before.

## December 27, 2026: follow-ups to the three measurements

The user asked for the follow-ups the evening's measurements left open, and
approved 70 GPU-minutes for the two that need a GPU: one job of up to 35
minutes each, no resubmission, nothing scored.

- **A check that predicts start-up refusals already existed.** The known-map
  planner's home-pose clearance, committed October 4, puts all 14 spurs the
  first sweep saw refused in overlap, and none of the 9 that started. The
  sweep's list was drawn without it, and its Result said no such check
  exists ([correction](MEASUREMENT_PREVIEW_SWEEP_2026-12-26.md#correction--december-27-2026)).
  Over every earlier run it agrees on 100 of 109 spurs
  (`tools/home_overlap_check.py`).
- **The sweep's fallback rule now tells a refused layout from a broken
  mode** (`tools/run_preview_sweep.py`).
- [The second preview sweep](MEASUREMENT_PREVIEW_SWEEP_2_2026-12-27.md#result--december-27-2026)
  ran as job `22541543`, 32 minutes. The preview-only mode works at about
  31 s a spur: 66 started, 19 refused, 47 previews, 36 usable. The home check
  agreed on 60 of 66.
- **A stricter check was tried and is worse.** One clear spur was refused
  because the arm starts inside wood it then sags clear of. Checking the
  start pose too agrees on 155 of 177 judged spurs, against 162 for the
  October rule, which stays (`tools/start_pose_clearance.py`).
- [The runner's step response](MEASUREMENT_STEP_RESPONSE_2026-12-27.md#result--december-27-2026)
  ran as job `22542736` and ended after 76 seconds. At one copy the tool
  settles at 0.20 to 0.27 of each commanded step and coasts on a zero output.
  The 16-copy process crashed while it was being built, most likely because
  of a profiler I had added.
- **Where the build time goes:** the ToF sensors load each copy's identical
  tree again, 1.4 s of the 1.9 s per copy on a CPU. Stored as one mesh the
  tree loads in 0.06 s. Not tried in the simulator.

The two jobs used 33 min 28 s of the 70 minutes reserved, and nothing more is
approved. Left open:

- (Answered that evening, below.) Whether each copy gets its own command, and whether the shares hold at 16,
  64 and 256 copies. The profiler is replaced and off by default, and the
  check now waits for rest between patterns. It needs a new protocol and a
  new approval.
- How the runner should command motion. It aims one step ahead of the
  measured position, which gives about 1 cm/s and no stop on zero. This is a
  choice to make before anything is trained.
- A one-mesh tree for the training environment, and its build time.
- Previews of the 57 spurs left that are clear and visible in the model.
  **Run the same evening**, see below.

## December 27, 2026, evening: two more jobs, and what the arm weighs

The user approved two of the open points: one job of up to 30 GPU-minutes and
one of up to 35, no resubmission, nothing scored.

- [The third preview sweep](MEASUREMENT_PREVIEW_SWEEP_3_2026-12-27.md#result--december-27-2026)
  ran as job `22543879`, 27 minutes. 40 of the 57 spurs started, none was
  refused, 36 previews are usable. That makes 81 usable previews of
  never-recorded spurs. 17 of the list were not reached.
- [Two step versions through the runner](MEASUREMENT_STEP_VERSIONS_2026-12-27.md#result--december-27-2026)
  ran as job `22543978`, 21 minutes, at 1, 16, 64 and 256 copies. Every copy
  follows its own command. The new version covers a whole step where the old one
  covers a fifth to a quarter, and swings up to 3.5 mm after a stop. All eight
  expectations held. The old version is still the default.
- **The simulated arm is about 8 kg too heavy at the wrist**, in every recorded
  run ([finding](FINDING_EXTRA_ARM_MASS_2026-12-27.md)). Eight frames without a
  mass were imported as bodies and got 1 kg each.

The two jobs used 48 min 21 s of the 65 minutes reserved, and nothing more is
approved.

Open, for the user to decide:

- (Decided that night, below.) Whether to import a corrected robot, and which runs should use it.
- (Decided that night, below.) Which step version to train with. The swing after a stop depends on the
  mass, so the robot comes first. The new version also runs up to 22% over
  4 cm/s, which nothing enforces.
- A one-mesh tree for the training environment, and its build time.
- The 17 clear and visible spurs the third sweep did not reach.

## December 27, 2026, night: a corrected arm

The user decided two of the open points: make a corrected arm under a new name
and keep the old one for everything already recorded, and choose the step
version on the corrected arm.

- **The arm exists.** `light_frames_v1` is a copy of the imported robot whose
  eight empty frames weigh 1 g each. The old arm stays the default.
- **The choice is `HeldSteps`** ([result](MEASUREMENT_CORRECTED_ARM_2026-12-27.md#result--december-27-2026)),
  by a rule committed before the runs. On the corrected arm it covers 0.97 to
  1.02 of a step and stops within 2.6 mm, at both start poses. The four runs
  used the simulator's physics on a CPU, no GPU time.

Open, for the user to decide:

- (Approved and done.) **A GPU check of the corrected arm**: job `22547182`, 2 min
  46 s of 10, [confirmed](MEASUREMENT_CORRECTED_ARM_2026-12-27.md#gpu-check-result--december-27-2026).
- (Approved and done.) **The policy is shown the target** that `HeldSteps` adds
  each step to: three numbers, as a group of their own.

  The 10 GPU-minutes for the check are closed, and nothing more is approved. The
  training protocol now names the corrected arm and `HeldSteps`.
- (Prepared and approved on December 28, above.)
  **Repeats of finished closed-loop runs on the corrected arm.** A finished run
  took 20 minutes of GPU time on average. The recorder's launcher always picks
  the default arm, and the planned paths start where the old arm sagged to, so
  both need work first.

## December 26, 2026, evening: three measurements run

The user approved a first stage of each remaining GPU option that day, at 105
GPU-minutes in all: one 35-minute job for the branch finder and at most two
for reinforcement learning. All three are measurements. Nothing is trained,
tested or graded, and no job is resubmitted. The three jobs used 64 min 41 s
of the 105 minutes reserved, and nothing more is approved.

- [Previews of never-recorded spurs](MEASUREMENT_PREVIEW_SWEEP_2026-12-26.md#result--december-26-2026),
  job `22525766`, ran 30 minutes. 23 spurs started, 14 refused at start-up
  for robot contact, 9 previews, all 9 usable. **The preview-only mode did
  not get a run:** the first two spurs were refused and the fallback recorded
  30 frames per spur instead.
- [Speed of the training environment](MEASUREMENT_ENV_SPEED_2026-12-26.md#result--december-26-2026),
  job `22525805`, ran 24 minutes. 7,583 environment steps per second at 256
  copies with a hold command and no policy. 1,024 copies were not built in
  the rung's 9 minutes.
- [The runner's loop on the simulated environment](MEASUREMENT_RUNNER_SPEED_2026-12-26.md),
  job `22526655`, ran 10 minutes at 1, 256 and 64 copies. Its rules were
  committed before the ladder ran (`558bf11`), and one number was amended
  after it and before submission (`85a8f53`): a rung's time limit, 15 minutes
  instead of 9. With a zero policy output the tool moved at most 19 µm and
  did not turn. The loop then ran with PPO updates in it: 6,508 environment
  steps per second at 256 copies. Nothing was learned, kept or evaluated.

Left open by these, and not approved:

- What a preview-only spur costs. The mode's return after the preview has
  never run in the simulator. *Answered December 27: about 31 s; see the
  section above.*
- Whether a start-up refusal can be predicted on CPU, from the geometry of
  the start pose. 14 of 23 starts were refused. *Answered December 27: a
  committed check already predicted all 14; see the section above.*
- Why building the environment's copies takes 1.9 s each, and whether 1,024
  copies can be built at all in a useful time.
- The step's response: how closely a non-zero policy output of up to 0.67 mm
  is tracked in the simulator, through the runner's wrapper. The recorder
  shows the environment follows absolute tool poses, at one copy. The tool's
  motion under small steps has not been recorded.
- An episode's end through the runner: no reset or time-out has passed
  through it on the simulated environment.
- The PPO numbers on this trainer. The learning rate reached a bound of its
  schedule in every rung of the timing.

## December 16, 2026: run and scored

Registered and submitted that morning, held until 16:00 as the user asked. Cap:
700 GPU-minutes, approved by the user that day. Used: 287 by the eleven
simulator runs, 11 by the branch finder, 23 by smoke runs, 321 in all.

- [Fresh closures](EVAL_PROTOCOL_FRESH_CLOSURES_2026-12-16.md): run from 16:07
  and scored at 18:25, 287 GPU-minutes. All ten predictions supported (G0–G3,
  C1, C2, W1–W4). [Result](EVAL_PROTOCOL_FRESH_CLOSURES_2026-12-16.md#result--december-16-2026).
- [Branch finder](EVAL_PROTOCOL_BRANCH_FINDER_2026-12-16.md): trained and
  scored at 16:10 to 16:22 (jobs `22430959`, `22430960`, 11 GPU-minutes). L0
  and L1 supported, L2 refuted, L3 not met: 1 of 25 and 1 of 23 held-out
  targets. No closed-loop run.
  [Result](EVAL_PROTOCOL_BRANCH_FINDER_2026-12-16.md#result--december-16-2026).
- [Jerk reward](EVAL_PROTOCOL_JERK_REWARD_2026-12-16.md): run and scored the
  same morning (CPU job `22431035`); J0–J3, J5, J6 supported, J4 refuted.
  [Result](EVAL_PROTOCOL_JERK_REWARD_2026-12-16.md#result--december-16-2026).
- [Jerk before the limit](EVAL_PROTOCOL_JERK_BEFORE_LIMIT_2026-12-16.md): the
  follow-up, registered at `5fdda9b` after a pilot on seeds 3 and 4, run by CPU
  job `22433840`. K0, K2–K6 supported; K1 refuted.
  [Result](EVAL_PROTOCOL_JERK_BEFORE_LIMIT_2026-12-16.md#result--december-16-2026).
- [Jerk on the mean action](EVAL_PROTOCOL_JERK_MEAN_ACTION_2026-12-26.md): the
  lever that follow-up named, registered at `42e373a` on December 26 after a
  pilot on seeds 3 and 4, run by CPU job `22520271`. M0–M6 supported: the
  lever is not the fix on this task.
  [Result](EVAL_PROTOCOL_JERK_MEAN_ACTION_2026-12-26.md#result--december-26-2026).

Finished and published:
- [control rerun on a reachable spur](EVAL_PROTOCOL_CONTROL_RERUN_2026-11-25.md#result--november-25-2026),
  November 25: all six registered predictions supported. The labelled jaw-hold
  arm passed 17/17 in 3 of 3 repeats on target 21386 with nothing beneath the
  ground, and one run on 14944 with the ToF ground switch on passed 17/17 with
  the ground in the sensors' view. 102 of the 180 reserved GPU-minutes used.
- [jaw-presence input for the gate](EVAL_PROTOCOL_JAW_PRESENCE_2026-11-25.md#result--november-25-2026),
  November 25: four of five registered predictions supported on a CPU replay;
  the one about the reading itself was refuted (5 of 87 closures accepted with
  the jaw 20 mm short).
- [longer episode at 66.7 and 100 ms delay](EVAL_PROTOCOL_DELAY_EPISODE_2026-11-25.md#result--november-25-2026),
  November 25: all six 30 s runs passed 17/17 with the arm home at the
  registered frames (D0–D3 supported), so the November 5 delay failures were
  the 20 s episode running out.
- [closure-hold sweep](EVAL_PROTOCOL_HOLD_SWEEP_2026-10-06.md#result--november-22-2026),
  scored November 22: 4 of 28 targets passed 17/17; the hold carried all 6
  closures to detachment; S1, S3–S6 supported, S2 untested, S7 refuted
  (control 530 failed on tracker drift during closure).
- [closure hold on unseen targets](EVAL_PROTOCOL_HOLD_GENERALIZATION_2026-10-04.md#result--october-5-2026):
  a negative result. 0 of 9 runs reached closure, so the hold was not
  exercised; the controls passed.
- [agreement arm in closed loop](EVAL_PROTOCOL_AGREEMENT_ARM_CLOSED_LOOP_2026-10-03.md#result--october-4-2026):
  evening 14944 passed 17/17 in 4 of 4 runs; A1–A5 supported.
- [jaw in the camera's view](EVAL_PROTOCOL_JAW_IN_VIEW_2026-10-01.md#result--october-2-2026):
  530 passed 17/17 in 3 of 3 runs, the first pass of a contact target.
  - P2–P6 and P8 supported, P7 partly supported.
  - P1 refuted, by one pixel on the jaw's outline.
- [depth-aware appearance check in closed loop](EVAL_PROTOCOL_DEPTH_APPEARANCE_CLOSED_LOOP_2026-10-01.md#result--october-2-2026):
  C1–C6 supported. 4 of 4 low-sun 15004 runs pass.
- [depth-aware appearance held-out replay](EVAL_PROTOCOL_DEPTH_APPEARANCE_HELDOUT_2026-10-01.md#result--october-1-2026):
  H1–H4 supported.
- [render-gap check](EVAL_PROTOCOL_RENDER_GAP_2026-09-30.md#result--october-1-2026):
  G0 and G2 supported, G1 partly supported, G3 refuted.
- [jaw-shadow counterfactual](EVAL_PROTOCOL_JAW_SHADOW_2026-09-30.md#result--october-1-2026):
  5 of 5 predictions supported.
- [rendered-lighting training](EVAL_PROTOCOL_LIGHTING_TRAINING_2026-09-27.md#result--september-30-2026).
- [known-map approach](EVAL_PROTOCOL_PLANNED_APPROACH_2026-09-27.md#result--september-30-2026).

## Needs a decision (no GPU)

- **Storage.** On November 22 the share held 1.71 TiB against the 1.5 TiB soft
  quota, with 3 weeks 6 days of grace left (to about December 19). This
  repository's directory is about 139 GiB of that.
  **December 16:** the share is at 1.46 TiB, under the soft quota. 4.9 GiB of
  that drop is this project's regenerable files (scoring clones, CI checkouts,
  temporary folders); the rest was freed outside this project. No recording
  was deleted.
- **A reading that tells the target from other wood (tested November 25).**
  The one-beam jaw-presence rule accepted 5 of 87 closures with the jaw 20 mm
  short. A ranged rule (one centred spur and nothing else in the gap) was then
  designed on half of the recordings and tested on the other half
  ([result](EVAL_PROTOCOL_JAW_READING_2026-11-25.md#result--november-25-2026)).
  It refused all 48 short jaws and cut false acceptances from 105 to 14 poses, but
  stopped 1 of 43 recorded cuts on targets other than 8235 and, as registered,
  every cut
  with other wood between the jaws. Not built into the gate. Open, and yours to
  decide: whether a cut with other wood in the jaw should be refused at all, and
  whether to widen the centre limit to the gate's 8 mm tolerance. A fair test of
  any revision needs recordings on targets neither half used, which means GPU
  time. Publishing a reading from the simulated tool also needs GPU time. None
  has been asked for.
  **Decided December 16:** the user chose to refuse a cut with other wood
  between the jaws, and to test the 8 mm limit on fresh runs of the ten spurs
  with a recorded closure
  ([protocol](EVAL_PROTOCOL_FRESH_CLOSURES_2026-12-16.md)). They are the same
  spurs, not unseen ones: the three unseen spurs with a plan need a
  shortened-plan mode the runner does not have.
  **Built into the gate December 16** (off by default; the centre limit is a
  parameter, 6 mm as registered). The node matches the Python reference on
  every replayed cycle at 6 and 8 mm
  ([section](ROS2_SIL.md#december-16-the-ranged-jaw-reading-in-the-gate)).
  Still open: nothing publishes the reading in a live run, and the 8 mm default
  waits for the fresh-closures verdict.
  **Done December 26:** a simulated sensor publishes the reading and the gate
  acted on it in two live runs, one cut kept and one refused
  ([result](EVAL_PROTOCOL_JAW_READING_LIVE_2026-12-26.md#result--december-26-2026)).
  The 8 mm default was settled on December 16. Still open: the sensor is
  ideal geometry, the reading stays off by default, and no hardware sensor
  exists.
- **The cut closes near the jaw tips (found November 25).** In the nine usable
  runs of the mouth study the spur's centre was 9.4 to 12.8 mm ahead of the mouth
  centre when the cut became ready. Whether to change the approach so it closes
  on the centre is on the roadmap, not started.
- **Recorded captures with the robot beneath the ground (audited November 25).**
  29 of 233 captures, on targets 530, 590, 3721, 3433, 3493, 3673 and 4438
  ([audit](GROUND_AUDIT_2026-11-25.md)). Each affected result carries a dated
  note, and no registered verdict has been edited. A pool screen
  (`tools/screen_ground.py`: 63 of 444 spurs fail) and a default-off ToF switch
  (`PRUNING_TOF_GROUND=1`) now exist; offline, the switch changes no first hold
  in the 204 captures above the ground and stops all 15 runs on 530 at frame 0.
  Done since (November 25): a [control rerun](EVAL_PROTOCOL_CONTROL_RERUN_2026-11-25.md#result--november-25-2026)
  on a spur reached from above the ground (3 of 3 on 21386, labelled arm) and
  one simulator run with the switch on (14944, no outcome changed). Open:
  whether the switch should become the default, a simulator run with the switch
  on and the robot beneath the ground (the frame-0 stop on 530 is a replay
  only; it needs GPU time that has not been approved), and a ground check for
  planned paths.
  **Decided December 16:** the switch is the default
  ([what changed](GROUND_AUDIT_2026-11-25.md#december-16-the-switch-becomes-the-default)),
  and one run on 530 with the robot beneath the ground is registered.
  **Done December 26:** [a ground check for planned paths](GROUND_AUDIT_2026-11-25.md#december-26-a-ground-check-for-planned-paths)
  (`tools/check_path_ground.py`, CPU). No modelled path, straight (444 spurs)
  or planned (34 candidates), goes beneath the ground unless the robot starts
  beneath it, so the home screen misses nothing on those 478 paths. It checks
  the planner's model, not recorded motion, and nothing is wired into the
  launcher.
  **Decided December 26, afternoon:** the user asked for the launcher to
  refuse a path that fails. It does now
  ([what it does with a path it has not checked](GROUND_AUDIT_2026-11-25.md#december-26-a-ground-check-for-planned-paths)).
  It refuses nothing today.
- **Blind ToF cycles per sensor.** One dead sensor was invisible to the gate
  (the documented non-stopping fault). **Built December 26 as an option, off
  by default that morning and the default since that afternoon**
  ([what it does and what it costs](ROS2_SIL.md#december-26-an-optional-per-sensor-tof-rule)):
  with `tof_sensor_missing_frames` at 4 the node stops on one dead sensor at
  its fourth cycle, and on 254 recordings no first hold moves. The margin is
  one cycle, the limit was kept after seeing those recordings, and no simulator
  run has had the rule on. Open: whether it becomes the default (the user's
  decision) and how often a real sensor drops out.
  **Decided December 26, afternoon:** the user asked for it as the default,
  after one simulator run with it on. **Run and scored the same afternoon**
  ([result](EVAL_PROTOCOL_TOF_PER_SENSOR_LIVE_2026-12-26.md#result--december-26-2026)):
  all six predictions supported on tree1 14944. The gate held in no cycle,
  both counters stayed at 0 and the run passed 17 of 17. By the registered
  rule it became the gate's default at 4 cycles
  ([what changed](ROS2_SIL.md#december-26-afternoon-the-per-sensor-rule-becomes-the-default)). Still open: no sensor was
  blind in that run, so the rule catching a dead sensor is shown on CPU only,
  and how often a real sensor drops out is not known.
- **Who stops the arm when the gate dies.** The simulator's arm side holds
  at the measured pose once a bundle goes unanswered, and stays held.
  **Tested and rehearsed December 26, on CPU**
  ([what was run and what it cannot show](ROS2_SIL.md#december-26-what-the-arm-side-does-when-the-gate-dies)):
  with the gate killed mid-closure in the container, every later command was
  a hold and no further bundle was published. This is the simulator's own
  wait (120 s of wall-clock time in a live run), not a deadline on the
  actuator side. Open: the same kill in a live simulator run (needs GPU time
  and a protocol; the switch exists and is off), whether the wait should be
  shorter (the slowest of 5,222 recorded answers took 1.63 s), and the rest
  of the hardening.
  **Decided December 26, afternoon:** the user asked for both. The wait is now
  30 s ([what changed](ROS2_SIL.md#december-26-what-the-arm-side-does-when-the-gate-dies)),
  and the live kill is wired as the `gate_kill` design; it is not yet run.
  **Run December 26, evening:** registered first, then run on tree1 14944
  ([result](EVAL_PROTOCOL_GATE_KILL_LIVE_2026-12-26.md#result--december-26-2026)).
  All eight predictions supported: the gate was killed after 40 decisions, the
  arm side waited 30 s and held in all 160 remaining frames, the tool
  travelled 2.13 mm and came to rest, and the jaw never closed. Still open:
  it is lockstep, so not a real-time bound; the hold is the simulator's own;
  one kill point on one spur; and the rest of the hardening.
- **Pixel-centre convention (measured November 22).** The jaw self-mask and
  the depth-aware check treat pixel index u as continuous u + 0.5, which the
  renderer's camera and every mask-fidelity check support. The point tracker
  uses OpenCV centres and back-projects with no offset, so its 3D target sits on
  a ray half a pixel away: 0.26 to 0.59 mm per axis over 95% of 17,261 tracking
  frames (0.61 mm at most), against the 8 mm mouth tolerance
  ([evidence](evidence/pixel_convention_2026-11-22.json)). Moving the tracker to
  u + 0.5 would change every baseline replay, so it needs a labelled,
  registered arm, not a silent fix.
- **Repository housekeeping.** Decide what to do with the uncommitted
  `studio/src` prototype and add repository topics.

## Approved follow-ups (October 2): CPU scoping first, GPU budget asked later

- **P1 with a 0.01 px outline band**, for future runs. Registered in the
  [jaw-in-view protocol](EVAL_PROTOCOL_JAW_IN_VIEW_2026-10-01.md#registered-for-future-runs--october-2-2026).
  The October 2 verdict stays refuted.
- **Perception-side target selection**: tried on the CPU, October 5–6. Only
  the home visibility check is reliable, and it is registered as S1 of the
  closure-hold sweep. The tracking-prediction study is unfinished (partial
  work in `pruning_work/perception_select_20261005/tracking/`).
- **Evening 14944: the registered agreement arm in closed loop**
  ([scope](SCOPE_AGREEMENT_ARM_CLOSED_LOOP_2026-10-02.md)): done October 4,
  4 of 4 passes (see Finished).

## Stretch goals

- **Approach planning from sensors.** The known-map experiment used the
  scene map, so it is an upper bound. The next step is a planner that sees the
  arm-side obstacles from its own sensors.
- **Appearance check robust to cast shadows.** Done as a labelled variant
  (D_strict + J, October 2) on simulator depth. Next, pair it with real jaw
  geometry and a real depth sensor's noise in place of the visual surrogate
  and ground-truth depth.
- **Repeatable renders.** The RGB render differs run to run, while depth and
  pose do not. Seeding the path tracer would make single-run comparisons
  meaningful; until then, a class change near a tracker floor counts only if
  it repeats.
- **Close the Isaac depth gap.** The rendered-lighting model fixes Blender
  evening but leaves the Isaac wrist camera above 0.5 m of target error.
- **Envy and UFO trees in Isaac.** The vision controller on the learned-depth
  families, and held-out Envy `00042` / `00065` and UFO rollouts. There is no
  spawn or target-selection path for these trees yet.
- **Motion planning.** Execute a CuRobo plan to the pre-cut standoff; this is
  blocked on a CUDA-extension build outside the pinned stack.
- **Policy learning.** Close the live observation feeds, validate the PPO
  trainer, then train variants A–D × 5 seeds.
- **Physical realism.** Blade actuation and wood severing, a calibrated camera
  model, the 30 cm box compared between Isaac and Blender, and PyBullet sim2sim
  numbers.
- **Hardware.** A ROS 2 hardware-in-the-loop demo, pending a physical rig.
