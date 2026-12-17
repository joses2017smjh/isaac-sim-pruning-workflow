# Fresh closures with the ground on, a ground stop, and a wider centre limit — protocol, December 16, 2026

Registered **before** submission. Three decisions were open after November 25,
and on December 16, 2026 the user said yes to all three:

1. **The ToF ground becomes the default.** Until today the ground relief was in
   the ToF sensors' mesh list only when asked for.
2. **The gate refuses a cut when other wood is between the jaws.** That is what
   the centred-spur jaw reading does, and it blocks every recorded cut on target
   8235. It is now the accepted policy. Building the reading into the gate is
   separate work and is not part of this protocol.
3. **A wider centre limit, 8 mm, is tested.** The registered 6 mm limit stopped
   one recorded cut whose spur sat 6.0 to 6.5 mm off centre
   ([result](EVAL_PROTOCOL_JAW_READING_2026-11-25.md#result--november-25-2026)).

**User confirmation.** On December 16, 2026 the user approved one fresh run on
each of the ten spurs that already have a recorded closure, to be reported as
*same spurs, new runs*, and one run on target 530 with the ground on. The cap is
**700 GPU-minutes** for the day: 450 for the ten fresh runs, 45 for the run on
530, 70 for smoke tests and 120 for training a learned model that is registered
separately. One GPU per task, 45 minutes per simulator run.

## What changed in the code

At `5e99dc0`, before this protocol:

- **The recorder's default.** `PRUNING_TOF_GROUND` unset now means the ground
  relief is among the ToF targets; `PRUNING_TOF_GROUND=0` leaves it out
  (`isaaclab_pruning.sim.tof_targets`).
- **Every plan states the switch.** `tools/run_vision_experiment.py` sets the
  variable for every run. An arm registered before today that does not name
  the ground is run with it off, so a rerun of it still records against the
  trees alone. The November 25 switch arm names the ground and keeps it. A test
  requires every arm to be on that frozen list or to state `tof_ground` itself.
- **The launcher refuses a spur beneath the ground.** A target the
  [pool screen](evidence/ground_screen_2026-11-25.json) puts the robot beneath
  the ground for stops the batch unless `--allow-beneath-ground` is passed.
- **The jaw reading's centre limit is an argument.** Left out it is the
  registered 6 mm, so every earlier score is unchanged.

The control rerun protocol says the switch "stays off by default afterwards;
making it the default is a separate decision". This is that decision. That
protocol's text is not edited.

## The arms

Two existing arms, each with one thing added: `"tof_ground": true`. A test pins
that it is the only difference.

| Arm | Is | Used for |
|---|---|---|
| `planned_pose_jaw_hold_ground` | `planned_pose_jaw_hold` plus the ground | 8 fresh spurs, and target 530 |
| `baseline_ground` | `baseline` (straight approach) plus the ground | 2 fresh spurs |

**Label.** Every result under `planned_pose_jaw_hold_ground` is *known-map
plan; jaw self-mask; closure hold with freshness and frame-reuse checks waived
on held frames*, reported apart from every unchanged-gate result and never
pooled. The two straight runs use the unchanged gate.

No gate, tracker, controller or grader setting changes. The light is source,
the episode is 200 frames.

## Targets, chosen by rule

**The ten fresh spurs** are the spurs with a recorded closure in the jaw
reading's evidence, each under an arm it has reached closure with. The pool
screen puts none of them beneath the ground.

| Batch | Arm | Spurs | Register |
|---|---|---|---|
| `fresh-hold-tree0-20261216` | `planned_pose_jaw_hold_ground` | tree0 8175, 12261, 12321, 21386, 28610 | [register](evidence/eval_targets_fresh_closures_hold_tree0_2026-12-16.json) |
| `fresh-hold-tree1-20261216` | `planned_pose_jaw_hold_ground` | tree1 14944, 15004, 36786 | [register](evidence/eval_targets_fresh_closures_hold_tree1_2026-12-16.json) |
| `fresh-straight-20261216` | `baseline_ground` | tree0 8235, tree1 14884 | [register](evidence/eval_targets_fresh_closures_straight_2026-12-16.json) |
| `ground-stop-530-20261216` | `planned_pose_jaw_hold_ground` | tree0 530 | [register](evidence/eval_targets_ground_stop_530_2026-12-16.json) |

Every entry is copied unchanged from a committed register or pool, including
the planned orientation where there is one. 8235 and 14884 run the straight
approach because all their recorded closures came from it.

**Target 530** is the control that every recording has the robot beneath the
ground for ([ground audit](GROUND_AUDIT_2026-11-25.md)). It is launched with
`--allow-beneath-ground`. It is not a physical scene and not a task result.

These are not new spurs. No qualified spur is left that the runner can run
unchanged and that has never been recorded, so a test on unseen geometry is not
possible today. Both sides of the November design/test split have been seen.

## What has already been seen

- **Every earlier recording of these spurs.**

  | Spur | Arm, earlier runs | Reached closing | Passed 17/17 |
  |---|---|---|---|
  | tree0 8175 | jaw-hold, 1 | 1 | 1 |
  | tree0 12261 | jaw-hold, 1 | 1 | 0 |
  | tree0 12321 | jaw-hold, 1 | 1 | 0 |
  | tree0 21386 | jaw-hold, 4 | 4 | 4 |
  | tree0 28610 | jaw-hold, 1 | 1 | 1 |
  | tree1 14944 | jaw-hold, 4 | 4 | 4 |
  | tree1 15004 | jaw-hold, 1 | 1 | 1 |
  | tree1 36786 | jaw-hold, 1 | 1 | 1 |
  | tree0 8235 | straight, 15 (several lights, early runs included) | 11 | 7 |
  | tree1 14884 | straight baseline, 6 | 6 | 0 |

- **The ground.** Nothing is beneath the ground in any of those recordings. In
  the offline replay the ground moved no first hold in any of the 204
  recordings with the robot above it, and it held all 15 recordings of 530 at
  frame 0 ([audit](GROUND_AUDIT_2026-11-25.md)). One simulator run with the
  ground on, on 14944, passed 17/17 on November 25.
- **Both centre limits on every recording.** Scored from a clean clone at
  `5e99dc0` ([evidence](evidence/centre_limit_seen_2026-12-16.json)): 205
  recordings with the tool point above the ground, 87 reaching closing.

  | Seen data | One-beam rule | 6 mm | 8 mm |
  |---|---|---|---|
  | Recorded closures kept, spurs other than 8235 | 76 of 76 | 75 of 76 | 76 of 76 |
  | Recorded closures kept, 8235 | 11 of 11 | 0 of 11 | 0 of 11 |
  | Closures refused with the tool 20 mm short | 82 of 87 | 87 of 87 | 87 of 87 |
  | Displaced poses without the target, accepted | 178 of 1,340 | 35 | 48 |
  | Displaced poses with the target, accepted | 2,080 of 2,080 | 1,100 | 1,199 |

  The 8 mm limit was proposed after these numbers were known. They are the
  reason for the predictions below, not a test of them. The farthest any
  recorded spur sat from the middle of the gap while closing is 6.45 mm (8175),
  then 5.9 mm (21386).

## Pre-registered predictions

Scored by `tools/score_fresh_closures.py`, which reads
`tools/score_centre_limit.py` run on the fresh recordings; both are committed
with this protocol. A run is **scored** when its configuration matches the
plan, it recorded 200 frames in order on the registered target, the ground
mesh is listed among its ToF targets, and its side of G0 holds. An unscored run
is listed and keeps a prediction from being supported without refuting it.

**The ground as the default**

- **G0 — the scenes are what they are meant to be.** In the ten fresh runs
  nothing is beneath the ground in any frame (`tools/audit_ground.py`, with
  forward kinematics reproducing the recorded tool point within 2 mm). In the
  run on 530 the robot is beneath the ground, as screened.
- **G1 — the ground stops 530 at frame 0.** The run on 530 stops with
  `tof_minimum_clearance` at frame 0: the report's sensor stop frame is 0 and
  the first frame carries that reason. It never reaches the closing phase and
  does not pass. *Refuted* otherwise. This is the replay's claim about 530,
  tested in the simulator for the first time.
- **G2 — above the ground no first hold moves.** In each fresh run the
  reference gate's first hold is the same whether the offline ToF cast includes
  the ground or not (`tools/replay_tof_ground.py`). *Refuted* by one fresh run
  where it differs.
- **G3 — the sensors read the ground.** In each fresh run the offline cast with
  the ground reproduces the recorded ToF grids up to the cut (at least 98% of
  zones agree on validity and at least 95% of the zones valid in both agree
  within 1 mm), and the gate replayed on that cast gives the recorded first
  hold. *Refuted* by one fresh run where either fails.

**The fresh runs themselves**

- **C1 — every fresh run reaches closing.** All ten. *Refuted* by one that does
  not. Target 8235 reached closing in 11 of its 15 earlier recordings, so this
  is the prediction most likely to fail.
- **C2 — earlier passes pass again.** The six spurs whose last run under the
  same arm passed all 17 checks (8175, 21386, 28610, 14944, 15004, 36786) pass
  again. *Refuted* by one that fails a check.

**The 8 mm centre limit, on the fresh closures**

- **W1 — it keeps recorded cuts.** At 8 mm every fresh closure on a spur other
  than 8235 replays unchanged: same verdict, reason, latch and jaw output in
  every cycle. *Refuted* by one changed capture.
- **W2 — it still refuses the jaw that stopped short.** At 8 mm, with the
  tool-short reading, the jaw output stays at 0 in every fresh closure.
  *Refuted* by one accepted closure.
- **W3 — it still refuses other wood.** At 8 mm the fresh closure on 8235 is
  refused. This is the accepted policy, registered as an expected outcome.
  *Refuted* if it is kept.
- **W4 — fewer false acceptances than one beam.** At 8 mm, of the fresh
  captures' displaced poses without the target between the jaws, fewer are
  accepted than under the one-beam rule. *Refuted* if as many or more.

W1 to W4 are judged on the closures that exist: a fresh run that does not reach
closing counts against C1, not against them.

Reported without a prediction: what the 6 mm limit does on the same fresh
closures, how far off centre each fresh spur sits while closing, the tool's
travel in the run on 530, and how many ToF zones the ground changes in each
run.

## What follows from the result

Stated now so the result cannot choose it.

- If W1, W2 and W3 hold, 8 mm is the centre limit the gate's ranged reading
  will be built with. If W1 fails, the limit stays a parameter with no
  recommended value and the reading is not ready to be turned on.
- Whatever W1 to W4 show, the reading stays off by default in the gate until it
  has been replayed for parity between the Python reference and the C++ node.
- If G1 fails, the ground stays the default (the decision is made), and the
  claim that the clearance check would have refused the 530 runs is withdrawn.

## What this cannot show

- **Not new geometry.** Ten spurs that have all been cut before, one run each.
  It says whether the limits behave on new recordings of known spurs, not on
  spurs neither limit has seen. It is not a success rate.
- **The registered runs state the switch.** The runner sets the variable to 1
  for these arms, so the recorder's own default is exercised by a unit test and
  by direct use of the recorder, not by these runs.
- **G1 is one run** in a scene that is not physical.
- **The jaw reading is still a calculation.** Beams are lines cast offline
  through recorded geometry; no sensor in the jaw is simulated.
- The labelled arm waives two checks on held frames. Jaws are visual only,
  release is a kinematic detach, depth is exact. Nothing here is hardware.

## Smoke test (not scored)

One run before registration, to check that a batch planned from the new code
runs end to end. Target 18143 on tree1 with `planned_pose_jaw_hold_ground`,
batch `smoke-ground-default-20261216`, array job `22430810`, from `5e99dc0`.
18143 is not among today's targets, and none of its three October runs reached
closure, so the run says nothing about any prediction here. It is not scored.

- The recording's configuration matched its plan.
- The recorded ToF mesh list has the ground mesh, with nothing set by hand.
- No ToF stop. The run stopped at frame 21 with `vision_invalid`, the stop the
  three October runs ended on (at frames 24, 1 and 1), and the grader ran.
  Slurm lists the task as failed because the runner returns non-zero for a run
  that does not pass.
- 21 min 52 s on an RTX 8000, one GPU, of the 70 GPU-minutes set aside for
  smoke tests.

Only `planned_pose_jaw_hold_ground` ran in the simulator. `baseline_ground` and
the `--allow-beneath-ground` path for 530 were checked by planning the batches
without submitting them.

## Cost

Eleven tasks at a 45-minute limit reserve 495 GPU-minutes. Runs of these arms
took 23 to 30 minutes each on an RTX 8000, so about 255 to 330 are expected.
The four batches run side by side, one GPU each, so at most four GPUs at once.
Storage is about 0.4 GB per run. Scoring is CPU work.

## Submission — December 16, 2026

Submitted at 09:51 from `9067dd4`. That commit holds this protocol, its scorer
and the registers unchanged from the registration commit `bab4fa3`, and adds
only the branch finder's registration. CI was green at both. All four batches
froze `9067dd4`.

The user asked for the runs to start at 4 to 5 pm. The batches wait on a
placeholder job that becomes eligible at 16:00 (`22430950`); each batch runs
one task at a time, so at most four GPUs are in use at once. `gpu,ampere`,
constraint `a40|rtx8000`, 45 minutes per task.

| Batch | Arm | Runs | Array job | Reserved |
|---|---|---|---|---|
| `fresh-hold-tree0-20261216` | `planned_pose_jaw_hold_ground` | 5 | `22430953` | 225 GPU-min |
| `fresh-hold-tree1-20261216` | `planned_pose_jaw_hold_ground` | 3 | `22430954` | 135 |
| `fresh-straight-20261216` | `baseline_ground` | 2 | `22430955` | 90 |
| `ground-stop-530-20261216` | `planned_pose_jaw_hold_ground`, `--allow-beneath-ground` | 1 | `22430957` | 45 |

CPU job `22430958` runs when all four have ended, whatever their outcome. From
a clean clone of `9067dd4` it rebuilds the gate cycles of the three fresh
batches, casts the jaw beams, scores both centre limits and runs the
registered scorer. It writes outside the repository and overwrites nothing.

**The scoring pipeline was dry-run first.** CPU job `22430913` ran the same
steps on two recordings that are not registered here: the smoke run above and
the November 25 switch run on 14944. Every step ran, both recordings came out
with the ground listed and nothing beneath it, and the jaw reading of the
14944 closure was found and joined. Nothing from the dry run is evidence. The
path taken by a run that stops at frame 0, as 530 is predicted to, has no
recording to dry-run on and is covered by unit tests only.

**Added before the start, December 16, about 10:12: captures that never
moved.** The last sentence above is too strong. No recording has a ToF stop at
frame 0, but four October targets have recordings in which the run stopped at
frame 0 for another reason (the target was not visible) and the arm stayed
where it was. The scorer's per-run step was run on two of them, tree0 4438 and
3721 (`pruning_work/fresh_closures_20261216/dryrun_frame0`, CPU). On both it
finished, built the gate replay with the first hold at frame 0 in the
recording and in both casts, measured 0.45 mm of tool travel and classed the
robot as beneath the ground. Both came out unscored, as they must: they are
not registered, and their ToF sensors did not have the ground. Nothing from
this is evidence. A frame-0 stop **by the ToF check** still has no recording;
the fields G1 reads for it are covered by unit tests.

## Result — December 16, 2026

All eleven runs ran from the frozen `9067dd4` snapshots, starting at 16:07:
ten on Quadro RTX 8000s and the run on 530 on an A40, one GPU each, 15 to 33
minutes a run, **287 GPU-minutes** in all. CPU job `22430958` (dgxh-1, 52 s)
scored them from a clean clone of `9067dd4`, and the verdict file confirms the
revision and a clean tree. The files are copied unchanged:

- [verdicts](evidence/fresh_closures_verdicts_2026-12-16.json) (sha256
  `ad7d426f…`);
- [both centre limits on the fresh closures](evidence/centre_limit_fresh_2026-12-16.json)
  (`98168896…`);
- the summaries of the [gate cycles](evidence/fresh_closures_cycles_summary_2026-12-16.json)
  and [jaw beams](evidence/fresh_closures_jaw_beams_summary_2026-12-16.json).

The cycles and beams themselves stay in
`pruning_work/fresh_closures_20261216/scored_9067dd4_22430958/` (sha256
`ebecf435…` and `8cad71c9…`).

Slurm lists four tasks as failed: 12261, 12321, 14884 and 530. The runner
exits non-zero for any run that does not pass all 17 checks. The scorer read
all eleven, and every one was scored.

| Prediction | Verdict | Count |
|---|---|---|
| G0 — the scenes are what they are meant to be | **supported** | 11 of 11 scored; nothing beneath the ground in the ten fresh runs; the robot beneath it in all 200 frames of the run on 530 |
| G1 — the ground stops 530 at frame 0 | **supported** | `tof_minimum_clearance` at frame 0; no closing; 0.45 mm of tool travel |
| G2 — above the ground no first hold moves | **supported** | 10 of 10 |
| G3 — the sensors read the ground | **supported** | 10 of 10 reproduced with the ground in the cast |
| C1 — every fresh run reaches closing | **supported** | 10 of 10 |
| C2 — earlier passes pass again | **supported** | 6 of 6 passed 17/17 |
| W1 — 8 mm keeps recorded cuts | **supported** | 9 of 9 unchanged |
| W2 — 8 mm refuses the short jaw | **supported** | 10 of 10 refused |
| W3 — 8 mm refuses other wood | **supported** | 8235 refused |
| W4 — fewer false acceptances than one beam | **supported** | 8 of 147 displaced poses without the target accepted, against 19 |

**The ten fresh runs.**

| Spur | Arm | 17/17 | Closing at | Held frames | Spur off centre while closing, max | ToF zones the ground changed |
|---|---|---|---|---|---|---|
| tree0 8175 | jaw-hold | yes | 71 | 5 | 7.10 mm | 3,633 |
| tree0 12261 | jaw-hold | no: `piece_dropped_after_release` | 71 | 5 | 4.70 mm | 393 |
| tree0 12321 | jaw-hold | no: `piece_dropped_after_release` | 71 | 5 | 3.45 mm | 298 |
| tree0 21386 | jaw-hold | yes | 71 | 5 | 5.85 mm | 0 |
| tree0 28610 | jaw-hold | yes | 72 | 5 | 4.65 mm | 0 |
| tree1 14944 | jaw-hold | yes | 71 | 0 | 2.65 mm | 4,703 |
| tree1 15004 | jaw-hold | yes | 71 | 0 | 2.70 mm | 4,591 |
| tree1 36786 | jaw-hold | yes | 71 | 4 | 3.30 mm | 0 |
| tree0 8235 | straight | yes | 71 | — | 7.60 mm, other wood in the gap | 4,136 |
| tree1 14884 | straight | no: `piece_dropped_after_release` | 71 | — | 1.90 mm | 4,782 |

Each run has 9,984 ToF zones up to the cut.

- **Seven of ten passed all 17 checks.** The three that did not each failed
  only `piece_dropped_after_release`. That is the same check, and the only
  one, that every earlier run of those spurs failed: 12261 and 12321 once
  each, under the hold sweep, and 14884 in all six of its straight runs. This
  says the outcome repeated. It does not say why the piece does not fall.
- **8235 passed 17/17 under the straight approach.** It had passed 7 of 15
  before.
- **The ground in the sensors' view moved no gate decision.** It changed up to
  4,782 zones in a run, and the nearest ground return in any fresh run was
  708 mm away. Without the ground, the offline cast missed the recorded grids
  in six of the ten runs (as low as 83% of zones agreeing on validity). With
  it, every run matched on every zone.

**Reported without a prediction.**

- **6 mm would have stopped a real cut again.** On the fresh 8175 closure the
  spur sat up to 7.10 mm off the middle of the gap, beyond the 6.45 mm of its
  one earlier closure (the October 6 hold sweep, scored with both limits on
  December 16). At 6 mm the reading refuses the closure, and the gate's
  first hold would be at frame 72, `jaw_empty_during_closure`. At 8 mm it is
  kept, with 0.9 mm to spare. (The first hold and its reason are from the
  registered replay, `tools/score_centre_limit.py`.)
- **Totals by limit.** 6 mm keeps 8 of the 10 recorded closures (it refuses
  8175 and 8235); 8 mm keeps 9 (it refuses 8235); one beam keeps all 10.
- **Displaced poses without the target between the jaws.** Of 147, one beam
  accepts 19, 8 mm accepts 8 and 6 mm accepts 7.
- **The run on 530 moved the tool 0.45 mm.** All 200 frames carried the stop.
  It failed nine checks: the seven that need a cut, a release or a return
  home, `vision_commands_applied_and_counted`, and `no_recorded_stops`.

**A side note, not registered.** The gate's rounding allowance was added
after this protocol (December 16; see the jaw-reading
[addendum](EVAL_PROTOCOL_JAW_READING_2026-11-25.md#addendum--december-16-2026-built-into-the-gate)). So
`tools/compare_jaw_rule_arithmetic.py`, from a clean clone of `9dfa4a7` (CPU
job `22433779`), compared the registered float arithmetic with the gate's on
the fresh casts. Of 356 candidate readings, neither differs from the exact
answer, and no fresh capture changes at 6 or 8 mm
(`pruning_work/jaw_reading_gate_20261216/compare_fresh.json`, sha256
`1b1e5b0b…`). The verdicts above therefore hold for the gate's arithmetic
too.

**What follows, as registered.**

- **G1 held.** The claim that the clearance check refuses the 530 runs is now
  tested once in the simulator as well as in replay. The ground stays the
  default.
- **W1, W2 and W3 held.** So 8 mm is the centre limit the gate's ranged
  reading is to be built with.
- **The reading stays off by default.** Parity between the Python reference
  and the C++ node was replayed on December 16, before this result
  ([ROS 2 SIL](ROS2_SIL.md#december-16-the-ranged-jaw-reading-in-the-gate)).
  Turning the reading on is not decided here.

**What it does not show.** Everything under "What this cannot show" stands:

- ten known spurs, one run each;
- not new geometry and not a success rate;
- G1 is one run in a scene that is not physical;
- the jaw reading is still a calculation on recorded geometry, not a sensor.

The 0.9 mm margin on 8175 is one closure; how far a spur sits off centre
varies from run to run, as 8175 itself shows.

## Addendum — December 16, 2026, evening: 8 mm is now the default

*A correction first.* This protocol registers ten predictions (G0 to G3, C1,
C2, W1 to W4), and all ten were supported, as the table above shows. The
README, RESULTS, ROADMAP and PENDING, and the message of the commit that
recorded the result (`e1c2f58`), said "eleven". That was a slip, counting the
eleven runs as predictions. Those summaries now say ten.

Added after the result; nothing above was changed. As registered under "What
follows", W1 to W3 held, so the gate's ranged reading now defaults to an 8 mm
centre limit. This covers the Python `JawReadingConfig`, the C++ config, and
the node's `jaw_reading_centre_max_m` parameter. The reading itself is still
off by default, and the limit is still a parameter. Tools that replay
registered results pass their limits explicitly and are unchanged. The tests
that check 6 mm behaviour now set 6 mm themselves.

What the change costs, from the numbers above:

- **8 mm was proposed after the seen data was known, and tested on the same
  ten spurs.** The fresh runs were new closures of known spurs, not new
  geometry.
- **It accepts more displaced poses without the target between the jaws.**
  On the fresh casts, 8 of 147 against 7 at 6 mm. On the seen data, 48
  against 35 (of 1,340).
- **The real cut it keeps had little margin.** 8175's spur sat 7.10 mm off
  the middle of the gap, 0.9 mm inside the new limit.
