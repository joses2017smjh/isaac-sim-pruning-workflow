# The jaw reading in a live run — protocol, December 26, 2026

Registered **before** submission. Since December 16 the safety gate can refuse
a closure when the nine-beam jaw reading does not show the target spur, centred
and alone, between the jaws
([how it was built](ROS2_SIL.md#december-16-the-ranged-jaw-reading-in-the-gate)).
Every reading it has been checked on was computed after the fact:
`tools/cast_jaw_beams.py` casts the beams offline at poses a finished run
recorded. No simulation has published a reading, so no run has been allowed or
stopped by one. This experiment adds a simulated sensor that reads the grid
while the simulation runs, and tests it in two live runs: one cut the rule
keeps and one it refuses.

**User confirmation.** On December 16, 2026 the user was offered, as the next
GPU work, "a simulated jaw-range sensor plus one live run at 8 mm, about 150
GPU-minutes, including one smoke run (~25 minutes) on a target that won't be
scored". On December 25 they answered "Continue through tasks and make sure to
front load GPU usage". That is read here as approval of this option with a cap
of **150 GPU-minutes**, counted by reserved time limits, and of nothing else.
Two differences from the offer. This protocol has **two** registered runs, not
one: a run in which the gate only ever accepts cannot show that the reading
does anything, so a refused cut is run beside the kept one. And each run,
the smoke run included, reserves 35 minutes. The plan reserves 105 minutes in
all (see [Cost](#cost)).

## What changed in the code

At `963d872` and `5ec2f7d`, before this protocol. The C++ gate, the jaw rule
(`isaaclab_pruning.task.jaw_reading`), the controller and the grader did not
change.

- **A simulated jaw-range sensor**
  (`isaaclab_pruning.sensors.jaw_range_sensor`). It casts the same nine beams
  as the offline tool, from each jaw toward the other, against the exported
  orchard meshes placed as the run placed them, with the ground relief
  included. It is given the measured tool pose, the jaw closure drawn in that
  frame and the measured pose of the selected piece, so the spur is where the
  simulation has it, including after release. Ranges are rounded to 0.1 mm. It
  is plain double-precision geometry in the recorder's process, not a rendered
  or physical sensor.
- **The recorder publishes it.** With `PRUNING_JAW_READING=1` the recorder
  reads the sensor with every sensor bundle (the preview and each frame) and
  writes the reading into the frame record. The gate's centre limit has no
  default there: the run must state it.
- **Transport.** Isaac Sim's bundled ROS 2 can only use standard messages, so
  the reading leaves the simulator as JSON on `/pruning/sim/jaw_ranges_raw`. A
  small node in the SIL container, `pruning_sil.jaw_range_relay`, republishes it
  as `pruning_sil_msgs/JawRanges` on `/pruning/jaw/ranges`, the topic the gate
  already reads. The relay is its own process and shares no code with the
  controller. The controller does not subscribe to either topic (a test checks
  this).
- **The gate is started with the reading on**, and with all three limits passed
  explicitly: centre 8 mm, thickness slack 2 mm, at least two spur beams.

## The runs

Frozen batch `jaw-reading-live-20261226`, design `jaw_reading` in
`tools/queue_ros2_live_loop.py`. One GPU at a time, 35 minutes per run, **A40**
nodes only. Every earlier live-loop run was on an A40, and the one RTX 8000
timing on record for a 200-frame run, 27 minutes in process, is too close to
the limit.

| Index | Role | Target | What the offline rule says about its recorded closures |
|---|---|---|---|
| 0 | kept | `tree1_SPUR_component_14944` | kept in 40 of 40 |
| 1 | refused | `tree0_SPUR_component_8235` | refused in 11 of 11: a neighbouring spur is between the jaws |

Both runs: source daylight, raw tracker input, the unchanged straight baseline
controller with 4 mm steps (arm `baseline_ground`), 200 frames at 10 fps, the
live lockstep ROS 2 loop with zero modelled delay, the C++ gate with the jaw
reading on at 8 mm, and the SIL container image built on November 5. The ROS 2
packages are built from the frozen code by a CPU job before the runs.

**Two things differ from the November 5 live runs, not one.** The jaw reading
is on, and the ground relief is in the ToF sensors' mesh list, which has been
the recorder's default since December 16. No live-loop run has had the ground
on. The evidence that this second change is harmless here is indirect: the
November 25 replay
([file](evidence/tof_ground_replay_2026-11-25.json)) recast the ToF grids with
the ground on 40 straight-arm recordings of 14944, 20 of them live-loop runs,
and on 15 recordings of 8235, and the gate's first hold changed in none. The
nearest ground return was 1,769 mm away on 14944 and 961 mm on 8235. In
process, 8235 passed all 17 checks under this arm on December 16, and 14944
passed with the ground on under the jaw-hold arm on November 25
(`planned_pose_jaw_hold_ctl_tof_ground`) and December 16. 14944 has not run
with the straight arm and the ground on together. If the kept run fails for a
ToF reason, that is this change, not the jaw reading, and the result will say
so.

## What has already been seen

Nothing here is new information about the rule. Both spurs' recorded closures
were cast offline and scored on November 25 and December 16, and the 8 mm limit
was chosen after seeing them.

- **14944 through the live loop.** Four November 5 runs at zero delay (the
  smoke run and three in the sweep) passed all 17 checks with the piece released
  after frame 77. The ground was off and there was no jaw reading.
- **8235 has never run through the live loop.** In process on December 16 it
  passed all 17 checks, released after frame 77. Under the reading it should be
  refused: the grader counts this cut as a success and the gate now stops it.
  That is the policy the user chose on December 16, and its price.
- **The rule on recorded readings.** With the C++ node replaying recorded
  cycles and offline casts at 8 mm (December 16,
  [evidence](evidence/jaw_reading_gate_harness_8mm_default_2026-12-16.json)),
  14944 closed in 40 of 40 captures, and 8235 was held with
  `jaw_reading_refused_during_closure` before the jaw moved in 11 of 11 (at
  frame 72 in ten, 71 in one).
- **The new sensor against the offline casts.** From a clean clone of
  `5ec2f7d` (CPU job `22518264`,
  [evidence](evidence/jaw_range_sensor_check_2026-12-26.json)), the sensor was
  read at every recorded cycle of the 243 captures that have an offline cast:
  50,001 readings, 900,018 beam sides. 900,017 sides are identical and one
  differs by 0.1 mm, the rounding step. No side has a return in one and none in
  the other, no gap differs, and the rule's answer is the same on every reading
  at 6 mm (3,691 accepted) and at 8 mm (4,401). With the tool 20 mm short and
  with the tool displaced, 7 more sides of 973,242 differ by 0.1 mm and no
  answer changes. L4's tolerance comes from this. The recorder's mesh loader
  returns the same 24 meshes as the offline tool's. An earlier run of this
  check at `963d872` reported hundreds of changed answers; that was the check
  tool sharing one sensor between captures with different jaw rolls, it is
  marked void, and `5ec2f7d` fixed the tool, not the sensor.
- **The message path on CPU.** From the same clean clone (CPU job `22518265`),
  the live loop's ROS 2 side was rehearsed in the SIL container on one recording
  of each spur, with the readings this sensor gives for it and the real relay
  and C++ gate. This is open loop: recorded poses do not respond. On 14944
  ([evidence](evidence/jaw_reading_live_rehearsal_14944_2026-12-26.json)) the
  gate answered 201 of 201 bundles, never held, accepted the reading on 12
  cycles from frame 66 and let the jaw reach 1.0. On 8235
  ([evidence](evidence/jaw_reading_live_rehearsal_8235_2026-12-26.json)) its
  first hold was on frame 72's bundle with
  `jaw_reading_refused_during_closure`, three spur beams and three foreign
  beams, and the gated jaw stayed at 0.0. In both the relay received and
  relayed 201 readings and rejected none. The recordings used are a November 5
  live run of 14944 and the December 16 in-process run of 8235.
- **The scorer's pairing.** L3 compares the node's recorded decision for a
  frame's bundle with the Python reference on that frame's rebuilt inputs.
  With the jaw reading off, that comparison was run on all 20 earlier live-loop
  recordings. On the 19 without an operator hold it finds no difference in
  4,400 cycles. The 20th is the November 5 panel run, where the gate held from
  frame 59 on an operator hold the rebuilt inputs do not carry: all 141 held
  cycles differ as they stand, and none of 200 once the hold is put back on the
  cycles where the node reported it; the node's cut certificate also matches
  the reference's on all 200. So rebuilt inputs do reproduce what the node saw
  after a live hold. What is **not** checked anywhere is a live hold caused by
  the jaw reading: in today's rehearsal the cycles after the hold cannot be
  compared, because the recording goes on to close and the node's inputs
  diverge from it. These were unregistered checks.

What is new is narrower than the rule: the reading is computed inside a running
simulation, crosses ROS 2, and is acted on in closed loop, so a refusal changes
what the arm does next.

## Pre-registered predictions

Scored by `tools/score_jaw_reading_live.py`, committed with this protocol. A
**cycle** is one sensor bundle and the gate's decision on it: the preview's,
then one per frame, 201 in a run. The gate's decision on frame *i*'s bundle is
applied in frame *i* + 1.

- **L0 — each run is what its row says.** In both runs: the launcher's
  configuration check passes (the recorder reports the sensor on at 8 mm, the
  limits were sent, and the gate's first decision says it is reading the jaw);
  November 5's R1 holds unchanged (the loop was on, the in-process ToF guard
  off, every frame has a gate decision, no cycle timed out, every applied arm
  command equals the gated command); all 201 bundles carry a reading with a gap
  and nine pairs of ranges; all 201 decisions say the jaw reading was on; no
  decision's reason is an input fault (`input_missing:…` or `invalid_…`); the
  relay received 201 readings, relayed 201, rejected none and left none
  undelivered; the gate's command line has `jaw_reading_enabled:=true` and
  `jaw_reading_centre_max_m:=0.008`; and the gate's decision log has 201 lines.
  *Refuted* if a run recorded all 200 frames and any of these fails.
- **L1 — the kept spur is cut.** Run 0 passes all 17 checks of the unchanged
  grader. The gate never holds. The gated jaw reaches 1.0 and the piece is
  released. At least one reading is accepted, and up to and including the cycle
  that releases the piece, no decision authorizes closure without an accepted
  reading. *Refuted* if run 0 satisfies L0 and any of these fails.
- **L2 — the refused spur is not cut.** In run 1 the gate's first hold has the
  reason `jaw_reading_refused_during_closure`. The gated jaw is 0.0 in every
  cycle. The piece is never released, and its recorded pose equals its starting
  pose in all 200 frames. Every frame after the holding decision is in phase
  `stopped_failure`. The run does not pass the grader. *Refuted* if run 1
  satisfies L0 and any of these fails.
- **L3 — live, the node decides what the reference decides.** In both runs, on
  each of the 200 frame cycles, the Python reference (with the node's jaw rule
  and the 8 mm limit) replayed on the recorded inputs, published readings
  included, gives the same pass or hold, the same reason, the same closure
  authorization, the same gated jaw and the same accept or refuse of the reading
  as the C++ node did during the run. *Refuted* by one differing cycle.
- **L4 — the published readings are the offline cast.** After the runs,
  `tools/cast_jaw_beams.py` casts the grid offline at each run's recorded
  poses. In both runs, on every frame cycle whose piece is still at its
  starting pose: the gap is equal, no side has a return in one and none in the
  other, no side differs by more than 0.1 mm, and the rule gives the same
  answer on both. *Refuted* by one such cycle.

The scorer gives each prediction one of three states. A run is **scored** when
it recorded all 200 frames in order. A prediction is *refuted* by a scored run
that tests it and fails it, *supported* when every run it needs is scored, tests
it and holds, and otherwise *unscored*, which is neither. A run that fails L0
does not test L1 or L2. A comparison that could not be made (no rebuilt inputs,
no offline cast) does not test L3 or L4.

**Reported without a prediction:** the frame of the first accepted reading, of
the release (77 on November 5) and of the hold (71 or 72 in the recordings);
how far the tool moved after the hold; the sensor's read time; the round-trip
time; each run's wall time.

## What follows from the result

- **All five hold:** in simulation, the gate's jaw reading works as a live
  input. The same rule, fed by a sensor inside the simulation, lets a known cut
  through and stops another before the jaw moves, and the node's live decisions
  are the reference's. The statement that nothing publishes the reading stops
  being true for the simulation, and stays true for hardware.
- **L1 fails:** the failed checks and the first hold's reason say whether the
  reading, the ground switch or something else stopped a cut that should have
  gone through.
- **L2 fails:** either the closed loop does not reach the pose the recordings
  reached (the hold has another reason, or comes from another input), or the
  refusal did not stop the jaw or the arm. The second would be a safety defect
  in the live path and would be reported as one.
- **L3 fails:** the node and the reference disagree on live inputs. The first
  differing cycles are in the scorer's output.
- **L4 fails:** the sensor in the simulation is not the offline cast. The
  rule's earlier evidence was all on offline casts, so it would not carry over
  to this sensor until the difference is explained.

**Infrastructure failures.** A run that hits its time limit, loses its node or
records fewer than 200 frames for a reason outside this code is unscored. One
run in total may be resubmitted **once**, from the same frozen code, which takes
the reserved total to 140 of 150 minutes. It is recorded in the batch
(`resubmission.json`) and in the result. A fault in this code is not an
infrastructure failure: it is reported as a failed attempt, and a rerun needs a
dated addendum, a new batch and room under the cap.

**Exposures.** The runner exits 0 only on a 17 of 17 pass with a matching
configuration, so Slurm states show pass or fail as runs finish, and run 1 is
predicted to exit non-zero. The scorer is committed before submission, so
nothing seen afterwards can shape it.

## What this cannot show

- **The sensor is ideal.** Exact ray geometry against the simulator's own
  meshes, rounded to 0.1 mm: no noise, no beam width, no dropouts, no latency,
  no mounting error. The jaws are in no mesh set, so the sensor cannot see its
  own jaws. A real sensor decides whether this rule is usable.
- **It reads the simulator's state**, in the recorder's process, in the same
  lockstep cycle as the other sensors. The reading can never be late or out of
  step with the pose, so the gate's freshness handling is not exercised.
- **One run per spur, both spurs seen before**, with a limit chosen after
  seeing them. This is not a success rate, not a false-refusal rate, and not a
  test of the 8 mm limit.
- **Nothing new about which cuts should be refused.** That 8235's cut is
  refused is the December 16 policy applied, not evidence that refusing it is
  right.
- **The transport is a workaround.** JSON on a string topic and a relay node
  exist because of Isaac Sim's bundled ROS 2, and say nothing about a sensor
  driver.
- Simulation only, one node, loopback, zero delay, source daylight.

## Smoke test (not scored)

One run before registration: batch `jaw-reading-smoke-20261226`, frozen from
`5ec2f7d`, GPU job `22518250`, on `tree1_SPUR_component_14884`, a spur the rule
keeps and that is in no registered row. Everything else was the registered
condition. Its question was whether the wiring runs inside Isaac Sim at all.
What would count as an answer was written down before it was submitted, and
tightened, with a date, while it was still queued
([criteria](evidence/jaw_reading_live_smoke_criteria_2026-12-26.txt)). It is
not evidence for any prediction.

It ran 17 min 5 s on an A40 (`cn-r-6`):

- The configuration check passed. The relay received and relayed 201 of 201
  readings. Every decision had the jaw reading on, and no cycle had an input
  fault.
- The gate never held. It accepted the reading on the bundles of frames 66 to
  79 (three spur beams, none foreign), and the gated jaw went from 0 to 1.0
  over frames 72 to 77. The piece was released after frame 77, as in the
  December 16 run of this spur.
- The scorer's functions were run on it by a side script (CPU job `22518251`,
  [output](evidence/jaw_reading_live_smoke_2026-12-26.json)). Every L0
  condition held. L3 found no differing cycle in 200. L4 found all 1,404 beam
  sides identical on the 78 cycles before the release. No decision authorized
  closure without an accepted reading.
- The sensor took 7.4 ms per reading at the median (8.4 ms at the 95th
  percentile). The round trip from sensor publish to gated command was 1.7 ms
  at the median.

The run failed one of the 17 checks, `piece_dropped_after_release`, and so
exited non-zero. That is this spur, not the wiring: its December 16 in-process
run under the same arm failed the same check and no other, and the criteria
said beforehand that 17 of 17 was not expected.

**What the smoke run did not exercise:** a refusal in closed loop. Its spur
closes, so L2's hold path, and L3 on the cycles after a hold caused by the jaw
reading, run for the first time in the registered run on 8235.

## Cost

Counted by reserved time limits, one GPU per run.

| Item | Runs | Minutes |
|---|---|---|
| Smoke run (unregistered) | 1 | 35 |
| Registered runs | 2 | 70 |
| Reserved in the plan | | **105** of 150 |
| One resubmission, if needed | 1 | 35 |

The smoke run used 17 of its 35 reserved minutes. Scoring, the offline cast and
every check listed under "What has already been seen" are CPU only.

## Submission — December 26, 2026

The smoke run met its written criteria, and this protocol, the scorer and the
CPU evidence were pushed as `60c3c2c` at about 01:31 PST. CI was green there.
At 01:33 a guarded script froze batch `jaw-reading-live-20261226` from
`60c3c2c` and submitted it. The script refuses unless the working tree is that
commit, pushed and clean, this protocol has no unfilled text, and no run code
differs from `5ec2f7d`, the commit the smoke run tested.

| Job | What |
|---|---|
| `22518919` | CPU: builds the ROS 2 packages from the frozen code |
| `22518920` | GPU array, two tasks, one at a time, A40 only, 35 minutes each: 70 GPU-minutes reserved |
| `22518921` | CPU, after both tasks whatever their outcome: from a clean clone of `60c3c2c`, the offline cast at the recorded poses, then the committed scorer |

Reserved in all: 35 (smoke) + 70 = 105 of 150 GPU-minutes.

## Result — December 26, 2026

Both runs ran on one A40 (`cn-r-3`) from the frozen `60c3c2c` snapshot: the
kept run from 01:46 to 02:03 (17 min 7 s) and the refused run from 02:03 to
02:19 (16 min 11 s), **33 GPU-minutes**. With the smoke run the experiment used
50 GPU-minutes of the 105 reserved. Nothing was resubmitted. CPU job
`22518921` (dgxh-1, 27 s) scored them from a clean clone of `60c3c2c`. The
files are copied unchanged:

- [verdicts](evidence/jaw_reading_live_verdicts_2026-12-26.json) (sha256
  `6bb48848…`);
- the [summary of the offline cast](evidence/jaw_reading_live_jaw_beams_summary_2026-12-26.json)
  (`b65fa9a4…`). The cast itself (`41917994…`) stays in
  `pruning_work/jaw_sensor_20261225/scored_60c3c2c_22518921/`.

Slurm lists the refused run as failed. The runner exits non-zero for any run
that does not pass all 17 checks, which is what L2 predicts for it. Both runs
recorded all 200 frames, and both are scored.

| Prediction | Verdict | Count |
|---|---|---|
| L0 — each run is what its row says | **supported** | In both runs: the configuration check passed; 201 of 201 bundles carried a reading and 201 of 201 decisions had the reading on; no input fault; the relay received 201, relayed 201, rejected none; 201 log lines |
| L1 — the kept spur is cut | **supported** | 14944 passed 17 of 17. The gate never held, the gated jaw reached 1.0 and the piece was released after frame 77. The reading was accepted on 12 cycles, and no decision authorized closure without it |
| L2 — the refused spur is not cut | **supported** | 8235: first hold on frame 72's bundle, `jaw_reading_refused_during_closure`, three spur beams and three foreign. Gated jaw 0.0 in every cycle. Never released; the piece at its starting pose in 200 of 200 frames; every frame after the hold in `stopped_failure` |
| L3 — live, the node decides what the reference decides | **supported** | 0 of 200 cycles differ in each run. On 8235 the reference holds on the same bundle for the same reason |
| L4 — the published readings are the offline cast | **supported** | 14944: 1,404 of 1,404 beam sides identical on the 78 cycles before the release (the 122 after it are not compared, as registered). 8235: 3,600 of 3,600 on all 200 cycles |

**Reported without a prediction.**

| | Kept (14944) | Refused (8235) |
|---|---|---|
| First accepted reading, by the frame whose bundle it was | 66 | 64, once: two spur beams and nothing else, the mouth still 18 mm from the spur. Closure was never authorized |
| Release | after frame 77, as on November 5 | none |
| Hold | none | frame 72, as in ten of the eleven recordings |
| Tool travel after the hold | not applicable | 0.0 mm |
| Sensor read time: median, 95th percentile, largest | 8.5, 9.7, 13.9 ms | 9.7, 9.9, 15.5 ms |
| Round trip on the 200 frame cycles: median, 95th percentile, largest | 2.2, 8.7, 15.5 ms | 4.0, 10.2, 34.3 ms |
| Round trip of the preview bundle | 1.40 s | 1.36 s |
| Wall time | 17 min 7 s | 16 min 11 s |

The 8235 row's accepted reading and the per-frame round trips were read from
the runs' decision logs and frame records afterwards; the scorer's file holds
the rest.

**What it means.** By the registered reading of "all five hold": in
simulation, the gate's jaw reading works as a live input. A sensor inside the
running simulation published the reading, the C++ gate acted on it in closed
loop, a known cut went through, and another was stopped before the jaw moved,
with the arm motionless from the next frame. The node's live decisions were
the Python reference's on every cycle, including the 127 after the first hold,
which no earlier check had covered. "Nothing publishes the reading" is no
longer true for the simulation. It is still true for hardware.

**What the refused run cost.** The grader counts 8235's cut as a success: it
passed 17 of 17 in process on December 16. With the reading on, the gate stops
it, so this run fails eight checks, all of them the ones that need a
detachment and a return home. That is the policy chosen on December 16 doing
what it was chosen to do, at the price this protocol named. It is not evidence
that refusing this cut is right.

**What it does not show** is unchanged from the section above: one run per
spur, both spurs seen before, an ideal sensor that reads the simulator's own
meshes, and a limit chosen after seeing these spurs. It is not a success rate
and not a test of the 8 mm limit.

**Notes on this record.**

1. *What "round trip" measures.* The smoke section calls its 1.7 ms figure the
   time "from sensor publish to gated command". More exactly, the recorder's
   clock starts when it has published a cycle's whole bundle (the jaw reading
   is the second-to-last message) and stops when the gated command arrives. It
   does not include the sensor's read time. The 1.4 s maximum in the smoke
   section is the preview bundle, the first exchange with the ROS 2 graph; on
   the smoke run's 200 frame cycles the largest was 13.9 ms.
2. *The runs were watched.* The gate's decision log of each run was read while
   it ran, at its closing cycles. The scorer was already committed, and
   nothing was changed.
3. *An unrelated job read the kept run while it was recording.* Two CPU jobs
   for a different change, the per-sensor ToF rule (`22519065` and `22519108`),
   rebuilt gate cycles from all of `artifacts/` and took in the kept run's
   first 1 and 51 frames. Both were cancelled, their output is marked void and
   cited nowhere, and the job was rerun with this batch left out. They read ToF
   grids and poses for another tool. Nothing from them reached this scorer.
4. *`develop` moved during the refused run.* `156a0e7` and `66afc69`, the
   per-sensor ToF rule (off by default), were pushed at 02:11. The batch ran
   from its frozen copy of `60c3c2c` and was scored from a clean clone of
   `60c3c2c`; neither commit is in either.
