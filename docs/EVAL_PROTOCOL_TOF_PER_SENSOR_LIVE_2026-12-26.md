# The per-sensor ToF rule in a live run — protocol, December 26, 2026

Registered **before** submission. Since November 5 the fault table has carried
one fault that does not stop the arm: a single dead time-of-flight sensor. The
gate's clearance check pools both sensors, so a cycle only counts as blind when
neither has a usable zone. On the morning of December 26 the gate got an
optional second rule that counts each sensor on its own
([what it does and what it costs](ROS2_SIL.md#december-26-an-optional-per-sensor-tof-rule)).
It is off by default, and every number about it so far is a replay or an
injected fault on CPU. No simulator run has had it on. This experiment turns it
on in one live run, on a cut the gate lets through.

**User confirmation.** On December 26, 2026 the user was shown five open
decisions and answered "Do all of these". Two of the five were GPU work offered
with a size: this run ("about 70 GPU-minutes": a smoke run and one registered
run at 35 minutes each) and the gate kill of the
[sister protocol](EVAL_PROTOCOL_GATE_KILL_LIVE_2026-12-26.md) (the same). That
answer is read here as approval of both, with a cap of **140 GPU-minutes** in
all, counted by reserved time limits, and of no other GPU work. The decision
itself read "Per-sensor ToF rule as the default. I recommend leaving it off
until one simulator run has had it on." The answer is read as: make it the
default **if this run supports it**. What each outcome does to the default is
registered [below](#what-the-result-does-to-the-default).

## What changed in the code

At `78be0b0`, before this protocol. The gate did not change: the rule is the
one built at `156a0e7`.

- **The limit reaches the gate from the plan.** A plan row can state
  `tof_sensor_missing_frames`. The runner hands it to the recorder, the recorder
  puts it in the latched run config, and the bring-up adds it to the gate's
  command line. This is how the jaw limits travel. A run that does not state it
  starts the gate without the parameter, which leaves the rule off.
- **The runner checks that it arrived.** A run counts as its row only if the
  limit is in what was sent and in the gate's own first decision.
- **The answer wait is 30 s and the row states it.** Until that afternoon the
  simulator's arm side waited 120 s for the gate's answer to a bundle
  ([what changed](ROS2_SIL.md#december-26-what-the-arm-side-does-when-the-gate-dies)).
  The report records the wait the run had.

## The run

Frozen batch `tof-per-sensor-live-20261226`, design `tof_per_sensor` in
`tools/queue_ros2_live_loop.py`. One GPU, 35 minutes reserved, an **A40** node,
as every earlier live-loop run.

| Index | Target | The row |
|---|---|---|
| 0 | `tree1_SPUR_component_14944` | the December 26 jaw-reading row, with `tof_sensor_missing_frames` 4 and `answer_wait_s` 30 |

Everything else is the row that ran that morning
([protocol](EVAL_PROTOCOL_JAW_READING_LIVE_2026-12-26.md)): source daylight,
raw tracker input, the straight baseline controller with 4 mm steps and the
ground relief in the ToF mesh list (arm `baseline_ground`), 200 frames at
10 fps, the live lockstep ROS 2 loop with zero modelled delay, and the
simulated jaw-range sensor feeding the gate's jaw reading at 8 mm.

**The control** is that morning's run of the same spur: batch
`jaw-reading-live-20261226`, run 0, from `60c3c2c`. It differs in two things:
the rule was off, and the wait was 120 s. It passed all 17 checks.

**The limit is 4 cycles**, the pooled rule's limit and the one the harness
uses. It was kept after the replay counts below had been seen.

## What had been seen before this was registered

The predictions below are expectations from data that had already been looked
at. The run can fail them. A pass is not a surprise.

- **254 recordings, replayed on CPU that morning**
  ([file](evidence/tof_per_sensor_replay_2026-12-26.json)). At 4 cycles no
  capture's first hold moves. At 3 cycles one does. The longest silence of one
  sensor in a run the gate lets finish is 3 cycles, so the margin is one cycle.
- **The three stored live runs of that morning**, which are not among the 254:
  replayed with the same tool from a working tree (unregistered; kept outside
  the repository). Neither sensor was blind in any cycle of any of the three,
  14944 included.
- **A CPU dry run of the wiring in the container** (job `22524515`, working
  tree). The stored 14944 run was played through the live graph with the limit
  set. The gate's command line carried it, 201 of 201 decisions carried the
  limit and both counters, and both counters stayed at 0.
- **The smoke run**, described next.

## The smoke run

Unregistered and unscored. Batch `live-options-smoke-20261226`, run 0, from
`78be0b0`: the same row on tree1 14884, a spur in no registered row, with the
limit at 4 and the wait at 30 s. What it had to show was written down before
it was submitted, and it showed all of it:

- the runner counted the run as its row;
- the gate's command line ended with `tof_sensor_missing_frames:=4`;
- all 201 decisions carried the limit and both counters;
- no bundle went unanswered, and the slowest answer took 1.35 s.

It also showed things that bear on the predictions:

- **The gate held in no cycle and both counters stayed at 0.** That is S1 and
  S4 on another spur.
- **The cut was made and one of the 17 checks failed,**
  `piece_dropped_after_release`. All 11 stored runs of 14884 fail that check,
  with the rule or without it, which is why the registered run is on 14944.
- **The phases started 1, 1, 1 and 2 frames earlier** than in that spur's
  smoke run of the same morning (alignment at frame 67 against 68, the end at
  144 against 146). Until this run, all six zero-delay live runs that made
  the cut had started their phases at the same frames. No hold explains the
  shift: there was none. Through the approach the tool stayed within 0.08 mm
  of the morning run's position, and three stored repeats of one live row
  differ from each other by up to 0.76 mm there. So this looks like ordinary
  run-to-run variation crossing a threshold a frame sooner, and one run cannot
  tell that from an effect of the rule. **S3 was written after seeing it**,
  with a tolerance of 3 frames.

The smoke run used 18 of its 35 reserved GPU-minutes. Between the smoke commit
and this registration nothing under `hpc`, `ros2` or `source` changed, and
neither did the runner or the live-loop tool. The launcher gained a ground
refusal (`0b7cb1b`); the four functions the live-loop tool imports from it
are unchanged.

## Predictions

Scored by `tools/score_tof_per_sensor_live.py`, committed with this protocol.

| | Prediction | Refuted when |
|---|---|---|
| **S0** | The run is its row and the rule ran in every cycle | the limit is missing from what was sent, from the gate's command line, or from any of the gate's 201 decisions; a decision lacks either counter; the wait is not 30 s; or any part of the jaw-reading path that L0 needed that morning is missing |
| **S1** | The rule does not stop the known cut | the gate holds in any cycle, or any decision names `tof_left_missing` or `tof_right_missing` |
| **S2** | The cut goes through | any of the 17 checks fails, the jaw does not close on accepted readings, or the piece is not released |
| **S3** | The run keeps the control's timing | the phases are not the control's in the control's order, or any phase starts more than 3 frames from where it started in the control (approach 0, align 68, closure 72, retreat 78, complete 146) |
| **S4** | Neither sensor is counted blind in any cycle | either counter is above 0 in any decision |
| **S5** | No bundle goes unanswered under the 30 s wait | the arm side times out on any bundle |

The run is *scored* when it recorded all 200 frames in order. A prediction is
refuted when the scored run tests it and fails it, supported when the scored
run tests it and holds, and otherwise unscored. S1 to S5 are tested only by a
run that is its row (S0): a pass with the rule off would look the same as a
pass with it on.

## What the result does to the default

Registered here, before the run.

- **S0, S1 and S2 all supported:** the rule becomes the gate's default at 4
  cycles. The node's parameter default and the Python reference's default
  change together, in their own commit, and only after the container harness
  has passed with the default on: the node against the reference on every
  recorded cycle, the stopping faults, and one dead sensor now among them.
- **S1 refuted:** the rule stopped a cut the gate lets through. The default
  stays off. There is no rerun at another limit under this protocol.
- **S0 refuted or unscored:** the run did not test the rule. The default stays
  off. The budget has no room for a repeat.
- **S2 refuted with S1 supported:** the cut failed for a reason other than
  this rule. The default stays off, because the run did not show the cut
  going through with the rule on.
- **S3, S4 and S5 do not decide the default.** S4 refuted with S1 supported
  would mean a sensor was counted blind and the limit was not reached; the
  count is reported.

**What "default" covers.** The ROS 2 gate node and the Python reference it is
checked against. The in-process recorder, which runs without ROS, calls the
pooled check directly and does not get the rule.

## What this cannot show

- **The rule catching a dead sensor.** The simulated sensors do not fail, and
  the live loop has no switch to make one fail. That is shown only on CPU, with
  injected faults.
- **A rate.** One run, on a spur that has been run many times, with ideal
  sensors.
- **That 4 cycles suits hardware.** How often a real 8×8 sensor returns nothing
  on thin wood is not known here.
- **A cost on new spurs.** The replay covers recorded spurs only.

## Cost

35 GPU-minutes reserved for this run. With the smoke batch (two rows, 70
minutes) and the gate-kill run (35 minutes) that is **140 of 140** approved.
Nothing can be resubmitted. A run that hits its time limit, or fails for a
reason outside the experiment, is reported as it is.

## Scoring

`tools/score_tof_per_sensor_live.py --batch <batch> --output <new file>` from a
clean clone of the registration commit, on CPU, after the run. The verdict
file and this document's Result section are added in a later commit. This
text is not edited after registration; corrections are dated additions.

## Submission — December 26, 2026

Submitted at 14:00 PST from the registration commit `bb82126`, after the
checks this protocol names: the tree clean and pushed, no run code changed
since the smoke run, and the batch directory absent. Build job `22524626`,
array `22524627`, scoring job `22524628` chained behind it.

## Result — December 26, 2026

The run ran on one A40 (`cn-r-6`) from the frozen `bb82126` snapshot, from
14:37 to 14:54 (16 min 35 s), and Slurm lists it as completed. CPU job
`22524628` (dgxh-1, 20 s) scored it from a clean clone of `bb82126`. The file
is copied unchanged:
[verdicts](evidence/tof_per_sensor_live_verdicts_2026-12-26.json) (sha256
`90b72f79…`). The run recorded all 200 frames and is scored.

| Prediction | Verdict | Count |
|---|---|---|
| S0 — the run is its row and the rule ran in every cycle | **supported** | The gate's command line ends `tof_sensor_missing_frames:=4`. 201 of 201 decisions carry the limit and both counters. The wait was 30 s. The jaw-reading path is whole: 201 readings received and relayed, none rejected, no input fault |
| S1 — the rule does not stop the known cut | **supported** | The gate held in 0 cycles, and no decision names one sensor |
| S2 — the cut goes through | **supported** | 17 of 17 checks. The gated jaw reached 1.0 and the piece was released after frame 77. The reading was accepted on 12 cycles, first on frame 66's bundle, and no closure was authorized without it |
| S3 — the run keeps the control's timing | **supported** | The same five phases in the same order, each starting on the control's frame: 0, 68, 72, 78, 146 |
| S4 — neither sensor is counted blind | **supported** | Both counters stayed at 0 in all 201 decisions |
| S5 — no bundle goes unanswered | **supported** | 201 of 201 answered. The slowest answer took 1.42 s, on the preview bundle |

**What follows for the default.** S0, S1 and S2 are supported, so by the rule
registered above the per-sensor rule becomes the gate's default at 4 cycles.
The change is its own commit, made after the container harness has passed
with the default on. Until that commit the default is still off.

**Reported without a prediction.**

| | This run | The control (rule off, 120 s wait) |
|---|---|---|
| Phase starts | 0, 68, 72, 78, 146 | 0, 68, 72, 78, 146 |
| First accepted reading, by the frame whose bundle it was | 66 | 66 |
| Release | after frame 77 | after frame 77 |
| Round trip on the 200 frame cycles: median, 95th percentile, largest | 1.6, 8.5, 22.5 ms | 2.2, 8.7, 15.5 ms |
| Round trip of the preview bundle | 1.42 s | 1.40 s |
| Wall time | 16 min 35 s | 17 min 7 s |

The tool's path is not a copy of the control's. The two differ from frame 1
on, by at most 1.28 mm (frame 71) and by 0.0005 mm in the last frame. The
four other stored zero-delay live runs of this spur that made the cut differ
from the control by at most 0.08, 0.14, 0.74 and 2.37 mm. The round trips and
the path comparison were read from the runs' frame records afterwards; the
scorer's file holds the rest.

**What it means.** In simulation, with the rule on at 4 cycles, the gate let a
known cut through in closed loop: it held in no cycle, neither counter left
0, and the run kept the control's phases frame for frame. That is the one
thing this run could show, and it is why the default changes.

**What it does not show** is unchanged from the section above. The run did
not show the rule catching anything: no sensor was blind in any cycle, so the
rule had nothing to act on. That a dead sensor stops the arm is shown on CPU
only, with injected faults. It is one run, on a spur that has been run many
times, with ideal sensors, and 4 cycles was kept after the recordings had
been seen.

**Notes on this record.**

1. *The smoke run's shift did not recur.* On 14884 the smoke run's phases
   started 1 to 2 frames earlier than that spur's morning run, and S3's
   tolerance of 3 frames was chosen after seeing it. This run needed none of
   it: every phase started on the control's frame.
2. *Cost.* 16 min 35 s of the 35 minutes reserved. The smoke row for this
   rule used 17 min 31 s of its 35.

**Added later on December 26: the default changed.** At `da897f4` a gate
that is given no limit runs the rule at 4 cycles. The container harness
passed from a clean clone of that commit before it was pushed: the node
against the reference on 51,623 of 51,623 recorded cycles, 24 of 24 stopping
faults, one dead sensor among them
([what changed, and the table](ROS2_SIL.md#december-26-afternoon-the-per-sensor-rule-becomes-the-default)).
