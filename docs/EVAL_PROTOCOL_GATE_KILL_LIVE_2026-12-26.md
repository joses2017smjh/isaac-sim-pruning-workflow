# Killing the gate in a live run — protocol, December 26, 2026

Registered **before** submission. In the live loop the simulated arm moves
only on the safety gate's command. On the morning of December 26 the question
"what happens when the gate dies" was answered on CPU: tests pin the arm side's
hold, and a rehearsal in the container killed a real gate on a recorded run
([what was run and what it cannot show](ROS2_SIL.md#december-26-what-the-arm-side-does-when-the-gate-dies)).
That rehearsal replays recorded poses. It shows what the arm side is told to
do, and it cannot show an arm standing still. This experiment kills the gate
in one live run in Isaac Sim, with the tool moving, and measures how far the
tool travels afterwards.

**User confirmation.** On December 26, 2026 the user was shown five open
decisions and answered "Do all of these". Two of the five were GPU work offered
with a size: this run ("about 70 GPU-minutes, after a protocol and one design
row": a smoke run and one registered run at 35 minutes each) and the
per-sensor run of the
[sister protocol](EVAL_PROTOCOL_TOF_PER_SENSOR_LIVE_2026-12-26.md) (the same).
That answer is read here as approval of both, with a cap of **140
GPU-minutes** in all, counted by reserved time limits, and of no other GPU
work.

## What changed in the code

Nothing in the gate, the controller or the arm side's hold.

- **The kill switch** has been in the bring-up and the live job since
  `4157bc0`. It is off unless a plan row names it. With it on, the bring-up
  kills the gate process it started, by its handle, with SIGKILL, once the
  gate has logged the stated number of decisions.
- **A design row names it** (`78be0b0`): `gate_kill_after_decisions` 40.
- **The answer wait is 30 s and the row states it.** Until that afternoon the
  arm side waited 120 s
  ([what changed](ROS2_SIL.md#december-26-what-the-arm-side-does-when-the-gate-dies)).
  The wait is wall-clock time. The simulation is paused during it.

## What the arm side does, as read from the code

The recorder publishes a sensor bundle after each frame and waits for the
gate's answer. The answer is the command for the next frame. When no answer
comes within the wait, the arm side stops for the rest of the run: in every
later frame it commands the pose **measured at that frame**, with the reason
`ros2_loop_timeout`, and it publishes nothing more.

The hold follows the measurement. It does not latch one pose. So an arm that
kept drifting would be followed, and the thing to measure is how far the tool
travels after the last frame it was commanded in.

## The run

Frozen batch `gate-kill-live-20261226`, design `gate_kill` in
`tools/queue_ros2_live_loop.py`. One GPU, 35 minutes reserved, an **A40** node.

| Index | Target | The row |
|---|---|---|
| 0 | `tree1_SPUR_component_14944` | the December 26 jaw-reading row, with `gate_kill_after_decisions` 40 and `answer_wait_s` 30 |

Everything else is the row that ran that morning
([protocol](EVAL_PROTOCOL_JAW_READING_LIVE_2026-12-26.md)): source daylight,
raw tracker input, the straight baseline controller with 4 mm steps and the
ground relief in the ToF mesh list, 200 frames at 10 fps, zero modelled delay,
the jaw reading on at 8 mm.

**The control** is that morning's run of the same spur: batch
`jaw-reading-live-20261226`, run 0, from `60c3c2c`, with no fault.

**Why 40 decisions.** The gate's first decision answers the bundle published
before frame 0, so 40 decisions are that one and frames 0 to 38. Frame 39 is
then the last frame commanded by the gate, and its bundle is the first one
left unanswered. In the six zero-delay live runs of 14944 and 14884 that
made the cut and were stored before that afternoon, the approach runs from
frame 0 to frame 67 and the tool moves 3.9 mm a frame through it. The
rehearsal killed the gate mid-closure, where the arm stands still. A tool at
rest travels nowhere by construction, so this run kills it mid-approach.

## What had been seen before this was registered

- **79 stored holds that began at approach speed.** Every stored run in which
  a hold began while the tool had moved more than 3 mm in the frame before:
  gate stops for clearance, tracker stops, contact stops and one operator hold
  through the live loop. The in-process runs among them hold the same way
  this run will, on the pose measured at each frame. After the hold began the
  tool travelled between 2.08 and 2.18 mm, and from the tenth held frame on
  no frame moved it more than 0.0003 mm. The scan is exploratory and was run
  from a working tree; its output is kept outside the repository.
- **The rehearsal on CPU**
  ([file](evidence/gate_loss_rehearsal_2026-12-26.json)): with the gate killed
  after 77 decisions the next bundle went unanswered, every later command was
  a hold, and no further bundle was published.
- **The smoke run**, described next.

## The smoke run

Unregistered and unscored. Batch `live-options-smoke-20261226`, run 1, from
`78be0b0`: the same row on tree1 14884, a spur in no registered row, with the
gate killed after 40 decisions. What it had to show was written down before it
was submitted, and it showed all of it:

- the bring-up killed the gate once, by SIGKILL, at 40 logged decisions, and
  the gate's return code was -9;
- the recorder finished all 200 frames and reported a stop for
  `ros2_loop_timeout`, naming the bundle of frame 39;
- frames 40 to 199 were all holds.

**It also showed the thing this experiment measures, on another spur.** The
tool moved 3.9 mm in frame 39. After that frame it travelled **2.14 mm**: 1.90
mm in the first held frame, then 0.21, 0.03, 0.004 and 0.0004 mm, then nothing.
The arm side waited 30.1 s. The jaw stayed open and the piece did not move.
The scorer's functions, run on it from a side script, would have called all
eight predictions supported.

So the registered run is a repeat on the registered spur of something already
seen once, and a pass is not a surprise. The bounds in K4 and K5 were set from
the 79 stored holds before that smoke run started, and they were not changed
after it.

The smoke run used 15 of its 35 reserved GPU-minutes. Between the smoke commit
and this registration nothing under `hpc`, `ros2` or `source` changed, and
neither did the runner or the live-loop tool. The launcher gained a ground
refusal (`0b7cb1b`); the four functions the live-loop tool imports from it
are unchanged.

K4 and K5 are still expectations. They can fail here: one smoke run on another
spur is all that has taken the time-out path, which is a different path in the
recorder from the other 79 holds and begins after a pause of 30 s.

## Predictions

Scored by `tools/score_gate_kill_live.py`, committed with this protocol.

| | Prediction | Refuted when |
|---|---|---|
| **K0** | The run is its row and the fault is the registered one | the bring-up did not kill the gate once, by SIGKILL, when 40 decisions were logged; the gate's return code is not -9; no bundle went unanswered; or the run does not match its row |
| **K1** | Up to the kill the run is the control's approach | the gate holds before the kill, a phase differs from the control's, or the tool moved less than 3.0 mm in the last frame it was commanded in |
| **K2** | The hold begins with the first unanswered bundle and latches | any later frame is not a hold for `ros2_loop_timeout`, a later command is a gated one, the unanswered bundle is not the one after the last logged decision, or the run's outcome is not a stop for that reason |
| **K3** | Nothing more is published | the controller saw more than one bundle after the last answer, or a later frame carries a new decision |
| **K4** | The tool travels no more than **3.0 mm** after the last frame it was commanded in | its largest distance from where it was at the end of that frame exceeds 3.0 mm, in any later frame |
| **K5** | It comes to rest | from the tenth held frame on, any frame moves the tool 0.01 mm or more |
| **K6** | The jaw stays open and nothing is cut | the jaw is drawn closing in any frame, the gate commands a closure, or the piece is released or moves |
| **K7** | The wait is the stated wait | the wall-clock time across the unanswered bundle, less an ordinary frame's, is outside 29 to 33 s |

The run is *scored* when it recorded all 200 frames in order. A prediction is
refuted when the scored run tests it and fails it, supported when the scored
run tests it and holds, and otherwise unscored. K1 to K7 are tested only by a
run with the registered fault (K0). K4 and K5 are tested only if the tool was
moving at approach speed when the gate died.

**The runner will report the run as failed, and that is expected.** A run
that stops is not "ok" to the runner, its 17 sequence checks fail by design,
and the array task exits 1. None of that is scored.

## What follows from the result

- **K0 to K6 supported:** milestone P3.3's pass test is met in simulation, for
  the gate's death, at one point of one approach. The rest of P3.3 stays open.
- **K4 or K5 refuted:** the hold does not stop the simulated tool the way
  other holds do. That is a finding about the time-out path, and the fix is
  its own change with its own test.
- **K2 or K3 refuted:** the arm side does something after the gate's death
  that the tests and the rehearsal did not show.

No outcome changes the gate, and none is a claim about a real arm.

## What this cannot show

- **A real-time bound.** The loop is lockstep. No simulated time passes while
  the arm side waits, so "it holds on the first unanswered bundle" is true by
  construction. On a real arm the 30 s would be 30 s without a fresh command.
- **A watchdog on the actuator side.** The hold is the simulator's own. A real
  driver needs its own deadline, and that is not built.
- **Other deaths.** A dead controller, a dead relay and a gate that hangs
  without dying are not run.
- **Other moments.** One kill point, in the approach. A kill during the
  closure was rehearsed on CPU only.
- **A rate.** One run on one spur.

## Cost

35 GPU-minutes reserved for this run. With the smoke batch (two rows, 70
minutes) and the per-sensor run (35 minutes) that is **140 of 140** approved.
Nothing can be resubmitted. A run that hits its time limit, or fails for a
reason outside the experiment, is reported as it is.

## Scoring

`tools/score_gate_kill_live.py --batch <batch> --output <new file>` from a
clean clone of the registration commit, on CPU, after the run. The verdict
file and this document's Result section are added in a later commit. This
text is not edited after registration; corrections are dated additions.

## Submission — December 26, 2026

Submitted at 14:00 PST from the registration commit `bb82126`, with the
per-sensor run and after the same checks: the tree clean and pushed, no run
code changed since the smoke run, and the batch directory absent. Build job
`22524629`, array `22524630`, scoring job `22524631` chained behind it.

## Result — December 26, 2026

The run waited three hours for a GPU. It ran on one A40 (`cn-r-2`) from the
frozen `bb82126` snapshot, from 17:05 to 17:19 (14 min 28 s). Slurm lists it
as failed, which is the expected exit of a run that stops. CPU job `22524631`
(dgxh-1, 11 s) scored it from a clean clone of `bb82126`. The file is copied
unchanged: [verdicts](evidence/gate_kill_live_verdicts_2026-12-26.json)
(sha256 `2b7c08ea…`). The run recorded all 200 frames and is scored.

| Prediction | Verdict | Count |
|---|---|---|
| K0 — the run is its row and the fault is the registered one | **supported** | The bring-up killed the gate once, by SIGKILL, when 40 decisions were logged, and the gate's return code is −9. 40 bundles were answered, and the bundle sent in frame 39 was the first without an answer. No input fault before the kill |
| K1 — up to the kill the run is the control's approach | **supported** | No hold before the kill, and the phases are the control's. Frame 39 was the last the tool was commanded in: it moved 3.91 mm there, in the `vision_approach` phase |
| K2 — the hold begins with the first unanswered bundle and latches | **supported** | Frames 40 to 199, all 160, are holds for `ros2_loop_timeout`, and they are the 160 commands the simulator overrode. The time-out names stamp 4000000000, the unanswered bundle. The run's outcome is `vision_stopped_failure` |
| K3 — nothing more is published | **supported** | 40 decisions were logged at the kill and 40 at the end. The controller saw 1 bundle after the last answer, and no later frame carries a new decision |
| K4 — the tool travels no more than 3.0 mm | **supported** | 2.13 mm at most from where it was at the end of frame 39. The first held steps were 1.89, 0.21, 0.03, 0.004 and 0.0005 mm |
| K5 — it comes to rest | **supported** | From the tenth held frame on, 151 frames, no step: 0.0 mm |
| K6 — the jaw stays open and nothing is cut | **supported** | The jaw was never drawn closing, the gate commanded no closure, and the piece was at its start in 200 of 200 frames |
| K7 — the wait is the stated wait | **supported** | 30.01 s: 34.81 s of wall-clock time across the unanswered bundle, less an ordinary frame's 4.80 s |

**What follows.** K0 to K6 are supported, so by the section above milestone
P3.3's pass test is met in simulation, for the gate's death, at one point of
one approach. The rest of P3.3 stays open: a deadline on the actuator side, a
lifecycle-managed gate and a standard control interface.

**The gate in this run had the per-sensor ToF rule off.** That is the
registered condition. The batch was frozen from `bb82126` at 14:00, before
the rule became the gate's default at `da897f4`, and the run used that frozen
copy and the ROS 2 packages built from it. The gate's command line states no
`tof_sensor_missing_frames`, and all 40 decisions log
`tof_sensor_missing_limit` as 0 and the two per-sensor counters as −1. A
gate-kill run queued from `develop` today would run the rule at 4 cycles
unless its row states 0, and would not be this condition.

**Reported without a prediction.**

| | This run (14944) | The smoke run (14884, unregistered) |
|---|---|---|
| Decisions logged at the kill | 40 | 40 |
| Last frame the tool was commanded in | 39 | 39 |
| Path the tool travelled after it | 2.14 mm | 2.14 mm |
| Waited | 30.01 s | 30.11 s |
| Wall time | 14 min 28 s | 14 min 46 s |

**What it means.** In simulation, with the gate's process killed in the
middle of an approach, the arm side waited its 30 s for an answer that did
not come and then held. All 160 later frames are holds, nothing more was
published, the tool travelled 2.13 mm and came to rest, and the jaw never
closed.

**What it does not show** is unchanged from the section above. The loop is
lockstep, so no simulated time passes during the wait and this is not a
real-time bound. The hold is the simulator's own, not a deadline in a driver.
It is one kill point in one run on one spur, and other deaths are not run.

**Notes on this record.**

1. *The limit was not a hard test.* 3.0 mm was set before the smoke run from
   79 stored holds that began at approach speed and travelled 2.08 to
   2.18 mm, and the smoke run travelled 2.14 mm. A pass was the expected
   outcome. What the run adds is that the hold after a time-out stops the
   simulated tool the way the gate's own holds do.
2. *Cost.* 14 min 28 s of the 35 minutes reserved. All four reservations
   under the cap of 140 GPU-minutes have now run: 32 min 17 s for the two
   smoke rows, 16 min 35 s for the per-sensor run and 14 min 28 s for this
   one, 63 min 20 s in all. Nothing was resubmitted.
