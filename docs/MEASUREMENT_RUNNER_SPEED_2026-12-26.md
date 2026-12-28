# The trainer's loop on the training environment: a timing, not a result (December 26, 2026)

**PPO updates run in this job. Nothing is kept, evaluated or reported about the
policy.** No checkpoint is written, no success rate is read, and
`tools/train.py` still refuses to start. This note was written and committed
before the [speed ladder](MEASUREMENT_ENV_SPEED_2026-12-26.md) (job `22525805`)
had run, so its rules could not be fitted to that ladder's figures.

## Why

The ladder times the environment alone. It leaves two questions that only a
run in the simulator can answer:

1. **Does the runner work on the real environment?**
   `policies/rsl_rl_runner.py` has run only against a stand-in with a point for
   a tool. The stand-in ignores orientation, so it cannot show that the action
   step and the environment agree on the frame and on the quaternion order.
2. **What does one collect-and-update iteration cost?** The ladder's figure has
   no policy and no update in it, so it is an upper bound.

## What runs

One 35-minute allocation, one process per rung, in this order:

| Rung | Copies | Hold | Iterations |
|---|---|---|---|
| 1 | 1 | 120 control steps | 3 |
| 2 | the largest count whose ladder rung finished on the tree scene | 60 | 10 |
| 3 | the largest finished count below that, if there is one above 1 | 60 | 10 |

`tools/queue_env_speed.py --runner-from <the ladder's results>` reads the
counts off the ladder's results file by that rule (`runner_copies`), and the
plan records the file's hash. Each rung runs
`hpc/inner/measure_runner_speed.py`:

- **Hold.** The policy output is zero for the stated number of control steps,
  through `PruningVecEnv.step`, the same path the runner uses. A zero step
  commands the tool's measured position and the orientation held since the
  reset, so the tool should stay where it is. The largest distance and turn
  from the start pose, over the copies, are written to the report **before any
  learning step**.
- **Iterations.** rsl_rl's own loop: 32 steps per copy, then the update, with
  the numbers carried over from the skrl file. The clock is read after queued
  GPU work has finished, at both ends.

## Rules fixed before the ladder was read

- **When the job is submitted.** Only if the ladder's one-copy rung on the tree
  scene finished. If it did not, there is nothing to time the runner on, no job
  is planned, and the 35 minutes stay unused. A ladder that failed is not
  rerun with this allocation.
- **One job, not resubmitted.** It is the last of the three 35-minute slots the
  user approved on December 26.
- **The hold's bounds: 20 mm and 5 degrees.** They are loose on purpose. They
  are there to catch a wrong quaternion order or a command in the wrong frame,
  not to grade how well a zero step holds. They were chosen before any run and
  have no measurement behind them.
- **A hold outside the bounds does not stop the timing,** because the cost of an
  iteration does not depend on it. It is reported beside every figure of that
  rung, and it means the action step is not yet right: the timing is then of a
  loop whose commands are wrong.
- **The job stops at the first rung that does not finish.** There is no control
  rung.

## What is recorded per rung

Build and reset time; the hold's largest distance and turn, with samples every
ten steps; per iteration, the runner's own collect and update times; the wall
time of all iterations and the environment steps per second it gives; how many
episodes ended; whether the weights changed and stayed finite; the learning
rate at the end; GPU model and memory.

## What this will not show

- **That anything was learned, or can be.** Three or ten iterations are a
  timing. The cut target is one fixed world point shared by every copy, so only
  the first copy is near it; the flow feed is zero and the depth feature is
  constant.
- **That the action step is a good one.** A policy output is a step from the
  tool's measured position at up to 0.04 m/s with the orientation held. It is a
  first choice. A step from the measured position cannot push back against
  drift, and the hold measures how much there is.
- **The skrl configuration's behaviour.** The runner carries the file's numbers
  to rsl_rl 5.0.1, which differs from what the file describes in ways the
  module lists: two networks instead of one shared, no standardised value
  targets, no bound on the log standard deviation, its own learning-rate
  bounds, and no seed.
- **Training speed on another GPU, or with cameras.**

## Budget

The user approved, on December 26, at most two 35-minute runs for
reinforcement learning. The ladder is the first and this is the second. With it
all 105 GPU-minutes approved that evening are reserved. Minutes it leaves
unused are not approved for anything else.

## Amended before submission — December 26, 2026

One number changed after the speed ladder (job `22525805`) and before this
job was submitted: **a rung's time limit is 15 minutes, not 9.** The plan had
copied the ladder's 9 minutes. The ladder then showed that building 256
copies of the environment takes 476 s, so a rung that builds them and then
holds and learns would have had about half a minute to spare, and a rung that
runs out of time stops the job before the next one.

Nothing else changed. The copy counts are read off the ladder by the rule
above: 1, then 256, then 64, because the ladder finished at 1, 4, 16, 64 and
256 copies and not at 1,024. The order, the hold's bounds, the stop rule and
the number of iterations are as first committed (`558bf11`). Three rungs at
this limit still fit the one 35-minute allocation, and the driver gives no
rung longer than the time left.

## Correction — December 26, 2026

The amendment above says three rungs at the 15-minute limit still fit the
35-minute allocation. As arithmetic that is wrong: three times 15 minutes is
45. What holds is narrower. The driver gives no rung longer than the time
left, less 75 s kept for the exit. And the times the ladder leads me to
expect fit with room: about 1 minute at one copy, 9 at 256 and 3 at 64. The
commit message of `85a8f53` carries the same sentence, and so did a comment
in the test, which is corrected.

Submitted as job `22526655` from `85a8f53`, batch
`artifacts/env_speed/runner-speed-20261226`.

## Result — December 26, 2026

Job `22526655` ran on one A40 (`cn-s-2`) from the frozen `85a8f53` snapshot,
from 18:54 to 19:04 (10 min 26 s of the 35 reserved). All three rungs
finished. The driver's results and every rung's report are in one file,
unchanged and with their hashes:
[evidence](evidence/runner_speed_2026-12-26.json). **PPO updates ran. Nothing
was kept, evaluated or reported about the policy,** and no checkpoint was
written.

**The hold.** A zero policy output through the runner's own interface, before
any learning step.

| Copies | Steps | Largest distance from the start pose | Largest turn | Within the bounds |
|---|---|---|---|---|
| 1 | 120 | 0.5 µm | none measured | yes |
| 256 | 60 | 19 µm | none measured | yes |
| 64 | 60 | 11 µm | none measured | yes |

The bounds were 20 mm and 5 degrees. "None measured" is 0.0 at every sample.
The calculation is in single precision, and the smallest turn it can report
is about 0.04 degrees. So a zero step holds the tool, in position and in
orientation. That is what an action step in the right frame and quaternion
order does. Read in the other order, the start orientation is a quarter turn
about one axis instead of a half turn about another, and an arm that follows
its commands would have turned towards it.

**It is not yet shown that the arm follows its commands.** A command that is
not applied at all would also leave the tool where it is. Neither this job
nor an earlier one measured that a non-zero step moves the tool by the
commanded amount: the iterations below sent non-zero steps, and the tool's
motion in them was not recorded. So the first question under "Why" is
answered in part. Nothing in the hold contradicts the frame and the order,
and a check of the step's response is still owed.

At 64 and 256 copies the distance was still growing when the hold ended: at
256 copies, 5.7 µm after 10 steps and 19 µm after 60. That is the drift a
step from the measured position cannot push back against. Sixty steps are one
simulated second and an episode is 3,600 steps, so how far it goes was not
measured. Which copy moved most is not recorded. Copies stand 5 m apart, and
positions that far from the origin are coarser in single precision, which is
a candidate cause nobody has checked.

**The loop.** rsl_rl 5.0.1's own collect-and-update loop: 32 steps per copy,
then the update.

| Copies | Built in | Iterations | Environment steps | Wall time | Environment steps per second | One later iteration, median | Against the ladder's figure |
|---|---|---|---|---|---|---|---|
| 1 | 5.2 s | 3 | 96 | 3.7 s | 26 | 1.14 s | 77% of 34 |
| 256 | 426 s | 10 | 81,920 | 12.6 s | 6,508 | 1.24 s | 86% of 7,583 |
| 64 | 108 s | 10 | 20,480 | 11.6 s | 1,766 | 1.15 s | 85% of 2,075 |

The last column sets each figure beside the
[ladder's](MEASUREMENT_ENV_SPEED_2026-12-26.md#result--december-26-2026) at
the same count, which had no policy and no update in its loop. The two jobs
ran on different nodes with the same GPU model. No episode ended in any rung,
the weights changed and stayed finite in every rung, and GPU memory in use was
2.5, 10.1 and 4.5 GiB.

**What it means.**

- **The trainer's loop runs on the simulated environment.** rsl_rl accepted
  the configuration and the interface, collected and updated. Until this job
  the loop had run only against a stand-in. Whether its commands move the
  tool as intended is the part still owed, as said above.
- **An iteration costs about 1.2 s at every count:** about 0.9 s to collect
  32 steps and about 0.3 s for the update. The update's cost did not grow with
  the copies, up to 256. The two parts come from the runner's own clock, read
  without waiting for the GPU, so their sum is the figure to rely on.
- **With learning in the loop, 256 copies collect about 6,500 environment
  steps per second:** a million steps in about 2.6 minutes, after a 7-minute
  build. That is arithmetic on a run in which no episode ended.
- **The learning rate ended at or near a bound in every rung.** It starts at
  3e-4, and rsl_rl's adaptive schedule multiplies or divides it by 1.5
  between 1e-5 and 1e-2. It ended at 1e-5, the floor, at 1 and at 64 copies.
  At 256 it ended at 1.3e-3, which is the ceiling divided by 1.5 five times
  and cannot be reached from 3e-4 without touching the ceiling. The numbers
  were carried over from the skrl file untuned, and this schedule is not
  skrl's. It is a note for whoever sets them, not a finding about learning.

**What it does not show** is unchanged from the section above, with two
things this run adds. No episode ended, so a reset and a time-out have not
passed through the runner on the simulated environment. And the tool stayed
near its start pose, where the ToF sensors saw wood in 3% to 6% of their
zones, so a step close to wood or in contact was not timed.
`tools/train.py` still refuses to start.

**Notes on this record.**

1. *The amended time limit was not needed in the event.* The 256-copy rung
   took 450 s in all, under the 9 minutes first committed. Its build took
   426 s on this node, against 476 s in the ladder's job.
2. *Cost.* 10 min 26 s of the 35 minutes reserved. Not resubmitted. The three
   jobs approved that evening used 64 min 41 s of the 105 minutes reserved,
   and nothing more is approved.

## Correction to the Result — December 26, 2026, later that evening

Two statements in the Result above are corrected here. The text above is left
as it was.

1. **"It is not yet shown that the arm follows its commands" is too broad.**
   The recorder (`hpc/inner/render_pruning_workflow.py`) builds a subclass of
   the same environment class, with the same configuration variant, and steps
   it with absolute tool poses, in the root frame and in wxyz order, through
   the same `_apply_action`. Every recorded approach is the tool following
   such commands, the gate-kill run of this evening among them. So an action
   that is not applied at all is ruled out for the environment, at one copy.
   Before writing that sentence I had checked only the environment smoke and
   the speed ladder, and neither records the tool's response.

   With that, the hold shows more than the Result says. The runner takes the
   tool's pose from `_control_tool_pose_b()`, which the recorder does not use,
   and a zero step commands that pose back. An environment that follows its
   commands would have moved or turned the tool if that method's frame or
   quaternion order differed from the action's. It did not, so the two agree
   at the start pose.

   What is still not measured is narrower:

   - how closely a non-zero step of up to 0.67 mm from the measured position
     is tracked through the controller's joint trust region, by way of the
     runner's wrapper. No run has recorded the tool's motion under such
     steps;
   - that commands are applied in every copy. That is read from the code,
     which is batched. The recorder runs one copy.

2. **"The learning rate ended at or near a bound in every rung" is loose for
   256 copies,** where it ended 7.6 times below the ceiling. What the figures
   support is that the rate reached a bound of its schedule during the run in
   every rung: the floor at 1 and at 64 copies, and the ceiling at 256.

## Addendum — December 27, 2026: the step's response, at one copy

Job `22542736` commanded known steps through the runner
([result](MEASUREMENT_STEP_RESPONSE_2026-12-27.md#result--december-27-2026)).
At one copy the tool covers 0.20 to 0.27 of a step once it moves steadily,
and it coasts when a zero output follows motion. So the hold above holds only
from rest: a zero output is not a stop. Whether each copy gets its own command
is still not shown, because the 16-copy process crashed while it was being
built. The timing figures above are unchanged.
