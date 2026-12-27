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
