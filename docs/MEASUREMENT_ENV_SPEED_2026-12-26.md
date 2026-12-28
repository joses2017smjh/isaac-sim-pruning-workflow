# Measurement: how fast the training environment steps (December 26, 2026)

**A measurement, not training.** No policy is built, nothing learns, and no
checkpoint is written. It answers one question that any budget for
reinforcement learning inside Isaac depends on, and that has never been
measured here: how many environment steps per second does the training
environment give, and at how many copies?

This note was committed before the job was submitted.

## Why

`tools/train.py` has no runner, and the only GPU evidence for the training
environment is a smoke run with one copy (job `21208215`). The training
protocol asks for 1,024 copies for the ray-cast variants. Whether the
environment builds at all above one copy is not known, so an estimate of
training cost made today would be a guess.

## What runs

- **One allocation of 35 GPU-minutes**, one job, not an array
  (`hpc/slurm/env_speed.sbatch`).
- **A ladder of copies: 1, 4, 16, 64, 256, 1,024.** One process per rung
  (`hpc/inner/measure_env_speed.py`), started in that order by
  `tools/run_env_speed_ladder.py`.
- **The environment:** observation variant `B_tof`, the task's own scene (the
  procedural tree, which every copy's ToF rays are cast against), ToF noise on
  as it is for training, and the robot's base raised 0.70 m as in the smoke
  run, because at floor level its start pose puts the tool in the ground.
- **The command:** hold the tool where it starts, plus a random offset of up to
  1 cm per axis, redrawn every step, so the IK and the joint drives have work
  to do. It is not a policy's output.
- **The clock:** 30 warm-up steps, then control steps are counted for 40 s of
  wall time. Queued GPU work is waited for before the clock is read at both
  ends.

## What is recorded

Per rung: seconds to build and to reset the environment, control steps per
second, environment steps per second (copies times control steps), simulated
seconds per wall second, GPU model, GPU memory in use, and whether the last
observation and reward were finite. A rung that dies leaves the phase it
reached and its traceback.

## Rules of the climb

- **It stops at the first rung that does not finish.** A failure above one
  copy is itself the finding, and the report says where.
- **If the first rung fails,** one control rung runs: the smoke run's own
  one-copy scene, a wall in front of the sensors, which is known to build. It
  tells a broken tree scene from a broken environment.
- **No rung starts with under two minutes left,** and none is given longer than
  9 minutes or the time left.

## What this will not show

- **That the environment is ready to train.** Read from the code, not from a
  run: the cut target is one fixed world point shared by every copy, so only
  the first copy is near it; the flow feed is zero and the metric-depth feed
  is constant. The roadmap still forbids reporting a learned policy without a
  scripted and an oracle baseline.
- **Training speed.** There is no network forward pass and no learning update
  in the loop. The figure is an upper bound on what a trainer would collect.
- **Speed on another GPU, or with cameras.** One node, headless, no rendering.

## Budget

The user approved this stage on December 26: write the runner on CPU, then
**at most two** 35-minute runs that measure speed. This is the first. The
second is used only if this one leaves a question that a run can answer, and
minutes not used are not approved for anything else.

## Result — December 26, 2026

Job `22525805` ran on one A40 (`cn-r-2`) from the frozen `9cce66f` snapshot,
from 17:56 to 18:21 (24 min 11 s of the 35 reserved). The driver's results
and every rung's report are in one file, unchanged and with their hashes:
[evidence](evidence/env_speed_ladder_2026-12-26.json). There was no policy,
no learning and no checkpoint.

| Copies | Built in | Control steps per second | Environment steps per second | Simulated seconds per wall second | Episodes ended | GPU memory in use |
|---|---|---|---|---|---|---|
| 1 | 4.8 s | 33.9 | 34 | 0.56 | 0 | 2.5 GiB |
| 4 | 9.0 s | 33.3 | 133 | 2.2 | 0 | 2.5 GiB |
| 16 | 31 s | 33.6 | 538 | 9.0 | 0 | 2.9 GiB |
| 64 | 120 s | 32.4 | 2,075 | 35 | 0 | 4.4 GiB |
| 256 | 476 s | 29.6 | 7,583 | 126 | 0 | 10.0 GiB |
| 1,024 | not built when its 9 minutes ended | | | | | |

The climb stopped at 1,024 by its rule. The first rung finished, so the
control rung did not run. Observations and rewards were finite in every
finished rung. The GPU has 44.4 GiB.

**What it means.**

- **Stepping scales.** A control step costs 30 to 34 ms of wall time at every
  count from 1 to 256 copies, so the environment steps per second grow almost
  in proportion to the copies: 224 times from 1 copy to 256.
- **One copy runs slower than real time.** 34 control steps a second against
  the 60 the simulated clock needs. From 4 copies on, more simulated time
  passes than wall time.
- **Building does not scale.** From 16 copies on the build takes about four
  times as long for four times the copies, and about 1.9 s per copy at 256.
  If that proportion holds, 1,024 copies take about half an hour to build.
  The rung was stopped after 9 minutes, still building.
- **The protocol's 1,024 copies were not reached.** That is the number
  `config/agents/protocol.yaml` gives for the ray-cast variants. It is a
  finding about the build, not about stepping: no 1,024-copy step was timed.
- **No episode ended in any window,** so each figure is a step rate and not a
  reset rate.

**What it does not show** is unchanged from the section above. Each figure is
an upper bound on what a trainer would collect, because the loop has no
policy and no update in it. At 256 copies a 32-step rollout is 8,192 steps
and takes about 1.1 s to collect at this rate.

**Notes on this record.**

1. *Where the build time goes is not known.* The measuring script times the
   build as one step. The simulator's log prints nothing after the 21st
   second of the 256-copy rung, and nothing between the 67th second and the
   time limit at 1,024 copies. One candidate is the ray-cast sensors, which
   are given every copy's tree mesh. That was not checked.
2. *The sensors saw little.* At the hold pose 1.6% to 4.0% of a sensor's ToF
   zones had a valid range, in every rung. The step cost was measured with
   most rays missing wood, and a pose close to wood was not timed.
3. *The first rung's start is slower.* The simulator took 17 s to launch in
   the first rung and 4 to 5 s in the others.
4. *Cost.* 24 min 11 s of the 35 minutes reserved. Not resubmitted.

**What follows.** The one-copy rung finished, so by the rule committed before
this job ran, the [runner's timing](MEASUREMENT_RUNNER_SPEED_2026-12-26.md)
was submitted as job `22526655`, at 1, 256 and 64 copies. One number of its
plan was amended after this ladder and before submission: a rung's time
limit, 15 minutes instead of 9, because of the 476 s build above.

## Addendum — December 27, 2026: where the build time goes

The ToF sensors' ray caster loads every copy's tree separately, and one tree
is 1,798 cylinders. Loading one takes 1.4 s on a CPU, of the 1.9 s per copy
measured above, and 0.06 s when the same tree is stored as one mesh. No
environment has been built with a one-mesh tree yet
([detail](MEASUREMENT_STEP_RESPONSE_2026-12-27.md#4-where-the-build-time-goes)).
