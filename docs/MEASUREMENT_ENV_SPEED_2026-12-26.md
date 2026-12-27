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
