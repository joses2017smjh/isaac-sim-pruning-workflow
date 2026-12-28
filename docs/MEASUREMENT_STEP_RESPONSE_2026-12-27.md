# Measurement: the runner's step response (December 27, 2026)

**A measurement, not an experiment.** Nothing is learned, kept or graded. It
answers what the [runner's timing](MEASUREMENT_RUNNER_SPEED_2026-12-26.md)
left open:

1. When a policy output asks for a step, how much of it does the tool cover,
   and along which line?
2. Is each copy's command applied to that copy?

Two more things are recorded in the same job, because they can only be
measured in the simulator and this is the one job approved for the runner:

3. What the tool does while PPO collects.
4. Where the time to build the environment's copies goes.

This note was committed before the job was submitted. The runner has
commanded non-zero steps in the simulator once before, in the timing job's
PPO iterations. What the tool did then was not recorded, so no response to a
step had been seen when this was written.

## Why

The timing job held the tool still with a zero policy output: it moved at
most 19 µm in 60 steps. That shows a zero step is a zero step. It does not
show that a step of 0.67 mm moves the tool 0.67 mm, or in the commanded
direction, or in the copy it was meant for. The recorder drives the same
environment with absolute tool poses, at one copy. The runner's wrapper
turns a policy output into "measured position plus a step" every control
step, and what the tool does with a step sent that way was never measured.

It matters for the step size. The limit of 0.67 mm per control step, on
each axis, was chosen to match the scripted approach's 4 cm/s. If the tool
covers a fraction of each step, the policy's top speed along an axis is that
fraction of 4 cm/s.

## What is commanded

`step_response` in `policies/rsl_rl_runner.py`, through
`PruningVecEnv.step`, the interface the runner uses.

- **Eight patterns, dealt to the copies in turn:** a full output along +x,
  −x, +y, −y, +z and −z of the robot's base frame, a zero output, and half
  an output along +x.
- **Out and back:** each copy gets its pattern for 30 control steps, then
  the negative for 30. At most 20 mm each way.
- **Neighbours differ.** Copies side by side get different commands, and one
  in eight gets none. A command that reached the wrong copy, or one copy's
  command sent to all, shows as motion along the wrong line or in a copy
  that should be still.
- **With one copy** the eight patterns are commanded one after another.

## What is recorded

Per pattern, over the copies that were dealt it. Every ratio is distance
covered along the commanded line over distance commanded.

| Figure | Meaning |
|---|---|
| `ratio_net_out` | over the whole out leg |
| `ratio_first` | for the first step alone |
| `ratio_steady_out` | over the last third of the out leg |
| `ratio_net_back` | over the back leg, along the reversed command |
| `off_axis_out_m` | net motion across the commanded line after the out leg |
| `direction_cosine` | between the out leg's net motion and the commanded line |
| `return_error_m` | distance from the start after the back leg |
| `turned_deg` | largest turn from the held orientation at any step |
| `moved_m` | for a copy commanded nothing: its largest distance from its start |

The command is re-anchored to the measured position every step, so the
target is never more than one step ahead of the tool. A ratio of 1 means the
tool covers a whole step per control step. A ratio of 0.5 means it moves at
half the commanded speed, not that it falls further behind.

## Two bounds, fixed before the run

They decide one yes-or-no line in the report, `applied_in_every_copy`:

- **A commanded copy followed its own command** if its net motion in the out
  leg is along the command and within about 26° of it (cosine at least 0.9).
- **An uncommanded copy was left alone** if it stayed within 1 mm. The
  millimetre was chosen knowing the hold's 19 µm.

A third line, `orientation_held`, uses the hold's bound of 5°.

**How much of a step is covered has no bound.** It is the measurement, and
no value of it is called a pass.

## What rides along

- **The tool's motion during PPO iterations** (`MotionRecorder`). The tool's
  position is read before and after every control step of rsl_rl's own
  loop. Per iteration: the mean commanded step, the mean distance moved, and
  the distance moved along each step's command over the distance commanded.
  The policy's output is noise around its mean here, so each step points a
  new way. A copy's step is left out when its episode ended in it, and so is
  its next step, which is kept apart: a jump there would say the runner
  built a command on a pose from before the reset. Reading the pose costs
  time, so this job's step rate is not set beside the timing job's.
- **Where the build time goes** (`sim/build_profile.py`). While the copies
  are built, Python's fault handler writes every thread's stack to a file
  once a second, from a watchdog thread that does not need the interpreter.
  The build is the same call as in the timing job and is not changed. The
  main thread's stacks are counted by which statement of the environment's
  constructor was running. It is a sample: one dump stands for one second.

**Neither may cost the step response.** Each part of a rung is run on its
own: if one raises, its error is written down beside whatever the part had
measured, and the next part still runs. The rung counts as finished when the
process reaches its end, and the report names the parts that failed.

## Rungs

1, 16, 64 and 256 copies, smallest first, one process each
(`tools/queue_env_speed.py --step-response`). 256 is the largest count the
ladder built and the one the timing was made at. A rung has 15 minutes. The
climb stops at the first rung whose process does not reach its end.

Building the copies took 5, 31, 108 and 426 s in earlier jobs, so the job
should use about 15 of its 35 minutes.

## What this will not show

- **Whether the base frame or the world frame is meant.** The robot's base
  is not turned against the world in this environment, so a step along the
  base's x is a step along the world's x. Positions are told apart, because
  the copies stand at different places: a command read as a world position
  would send all but the first copy far off.
- **Tracking under load or near wood.** The steps start from the start pose
  and are meant to stay in free space. Contact is not measured here. The
  hold never moved the tool, so it says nothing about what is 20 mm away.
  The only sign of a touch would be one axis whose two directions differ.
- **Anything about learning.** PPO updates run only so the tool's motion
  under the policy's noise can be recorded. Nothing is evaluated or kept,
  and `tools/train.py` still refuses to start.
- **A full account of the build.** Seconds sampled once a second, at four
  copy counts, on one node. A part shorter than a second can be missed.

## Budget

The user approved this on December 27: one job of up to 35 GPU-minutes, no
resubmission, nothing scored. Minutes it does not use are approved for
nothing else. None of this code has run in the simulator. Its arithmetic is
tested on a CPU against stand-in environments with known answers: a tool that
goes where it is told, one that covers half of each step, one that gets
another copy's command, one that moves along the wrong axis, and one that
turns.
