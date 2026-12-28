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

## Result — December 27, 2026

Job `22542736` ran on one RTX 8000 (`cn-gpu6`) from the frozen `37111bf`
snapshot, from 17:37 to 17:39: 76 seconds of the 35 minutes reserved. **One
copy finished. The 16-copy process crashed while its copies were being
built, and the climb stopped there by its rule.** The profile I added to the
job is what crashed it. Everything is in one
[evidence file](evidence/step_response_2026-12-27.json). The job is not
resubmitted.

So question 1 is answered at one copy, question 2 is not answered, 3 is
answered at one copy, and 4 is answered mostly by CPU work after the job.

### 1. The tool covers about a fifth to a quarter of each step

| Commanded, 0.67 mm per step | First step | 30th step | Whole 30 steps | 30 steps back |
|---|---|---|---|---|
| +x | 0.09 | 0.20 | 0.19 | 0.18 |
| −x | 0.20 | 0.20 | 0.20 | 0.18 |
| +y | 0.00 | 0.24 | 0.16 | 0.08 |
| −y | 0.23 | 0.27 | 0.26 | 0.07 |
| +z | 0.02 | 0.24 | 0.16 | 0.05 |
| −z | 0.21 | 0.27 | 0.25 | 0.04 |
| +x, half a step | 0.09 | 0.20 | 0.19 | 0.18 |

Each figure is distance covered along the command over distance commanded.
Half a step gives the same shares as a whole one, and the tool turned at most
0.08°. The first-step column also holds motion left over from the pattern
before, which is explained below.

- **A policy built on this interface tops out near 1 cm/s along an axis,**
  not the 4 cm/s the step limit was chosen for.
- **The response lags.** After a reversal along y or z the tool keeps moving
  the old way for 7 to 10 steps, about a sixth of a second.
- **A zero output is not a stop.** In the round that commanded nothing, the
  tool coasted 2.05 mm from the round before. The hold of December 26 began
  at rest, so it could not show this.

**The size follows from the controller's own settings.** The runner puts the
target one step ahead of the measured position, every step. The joint drives
(stiffness 800, damping 40) then never have more than one step's error to
push with. `tools/predict_step_ratio.py` works out where that settles, from
the gains, the update rate, the IK damping and the robot's geometry, with
nothing fitted:

| | Predicted | Recorded at the 30th step |
|---|---|---|
| x | 0.19 | 0.20 and 0.20 |
| y | 0.26 | 0.24, still rising, and 0.27 |
| z | 0.26 | 0.24, still rising, and 0.27 |

x is lower because the training environment starts with every joint at zero,
close to a singular pose, where the damped IK gives up part of the motion.
The prediction was made after the figures were seen.

### The yes-or-no line reads no, for a reason in my design

`applied_in_every_copy` is false, and it stays false. Six of seven commanded
patterns followed their own command. The +z pattern's cosine is 0.86, under
the 0.9 bound, and the pattern that commanded nothing moved 2.05 mm, over
the 1 mm bound.

At one copy the patterns run one after another, and I did not make the tool
come to rest between them. +z began while it still moved along y, and the
zero pattern while it still moved along z. The check now waits for rest
before each round (`SETTLED_M_PER_STEP`), and a test with a coasting tool
fails without the wait and passes with it. That is a CPU test. It does not
turn this job's line into a yes.

### 3. Under the policy's noise the tool hardly follows

Over three PPO iterations at one copy the commanded step averaged 0.79 to
0.86 mm and the tool moved 0.08 to 0.10 mm per step. 4% to 7% of the
commanded distance was covered along each command. The output is fresh noise
every step and the arm takes about ten steps just to stop, so most of the
noise cancels. In 96 steps the tool got at most 2.3 mm from its start.

### 4. Where the build time goes

- **The ToF sensors load every copy's tree separately.** The library's ray
  caster keeps loaded meshes by path. Each copy has its own path, so each
  identical tree is converted again, in Python.
- **One tree is 1,798 cylinders.** Loading one with the library's own
  helpers takes 1.4 s on a CPU (`tools/time_tree_mesh.py`), of the 1.9 s per
  copy the ladder measured on its own nodes. The same tree stored as one
  mesh loads in 0.06 s.
- **The samples agree, as far as they go.** 3 of the 6 at one copy, and 2 of
  the 5 whole ones at 16 copies before the crash, were inside that loading.

Nobody has built the environment with a one-mesh tree yet, so the time saved
is an expectation. The remaining half second per copy is not accounted for.

### Why the job stopped

I used Python's fault handler to write the stacks, because it needs nothing
from the interpreter. That is also the danger: it reads the main thread's
stack while that thread is changing it. The 16-copy process died of a
segmentation fault six seconds into the build, and its stack file ends in the
middle of a line.

`tools/check_stack_sampler.py` puts both methods under a load made to be
hard, on a CPU. Two of two processes read by the fault handler crashed after
one sample. Two of two read by the replacement survived about 1,400 samples
each, and so did the control with no sampling. That shows the fault handler
can do this. Together with the cut-off file it is the likely cause here. It
does not prove that this crash had no other one.

Two sentences above are therefore wrong:

- *"The build is the same call as in the timing job and is not changed."* The
  call is the same. The process around it was not.
- *"Neither may cost the step response."* I guarded against a part that
  raises an error. A crash is not an error a program can catch, and it cost
  the job its other three rungs.

The replacement samples from a thread that holds the interpreter's lock
(`sim/build_profile.py`). It is off unless a rung asks for it, so a next job
can put the profile in a last rung of its own.

### Still open, and it needs a new approval

- **Whether each copy gets its own command,** at 16, 64 and 256 copies.
- **Whether the shares hold** at those counts.
- **What to do about the short steps.** The choices are to aim from the last
  commanded position with a leash, to command a longer step, or to accept
  about 1 cm/s. None is chosen, and it should be settled before anything is
  trained.

## Correction to the Result — December 27, 2026, the same evening

The Result's first paragraph says of the profile "is what crashed it". That is
stronger than the evidence. The section "Why the job stopped" has it right:
the profile is the likely cause, and the crash itself was not repeated in the
simulator. No figure changes.
