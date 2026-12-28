# Measurement: two step versions through the PPO runner, at 1 to 256 copies (December 27, 2026)

**A measurement, not an experiment.** No policy is kept, evaluated or
reported. It asks what the first
[step-response job](MEASUREMENT_STEP_RESPONSE_2026-12-27.md#result--december-27-2026)
left open, and it tries a second way of commanding a step:

1. Does each copy of the environment get its own command, at 16, 64 and 256
   copies?
2. What does the tool do with a step when the step is added to the last target
   instead of the measured position?

This note, the predictions, the scorer and the code were committed before the
job was submitted.

## The two versions

- **`StepActions`, the runner's default, unchanged.** Each step is added to the
  measured position. At one copy the tool settled at 0.20 to 0.27 of each step,
  and a zero output let it coast.
- **`HeldSteps`, new.** Each step is added to the last target, so the target
  can get ahead of the tool and pull harder, and a zero output leaves a target
  to hold. Two limits come with it:
  - **a reach of 5 mm.** Neither the target nor the pose sent is ever further
    than that from the measured tool, so a blocked tool is not pushed ever
    harder;
  - **a brake of 0.05 s.** The pose sent also leads or trails by 0.05 s times
    the difference between commanded and measured speed.

**Why a brake.** Without one, a model of the arm swung about the stopping point
for more than a second. 0.05 s is the joint drives' own damping over their
stiffness (40 / 800), so it is not tuned. A longer brake would swing less with
the arm as it is simulated now. At 0.1 s the modelled arm no longer settles if
the extra mass described below is taken away, so I did not go higher.

`HeldSteps` is not made the default by this job, whatever it shows. The policy
does not see the target, which is a change to the learning problem and needs its
own decision.

## The model, and the one number in it that was fitted

`tools/model_step_response.py` runs the runner's own code on a modelled arm:
the mass matrix from the robot description, the joint drives, and the damped
inverse kinematics.

With the masses in the robot description alone, the modelled arm answers about
twice as fast as job `22542736` recorded. The simulator's log says why this
could be. **Eight frames after the wrist, the flange and the tool mounts'
bases and tips, are rigid bodies with no mass, and the simulator puts a default
in.** With 1 kg on each, the model follows all seven recorded patterns to about
0.01 of a step.

That 1 kg was chosen after seeing the recording. So the agreement with the
first job is a fit of one number and tests nothing. If it is right, the
simulated arm carries about 8 kg at the wrist that the real tool does not have:
the tool parts with a mass add up to 0.37 kg. This job reads the masses.

## What is expected

The figures are in
[the committed predictions](evidence/step_version_predictions_2026-12-27.json).
`tools/score_step_versions.py` compares them with the job. Every line below is
read at 16, 64 and 256 copies, except the last. A count that does not run is
"not measured" and never "held".

| | Expectation | Held when |
|---|---|---|
| E1 | `StepActions`: every copy follows its own command | Every commanded copy moves along its own line (cosine at least 0.9), every uncommanded copy stays within 1 mm, no copy turns more than 5° |
| E2 | `HeldSteps`: the same | The same |
| E3 | `StepActions`: share of a step covered in the last third of the out leg: 0.18 on x, 0.23 on y, 0.22 on z | The median copy of each pattern is within 0.03 |
| E4 | `HeldSteps`: the same share: 0.99 to 1.00 on x, 1.15 on y, 1.21 on z | Within 0.10 |
| E5 | `StepActions`: after the command goes to zero the tool goes on for 0.4 mm on x, 1.8 mm on y, 1.9 mm on z | Within 0.7 mm |
| E6 | `HeldSteps`: the same: 2.8 mm on x, 4.1 mm on y, 4.8 mm on z | Within 1.5 mm |
| E7 | `HeldSteps`: every copy has stopped by the end of the stop leg | Below 2 mm/s within 60 steps, and not above it again |
| E8 | The eight frames weigh 1 kg each in the simulator | Each within 0.01 kg |

**`HeldSteps` is not expected to stop shorter.** It moves four to five times
faster when the command ends, so it goes further. On y and z the model has it
swing back 2 to 3 mm and settle in 0.6 to 0.9 s. A share above 1 is the tool
running faster than commanded for a while.

## What runs

One allocation of 35 GPU-minutes, one job, one process per copy count: 1, 16,
64, 256. The climb stops at the first count that does not finish. Each process
does the same, in this order, and writes each part down as it ends:

1. builds the copies and resets them once;
2. known steps with `StepActions`: 30 one way, 30 back, then 60 with a zero
   output, a different command per copy, starting from rest;
3. the same with `HeldSteps`;
4. PPO iterations with `StepActions`, the tool's motion recorded: 3 at one copy
   and 10 at the others;
5. the same with `HeldSteps` and a new policy;
6. after all of it is on disk, the mass of each link.

**No profiler runs.** The first job most likely died of one. The old version is
measured before the new one, so a fault in new code cannot cost the first
question. At one copy the commands run in eight rounds, each started from rest.

The job should take 15 to 20 minutes. Building 256 copies took 8 of them on an
A40 and may take longer on another card.

## What this will not show

- **That either version is good for learning.** Nothing is learned that is
  looked at.
- **A step near wood, or a step from another pose.** Every copy starts with
  every joint at zero, which is close to a singular pose.
- **What happens when an episode ends.** No episode is expected to. That
  `HeldSteps` forgets its target then is tested on a CPU only.
- **How the arm would move without the extra 8 kg.** The model has a guess. The
  robot file is not changed here, because every recorded run used it.

## Budget

The user approved this on December 27: one job of up to 35 GPU-minutes, both
versions, 1 to 256 copies, no profiler. It is not resubmitted, nothing is
scored as a policy, and minutes it does not use are approved for nothing else.

## Result — December 27, 2026

Job `22543978` ran on one RTX 8000 (`cn-gpu6`) from the frozen `c4b5553`
snapshot, from 19:23 to 19:44 (21 min 16 s of the 35 reserved). All four
copy counts finished and no part failed. The
[evidence](evidence/step_versions_2026-12-27.json) (sha256 `a5c9a48b…`) was
written by `tools/score_step_versions.py`. The job is not resubmitted.

**Every copy follows its own command, with both versions.**

| Copies | `StepActions`: commanded copies on their own line | Left alone and still | `HeldSteps`: commanded | Left alone and still |
|---|---|---|---|---|
| 1 | 7 of 7 | 1 of 1 | 7 of 7 | 1 of 1 |
| 16 | 14 of 14 | 2 of 2 | 14 of 14 | 2 of 2 |
| 64 | 56 of 56 | 8 of 8 | 56 of 56 | 8 of 8 |
| 256 | 224 of 224 | 32 of 32 | 224 of 224 | 32 of 32 |

A copy without a command moved at most 0.03 mm at 16 copies and more. This
is the question the first job's crash left open. The 16-copy build that crashed
then finished here, without a profiler.

**All eight expectations held.** They were committed before the job.

| Share of a step, last third of the out leg | `StepActions` expected | measured | `HeldSteps` expected | measured |
|---|---|---|---|---|
| x | 0.18 to 0.19 | 0.19 to 0.20 | 0.99 to 1.00 | 0.99 to 1.00 |
| y | 0.23 | 0.24 | 1.15 | 1.15 |
| z | 0.22 | 0.22 | 1.21 | 1.22 to 1.23 |

The largest miss of a share was 0.012 for `StepActions` and 0.016 for
`HeldSteps`. The measured figures are medians over the copies of each pattern at
16, 64 and 256 copies, both directions.

| mm after the command is zero | `StepActions` expected | measured | `HeldSteps` expected | measured | `HeldSteps` swing back, expected | measured |
|---|---|---|---|---|---|---|
| x | 0.4 | 0.4 | 2.7 to 2.8 | 2.5 to 2.6 | 0.0 | 0.0 |
| y | 1.8 | 2.0 | 4.1 | 4.0 to 4.1 | 2.3 | 2.6 |
| z | 1.9 | 2.1 | 4.8 | 5.0 | 3.0 | 3.5 |

- **`HeldSteps` reaches the speed the step size was chosen for:** 4 cm/s, about
  five times what `StepActions` gives. On y and z it runs 15 to 22% faster than
  commanded for a while.
- **It pays for that at the stop.** The tool goes on for up to 5 mm, swings
  back by about 2.6 mm on y and 3.5 mm on z, and the slowest copy needed 56
  of the 60 steps, 0.9 s, to come to rest. The model had the swing smaller
  and the stop on y sooner (0.6 s, and it took 0.8). Neither had a tolerance.
- **The eight frames weigh 1 kg each** in all four processes, as
  [the recorded torques](FINDING_EXTRA_ARM_MASS_2026-12-27.md) had already said.
  A ninth, `ur5e__base_link`, does too, and is fixed to the world.
- **Under the noise of an untrained policy** `StepActions` moved the tool
  0.04 to 0.05 of each step along its command and `HeldSteps` 0.17 to 0.21. The furthest
  any copy got from its start in ten iterations was 21 mm and 95 mm. So
  an untrained policy covers more ground with `HeldSteps`. Near wood that would be
  a risk as well as a gain, and it was not tried.
- **No episode ended,** so what either version does at a reset is still tested on
  a CPU only.
- **Building took longer on this card:** 47, 178 and 768 s for 16, 64 and 256
  copies, against 31, 120 and 476 s on an A40.

### What follows from it

`StepActions` stays the default. The choice between them should wait for the
arm's mass. The swing of `HeldSteps` is mostly the extra 8 kg by the model: 0.6 mm
on z without it, not 3 mm. That is a prediction for an arm nobody has run.

## Addendum — December 27, 2026, later that evening

Three things the Result should have said, found in a review of it.

1. **`HeldSteps` goes over the speed its step was sized from.** 4 cm/s is the
   scripted approach's speed. Nothing enforces it: not the environment, the
   runner or the gate. At 1.15 and 1.22 of a step the tool ran at about 4.6 cm/s
   on y and 4.9 on z. A policy trained on this version could go faster than the
   approach it is meant to replace, so a real limit has to be on the measured
   speed.
2. **The 256-copy rung finished 60 s inside its time limit:** 840 of 900 s. I had
   planned with the build time of an A40, and the job script also allows an RTX
   8000, where the build took 768 s and not 476. The third preview sweep fell
   short of its expected count for the same reason. The next plan should use the
   slower card's times.
3. **The 0.6 mm of swing for a corrected arm is a rough figure.** On the arm as
   it is, the model put the swing on z at 3.0 mm and 3.5 was measured, and it put
   the stop on y at 34 steps and 48 were needed. What stands is that the swing
   depends on the mass.
