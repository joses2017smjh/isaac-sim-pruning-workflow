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
