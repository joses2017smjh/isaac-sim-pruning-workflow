# Measurement: the corrected arm, and which step version training should use on it (December 27, 2026)

**A measurement with a decision rule, not an experiment about pruning.** Nothing
is learned, and no policy is run. The user approved two things after the
[arm-mass finding](FINDING_EXTRA_ARM_MASS_2026-12-27.md):

1. a corrected arm under a new name, with the old one kept for everything
   already recorded;
2. choosing the step version for training on that corrected arm, because how far
   the tool swings after a stop depends on its weight.

This note, the predictions, the rule and the code were committed before the runs
below were submitted.

## The corrected arm

`light_frames_v1` is a byte-for-byte copy of the imported robot with one change
in its top layer: the eight empty frames after the wrist weigh **1 g each**
instead of the simulator's default 1 kg. That is 8 g beside 374 g of real tool
parts. Zero is not possible, because the simulator reads a zero mass as "not
given".

`tools/make_corrected_arm.py` wrote it without importing the robot again. It
opened both robots and compared all 235 parts: only the eight masses differ.
The record is `docs/evidence/corrected_arm_asset_2026-12-27.json`.

- **The old arm stays the default.** A run uses the new one only when it asks
  for it by name (`robot_environment("light_frames_v1")`).
- **The robot's base** also has no mass and keeps the simulator's 1 kg. It is
  fixed to the world, so its weight moves nothing.

## The runs: a CPU, not a GPU

The simulator's physics also runs on a CPU, and this test needs no pictures. So
it costs no GPU time. Four runs of about two minutes, one copy each:

| arm | start pose | what it is for |
|---|---|---|
| default | all joints at zero | control: the same test is on record from a GPU |
| default | the recorder's start pose | control: where this arm comes to rest is on record |
| corrected | all joints at zero | the choice |
| corrected | the recorder's start pose | the choice |

The zero pose is where the training environment starts. The recorder's pose is
where real approaches start; here the base stands 3 m from the tree, so nothing
is touched. Each run commands the seven known steps with both step versions, as
[before](MEASUREMENT_STEP_VERSIONS_2026-12-27.md): 30 steps out, 30 back, then
60 steps of nothing.

**The control comes first.** The default arm must reproduce the record:

- at the zero pose, one copy of job `22543978` (a GPU): shares within 0.01 of a
  step, travel and swing within 0.1 mm, masses within 1 g;
- at the recorder's pose, the rest position of the finished runs: 63.4 mm of sag
  within 1 mm, each joint within 0.005 rad.

If any row fails, the corrected arm is not scored and the choice is
**undecided**.

## The rule

A step version **meets the limits** when all of these hold for every commanded
pattern, at **both** poses:

| limit | value | where it comes from |
|---|---|---|
| share of its step the tool covers once up to speed | 0.90 to 1.05 | a step should mean what it says. Above 1 the tool exceeds the 4 cm/s the step limit stands for; the 5 % is my margin |
| travel after the last command | at most 3.0 mm | K4 of the [gate-kill protocol](EVAL_PROTOCOL_GATE_KILL_LIVE_2026-12-26.md) |
| at rest within the 60 steps of nothing | yes | the test's own length |
| every command followed, tool angle held, at rest before each pattern | yes | the test's own checks |

The choice:

- **`StepActions`** if it meets the limits, whatever `HeldSteps` does. It is the
  default and changes nothing about the learning problem.
- **`HeldSteps`** if it meets them and `StepActions` does not.
- **Neither** if neither does. A version that passes at one pose only does not
  pass.
- **Undecided** if the control fails or a run of the corrected arm is missing.

**What was known when the limits were set.** `StepActions` covers about a fifth
of its step on the old arm and in the model of the new one, so it will almost
certainly fail the first limit. On the old arm `HeldSteps` would fail too: up to
1.22 of a step, and 5.0 mm after the stop. The model puts it inside on the new
arm, but not by much: 0.97 to 1.02 of a step, and up to 2.8 mm of the 3.0.

## What the model expects

`docs/evidence/corrected_arm_predictions_2026-12-27.json`, from the same model as
before with 1 g on each frame. These are expectations. The choice does not use
them.

| | zero pose | recorder's pose |
|---|---:|---:|
| torque that holds the shoulder lift joint | 62.8 N·m | 50.5 N·m |
| sag when only the joint drives hold it | 72.7 mm | 32.7 mm |
| `StepActions`: share of its step | 0.19 to 0.26 | 0.25 to 0.27 |
| `StepActions`: furthest after the stop | 1.1 mm | 0.6 mm |
| `HeldSteps`: share of its step | 0.97 to 1.02 | 0.99 to 1.00 |
| `HeldSteps`: furthest after the stop | 2.8 mm | 2.0 mm |

Tolerances: masses 0.01 g, torque 0.01 N·m, sag 1 mm, and for the steps the
earlier note's own (shares 0.03 and 0.10, travel 0.7 and 1.5 mm).

## What this cannot show

- **It is CPU physics at one copy.** The control shows the CPU and the GPU agree
  for the old arm. The new arm has very light parts in its chain, where two
  solvers could differ. Training would run on a GPU with many copies, so a short
  GPU run of the corrected arm should confirm the figures before anything is
  trained. That needs GPU time the user has not been asked for yet.
- **It does not change the default.** `HeldSteps` moves from a target the policy
  cannot see. If it is chosen, whether the policy is shown that target is a
  separate decision.
- **Nothing here is about a real UR5e**, or about contact with wood.

## Runs made before this note

- **The default arm at the zero pose, one run on a CPU** (job `22545280`), to
  find out whether a CPU can run the environment at all. Every share matched the
  GPU record to 0.001 and every distance to 0.001 mm; one stop came a step
  earlier. The control's tolerances were set after seeing that. The control is
  run again and scored.
- **The corrected arm, started and stopped** (job `22545281`). I cancelled it
  once the masses were on file, before any step was measured. I read the masses:
  1 g on each of the eight frames. The file also holds the torque at the zero
  pose, which I have not read.
- **A smoke run of the final script** (job `22545441`), the default arm at a pose
  used nowhere else. It is never scored.

## Commands

```bash
python tools/score_corrected_arm.py predict --output docs/evidence/corrected_arm_predictions_2026-12-27.json
python tools/queue_corrected_arm.py --batch-id <name> --submit
python tools/score_corrected_arm.py score --batch-dir artifacts/corrected_arm/<name>
```

## Result — December 27, 2026

**`HeldSteps` is the choice.** On the corrected arm it meets every limit at both
poses. `StepActions` does not: it covers a fifth to a quarter of its step. The
control passed all 83 of its rows.

Job `22545520`, four tasks of 47 to 114 seconds on `dgxh-1`, `cn-d21` and
`cn-e02`, code `013096a`. No GPU was used. Evidence:
`docs/evidence/corrected_arm_step_test_2026-12-27.json`.

| corrected arm | limit | `StepActions` | `HeldSteps` |
|---|---|---:|---:|
| share of its step, zero pose | 0.90 to 1.05 | 0.20 to 0.27 | **0.97 to 1.02** |
| share of its step, recorder's pose | 0.90 to 1.05 | 0.27 to 0.28 | **0.99 to 1.00** |
| furthest after the stop, zero pose | 3.0 mm | 1.2 mm | **2.6 mm** |
| furthest after the stop, recorder's pose | 3.0 mm | 0.6 mm | **1.8 mm** |
| slowest stop | 60 steps | 13 steps | **22 steps** |
| meets every limit | | no | **yes** |

- **The control.** For the old arm the CPU gave what is on record: shares to
  0.0001 of a step, distances to 0.001 mm, and 63.42 mm of sag where the
  recorder's runs have 63.42.
- **Correcting the weight is what lets it pass.** On the old arm the same rule
  rejects `HeldSteps` at both poses. At the zero pose it covers up to 1.22 of a
  step and goes on for 5.0 mm. At the recorder's pose it covers 1.06, just over
  the limit.
- **The swing back is mostly gone:** at most 0.7 mm on the corrected arm, against
  3.5 mm on the old one.
- **Top speed.** The largest share, 1.02, is 4.1 cm/s. That is still a little
  over 4 cm/s, inside the 5 % I allowed.

### The model's expectations: six of seven held

Masses, holding torque, and both versions' shares and travel came out within
their tolerances. **The sag did not.** At the zero pose the arm came to rest
74.7 mm down, where the model said 72.7 with a tolerance of 1 mm. At the
recorder's pose it was 33.0 against 32.7. The old arm also sags about 1 % more
than the model says. I have not found out why. The choice does not use the
model.

### One fix after the runs, before they were read

The committed scorer stopped with an error on its first use. It looked for the
recorded rest pose in the wrong place in a file, and my tests had not covered
that line. It had printed no figure. I corrected the lookup, added a test of the
whole path from files to choice, and ran it again. The rule, the limits and the
tolerances are as committed in `013096a`.

### What this does and does not settle

- **Training should use the corrected arm and `HeldSteps`.** The code's defaults
  are not changed yet: the runner still starts with `StepActions` and the old
  arm.
- **The policy cannot see the target `HeldSteps` moves from.** Whether to show it
  that target is open. I recommend it: three numbers, the target's offset from
  the tool.
- **It is one copy on a CPU.** The check below would show whether a GPU with many
  copies gives the same.

## The GPU check — written December 27, 2026, not approved and not run

The step-response job's two smallest rungs, 1 and 16 copies, on the corrected
arm. The same rungs took 101 s and 98 s with the old arm on an RTX 8000, so about
4 minutes with the start of the job. It would reserve 10, as one job that is not
resubmitted. `tools/score_corrected_arm.py confirm` reads it:

- **Same as the CPU:** at one copy and the zero pose, every share within 0.01 of
  a step, every distance within 0.1 mm, every mass within 1 g of the CPU run.
- **Holds with many copies:** at 16 copies every copy follows its own command,
  and the worst copy of each pattern is inside the limits above with
  `HeldSteps`.

If both hold, the choice is **confirmed**. If one does not, it is **not
confirmed**, and nothing is trained on it. If a rung is missing, it is **not
measured**.

**Two notes on the scorer (December 27, 2026, later that night).** The commit that
recorded the result (`4c813a8`) also added `confirm` to it. Scoring the runs again
with that version gave the same evidence file, byte for byte. `confirm` was then
tried on the old arm's own GPU job, `22543978`, against the old arm's CPU run. It
found every figure the same and the limits exceeded, as it should.

## GPU check, result — December 27, 2026

**Confirmed.** The user approved the check, and job `22547182` ran once, from code
`35133cd`: 2 min 46 s of its 10 minutes, on an A40 (`cn-s-1`). Both rungs
finished. Evidence: `docs/evidence/corrected_arm_gpu_check_2026-12-27.json`.

| | needed | found |
|---|---|---|
| one copy, GPU against CPU: shares | within 0.01 of a step | 0.0001 at most |
| travel and swing | within 0.1 mm | 0.0007 mm at most |
| masses | within 1 g | the same |
| 16 copies: every copy follows its own command | all | 14 of 14, and the 2 without a command stayed still |
| `HeldSteps`, worst copy: share of its step | 0.90 to 1.05 | 0.97 to 1.02 |
| `HeldSteps`, worst copy: furthest after the stop | 3.0 mm | 2.6 mm |

The scorer is the one committed before the job. The job also ran PPO updates for
timing, as the earlier one did. Nothing was kept or evaluated.

**What it does not cover:** the recorder's start pose was not run on a GPU, only on a
CPU. No step was near wood, no episode ended, and 16 copies is the most the
corrected arm has run with.

## What training uses now — December 27, 2026

- **The training protocol names both choices** (`config/agents/protocol.yaml`):
  `robot: light_frames_v1` and `step_version: HeldSteps`. `build_runner`, which
  training goes through, reads them, and refuses to start on another arm.
- **Everything else keeps its default.** A run that names no robot gets the old arm,
  so the recorder and every recorded result are as they were.
- **The policy is shown the target.** The user approved it. The actor and the critic
  read three more numbers: where the target stands from the tool, along x, y and z.
  The environment's own 278 are unchanged, so the comparison between observation
  variants is too.

**Why shares and not metres.** The three numbers are given as a share of the 5 mm
reach. The trainer divides each input by its spread plus 0.01. A few millimetres
written in metres are smaller than that 0.01: a spread of 2 mm would reach the
network at a sixth of its proper size.

**Checked in the simulator, on a CPU** with the corrected arm
(`docs/evidence/step_target_observation_2026-12-27.json`, code `90b36d1`). Over 120
known steps, the command that was sent was worked out again from what the policy
could see: its output, the tool's pose and speed, and the shown target. It matched
exactly at every step that uses the target. Without the target it would
have been off by up to 2.7 mm. The first two steps of an episode do not use it, and
the policy is shown zeros there.

This says the policy has what it needs to predict its own command. It does not say
that a policy learns better with it. Nothing has been trained.

## Correction — December 27, 2026, later that night

**"From what the policy could see" was wrong.** The check above rebuilt each command
with the tool's movement over the last step, which the script had kept for itself.
The policy does not see that movement. It sees joint velocities, and it has no memory
of the step before. So the exact match shows that the shown target is the right one,
read at the right moment. It does not show that the policy could work out its command
exactly.

The check now asks that as well
(`docs/evidence/step_target_observation_2026-12-27_second.json`, code `db03317`, the same
120 steps):

| the command rebuilt with | off by, at most |
|---|---:|
| the shown target and the tool's true movement | 0 mm |
| the shown target and the speed the observation's joint velocities give | 0.19 mm (0.08 mm in the median step) |
| the tool's true movement, without the target | 2.7 mm |

One full step is 0.67 mm. So the policy can predict its command closely with the
target, and cannot without it. Showing it the last step's movement too would close the
rest. I have not added that.

The first check was also run once from the working tree before its code was committed,
with the same figures.
