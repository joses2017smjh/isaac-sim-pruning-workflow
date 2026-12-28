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
