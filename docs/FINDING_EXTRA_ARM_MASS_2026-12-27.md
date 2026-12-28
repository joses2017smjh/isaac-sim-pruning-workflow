# Finding: the simulated arm carries 8 kg at the wrist that the real one does not (December 27, 2026)

**Every recorded simulator run that kept its gravity torque has it: 249 runs
in 73 batches.** Nothing has been changed yet. What to do about it is a decision
for the project's owner, below.

## What is wrong

Eight frames after the wrist are bare reference points in the robot
description: the flange, `tool0`, and the bases and tips of the three mounting
plates. They have no mass there. The import turned each into a rigid body, still
without a mass. The simulator warns about each one at start-up and then gives it
a default: **1 kg.**

The tool parts that do have a mass add up to 0.37 kg. So the simulated wrist
carries about 8.4 kg instead of 0.4.

## How it was found

The step-response job of December 27 showed the tool following more slowly than
a model of the arm said it should. With 1 kg on each of the eight frames the
model fits. That was one fitted number, so it proved nothing by itself.

The recorded runs hold a direct reading. The environment holds the arm up with
the simulator's own gravity torque and writes that torque down beside the joint
angles. The torque depends on what the arm weighs.
`tools/weigh_arm_from_records.py` compares it with the robot description:

| | Largest torque left unexplained |
|---|---|
| Masses of the robot description only | 37 to 46 N·m |
| The same with 1 kg on each of the eight frames | 0.0002 N·m |

Fitted freely, the mass comes out at **1.0000 kg per frame** in all 996 recorded
torques ([evidence](evidence/arm_mass_from_records_2026-12-27.json)). The frames
sit close together, so the torque fixes what they weigh together. That they
share it equally is the simulator's default.

**Read directly the same evening:** job `22543978`
([result](MEASUREMENT_STEP_VERSIONS_2026-12-27.md#result--december-27-2026))
asked the simulator for each link's mass. All eight frames weigh 1 kg. This
finding was committed before that job read them.

A second check gives the same answer. When only the joint drives hold the arm,
it sags from its commanded start pose. The tool was recorded 63 mm lower. The
model says 63 mm with the extra mass and 33 mm without.

## What it changes, and what it does not

- **The arm is slower to follow.** The model puts the inertia at the shoulder
  and elbow at more than twice what it should be. This is part of why the tool
  covered so little of each step, but not the main part. Without the extra mass
  the default step version would still settle at 0.19 to 0.26 of a step.
- **The arm starts about 30 mm lower than it should.** By the planner's own
  clearance, that matters for at most **1 of the 65** spurs whose start-up was
  refused. The other 64 have the same answer half way down, which is about where
  the arm would rest without the extra mass.
- **What the camera saw, and what the models were trained on,** does not depend
  on a mass. The arm's pose in each frame was recorded, not assumed.
- **Not tested:** whether any closed-loop result would change. The runs that
  were compared with each other all had the same arm, so the comparisons stand
  as comparisons. How hard the tool presses on wood, and how far it goes after a
  stop, do depend on the mass. Those figures belong to the heavier arm.
- **A real UR5e** holds itself up and is told its payload. None of this says
  anything about one.

## The decision

The fix is small: give the eight frames a negligible mass, or merge them into
their parents, and import the robot again. The cost is comparability. Every
recorded run, every planned path (they start from the sagged pose) and the
expected start-up outcomes used the heavier arm.

**Recommendation:** import a corrected robot under a new name, leave the old one
in place for everything already recorded, and use the corrected one for new
training and new experiments. The first use should be a few repeats of finished
runs, to see what changes.

## Addendum — December 27, 2026, later that evening

- **A corrected start pose cuts both ways.** The count above looks only at the
  refused spurs. By the same clearances, 4 of the 112 spurs that started are
  clear where the heavy arm rests and overlap half way down, about where a
  corrected arm would rest: tree0 13688, tree0 6216, tree1 18562 and tree1 33366.
  So a corrected arm might start 1 spur that is refused now and be refused at 4
  that start now. The clearance model is not the simulator: it is wrong on 15 of
  215 spurs.
- **This page was edited after it was first pushed** (`a0590b2`). The commit that
  recorded job `22543978` (`b04c7dc`) replaced the sentence that said the job was
  waiting with its reading of the masses, and changed "about twice" to "more than
  twice" for the inertia.
- **Decided.** The user approved the recommendation: a corrected arm under a new
  name, with this one kept as the default for everything already recorded. It is
  `light_frames_v1`. How it was made, and the test that chooses the step version
  on it, are in [the corrected arm's note](MEASUREMENT_CORRECTED_ARM_2026-12-27.md).
  In the simulator it rests 33.0 mm below its commanded start, where the model
  above said 33.
