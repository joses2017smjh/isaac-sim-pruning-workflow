# Protocol: finished closed-loop runs, repeated on the corrected arm (December 28, 2026)

**Registered before the forecast was computed and before any run.** The user
approved the preparation below. It uses no GPU. The runs need GPU time, and that is
**not approved**.

## The question

Every recorded run used an arm that carried 8 kg too much at the wrist
([finding](FINDING_EXTRA_ARM_MASS_2026-12-27.md)). The corrected arm,
`light_frames_v1`, is ready and checked
([note](MEASUREMENT_CORRECTED_ARM_2026-12-27.md)). **Do finished runs end the same
way on it?**

## What a repeat changes

One thing: the arm. The spur, the approach, the registered final tool orientation,
the camera, the gates and the grader stay as they were. Three things follow from the
arm, and they are part of what is tested:

- **The start.** The arm rests 33 mm below its commanded start instead of 63 mm. So
  the tool starts about 30 mm higher and tilted by about 4 degrees.
- **The path.** The recorder plans from wherever the tool rests, so the path to the
  spur is a different one. A straight approach holds its starting angle, so it also
  arrives about 4 degrees differently. A planned approach arrives at its registered
  orientation.
- **The motion.** A lighter arm follows its commands more closely.

If a result changes, one repeat does not say which of the three did it.

## Which runs

`tools/plan_arm_repeats.py` applies the rule. Results count as the same when the
outcome, the reason for stopping and the grader's failed checks are all the same.

**Part 1, from the recordings alone.** The candidates are the in-process runs with
the present ToF setting, which sees the ground. There are two approaches: straight,
and planned with the closure hold. There are two kinds of result: 17 of 17 checks, and
fewer. For each of the four combinations, take the spur with the most recorded runs
of that setting that all ended the same way. Runs from before the ground was added to
the ToF sensors count here. Spurs where the robot is beneath the ground are out. A tie
goes to the lower tree, then the lower vertex.

It gives
([selection](evidence/arm_repeats_selection_2026-12-28.json)):

| approach | recorded result | spur | recorded runs, all the same |
|---|---|---|---:|
| straight | 17 of 17 | tree0 8235 | 2 |
| straight | 16 of 17: the piece did not fall | tree1 14884 | 5 |
| planned with hold | 17 of 17 | tree0 21386 | 5 |
| planned with hold | 16 of 17: the piece did not fall | tree0 12261 | 2 |

**Part 2, from the forecast.** Four runs that all end as before would be weak
evidence if nothing was expected to change. So one more run goes where a change is
expected. Of all recorded layouts the planner can follow, take those where

- it expects a different stop from the new rest pose than from the old one,
- its answer from the old pose fits how every recorded run ended, and those runs all
  ended the same way,
- no part of the robot is beneath the ground at either pose.

Of these, the one with the most recorded runs. If there is none, there is no fifth
run. **The forecast has not been computed for the new pose as this is committed.**

## The forecast

The known-map planner follows each recorded path from both rest poses, on a CPU: is
the robot clear of wood at the start, can the camera see the spur, and does the path
touch wood, bring a ToF sensor closer than 60 mm, or lose sight of the spur.

- **The control comes first.** From the old rest pose it must give what the planner's
  own files already say: clearance and ToF distance within 0.01 mm, and the same first
  event. If any row fails, the new pose is not read.
- **What it cannot see:** the tracker. Many recorded runs stopped because the tracker
  lost the spur on a path that was clear.

Before this was committed I tried the code on the old rest pose only, on seven
layouts.

## The verdict for each repeat

- **unchanged:** it ends the same way as the recorded runs of its setting.
- **changed:** anything else, including a start in contact with wood.
- **not measured:** no finished run, a configuration other than the plan's, or a tool
  that did not rest within 3 mm of where the corrected arm rests. The old arm rests
  30 mm away, so this shows which arm ran.

Reported beside it, and deciding nothing: the frame of the cut, the largest contact
force, how far the piece fell, and the error on return, next to the same figures of
the recorded runs.

`tools/score_arm_repeats.py` is committed with this. A run whose job fails is not
repeated without asking.

## What this can and cannot show

- **It is four or five runs, one each.** It can find a result that depends on the
  extra weight. It cannot show that none does.
- **It is not a success rate,** and is never pooled with runs of the old arm.
- **The code has changed too.** The originals were recorded between September and
  December 16. Since then the recorder has gained options that these runs leave off.
  If a repeat is *changed*, the next step is one run of the old arm with today's code
  on that spur. That would be a new request.

## What the runs would cost

The ten runs of December 16 took 20 to 33 minutes each, 27 on average. Their time
limit was 45 minutes. The request to the user will follow the forecast. It starts with
one short smoke run of 30 frames on tree1 15004, which part 1 did not choose. The
recorder has never run this arm with its cameras. The smoke run is never scored.

## Commands

```bash
python tools/plan_arm_repeats.py select --output docs/evidence/arm_repeats_selection_2026-12-28.json
sbatch hpc/slurm/arm_repeats_forecast.sbatch <clean clone> <new directory>
python tools/plan_arm_repeats.py forecast --parts <directory>/part_*.json --output docs/evidence/arm_repeats_forecast_2026-12-28.json
python tools/queue_vision_robustness.py --robot light_frames_v1 --strategy <strategy> --targets-file <register>
python tools/score_arm_repeats.py --batch-dir <batch> --output docs/evidence/arm_repeats_verdicts_2026-12-28.json
```

## Change to the control — December 28, 2026, before the new pose was read

**The control failed on 1 of its 42 rows, and the row was compared wrongly.** The
forecast ran from commit `65a31a9`. As registered, the tool then held back
everything about the new rest pose, and I have not read it.

The row is tree0 18669. The planner's stored answer for it starts from that run's own
first pose. In that run the arm was already resting on a twig when it was let go, so
one joint stood 0.022 rad away from the arm's usual rest pose. I had compared the
stored answer with one from the usual pose. The two differ by 8.5 mm of clearance. The
other 41 rows agree within 0.0015 mm.

**The change:** a stored answer is compared from the pose it was computed from. The row
is not dropped. Of the planner's eleven stored replays, this is the only one that
started elsewhere (by more than 0.0001 rad in any joint). From its own start the tool
gives the stored answer
([evidence](evidence/arm_repeats_own_start_2026-12-28.json)), so the control passes
with all 42 rows.

Nothing else in the rule, the forecast or the verdicts is changed. For tree0 18669
itself, the forecast from either rest pose does not describe a run, because the twig is
in the way of both.

**Eleven of the 23 shares ran twice.** They failed at once on two older nodes, where the
simulator's Python does not start. The job script now asks for newer nodes, and the
eleven were run again with the same code. No share ran to the end twice.
