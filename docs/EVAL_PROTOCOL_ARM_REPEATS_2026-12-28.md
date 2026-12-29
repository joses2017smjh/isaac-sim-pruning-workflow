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

## The forecast — December 28, 2026, before any run

The control passed on all 42 rows, so the new pose was read
([forecast](evidence/arm_repeats_forecast_2026-12-28.json)). It covers 91 recorded
layouts on 88 spurs. From the old pose, the planner's answer fits how the runs ended
on 76 of them. From the new pose it expects a different stop on 9, and 3 of those 9
can be used by the rule.

**Part 2 chose tree1 19145, straight.** All five of its recorded runs were refused at
the start, because the arm rested 22 mm deep in wood. The corrected arm should rest
4 mm clear of that wood and start, but its camera should not see the spur.

**What I expect of each repeat**

| spur | approach | recorded | expected on the corrected arm |
|---|---|---|---|
| tree1 14884 | straight | piece did not fall | **the same.** The path stays 18 mm clear |
| tree0 8235 | straight | 17 of 17 | **too close to call.** The path cleared a branch by 0.6 mm and now touches it by 0.5 mm. The planner says contact |
| tree0 12261 | planned with hold | piece did not fall | **stops before the cut** (see below) |
| tree0 21386 | planned with hold | 17 of 17 | **stops before the cut,** less surely |
| tree1 19145 | straight | refused at the start | **starts,** and does not see the spur |

**Why the planned approaches should stop.** Their paths stay clear. But the open jaw
hides part of the spur from the camera, and the tracker needs 140 of 169 patch
elements. These orientations were chosen for the old rest pose. From the new one, the
planner expects 134 elements on 12261 and 143 on 21386. It tends to count too many:
over the 20 recorded approaches that reached the cut, the recorded count was between
25 lower and 2 higher. On 21386 it was 14 to 25 lower in all five runs. And all 9
recorded runs that fell short of 140 stopped before the jaw moved
([counts](evidence/arm_repeats_jaw_counts_2026-12-28.json)).

I looked at these counts after the forecast. They do not change which runs are
repeated or how a repeat is judged. The scorer now also reports the tracker's last
state.

**The registered plans mostly do not suit the new arm.** The planner accepts a plan
when the path is clear, the jaw leaves the 140 elements on the way in, and it hides
more than that while closing. Of the 34 recorded planned approaches, 32 pass from the
old rest pose and **10 from the new one**. In 21 of the 23 that no longer pass, the
only failure is the count on the way in. So planned approaches need a new search from
the new rest pose. It runs on a CPU
(`hpc/slurm/arm_repeats_replan.sbatch`), and its plans are for later runs, not for
these repeats. From the old rest pose the same code gives the stored search's answers
on the four spurs I tried, within 0.00002 mm.

## Change to two runs — December 28, 2026, before any run

- **tree1 19145 is run as a preview.** The recorder stops after the start and nothing
  is commanded. That is enough for the registered verdict: refused again is
  *unchanged*, and any start is *changed*. It takes about 1 minute instead of 27. It
  will not show how a full run would end.
- **The smoke run on tree1 15004 is a preview too,** in the same job, instead of 30
  frames. It shows whether the recorder loads this arm, where the arm rests, and what
  the cameras see. It does not show the arm moving. The first full repeat does that,
  and the others wait for it.

The job is limited to 10 minutes
([register](evidence/eval_targets_arm_repeats_start_2026-12-28.json)). The other four
repeats are full runs, as registered.

## Correction to the scorer — December 28, 2026, before any run

I ran the scorer on five recordings of the old arm. It counts none of them, as it
should. But it would also have thrown out a valid result. Wood that stops an arm at
the start also holds it off its rest pose. On tree1 19145 the old arm sat 21 mm from
where it usually rests. So a corrected arm that is refused again could not have
passed the 3 mm check, and the verdict would have been *not measured* instead of
*unchanged*.

**The change:** for a start refused by contact, the robot's file says which arm it
was: its name and asset id, with the file hashes frozen in the plan. Every other run
still has to rest within 3 mm of the corrected arm's pose.

One of the five recorded runs on tree1 19145 used another tracker. The scorer compares
with the four that share the repeat's setting. All five were refused before any
tracker ran.

## Order, and what the scorer reports — December 28, 2026, before any run

**The previews come first, and they are a gate.** No full run is submitted unless the
unscored preview on tree1 15004 shows all four of these:

1. the recorder reached the end of its start and wrote it;
2. its report names the corrected arm;
3. the tool rests within 3 mm of where the forecast puts it;
4. nothing touches wood at the start.

The recorder then moves this arm for the first time in a full run that counts. The
first full run is looked at before the others are sent.

**Why a tracker stopped.** The scorer now reports the first frame the tracker refused,
and why. An earlier version today reported the tracker's last state. That says only
that the spur is lost, also in runs that passed, because the jaw covers the spur while
it closes. In all nine recorded runs that fell short of 140 elements, the first
refusal reads `jaw_mask_occluded`.

**What "forecast fits" means.** It is about the path alone. The planner cannot see the
tracker, so a clear path also fits a run the tracker stopped.

**The time limit** is 45 minutes for each full run, as on December 16. The queue tool's
printed estimate of 17 minutes a run is from September and is too low.

## Approval — December 28, 2026, before any run

The user approved the runs: at most **190 GPU-minutes**. That is 10 for the preview
job, 90 for the two straight repeats and 90 for the two planned ones. They go in that
order, with the two stops described above. There is no separate 30-frame test of the
moving arm: the first full run is that test, and it counts. The second straight run is
held in the queue until the first has been looked at. Looking means checking that the
run finished and that it used the planned arm and settings. How it ended does not
decide whether the others run. A failed job is not repeated without asking.

## New plans for the corrected arm — December 28, 2026

This is for later runs. It changes nothing about the repeats. The first full repeat
had finished when the search did, and the planned ones had not started.

The search covered the planner's pool of 442 spurs from the corrected arm's rest pose
([evidence](evidence/arm_repeats_replan_2026-12-28.json)). It used the planner's own
rule, 15.7 CPU-hours and no GPU.

| | from the old rest pose | from the new one |
|---|---:|---:|
| spurs with a plan that qualifies | 34 | **25** |
| in both lists | 9 | 9 |
| robot touches wood at the start | 233 | 238 |
| spur not visible at the start | 25 | 28 |

- **Four of the 25 cannot be used:** tree0 590 and 650, tree1 3433 and 3493. The
  ground screen puts the robot beneath the ground there, and the planner does not
  know the ground. That leaves 21.
- **None of the 25 has a safe jaw count.** The planner expects 140 to 164 elements to
  stay visible on the way in, and the tracker needs 140. The recorded count was up to
  25 lower than the planner's. From the old pose the plans had 140 to 166, most of
  them 157 or more.
- **Why the counts are lower is not studied.** The orientations tried and the camera's
  aim both follow from the rest pose.

The search code was checked first. From the old rest pose it gives the stored answers.
From the new one, its clearance at the start is the forecast's on all 86 spurs that
are in both.

---

# Result — December 28, 2026

**Three of the five ended as before and two did not. One of the two is a run that used
to reach the cut and now loses the spur just before it.** So the arm's extra mass can
change how a run ends, and a finished run on the old arm cannot be assumed to hold for
the new one ([verdicts](evidence/arm_repeats_verdicts_2026-12-28.json)).

| spur | approach | old arm | corrected arm | verdict | my expectation |
|---|---|---|---|---|---|
| tree0 8235 | straight | 17 of 17 | 17 of 17, cut at frame 78 (77 before) | **unchanged** | too close to call; the planner said contact, and there was none |
| tree1 14884 | straight | 16 of 17, the piece did not fall | tracker lost the spur at frame 67, no cut | **changed** | the same: **wrong** |
| tree0 12261 | planned with hold | 16 of 17, the piece did not fall | 16 of 17, the piece did not fall, cut at frame 78 (77 before) | **unchanged** | stops before the cut: **wrong** |
| tree0 21386 | planned with hold | 17 of 17 | 17 of 17, cut at frame 79 (77 before) | **unchanged** | stops before the cut: **wrong** |
| tree1 19145 | straight | refused at the start | starts, and the camera does not see the spur | **changed** | as expected |

All used the corrected arm, which rested within 0.01 mm of the forecast. The start gate
passed before any full run was sent. The runs used **106 of the 190 approved
GPU-minutes** (jobs `22564125`, `22564147`, `22564505`). None was repeated.

**What happened on 14884.** The path stayed clear, as forecast, and nothing touched. At
frame 66 the tool was 11.9 mm from the spur and the patch's match fell from 0.99 to
0.75. One frame later 3 of 8 tracking points agreed, the tracker needs 4, and the gate
stopped the arm. All five runs on the old arm got past this point.

**Where my forecast was wrong.** Of four clear expectations one held.

- **The planner's jaw count is a poor guide.** For 12261 it said 134 visible elements
  on the way in, and the run had 148 at the least. For 21386 it said 143, and the run
  had 144. I had measured that the planner says too much, by up to 25, and concluded
  that both would stop. On 12261 it said too little, by 14. That is outside the range I
  had measured (25 lower to 2 higher).
- **So the count does not say which plans will stop.** "10 of 34 registered plans still
  pass" and "25 new plans qualify" are statements about the planner's rule. They are
  not predictions of what a run does.
- **"Clear path" is not "will finish".** The planner does not see the tracker, and it was
  the tracker that failed on 14884.

**What this cannot show**

- **One run each.** The simulator repeats closely but not exactly, and these runs also
  used today's code. On 14884 the old runs are from September and December 16. One run
  of the old arm with today's code would tell the arm from the code. It is not
  approved.
- **Five spurs, chosen by a rule and not at random.** Two in five is not a rate.
- Nothing here says that the corrected arm is better or worse at cutting.
