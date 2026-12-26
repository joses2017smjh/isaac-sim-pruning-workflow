# Jerk measured on the mean action, on the same toy — protocol, December 26, 2026

Registered **before** the run on the registered seeds. This is the lever that
the [December 16 follow-up](EVAL_PROTOCOL_JERK_BEFORE_LIMIT_2026-12-16.md#result--december-16-2026)
named and did not run: "measure the term on the mean action". On December 16
the user asked for more reinforcement-learning work, and on December 25 said
to continue through the tasks. This needs no GPU.

## Why

A smoothness term in the reward can be satisfied without the policy being
smooth. The two earlier studies found two ways:

- **Asking for more than the limit.** The limit cuts the policy's noise off.
  Measuring the term before the limit took most of this away.
- **Repeating the previous command.** That turns independent noise into a
  slow wander. Measuring before the limit left it: the policy's mean still
  followed 0.58 of its previous command.

Both are ways of filtering the policy's own exploration noise out of the
command. The robot would run the mean, which has no such noise. So the next
question is what happens when the term is measured on the mean itself.

## What changes

One thing: where the jerk term is measured.

| Arm | Return | Jerk measured on |
|---|---|---|
| `sparse` | 1 on success, else 0 | — |
| `jerk_requested` | success × (1 − 0.5 × jerk term) | the command as requested, before the limit (as on December 16) |
| `jerk_mean` | success × (1 − 0.5 × jerk term) | the policy's mean command at the states the rollout visited: before its noise is added and before the limit |

The jerk term is unchanged: the episode's mean length of the second
difference of the command, in units of the largest step, divided by 1.5 and
capped at 1. The rollout is still sampled, with noise, and the environment
still executes the noisy command after the limit, so the task and the
exploration are the same. Only the sequence the term reads differs: for
`jerk_mean` it is the mean the policy computed at each cycle.

The after-limit arm is dropped. Two studies have measured it, and it is not
what this study asks about. The before-limit arm stays as the comparison.

Everything else is the earlier studies' code and settings, unchanged:

- the task, the demonstrator and the starting policy;
- the group-relative update and its settings;
- the 300 iterations of 64 scenes × 8 rollouts;
- the 2,000 held-out scenes and their evaluation noise;
- the weight 0.5 and the reference 1.5.

`tools/run_jerk_mean_action_study.py` calls the first study's seed loop with
the three arms above. Within a seed the three arms start from the same weights
and draw the same training scenes and noise; only the reward differs.

**New seeds: 301 to 305.** The earlier studies used 101 to 105 and 201 to 205.
Pilots use seeds below 100, and the tool refuses a registered seed of any of
the three studies in a pilot.

## Measures

The earlier measures, plus one:

- **Mean-command jerk:** the jerk measure on the policy's mean at the states a
  sampled rollout visited. This is what the `jerk_mean` reward reads. In a
  rollout without noise the command is the mean, so there it is the same
  number as the mean-action jerk.

"At the limit", "overshoot" and "repeats last command" are as before. Sampled
and mean-action evaluations are as before: sampled is the policy with its
learned noise, mean action is the same policy without it.

## What has already been seen

- **Both December 16 studies and their pilots.** Seeds 101 to 105 and 201 to
  205, and pilots on development seeds 3 and 4.
- **One pilot of this study,** on development seeds 3 and 4, with this code
  (job `145` of the CPU worker, 5.7 minutes, not registered and never
  scored). Both seeds, in that order:

| Policy | Success, sampled | Jerk, executed | Jerk, requested | Mean-command jerk | At the limit | Overshoot | Repeats last command | Std | Jerk, mean action | Success, mean action |
|---|---|---|---|---|---|---|---|---|---|---|
| Starting policy | 85.7%, 84.7% | 1.11, 1.11 | 1.18, 1.17 | 0.19, 0.19 | 21%, 20% | 0.04, 0.04 | 0.11, 0.11 | 0.30 | 0.022, 0.023 | 96.4%, 96.9% |
| `sparse` | 98.2%, 97.6% | 0.85, 0.83 | 0.97, 0.95 | 0.22, 0.21 | 43%, 44% | 0.11, 0.12 | 0.21, 0.22 | 0.25 | 0.048, 0.050 | 99.2%, 98.9% |
| `jerk_requested` (before the limit) | 91.8%, 92.9% | 0.55, 0.54 | 0.64, 0.64 | 0.30, 0.30 | 40%, 44% | 0.09, 0.10 | 0.59, 0.60 | 0.21 | 0.063, 0.068 | 97.9%, 98.5% |
| `jerk_mean` (on the mean) | 88.7%, 86.7% | 0.38, 0.40 | 0.78, 0.78 | 0.24, 0.25 | 77%, 77% | 0.67, 0.69 | 0.65, 0.69 | 0.21 | 0.114, 0.114 | 96.1%, 96.3% |

The `sparse` and `jerk_requested` rows are the December 16 pilot's rows on the
same seeds, digit for digit. Adding the new arm changed nothing in the other
two.

What the pilot suggests, and it is not what the lever was expected to do:

- **The saturation route reopens.** The arm's command is at the limit on 77%
  of cycles and asks for 0.67 to 0.69 of a step beyond it. That is the
  after-limit arm's pattern from December 16, not the before-limit arm's.
- **The repeating route stays.** Its mean follows 0.65 to 0.69 of its previous
  command.
- **Without noise it is the roughest of the three.** Its mean-action jerk is
  0.114, against 0.048 to 0.050 for sparse and 0.063 to 0.068 for the
  before-limit arm.
- **The term it was trained on did not fall.** Its mean-command jerk ended at
  0.24 to 0.25, above the starting policy's 0.19.
- **It costs the most success.** 9.5 and 10.9 points below sparse, against 6.5
  and 4.7 for the before-limit arm.

**A reading of why, not tested here.** In this task the policy's noise reaches
its mean only through the state: the position the noisy command produced, and
the previous command as executed. The limit sits between the two. A policy
that asks for more than the limit executes the same full step whatever its
noise, so the states its mean sees stop carrying the noise. Measured this way,
the mean-command jerk can be lowered by saturating, without the noise-free
policy getting smoother. The pilot's numbers fit that: with noise the arm's
mean-command jerk is about 2 times its noise-free jerk, against about 9 times
for the starting policy. The registered run tests the pattern, not this
reading.

The pilot ran from the working tree after commit `c0ec587`, with the measure
and the arm as committed with this protocol. The predictions below are its
pattern, stated before five new seeds test it.

## Pre-registered predictions

Scored by `tools/score_jerk_mean_action_study.py`, committed with this
protocol. "Mean-action arm" is `jerk_mean`; "before-limit arm" is
`jerk_requested`.

- **M0 — the registered run, with a usable starting policy.** The file comes
  from a clean clone at the commit the scorer runs from, with the registered
  seeds, arms and settings. The starting policy succeeds in 60% to 95% of
  held-out scenes in every seed. Otherwise M1 to M6 are not judged.
- **M1 — measured on the mean, the command saturates again.** In every seed
  the mean-action arm's at-the-limit share is at least 0.15 above the sparse
  arm's and at least 0.15 above the before-limit arm's.
- **M2 — it still repeats its previous command.** In every seed the
  mean-action arm's mean repeats at least 0.4 of its previous command.
- **M3 — without noise it is rougher than both.** In every seed the
  mean-action arm's mean-action jerk is above the sparse arm's and above the
  before-limit arm's.
- **M4 — it costs success.** Averaged over seeds, the mean-action arm's
  sampled success is 5 to 16 points below the sparse arm's. *Refuted* below 5
  or above 16.
- **M5 — it costs more success than measuring before the limit.** Averaged
  over seeds, the mean-action arm's sampled success is below the before-limit
  arm's.
- **M6 — the term it was trained on does not fall below the starting
  policy's.** In every seed the mean-action arm's mean-command jerk, sampled,
  is above the starting policy's.

The bands come from two pilot seeds. The December 16 follow-up had one band
that was too narrow for five seeds, so M1 asks for 0.15 where the pilot showed
0.32 to 0.37, and M4 allows 5 to 16 points where the pilot showed 9.5 and
10.9.

Reported without a prediction:

- the executed and the requested jerk;
- the overshoot and the learned standard deviation;
- the mean-action success;
- the contact and time-out shares;
- the before-limit arm's numbers beside the December 16 study's.

## What follows from the result

- **If M1 and M3 hold:** measuring the term on the mean action is not the fix
  on this task. It brings back the saturation that measuring before the limit
  had removed, and it leaves the noise-free policy rougher than a policy
  trained with no smoothness term at all.
- **If M2 and M6 also hold:** the term is being lowered, where it is lowered at
  all, by keeping the noise out of the states the mean sees, not by a smoother
  mean. That would point at the remaining lever from December 16, giving the
  policy less noise to filter, and at measuring the term on a rollout with no
  noise in it. Neither is run here.
- **If M1 or M3 is refuted:** the pilot's pattern was particular to its two
  seeds, and the columns say what happened instead.
- **Nothing here changes the Isaac scene.** No term is added to the simulated
  arm's controller. The December 16 advice stands: a smoothness term carried
  into the Isaac scene should be measured before the limit.

## What this cannot show

Everything under "What this cannot show" in the two earlier protocols stands:

- a toy with exact positions and no dynamics;
- roughness that is the policy's own Gaussian noise;
- one weight, one reference, one training length, one measure;
- five seeds;
- not reinforcement learning in Isaac;
- nothing about a vision-language-action model or about SmoothVLA's method.

And for this study:

- **One way of measuring on the mean.** The mean is read along a sampled
  rollout. A term read on a separate rollout without noise is a different
  design and is not tested.
- **The reading of why is not tested.** No arm changes what the policy
  observes, so the route through the executed previous command is a
  hypothesis that fits the pilot.

The pilot chose the predictions. It did not change a setting.

## Cost

No GPU. One CPU job, about three minutes a seed: the pilot took 5.7 minutes
for two seeds.

## Result — December 26, 2026

Registered at `42e373a`, with CI passed on all three workflows before the run
was submitted. CPU job `22520271` (dgxh-2, 4 CPUs, 14 min 6 s) ran seeds 301 to
305 and the registered scorer from a clean clone of `42e373a`, and the verdict
file confirms the revision and a clean tree. Both files are copied unchanged:
[study](evidence/jerk_mean_action_study_2026-12-26.json) (sha256 `72e862f6…`)
and [verdicts](evidence/jerk_mean_action_verdicts_2026-12-26.json)
(`379e3d35…`).

| Prediction | Verdict | By seed (301 to 305) |
|---|---|---|
| M0 — the registered run, starting policy in 60% to 95% | **supported** | 83.55%, 85.65%, 87.4%, 87.35%, 89.1% |
| M1 — at the limit at least 0.15 above sparse and above the before-limit arm | **supported** | above sparse by 0.27, 0.25, 0.30, 0.28, 0.21; above the before-limit arm by 0.38, 0.36, 0.39, 0.37, 0.39 |
| M2 — still repeats at least 0.4 of its previous command | **supported** | 0.69, 0.71, 0.72, 0.72, 0.79 |
| M3 — mean-action jerk above sparse's and above the before-limit arm's | **supported** | 0.117, 0.114, 0.118, 0.114, 0.126, against sparse 0.053 to 0.058 and before-limit 0.063 to 0.065 |
| M4 — mean sampled success 5 to 16 points below sparse | **supported** | 12.45, 11.35, 14.05, 14.2, 11.6 points; mean **12.7** |
| M5 — mean sampled success below the before-limit arm's | **supported** | mean cost 12.7 points against the before-limit arm's 5.5 (4.85, 4.55, 7.45, 5.4, 5.45) |
| M6 — mean-command jerk, sampled, above the starting policy's | **supported** | 0.249, 0.261, 0.253, 0.252, 0.265, against 0.187, 0.186, 0.190, 0.188, 0.193 |

Means over the five seeds, sampled evaluation unless marked:

| Policy | Success | Jerk, executed | Jerk, requested | Mean-command jerk | At the limit | Overshoot | Repeats last command | Std | Jerk, mean action | Success, mean action |
|---|---|---|---|---|---|---|---|---|---|---|
| Starting policy | 86.6% | 1.11 | 1.18 | 0.19 | 22% | 0.04 | 0.11 | 0.30 | 0.024 | 97.2% |
| `sparse` | 98.6% | 0.82 | 0.96 | 0.21 | 52% | 0.16 | 0.23 | 0.25 | 0.055 | 99.4% |
| `jerk_requested` (before the limit) | 93.1% | 0.55 | 0.64 | 0.30 | 40% | 0.09 | 0.59 | 0.21 | 0.064 | 98.1% |
| `jerk_mean` (on the mean) | 85.9% | 0.38 | 0.79 | 0.26 | 78% | 0.69 | 0.73 | 0.21 | 0.118 | 94.6% |

**What it says.**

- **Measuring the term on the mean action is not the fix on this task.** All
  seven predictions held, and they were predictions that the lever fails. The
  command sat at the limit on 78% of cycles and asked for 0.69 of a step
  beyond it. That is the after-limit arm's pattern from December 16 (81% and
  0.76), which measuring before the limit had removed (40% here, 0.09).
- **The noise-free policy is the roughest of the three.** Its mean-action
  jerk was 0.118, against 0.055 for sparse and 0.064 for the before-limit arm,
  and five times the starting policy's 0.024.
- **The term it was trained on did not fall.** Its mean-command jerk ended at
  0.26, above the starting policy's 0.19 in every seed.
- **It cost the most success.** 12.7 points below sparse, against 5.5 for the
  before-limit arm.
- **The before-limit arm repeated December 16 on new seeds.** 93.1% success,
  at the limit on 40% of cycles, 0.59 of its previous command repeated,
  mean-action jerk 0.064. On seeds 201 to 205 these were 93.4%, 39%, 0.58 and
  0.063.

Two things outside the predictions:

- **Fine-tuning with this reward bought no success.** Its sampled success,
  85.9%, is at the starting policy's 86.6%, and below it in three of the five
  seeds. Without noise it succeeded in 94.6% of scenes, below the starting
  policy in all five seeds (97.2% on average). The policy a robot would run
  got worse at the task and rougher.
- **The numbers fit the reading in "What has already been seen", and do not
  test it.** With noise, the arm's mean-command jerk was 2.1 to 2.3 times its
  noise-free jerk. For the starting policy the ratio was 7.8 to 8.2, for
  sparse 3.4 to 3.9 and for the before-limit arm 4.6 to 4.8. So this arm's
  mean is the least disturbed by its own noise, which is what keeping the
  noise behind the limit would do. No arm changed what the policy observes,
  so the route is still a hypothesis.

**What follows.** The registered consequences for M1, M2, M3 and M6 holding
apply as written:

- measuring on the mean action brings back the saturation that measuring
  before the limit had removed, and leaves the noise-free policy rougher than
  one trained with no smoothness term;
- where the term was lowered at all, it was lowered by keeping the noise out
  of the states the mean sees, not by a smoother mean;
- the levers left are giving the policy less noise to filter, and measuring
  the term on a rollout with no noise in it. Neither is run here;
- the December 16 advice stands: a smoothness term carried into the Isaac
  scene should be measured before the limit.

**What it does not show.** Everything under "What this cannot show" stands:
a toy with exact positions, five seeds, one weight and one measure, and one
way of reading the mean. All seven predictions were set from a pilot that had
already shown this pattern on two seeds, so this is a pattern confirmed on
five new seeds, not a surprise survived. It says nothing about SmoothVLA's
method or about a vision-language-action model.

### Note added December 26, after the result was committed

Three things in the text above need scoping, and one fact is added. No number
or verdict changes.

- **The result is about a reward term under this update rule.** The update
  moves the mean toward the commands that were sampled in the rollouts that
  scored above the others of the same scene. The mean at a state does not
  depend on the command sampled there. So among the rollouts of one scene, the
  mean-command jerk differs only through which states the noise led to. The
  update can favour noise that leads to states where the mean varies less. It
  never differentiates the term with respect to the mean. A smoothness term in
  the loss on the mean itself is a different design, and this study says
  nothing about it.
- **One of the two levers named above cannot work as a reward here.** A jerk
  term read on a rollout with no noise is one number for all eight rollouts of
  a scene. The return is success times one minus half the term, so inside a
  scene the term only rescales success, and the group-relative advantage
  divides the rescaling out. That arm would be the sparse arm.
  `test_a_term_shared_by_a_scenes_rollouts_cancels_in_the_advantage` checks
  this. The levers left are less noise for the policy to filter, and a
  smoothness term in the loss on the mean.
- **The reading is still untested.** The second bullet under "What follows"
  states it flatly ("it was lowered by keeping the noise out of the states the
  mean sees"). It is the hypothesis from "What has already been seen" and no
  more. The ratio quoted for it is weak support: it fell mostly because the
  noise-free jerk rose fivefold. The gap between the two numbers is 0.14 for
  this arm, against 0.15 for sparse, 0.17 for the starting policy and 0.24 for
  the before-limit arm.
- **With its noise, this arm has the lowest executed jerk of the three:**
  0.38, against 0.55 for the before-limit arm and 0.82 for sparse. Judged on
  that number alone it would look like the smoothest policy. It is the
  December 16 trap again: the executed command is smooth because it sits at
  the limit.
