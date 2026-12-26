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
