# Jerk measured before the command limit, on the same toy — protocol, December 16, 2026

Registered **before** the run on the registered seeds. This is the follow-up
that the [jerk-reward study](EVAL_PROTOCOL_JERK_REWARD_2026-12-16.md#result--december-16-2026)
named and did not run. On December 16 the user asked for more
reinforcement-learning work. This needs no GPU.

## Why

The earlier study measured jerk on the command **as executed, after the
10 mm limit**. Its jerk arm got smooth mostly by two routes:

- **Asking for more than the limit.** That cuts its noise off. Its command was
  at the limit on four cycles in five.
- **Repeating its previous command.** That turns independent noise into a
  slow wander.

Without its noise, the jerk arm was rougher than the policy it started from.
A smoothness term that can be satisfied by hiding behind the limit is a poor
term to carry into the Isaac scene, so the next question is what happens when
it cannot hide.

## What changes

One thing: where the jerk term is measured.

| Arm | Return | Jerk measured on |
|---|---|---|
| `sparse` | 1 on success, else 0 | — |
| `jerk` | success × (1 − 0.5 × jerk term) | the command as executed, after the limit (as before) |
| `jerk_requested` | success × (1 − 0.5 × jerk term) | the command as requested, before the limit |

The jerk term is unchanged: the episode's mean length of the second
difference of the command, in units of the largest step, divided by 1.5 and
capped at 1. The requested command is the policy's mean plus its noise, before
the limit clips it. The environment still executes the clipped command, so the
task is the same. The action-rate arm is dropped. In the earlier study it tied
with the jerk arm, and it is not what this study asks about.

Everything else is the earlier study's code and settings, unchanged:

- the task, the demonstrator and the starting policy;
- the group-relative update and its settings;
- the 300 iterations of 64 scenes × 8 rollouts;
- the 2,000 held-out scenes and their evaluation noise;
- the weight 0.5 and the reference 1.5.

`tools/run_jerk_before_limit_study.py` calls the earlier tool's seed loop with
the three arms above. Within a seed the three arms start from the same weights
and draw the same training scenes and noise; only the reward differs.

**New seeds: 201 to 205.** The earlier study used 101 to 105. Pilots use
seeds below 100, and the tool refuses a registered seed of either study in a
pilot.

## Measures

The earlier measures, plus two:

- **Requested jerk:** the jerk measure on the command before the limit.
- **Overshoot:** the mean, over live cycles, of how far the largest axis of the
  requested command goes past the limit, in units of the largest step. Zero
  when the policy asks for no more than the limit.

"At the limit" and "repeats last command" are as before. Sampled and
mean-action evaluations are as before: sampled is the policy with its learned
noise, mean action is the same policy without it.

## What has already been seen

One pilot, on development seeds 3 and 4, with this code (job `076` of the CPU
worker, 5.7 minutes, not registered and never scored). Both seeds, in that
order:

| Policy | Success, sampled | Jerk, executed | Jerk, requested | At the limit | Overshoot | Repeats last command | Std | Jerk, mean action | Success, mean action |
|---|---|---|---|---|---|---|---|---|---|
| Starting policy | 85.7%, 84.7% | 1.11, 1.11 | 1.18, 1.17 | 21%, 20% | 0.04, 0.04 | 0.11, 0.11 | 0.30 | 0.022, 0.023 | 96.4%, 96.9% |
| `sparse` | 98.2%, 97.6% | 0.85, 0.83 | 0.97, 0.95 | 43%, 44% | 0.11, 0.12 | 0.21, 0.22 | 0.25 | 0.048, 0.050 | 99.2%, 98.9% |
| `jerk` (after the limit) | 95.0%, 93.6% | 0.40, 0.38 | 0.75, 0.77 | 76%, 78% | 0.59, 0.64 | 0.67, 0.66 | 0.21 | 0.126, 0.122 | 96.1%, 97.3% |
| `jerk_requested` | 91.8%, 92.9% | 0.55, 0.54 | 0.64, 0.64 | 40%, 44% | 0.09, 0.10 | 0.59, 0.60 | 0.21 | 0.063, 0.068 | 97.9%, 98.5% |

What the pilot suggests:

- **The saturation route closes.** Measured before the limit, the arm is at
  the limit about as often as the sparse arm, and asks for little more than
  the limit.
- **The repeating route stays.** Its mean still follows its previous command
  almost as much as the after-limit arm's does.
- **Without noise it is half as rough as the after-limit arm.** It is still
  rougher than the sparse arm.
- **The command it executes is rougher than the after-limit arm's,** because
  the limit no longer hides its noise.
- **It costs more success** than the after-limit arm did on these seeds.

The pilot ran from the working tree after commit `9fc56de`, with the measures
and the arm as committed with this protocol. The predictions below are its
pattern, stated before five new seeds test it.

## Pre-registered predictions

Scored by `tools/score_jerk_before_limit_study.py`, committed with this
protocol. "Before-limit arm" is `jerk_requested`; "after-limit arm" is `jerk`.

- **K0 — the registered run, with a usable starting policy.** The file comes
  from a clean clone at the commit the scorer runs from, with the registered
  seeds, arms and settings. The starting policy succeeds in 60% to 95% of
  held-out scenes in every seed. Otherwise K1 to K6 are not judged.
- **K1 — measured before the limit, the command stops saturating.** In every
  seed the before-limit arm's at-the-limit share is within 0.10 of the sparse
  arm's and at least 0.25 below the after-limit arm's.
- **K2 — the requested command gets smoother.** In every seed the before-limit
  arm's requested jerk is at most 0.75 of the sparse arm's and below the
  after-limit arm's.
- **K3 — it still repeats its previous command.** In every seed the
  before-limit arm's mean repeats at least 0.4 of its previous command.
- **K4 — without noise it lies between the two.** In every seed the
  before-limit arm's mean-action jerk is above the sparse arm's and below the
  after-limit arm's.
- **K5 — it costs success.** Averaged over seeds, the before-limit arm's
  sampled success is 2 to 9 points below the sparse arm's. *Refuted* below 2,
  which would be smoothness almost for free, or above 9.
- **K6 — the executed command is rougher than the after-limit arm's.** In every
  seed the before-limit arm's executed jerk (sampled) is above the after-limit
  arm's.

Reported without a prediction:

- the mean-action success;
- the contact and time-out shares;
- the learned standard deviation;
- the overshoot;
- the after-limit arm's numbers beside the earlier study's.

## What follows from the result

- **If K1 and K4 hold:** measuring before the limit removes one way to satisfy
  the term without being smooth, and halves the damage to the noise-free
  policy. It does not remove the damage.
- **If K3 also holds:** the remaining route is the policy filtering its own
  noise. A term computed on sampled actions rewards that filtering, and the
  mean that a robot would run does not need it. The next lever, not run here,
  is to measure the term on the mean action, or to give the policy less noise
  to filter.
- **If K1 is refuted:** the saturation route survives measurement before the
  limit, and the columns say how.
- **Nothing here changes the Isaac scene.** No term is added to the simulated
  arm's controller.

## What this cannot show

Everything under "What this cannot show" in the earlier protocol stands:

- a toy with exact positions and no dynamics;
- roughness that is the policy's own Gaussian noise;
- one weight, one reference, one training length, one measure;
- five seeds;
- not reinforcement learning in Isaac;
- nothing about a vision-language-action model or about SmoothVLA's method.

The pilot chose the predictions. It did not change a setting.

## Cost

No GPU. One CPU job, about three minutes a seed: the pilot took 5.7 minutes
for two seeds.
