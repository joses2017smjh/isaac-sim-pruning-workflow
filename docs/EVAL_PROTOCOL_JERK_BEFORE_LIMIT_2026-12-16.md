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

## Result — December 16, 2026

Registered at `5fdda9b`. The run started at 18:20, while CI on that commit
was still running; CI then passed on all three workflows. CPU job `22433840` (dgxh-1, 4 CPUs, 16 min 51 s) ran seeds 201 to 205
and the registered scorer from a clean clone of `5fdda9b`, and the verdict
file confirms the revision and a clean tree. Both files are copied unchanged:
[study](evidence/jerk_before_limit_study_2026-12-16.json) (sha256
`e1784777…`) and [verdicts](evidence/jerk_before_limit_verdicts_2026-12-16.json)
(`65ccc0b0…`).

| Prediction | Verdict | By seed (201 to 205) |
|---|---|---|
| K0 — the registered run, starting policy in 60% to 95% | **supported** | 83.8%, 85.5%, 85.3%, 85.2%, 88.3% |
| K1 — at the limit within 0.10 of sparse, and at least 0.25 below the after-limit arm | **refuted** | below the after-limit arm by 0.41, 0.40, 0.41, 0.43, 0.44; but **below** sparse by 0.16, 0.08, 0.12, 0.05, 0.14 |
| K2 — requested jerk at most 0.75 of sparse's, and below the after-limit arm's | **supported** | 0.68, 0.66, 0.67, 0.66, 0.64 of sparse's; below the after-limit arm in all five |
| K3 — still repeats at least 0.4 of its previous command | **supported** | 0.58, 0.58, 0.57, 0.58, 0.59 |
| K4 — mean-action jerk above sparse's and below the after-limit arm's | **supported** | 0.062, 0.061, 0.066, 0.064, 0.061, against sparse 0.051 to 0.060 and after-limit 0.121 to 0.130 |
| K5 — mean sampled success 2 to 9 points below sparse | **supported** | 4.9, 5.6, 3.0, 5.5, 7.2 points; mean **5.2** |
| K6 — executed jerk above the after-limit arm's | **supported** | 0.55 to 0.56, against 0.34 to 0.37 |

Means over the five seeds, sampled evaluation unless marked:

| Policy | Success | Jerk, executed | Jerk, requested | At the limit | Overshoot | Repeats last command | Std | Jerk, mean action | Success, mean action |
|---|---|---|---|---|---|---|---|---|---|
| Starting policy | 85.6% | 1.11 | 1.18 | 21% | 0.04 | 0.11 | 0.30 | 0.023 | 96.8% |
| `sparse` | 98.7% | 0.83 | 0.97 | 50% | 0.15 | 0.21 | 0.25 | 0.055 | 99.2% |
| `jerk` (after the limit) | 93.8% | 0.36 | 0.78 | 81% | 0.76 | 0.67 | 0.21 | 0.126 | 97.1% |
| `jerk_requested` | 93.4% | 0.56 | 0.64 | 39% | 0.09 | 0.58 | 0.21 | 0.063 | 98.4% |

**What it says.**

- **K1 is refuted in the direction of the hypothesis, not against it.**
  Measured before the limit, the arm was at the limit on 39% of cycles. That
  is below the sparse arm (50%) and far below the after-limit arm (81%), and
  it asked for little beyond the limit (overshoot 0.09, against 0.76). It
  still saturated more than the starting policy (21%), as sparse fine-tuning
  did. K1 wanted it within 0.10 of sparse; it was below that band. The band
  was too narrow on these seeds, where the sparse arm moved between 45% and
  57%. The verdict stands as registered.
- **Without its noise, the policy is nearly as smooth as the sparse arm.** Its
  mean-action jerk was 0.063, against 0.055 for sparse and 0.126 for the
  after-limit arm. Of the after-limit arm's rise over sparse (0.071), about
  0.008 remains. Its mean-action
  success was higher than the after-limit arm's in all five seeds (98.4%
  against 97.1% on average). This is reported without a prediction.
- **It costs the same success as the after-limit arm.** 93.4% against 93.8%,
  sampled, both about five points below sparse.
- **The repeating route stays.** Its mean still follows 0.58 of its previous
  command, almost as much as the after-limit arm's 0.67. The executed command
  is rougher than the after-limit arm's, because the limit no longer hides its
  noise.

**What follows.** The registered consequences were written for K1 and K4
holding. K1 is refuted, so they do not apply as written. What the numbers
show, outside the predictions:

- measuring before the limit took away the extra saturation: the arm sat at
  the limit less often than sparse fine-tuning, though more often than the
  starting policy;
- it removed most of the damage to the noise-free policy;
- K3 held, so the policy still filters its own noise, and a term computed on
  sampled actions still rewards that.

The next lever, not run here, is to measure the term on the mean action, or to
give the policy less noise to filter. Any smoothness term carried into the
Isaac scene should be measured before the limit.

**What it does not show.** Everything under "What this cannot show" stands:
a toy with exact positions, five seeds, one weight and one measure. It says
nothing about SmoothVLA's method or about a vision-language-action model.

*Correction, December 16, 19:30.* The first version of this section said the
arm "stopped saturating" and that the saturation route "closed". It still sat
at the limit on 39% of cycles, nearly twice the starting policy's 21%. The
section now gives both comparators. A garbled phrase about the noise-free
jerk was replaced with the arithmetic. No number or verdict changed.

*Added December 26.* The lever named above, the term measured on the mean
action, has been run on five new seeds. It is not the fix: the command went
back to the limit (78% of cycles) and the noise-free policy came out rougher
than with no smoothness term.
[Result](EVAL_PROTOCOL_JERK_MEAN_ACTION_2026-12-26.md#result--december-26-2026).
