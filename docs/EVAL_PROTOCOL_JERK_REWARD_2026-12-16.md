# A jerk term in a sparse success reward, on a fast cut-approach task — protocol, December 16, 2026

Registered **before** the run on the registered seeds. On December 16, 2026
the user asked to "test out SmoothVLA" and to do more reinforcement-learning
work, and chose this order: a branch finder first, then a SmoothVLA-style
jerk-reward comparison on a small policy in a fast environment without a
renderer, on a CPU.

## What is borrowed, and what is not

[SmoothVLA](https://arxiv.org/abs/2603.13925) (March 2026) fine-tunes a
vision-language-action model with reinforcement learning. Its abstract states
this much: supervised fine-tuning is limited by its demonstrations;
reinforcement learning explores better but "often induces erratic, jittery
trajectories"; the method's reward combines a binary sparse task reward with a
continuous dense term derived from trajectory jerk, computed from the policy's
own rollouts; the optimiser is Group Relative Policy Optimization; and on the
LIBERO benchmark it reports 13.8% better smoothness than standard
reinforcement learning. I read the abstract, not the full paper, and found no
released code. Nothing here reproduces that system and none of its numbers
are used.

**Borrowed:** the shape of the experiment. Fine-tune a policy on sparse
success combined with a jerk term; compare with fine-tuning on sparse success
alone; use a group-relative advantage with no value network.

**Not borrowed:** everything else. There is no vision-language-action model, no
language, no image, no robot arm and no benchmark suite. The policy is an MLP
of about 5,000 weights. Starting from a clone of a scripted demonstrator, the
way the two rewards are combined, the jerk measure and every number below are
this project's choices. This says how a jerk term behaves on this toy. It is
not evidence about the paper's method.

## The task

`isaaclab_pruning.policies.cut_approach_env`: a tool point, a cut point at the
origin, and one branch lying across the straight line between them. It keeps
three things from the Isaac scene: success means stopping within the gate's
8 mm mouth tolerance, touching wood ends the episode as a failure, and the
command is a Cartesian step limited to 10 mm on each axis. A command that asks
for more gets the limit. Episodes last at most 60 control cycles. Positions
are exact. There is no arm, camera, jaw or cut.

The observation has 13 numbers: the way to the cut point, the way to the
nearest point of the branch, the branch's direction, the previous command as
executed, and the time left.

## The policies

- **Scripted demonstrator.** A potential field that heads for the cut point
  and slides round the branch. It reads the same observation.
- **Starting policy.** The MLP's mean is fitted to the demonstrator on 2,048
  scenes, with noise added to the executed command so the data covers states
  off the demonstrator's path. It then acts with Gaussian noise of standard
  deviation 0.3 of the largest step on each axis.
- **Three fine-tuned copies** of the starting policy, one per reward, 300
  iterations each. Each iteration rolls 64 scenes out 8 times. A rollout's
  advantage is its return relative to the other seven rollouts of the same
  scene; the update is the clipped policy-gradient step with a penalty on
  drifting from the policy that collected the data. The standard deviation is
  learned, one value per axis.

Within a seed the three copies start from the same weights and draw the same
training scenes and the same noise. Only the reward differs.

## The rewards

For one finished episode:

| Arm | Return |
|---|---|
| `sparse` | 1 on success, else 0 |
| `jerk` | success × (1 − 0.5 × jerk term) |
| `action_rate` | success × (1 − 0.5 × action-rate term) |

Positions are the running sum of the commanded steps, so the third difference
of position, jerk per cycle cubed, is the second difference of the command.
The **jerk term** is the episode's mean length of that second difference, in
units of the largest step, divided by 1.5 and capped at 1. The **action-rate
term** is the same with the first difference, divided by 1.0. Both are measured
on the command **as executed, after the limit**. The action-rate arm is the
usual smoothness penalty in robot RL and is there for comparison.

The weight 0.5 and the two references were set before any training and were
not tuned.

## Two evaluations, and which one a robot would run

Every policy is run on the same 2,000 held-out scenes, drawn from a seed no
training stream uses.

- **Sampled:** the policy with its learned noise, the way it acts during
  training. The reward is computed on this behaviour, so J1 to J5 use it.
- **Mean action:** the same policy without noise. A Gaussian policy is
  normally deployed this way. J6 uses it.

In this toy the starting policy's roughness **is** its noise. Without noise it
is already smoother than the demonstrator (jerk 0.02 against 0.05 in the
pilot), so on the mean-action evaluation there is nothing for a jerk term to
remove. The sampled evaluation is the one that resembles a policy that samples
its actions when it runs.

Five seeds: 101 to 105. A seed fixes the demonstrations, the starting policy
and the training scenes.

## What has already been seen

Pilots on development seeds 1 and 2, with this code and its earlier versions.
Seeds below 100 are reserved for pilots and the tool refuses a registered seed
in one.

- **Settings came from the pilots.** A first demonstrator kept too little
  margin and its clone hit the branch in most scenes (10% success with the
  mean action). The demonstrator's margin and the number of fitting steps were
  raised until the clone succeeded in 98% with the mean action. The
  fine-tuning settings and the reward weights were not changed.
- **Seeds 1 and 2, 300 iterations.** Both seeds, in that order:

  | Policy | Success, sampled | Jerk, sampled | Std | At the limit | Repeats last command | Jerk, mean action |
  |---|---|---|---|---|---|---|
  | Demonstrator, no noise | 100% | 0.05 | — | 0% | 0.00 | 0.05 |
  | Starting policy | 87.3%, 87.5% | 1.11, 1.11 | 0.30 | 22%, 21% | 0.11, 0.11 | 0.023, 0.023 |
  | `sparse` | 97.7%, 98.9% | 0.88, 0.80 | 0.26, 0.25 | 47%, 57% | 0.16, 0.24 | 0.049, 0.059 |
  | `jerk` | 94.1%, 94.6% | 0.37, 0.36 | 0.21, 0.21 | 80%, 81% | 0.64, 0.70 | 0.123, 0.128 |
  | `action_rate` | 91.3%, 92.9% | 0.38, 0.36 | 0.21, 0.21 | 80%, 83% | 0.59, 0.58 | 0.097, 0.103 |

  "At the limit" is the share of control cycles whose executed command is at
  the 10 mm limit on some axis. "Repeats last command" is how much the
  policy's mean moves when its previous command moves by one unit, on the same
  axis: 0 ignores it, 1 repeats it.

- **How the jerk arm got smooth.** Its noise fell by a third (0.30 to 0.21)
  and its jerk by two thirds. Independent noise of 0.21 on each axis would
  give a jerk of about 0.82; the arm measured 0.37. The two new columns say
  where the rest went. The policy asks for more than the limit on four cycles
  in five, which cuts its noise off at the limit. And its mean follows its own
  previous command, which turns independent noise into a slow wander.
- **Without noise the jerk arm is rougher.** Its mean-action jerk is five
  times the starting policy's and more than twice the sparse arm's.

The predictions below are these two seeds' pattern, stated before five new
seeds test it. They are a replication test, not a discovery. The two measures
behind J5 were added after the first two pilots, because the smoothness was
not explained by the noise; the registered run is the first to test them on
seeds that did not suggest them.

## Pre-registered predictions

Scored by `tools/score_jerk_reward_study.py`, committed with this protocol.

- **J0 — the registered run, with a usable starting policy.** The file comes
  from a clean clone at the commit the scorer runs from, with the registered
  seeds and settings and every arm present, and the starting policy succeeds in
  60% to 95% of held-out scenes in every seed. Outside that range there is no
  room to improve or no room to get worse, and J1 to J6 are not judged.
- **J1 — fine-tuning on sparse success raises success.** In every seed the
  `sparse` arm succeeds at least 5 points more often than the starting policy.
- **J2 — the jerk term makes the sampled policy smoother.** In every seed the
  `jerk` arm's jerk is at most 0.6 of the `sparse` arm's.
- **J3 — and it costs success.** Averaged over seeds, the `jerk` arm's success
  is 1 to 6 points below the `sparse` arm's. *Refuted* below 1 point, which
  would be smoothness at no cost, or above 6.
- **J4 — the jerk term keeps more success than the action-rate term.** The
  `jerk` arm's success is above the `action_rate` arm's in at least 4 of the 5
  seeds.
- **J5 — the smoothness comes from the limit and from repeating the
  command.** In every seed the `jerk` arm's command is at the limit on at
  least 65% of cycles, and its mean repeats at least 0.4 of its previous
  command. *Refuted* if either fails in any seed.
- **J6 — without its noise the jerk arm is rougher, not smoother.** In every
  seed the `jerk` arm's mean-action jerk is above the starting policy's and
  above the `sparse` arm's.

Reported without a prediction: contact and time-out shares, steps to success,
the learned standard deviation, each policy's jerk as a share of what
independent noise of its standard deviation would give, the mean-action
success, and the demonstrator on the same scenes.

## What follows from the result

- If J2, J5 and J6 hold, the lesson is about the reward, not about
  smoothness: the term was satisfied by saturating the command and filtering
  the policy's own noise, and the noise-free policy got rougher. A jerk term
  in the Isaac scene would need its measure taken before the limit, or a limit
  the policy cannot hide behind, and its weight chosen against a stated
  success floor.
- If J5 is refuted, the smoothness has another source and the columns above
  say which.
- The natural next experiment, not run here, measures jerk on the command
  before the limit.
- Nothing here licenses a claim about a vision-language-action model.

## What this cannot show

- **It is a toy.** Exact positions, no perception, no dynamics, no arm. A
  smooth command here is not a smooth joint trajectory.
- **The roughness is the policy's own Gaussian noise.** In a
  vision-language-action model roughness can also come from how actions are
  represented and decoded. This task has none of that.
- **One weight, one reference, one training length, one measure of jerk.** No
  sweep. A different weight or a squared measure would move the trade.
- **Five seeds.** Enough to see a pattern repeat, not to estimate a rate.
- **Not reinforcement learning in Isaac.** The Isaac environment is single and
  rendered, and no trainer is installed there.

## Cost

No GPU. One CPU job, about three minutes a seed.

## Result — December 16, 2026

Registered at `ce33ac0`; CI was green there. CPU job `22431035` (dgxh-1, 4
CPUs, 16 min 35 s) ran seeds 101 to 105 and the registered scorer from a clean
clone of `ce33ac0`, which the verdict file confirms. Both files are copied
unchanged: [study](evidence/jerk_reward_study_2026-12-16.json) (sha256
`66bc69e0…`) and [verdicts](evidence/jerk_reward_verdicts_2026-12-16.json)
(sha256 `2047790e…`).

| Prediction | Verdict | By seed (101 to 105) |
|---|---|---|
| J0 — the registered run, starting policy in 60% to 95% | **supported** | starting success 89.6%, 85.2%, 86.4%, 86.4%, 89.2% |
| J1 — sparse fine-tuning gains at least 5 points | **supported** | +9.4, +13.5, +12.5, +12.0, +10.2 points |
| J2 — jerk arm's jerk at most 0.6 of the sparse arm's | **supported** | 0.42, 0.46, 0.42, 0.46, 0.44 |
| J3 — the jerk arm costs 1 to 6 points of success on average | **supported** | 4.6, 3.7, 5.8, 2.9, 7.0 points; mean **4.8** |
| J4 — the jerk arm beats the action-rate arm in at least 4 of 5 seeds | **refuted** | −1.2, +1.0, +1.7, +0.6, −0.2 points: ahead in 3 of 5 |
| J5 — at the limit on at least 65% of cycles, repeat at least 0.4 | **supported** | at the limit 82%, 80%, 83%, 78%, 80%; repeat 0.67, 0.66, 0.65, 0.70, 0.71 |
| J6 — without noise the jerk arm is rougher than the start and than sparse | **supported** | mean-action jerk 0.13, 0.12, 0.13, 0.13, 0.13 against start 0.02 and sparse 0.05 to 0.06 |

Means over the five seeds, sampled evaluation unless marked:

| Policy | Success | Jerk | Std | At the limit | Repeats last command | Jerk, mean action | Success, mean action |
|---|---|---|---|---|---|---|---|
| Demonstrator, no noise | 100% | 0.05 | — | 0% | 0.00 | 0.05 | 100% |
| Starting policy | 87.4% | 1.11 | 0.30 | 22% | 0.11 | 0.024 | 97.6% |
| `sparse` | 98.9% | 0.83 | 0.26 | 51% | 0.22 | 0.055 | 99.0% |
| `jerk` | 94.1% | 0.36 | 0.21 | 81% | 0.68 | 0.128 | 96.8% |
| `action_rate` | 93.7% | 0.38 | 0.21 | 81% | 0.57 | 0.098 | 97.6% |

**What it says.**

- **The pilot pattern repeated on five new seeds**, except J4. A jerk term
  made the sampled policy less than half as jerky as sparse fine-tuning, at a
  cost of about five points of success.
- **It got there by the two routes J5 names.** The jerk arm's command was at
  the limit on four cycles in five, and its mean repeated about two thirds of
  its previous command. Its measured jerk was 44% of what independent noise
  of its own standard deviation would give; the sparse arm's was 83%.
- **Without its noise it was rougher.** The jerk arm's mean-action jerk was
  about five times the starting policy's and more than twice the sparse arm's,
  and its mean-action success was the lowest of the three fine-tuned arms. The
  term was satisfied on the behaviour it was measured on, and the noise-free
  behaviour got worse on the same measure.
- **J4 is refuted: jerk and action rate were indistinguishable on success.**
  The jerk arm was ahead in 3 of 5 seeds, by 0.4 points on average. Both
  smoothness arms reached the same jerk by the same two routes. In this toy a
  jerk term behaved like any smoothness penalty on the executed command; the
  pilot's two-seed lead was noise.

**What follows.** As registered: a smoothness term measured after the command
limit is partly satisfied by saturating the command. Any such term in the
Isaac scene would need to be measured before the limit, and its weight chosen
against a stated success floor. The next experiment, not run, measures jerk on
the command before the limit and evaluates the policy without noise.

**What it does not show.** Everything under "What this cannot show" stands: a
toy with exact positions, five seeds, one weight, one measure. It says nothing
about SmoothVLA's method or about a vision-language-action model.

