# Protocol: how long a stop takes when nothing waits (December 28, 2026)

Roadmap P3.4, the part without a simulator. Registered before any scored run. CPU only.

## The question

In every recorded run the simulator waits for each answer, so a late message costs nothing and a delay in milliseconds
means nothing. A robot does not wait. **Somebody presses stop: how many milliseconds until the arm is at rest, and what
do late, uneven and lost messages do to that?**

There is a reason to look closely. The gate has no message that says "stop". It sends the arm a pose, the one in the
sensor bundle it is judging (`command = pose_message;  // hold where the arm is`). That is where the arm is only if the
bundle is fresh. And the gate notices a press only when the next bundle is complete.

## What is compared

- **gate**: as it is. A stop reaches the arm as a pose from the gate.
- **arm**: the arm's controller has a new switch, `stop_at_the_arm`, off by default. It then hears the operator's hold and
  the gate's decision itself, and holds where the arm is in that control update. It stays held, as after a missed
  deadline.

## The bench

[`rehearse_real_time.py`](../tools/rehearse_real_time.py) on top of the [arm-side bench](EVAL_PROTOCOL_ARM_SIDE_2026-12-28.md):
the C++ gate and `ros2_control` as real processes, a made-up cut, an arm in memory without mass, updated 100 times a
second. A new bundle of six messages goes out every 0.1 s. New is a network in front of the gate: each message has its
own delay and may be lost. The button's message is as late as the others and is never lost.

| Level | Delay | Plus an even draw up to | Lost |
|---|---|---|---|
| `clean` | 0 | 0 | 0 |
| `delay_50`, `_100`, `_200` | 50, 100, 200 ms | 0 | 0 |
| `jitter_50`, `_100`, `_200` | 0 | 50, 100, 200 ms | 0 |
| `loss_0.1`, `_1`, `_5` | 0 | 0 | 0.1%, 1%, 5% |
| `mixed` | 50 ms | 50 ms | 0.1% |

The levels are round numbers, not measurements of a network. At each level and for both ways: 20 runs with a **press**
at a random moment on the way (between 2 and 9 cm), and 20 **undisturbed** runs. Seeds 20261228 to 20261247. 880 runs in
one job, `hpc/slurm/real_time_rehearsal.sbatch`, eight at a time on 32 cores.

## What is measured

From the arm's own log. **Time to rest**: from the press to the last update in which the arm moved more than 0.01 mm. The
arm is watched for 3 s and has to be at rest for the last one, or it did not stop. Also how far it was from the place of
the press, and the length of its way. For undisturbed runs: did it cut and come back, and if not, who stopped it. A run
that was stopped before the press has no time to rest; it is counted and named.

## Statements

| | Statement | In the trials (2 or 3 a cell) |
|---|---|---|
| T1 | `gate`, clean: the median is at most 200 ms and the longest at most 300 ms | 103, 121, 153 |
| T2 | `gate`, 200 ms late: the median is at least three times the delay, 600 ms | 973, 1001, 1073 |
| T3 | `arm`, at every level without loss: no stop takes longer than the longest possible delay plus 30 ms | at most 11 ms more |
| T4 | `arm`: every pressed run comes to rest, and its way is at most 0.1 mm longer than its distance: it never goes back | all |
| T5 | At 1% loss at most half of the undisturbed `gate` runs finish. Without loss all of them do | 0 of 3, all |
| T6 | `arm`: without loss all undisturbed runs finish, so the switch stops nothing by itself | 3 of 3 |

Reported for every level and both ways: median, 95th percentile and longest time to rest, and which rule stopped the
undisturbed runs. A process that does not start counts as an error, is reported and is not repeated.

**If T1 to T4 and T6 hold**, the switch is what I would recommend for anything that moves. It stays off by default until
the user decides, because it changes who may stop the arm. **T5 is a finding about the design either way**: the gate
judges bundles in order and waits 0.25 s for a missing message, which is the arm's own deadline.

## What this cannot show

- **How far a real arm travels.** This one has no mass, so it stops in one update when told where it is.
- **A real-time bound.** It is a normal Linux computer shared with others. The numbers are measured.
- **A real network.** Losses here are independent. Real ones come in bursts, and ROS 2 repeats lost messages on the
  reliable topics used here, which turns a loss into a delay.
- **The simulator.** The loop with rendered pictures on a wall clock needs a GPU and is not part of this page.
- **A certified stop.** The button is a message like any other. An emergency stop of a robot cuts the power.

# Result — December 28, 2026

**All six statements hold.** 880 runs, no errors, one job (`22569712`, on `cn-r-4`, CPU only) from a clean clone of
`b295bf4`, the commit that registered this page ([evidence](evidence/real_time_2026-12-28.json)).

| | Measured | |
|---|---|---|
| T1 | `gate`, clean: median 131 ms, longest 178 ms | holds |
| T2 | `gate`, 200 ms late: median 1,035 ms, five times the delay | holds |
| T3 | `arm`: at most 11.4 ms more than the longest possible delay, at every level without loss | holds |
| T4 | `arm`: all 183 pressed runs came to rest, and no way was longer than its distance | holds |
| T5 | At 1% loss 1 of 20 undisturbed `gate` runs finished. Without loss 140 of 140 | holds |
| T6 | `arm`: without loss 140 of 140 undisturbed runs finished | holds |

**Time from the press to rest**, in milliseconds, 20 runs a cell unless a run was stopped before the press:

| Messages | Through the gate: median | longest | Stop at the arm: median | longest |
|---|---:|---:|---:|---:|
| on time | 131 | 178 | 5 | 10 |
| 50 ms late | 336 | 370 | 59 | 61 |
| 100 ms late | 452 | 521 | 108 | 111 |
| 200 ms late | 1,035 | 1,071 | 208 | 211 |
| up to 50 ms late, by chance | 292 | 338 | 29 | 58 |
| up to 100 ms late, by chance | 413 | 530 | 36 | 100 |
| up to 200 ms late, by chance | 805 | 963 | 106 | 200 |

**Why the gate's way takes so long.** It has no word for "stop". Its hold is a pose: the one in the bundle it has just
judged. When bundles are late, that is where the arm was some time ago, so the arm drives back to it, is seen there late,
and is sent somewhere else again. At 200 ms the arm went up to 4.3 mm back over its own way. With the switch on, the arm
stops where it stands and takes no more commands, so only the button's own delay is left.

**Losing messages is worse than getting them late.** One message in a thousand lost ended 9 of 20 undisturbed runs. At one
in a hundred 19 of 20 ended, and at one in twenty all of them. Nearly every time it was the arm's own deadline: the gate
waits up to 0.25 s for the missing message, and the arm waits exactly as long for the gate. Each of the two limits is
sensible alone, and together they leave no room. The switch changes nothing here: the same runs ended with it on and off.

**What follows**

- By the rule written above, `stop_at_the_arm` is what I would recommend for anything that moves. It stays off until the
  user decides.
- The next thing to build is a gate that passes over a bundle with a hole when a newer whole one is there. It needs a
  protocol of its own, because it changes when the gate speaks.

The limits listed under "What this cannot show" stand. The arm here has no mass, so the times are what the messages cost,
without the way a real arm needs to brake.

### Added on December 29: the switch is now on

The user decided for `stop_at_the_arm`, and it is on in the controller's settings and in its code. The rehearsals name the
switch in both directions now, so the runs called "through the gate" above still go through the gate when they are repeated.

Nothing else was to change, so all ten scenarios of the [arm-side protocol](EVAL_PROTOCOL_ARM_SIDE_2026-12-28.md) ran again
with the new default, three times each, with other seeds: **30 of 30 end as they should**
([runs](evidence/stop_at_the_arm_default_2026-12-29.json)). That is a check of a changed default, not a new result.
