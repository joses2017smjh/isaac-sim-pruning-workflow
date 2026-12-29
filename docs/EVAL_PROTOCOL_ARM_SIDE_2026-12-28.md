# Protocol: what the arm does when the gate is late, dead or not there yet

Registered December 28, 2026, before any scored run. Milestone P3.3. CPU only: no simulator,
no robot.

## The question

The safety gate decides whether the arm may move. Until now the simulator's own wait of 30 s
decided what happens when the gate says nothing ([December 26](ROS2_SIL.md#december-26-what-the-arm-side-does-when-the-gate-dies)).
A real arm needs that on its own side, and quickly. Two things are tested:

1. **Kill the gate in a run.** Does the arm hold within a stated number of control updates?
2. **Start things in the wrong order.** Does anything move?

## What is built

- **The arm's side** (`ros2/pruning_arm_control`): a `ros2_control` controller, updated 100
  times a second. It is the only sender to the arm and has three states. *Waiting*: no
  command yet, stay at the start. *Following*: pass the gate's newest command on. *Held*: stay
  where the arm was when the hold began, whatever arrives later, until the controller is
  started again.
- **The deadline** is 0.25 s after the last usable command. The gate answers every 0.1 s, so
  two answers may be missed. A command that answers a measurement older than 0.35 s does not
  count. A broken command, or one that goes back in time, holds at once.
- **A managed gate** (`managed_safety_gate_node`): the same gate, silent until it has been
  configured and activated. Once stopped it cannot be activated again, because a new gate
  would not know the holds of the old one.
- **The arm** is a pose in memory that moves towards its target at up to 0.1 m/s. It has no
  mass, so it never coasts.

The gate's own rules and its usual process are not changed.

## The runs

`tools/rehearse_arm_side.py` plays the sensors and the pruning controller of one made-up cut,
in real time: 12 cm ahead, close the jaw, go back. Every process is a real one. Each scenario
runs **10** times with seeds 20261228 to 20261237, which set where in the run the event comes.

| Scenario | What happens | Registered condition, in every run |
|---|---|---|
| `complete` | Nothing goes wrong, managed gate | The cut is made and the arm is back. No hold |
| `kill_approach` | SIGKILL to the gate on the way | Held, in time, for the deadline |
| `kill_closing` | SIGKILL while the jaw closes | The same, and the jaw stays as it was |
| `freeze` | The gate is stopped for 1 s and goes on | The same. It stays held afterwards |
| `restart` | Killed, then a new gate that passes everything | The same, though the new gate passes at least 10 cycles |
| `gate_stopped` | The managed gate is deactivated | The same. A second activation is refused |
| `broken_command` | A second sender sends a pose that is not a number | Held for that reason |
| `gate_late` | No gate, then unconfigured, then inactive, then active | Nothing moves and nothing is passed before the activation. After it the arm moves |
| `controller_late` | The gate passes before the arm's controller runs | Nothing moves before. The first command obeyed is newer than the start |
| `restart_without_the_deadline` | The control: `restart` with a deadline of 1000 s | The arm moves at least 1 cm after the restart |

- **In time**: at most **30** control updates and at most **0.30 s** after the last command.
  25 or 26 are expected; the rest is for a shared computer.
- **Held**: the state stays held for as long as it is watched, at least 1 s, and the arm moves
  less than 0.001 mm and the jaw less than 0.000001 of its way.
- **Nothing moves**: less than 0.001 mm.

The run is one CPU job, `hpc/slurm/arm_side_rehearsal.sbatch`, from a clean clone of the
commit that holds this page, with four scenarios side by side on 16 cores.

**Supported** if every condition holds in all 100 runs. One failure is reported as a failure.
A run that breaks for another reason, such as a process that does not start, counts as failed
and is not repeated.

In addition, the managed gate has to give every recorded verdict of the 16 gate bags, after its
activation, as the usual process does.

## What I have seen already

While building this I ran each scenario once with seed 7, which is not one of the ten. All
conditions held, with holds after 25 or 26 updates. Two trials failed to start on the login
node, which limits a user's threads. That is why the scored run gets a compute node. The 16
bags gave every recorded verdict with the managed gate.

## What I expect

- Holds after 26 updates at the median, and none above 28.
- All ten controls move. The control matters because the arm is told *where* to go and not how
  fast: without any deadline it also stops, at the last target. The deadline changes three
  things: it stops the arm on the way, it stops the jaw, and a new gate cannot move it again.
- `freeze` is the scenario most likely to surprise: the gate wakes up and answers the
  measurements it slept through.

## What this will not show

- **How far a real arm travels after a stop.** The arm in memory has no mass. The simulator
  run of December 26 measured 2.13 mm, and a robot has its own number.
- **A real-time guarantee.** It is a normal Linux computer, shared with others. The numbers are
  measured, not bounded.
- **A driver.** The tool's pose is commanded directly. A UR5e takes joint commands, so inverse
  kinematics or a Cartesian controller has to stand in between, and would need its own checks.
- **A run in Isaac Sim.** Its loop waits for each answer, so its clock stands still while the
  gate is silent, and a deadline in seconds means nothing there.

# Addendum — December 28, 2026, evening: before any scored run

Two things happened after this page was committed (`2014a94`). No scored run has started yet.

**The first job stopped before any run.** Job `22566676` built the packages and passed the 9
unit tests. It then stopped at the gate bags, after 1 min 41 s, because ROS could not make its
log folder: Apptainer had ignored the home folder that my job script set. None of the 100 runs
started, and no bag was compared.

The rule above says that a run that breaks counts as failed and is not repeated. I wrote it for
the 100 runs and did not think of a job that stops before the first of them. I read it as not
applying here, because there is no result that a second job could replace. Anyone who reads it
more strictly should count this protocol as failed at the first try.

**A trial then showed that `restart` could pass for the wrong reason.** To test the repaired
script I ran all ten scenarios once more with the trial seed 7. Nine were as registered. The
control was not: without the deadline the arm moved 5.5 mm, and 10 mm are asked for.

A new gate first answers the measurements that waited for it, all at once. Often the arm's
controller has not found the new gate's topic by then. In six trials with the seeds 7 to 12,
the gate had passed 15 cycles and the arm had obeyed between 0 and 5 of them. So with the
deadline on, "the arm stayed held although the new gate passed 10 cycles" could be true with no
command ever reaching the arm.

| | As registered | Now |
|---|---|---|
| `restart` and its control, how long | until the new gate passed 15 cycles | 3 s longer |
| `restart` | held, in time, the new gate passed 10 | also: the arm obeys none of the new gate's commands |
| the control | the arm moves at least 1 cm | also: the arm obeys at least 10 of them |

No limit is looser, and the seeds are the same. The gate and the arm's side are as they were. The
job script now sets the home folder and can be tried with other seeds.

**What I have seen with these changes.** The whole script ran once with the trial seeds 7, 8 and 9,
in job `22566853`: 30 of 30 runs as registered. In the three controls the arm obeyed 32 to 36 of the
new gate's commands and moved 62 to 76 mm. So I now expect the scored run to hold in full.

**Once the next job has started, whatever happens to it is the result.**

# Result — December 28, 2026

**Supported: all 100 runs were as registered**, and the managed gate gave every recorded
verdict of the 16 bags, 586 cycles
([evidence](evidence/arm_side_rehearsal_2026-12-28.json)). One job, `22566935`, on `cn-e06`,
from a clean clone of `0ce8ae9`. It started after the addendum above was pushed.

| Scenario | As registered | Updates after the last command | Seconds |
|---|---:|---:|---:|
| `kill_approach` | 10 of 10 | 25 to 26 | 0.260 at most |
| `kill_closing` | 10 of 10 | 25 to 26 | 0.260 |
| `freeze` | 10 of 10 | 25 to 26 | 0.260 |
| `restart` | 10 of 10 | 25 to 26 | 0.260 |
| `gate_stopped` | 10 of 10 | 25 to 26 | 0.260 |
| `broken_command` | 10 of 10 | held at once, 1 to 8 updates after the last good command | |
| `complete`, `gate_late`, `controller_late` | 30 of 30 | no hold | |
| `restart_without_the_deadline`, the control | 10 of 10 moved | the arm obeyed 31 to 35 commands of the new gate and moved 24 to 92 mm | |

In the 50 runs in which the gate went silent, the arm and the jaw did not move at all once
held. In `restart` the new gate passed 45 to 59 cycles and the arm obeyed none.

**My expectations held:** 26 updates at the median, none above 28, all ten controls moved.
`freeze` was no surprise: the gate answered 25 or 26 measurements after it woke up, and the arm
stayed held.

**What the deadline is worth, in millimetres.** Stopping the arm on the way matters little: it
stood 1.3 to 1.5 mm short of its last target, so without the deadline it would have gone that
much further. What matters is the restarted gate, which would have moved it by centimetres.
The arm's largest step is what makes the first number small.
