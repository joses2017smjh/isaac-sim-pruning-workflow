# Measurement: the training environment had a task nobody could do (December 28, 2026)

**A check of the environment, not an experiment about pruning.** Nothing is
learned and no policy is judged. The simulator's physics runs on a CPU; no GPU
was used.

The roadmap named four things that stood between this environment and training.
Working on the second one, the true target inside the policy's observation,
showed that two others were worse than written down.

## What was wrong

| What | How it was | Checked by |
|---|---|---|
| **The target was out of reach** | One made-up point, 1.50 m from the arm's shoulder. The tool gets about 1.14 m away from it | the arm's own kinematics, 6,000 random poses |
| **Copies shared one target** | The point was a place in the world. With four copies, each tool was 2.6 to 4.5 m from it | the simulator, four copies |
| **Success was not a cut** | Of the poses the project's cut rule accepts, the environment called 0.6% a success. The poses it did call a success were 59 mm from the cut point (median) | 200,000 random tool poses around a branch |
| **The policy saw the true target** | The first three numbers of its observation | the code |

No policy was ever trained here, so no result has to be taken back. The speed
measurements of December 26 and 27 timed this scene and stay as they are: they
say how fast it runs, not that the task can be done.

**Why success was wrong.** It used two boxes from an older cutter model. One is
the mouth; wood in the other counts as a failure. The second box covers nearly
all of the first, and the point where the recorded runs cut lies inside it. Only
about the front 7 mm of the mouth was left. A policy trained on this would have
learned to stop about 6 cm short.

## What it is now

- **Real targets within reach.** 15 pieces of 10 shoots on one L-Py tree
  (`config/training/scene.yaml`). The arm stands as in the recorded runs, turned
  at its base to face the tree. A policy here moves the tool and does not turn
  it, so a spur counts only if the jaws close across it from the start
  direction, and if the straight way to it is clear
  (`tools/choose_training_targets.py`). Two whole shoots are held out.
- **Each copy has its own target**, drawn anew for every episode, and everything
  the policy sees is measured from its own copy's origin.
- **Success is the rule of the recorded runs** (`task/cut_ready.py`): within
  12 mm of the cut point, jaws across the branch within 15 degrees, nothing
  touched, slower than 25 mm/s, three steps in a row. A test runs 60 random tool
  paths through both versions of the rule and wants the same step each time.
  **One thing is wider:** the 12 mm count from the piece of spur, about 50 mm
  long, and not from its centre. A cut anywhere on it is the right cut, and along
  a round piece of wood no sensor can tell where it is. Measured to the centre,
  the best possible policy would end at 68%.
- **The policy is told a map point**, 12 mm off per axis (19 mm on average),
  drawn once per episode. The true place goes to the critic only, which exists
  in training and not on a robot.
- **The runner refuses** to train without this scene, or with a policy that is
  told the truth.

The old scene stays the default for the checks that were written for it.

## How it is checked

`hpc/inner/check_training_env.py` gives every training target four copies, 48 in
all. A script steps the tool to a place 250 mm in front of the told one and then
straight in, through the same interface a policy uses. It does this three times,
with the same map errors:

1. **to the true place.** If this does not cut, the task cannot be done.
2. **to the told place.** If this cuts as often, there is nothing to learn. By the
   size of the map error it should cut in 39% of all draws.
3. **to the told place, moved onto the wood the range sensors saw on the way**
   (`baselines/range_memory.py`). This is the bar for a learned policy.

**Why the third script remembers.** The two range sensors stand 47 mm to each
side of the tool and look straight ahead. Cast on this tree, about 4 of their 128
rays hit the spur between 200 and 80 mm before the tool, and almost none in the
last 40 mm. A policy that only reacts to its latest reading is blind at the
moment it has to be exact. The script keeps all points from the way in and lays
a line through the ones near the told place. A learned policy needs a memory too.

## What this does not say

- **It is one tree**, with thin wood (3 mm radius for most spurs) and ten shoots.
  It is enough to find out whether anything can be learned, not whether it holds
  elsewhere. The tree is on the project's list of trees that are never used to
  judge anything.
- **Spurs do not collide** with the arm in this scene. Only trunk and branches do.
- **Success says that the jaws would start to close.** The recorded runs are
  graded on 16 checks, and a comparison with the scripted servo has to use those.
- **The straight way is clear by a coarse check** (the arm as lines between its
  joints, 6 cm from trunk and branches). The simulator's contact sensors are the
  real one.
