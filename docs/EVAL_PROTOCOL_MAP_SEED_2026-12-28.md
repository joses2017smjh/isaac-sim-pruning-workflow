# Protocol: a map point instead of the truth (December 28, 2026)

Roadmap P4.2 and P4.3. Written before any preview of the test group was scored.

## The question

A run is told three things by the simulator that a robot would not know: the pixel to follow, the direction of the
wood there, and its radius. The plan was to train a network for them. Before that comes a cheaper question: a robot
in an orchard has a map from an earlier scan, and that map is a little off. **Is such a point plus one depth picture
enough to get the three?** If it is, a network has to beat it. If not, we know what the network is for.

The target is the whole **shoot**, not the 50 mm piece the simulator calls a spur
([audit](AUDIT_SPUR_PIECES_2026-12-28.md)). The seed may lie anywhere on it.

## What is compared

A map point is the target's true centre moved by a random error, the same size along each axis. For each point:

- **geometry**: [`map_seed.py`](../source/isaaclab_pruning/isaaclab_pruning/perception/map_seed.py). The nearest
  surface, the connected surface within 35 mm around it, a line through that, and half its width. Wood that measures
  thicker than 9 mm in radius, or has no clear direction, is passed over. Nothing is learned.
- **nearest**: the same without those two rules.
- **network**: the branch network of the sibling project, [unchanged](EVAL_PROTOCOL_BRANCH_NETWORK_2026-12-28.md), with
  the picture turned upright and exact depth. The part whose axis is nearest to the map point.

Map errors of 5, 12, 20 and 30 mm per axis. **12 mm is the judged one**: its mean distance is 19 mm, and a
[published reconstruction](https://arxiv.org/abs/2309.11580) from a camera on an arm reports 19.4 mm for main branches
in an orchard, 4 mm in the laboratory. 20 draws each. Depth once as rendered and once with the errors of the
[sensor study](EVAL_PROTOCOL_SENSOR_ERRORS_2026-12-28.md): noise level 2 and holes level 2.

## The test group

Previews from December 26 and 27 whose shoot has **no recorded run**: 68 previews of 48 shoots. Judged are the 55
previews, on **39 shoots**, whose target the recorder found visible. The other 13 are reported and not judged: from
there nobody can see the target. `tools/score_map_seed.py list --group unseen` prints the list and no answer.

These previews were made to look for targets. Their pictures were not used for the module, the network or a tracker.

## Words

- **right**: the seed lies within 5 mm of wood of the named shoot (12 mm for the network, whose points run inside the
  wood). **good**: right, and the direction is within 15 degrees, the certificate's limit. **wrong**: on other wood or
  on something else. **refused** is neither.
- Direction and radius are compared with the cylinder nearest to the seed, not with the recorded numbers, which are
  too large for bent pieces.
- Every share is a mean over a preview's draws, then over the previews of a shoot, then over shoots. Intervals come
  from drawing whole shoots again.

## Statements

At 12 mm, geometry, depth with errors:

| | Statement | On the development half |
|---|---|---|
| M1 | good in at least 80% | 94.1% |
| M2 | wrong in at most 5% | 0.4% |
| M3 | the radius is more than 3 mm too small in at most 5% | 0.0% |
| M4 | good falls by at most 5 points from exact depth to depth with errors | 0.1 |
| M5 | with exact depth, good is ahead of the unchanged network, interval above zero | +44 [32, 56] |

M3 has a use: the jaw takes 12 mm and the module takes 9 mm as measured. Reported and not judged: the other map
errors (at 30 mm good was 81.5%), how far along the shoot the seed lies from the point that was meant, a radius that is
too large, and the hidden targets.

## What follows

- **M1, M2 and M3 hold:** a map point can stand in for the truth at the start of a run. A closed-loop protocol may be
  written. A run needs a GPU budget that the user approves.
- **One of them fails:** the way it fails says what a network has to do, and that goes into the training protocol.
- Either way the result is the **bar for a trained network**. It does not say that geometry beats learning: this
  network was trained on far views and has never seen a close-up.

## What this cannot show

- **Settings and bars were chosen with the development half in view:** the 35 mm, both rules, 80% and 5%. That half is
  30 previews of 27 shoots.
- **The camera was placed with the truth.** Every preview looks at the true centre from a pose planned for it. With a
  map the arm would look at the map point. The roll of the jaw is also set from the true axis before the first
  picture, and a closed loop has to solve that first.
- **Errors of a real map are not like this.** Here every draw is new and the same in all directions. A real scan is
  shifted as a whole, and can miss the shoot. The published figure is for main branches.
- **Same two trees** as everything else, and cylinders without leaves.
- **Seen targets only**, by the recorder's own rule.
- **A first pixel is not a run.** Whether the tracker holds a seed at another place on the shoot is not in here.

## Checks before the first score

- The list gives 68 previews on 48 shoots and 55 on 39, the same as a separate count.
- The scoring path ran on two previews of recorded shoots, which belong to neither group. Not scored.
- That smoke run found the recorded radius to be wrong for bent pieces. The truth was changed to cylinders before
  anything here was fixed, and the development half was scored again.
