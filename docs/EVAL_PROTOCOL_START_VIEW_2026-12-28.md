# Protocol: where should the arm start? (December 28, 2026)

Roadmap P1.5, on a CPU. Written before the test group was looked at.

## The question

Every recorded run started the same way: the tree is put so that the target is at one fixed place, and the arm waits in
one fixed pose in front of it. In the model of October 4 that pose

- **overlaps the tree for 233 of 442 spurs**, and the simulator refuses to start there;
- **does not see 25 of the other 209**, because other wood is in between.

So 58% of the spurs that fit the jaw were never a question of perception or control. The arm stood in the wrong place.
**How many of them can be started if the arm chooses where to stand?**

## The rule

`tools/choose_start_view.py`. From a map of the tree, 126 starts are tried: the home pose turned around the target by up to
60 degrees to the side and 45 up or down, at the same distance or 8 cm further away. The least turn is taken that

- the arm can reach;
- leaves **35 mm** between the arm and all wood;
- sees at least **half** of the side of the spur that faces the camera.

If none does, the spur gets no start, and that counts against the rule.

35 mm because the map is wrong: at 12 mm error per axis, the figure of the map-seed study, 95 of 100 errors are shorter
than 34 mm.

## How a start is judged

The tree is then moved by a random map error, 12 mm per axis, eight times for each spur. The arm goes to the pose it chose
from the map. A start is **good** if in the true tree

1. the arm is clear of all wood by 5 mm or more, and
2. one depth picture from there gives a good seed: the right shoot, within 15 degrees of its direction, found by the
   [map-seed geometry](EVAL_PROTOCOL_MAP_SEED_2026-12-28.md) from the inexact map point.

The same is asked of the fixed home pose. No simulator: clearance and depth pictures are ray casts in the orchard's
geometry (`tools/known_map_planner.py`, unchanged). Against five recorded previews such a depth picture is off by
0.4 to 0.8 mm in the median. The gripper's own jaws are not in it.

**Test group:** the pieces of the October search whose shoot has no recorded run: 257 pieces of 132 shoots. The rule was
set on the others. Every shoot counts once, and intervals draw whole shoots.

## Statements

| | Statement | Development: 93 pieces, 58 shoots |
|---|---|---|
| S1 | A start is found for at least 60% | 80% |
| S2 | From a chosen start the arm is clear in at least 97% | 99.6% |
| S3 | From a chosen start the seed is good in at least 85% | 91% |
| S4 | From a chosen start the seed is on wrong wood in at most 5% | 4.6% |
| S5 | Good starts are more frequent than from the home pose, interval above zero | 72% against 52%, +20 points [10, 30] |

Reported and not judged: the spurs October called hidden, how far the arm turned, and what stands in the way of the rest.

S4 is the one I am least sure of: 4.6% is close to the limit. The wrong wood is mostly a wire or a post right beside the
spur, which the seed's geometry cannot tell from a thin shoot. Of the 26 pieces without a start 22 overlap the arm at home
as well. Rolling the tool around its own axis as well found no start for any of the 15 pieces I tried it on (part of the
development group): there is wood on all sides.

## What follows

- **All five hold:** I ask for one preview job in the simulator, about 30 GPU-minutes, on spurs the home pose cannot
  start. It has to show the same there before any run starts from a chosen pose.
- **S2 fails:** the room is not enough for this map error, and no start is chosen this way.
- **S3 or S4 fails:** the rule has to look at more than half of the spur being visible.

## What this cannot show

- **How the arm gets there.** The way from a resting pose to the start is not planned here.
- **Whether the cut can be reached from there.** A new start means a new direction to come from.
- **The whole tree is known**, up to a shift. A real map also has wrong shapes and missing twigs.
- **Two trees**, and a target always at the same distance from the arm's base.
