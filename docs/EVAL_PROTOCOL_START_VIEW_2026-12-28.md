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

## Result — December 28, 2026

[Evidence](evidence/start_view_2026-12-28.json), code as in the commit that registered this page (`e689f2c`), 257 pieces
of 132 shoots. **All five statements hold.**

| | Statement | Found | |
|---|---|---|---|
| S1 | A start for at least 60% | **83%** [77, 89] | holds |
| S2 | Clear in at least 97% | **100%**, 1,736 of 1,736 | holds |
| S3 | A good seed in at least 85% | **91.6%** [88, 95] | holds |
| S4 | On wrong wood in at most 5% | **3.3%** [1.9, 4.9] | holds |
| S5 | More good starts than from home | 76% against 33%, **+43 points** [35, 50] | holds |

**From the fixed pose 61 of the 257 pieces start well in at least 7 of 8 draws. From a chosen one 176 do.**

- The home pose is not clear for 166 pieces. 131 of them get a start.
- The turn is small: none for 74 pieces, 15 degrees for 104, 30 for 32, 45 for 7. For 57 pieces the rule keeps the
  home pose as it is.
- The smallest room in the true tree was 8.0 mm, and 95 of 100 starts had 28 mm or more.
- October called 15 of the clear ones hidden. 14 get a start, and good starts go from 36% to 81%.

**The gain is larger than in development (+20), and the home pose is the reason, not the rule.** The development group
holds the spurs that have recorded runs, so the home pose had to work for some of them. The test group has none. The
chosen starts are about as good in both: 72% and 76%.

**What still goes wrong** in the 1,736 draws from a chosen start: the seed is refused in 49, it lies on a wire or post
in 41, on another shoot in 22, on a branch in 7, and on the right shoot but more than 15 degrees off in 69.

**40 pieces get no start**, 36 of them on tree1. For 35 the home pose is not clear either.

As registered, the next step is one preview job in the simulator on spurs the home pose cannot start. It needs a GPU
budget and has not run.

### Added on December 29: one number above was not registered

"In at least 7 of 8 draws", 176 pieces against 61, is a count I chose after the run because it is easier to picture. It
decides nothing. The registered comparison is S5: 76% against 33% of draws.

### Added on December 29: the ground

The study asked for room to the wood, the pedestal and the floor of the cell, and not to the orchard's own ground, which
rises or sinks with the place of the spur. By the [ground screen](GROUND_AUDIT_2026-11-25.md) of November the arm at home is
beneath that ground for 29 of the 257 spurs. 20 of them were given a start here, and it is beneath the ground in all 20.
Such a start is not one.

Without the 29 spurs, 228 of 118 shoots are left, and **the five statements still hold**:

| | All 257, as registered | Without the 29 |
|---|---|---|
| S1 a start | 83% | 85% |
| S2 clear | 100% | 100% |
| S3 a good seed | 91.6% | 92.0% |
| S4 on wrong wood | 3.3% | 3.6% |
| S5 good starts, chosen against home | 76% against 33%, +43 [35, 50] | 78% against 36%, +43 [34, 51] |

No start that is above the ground at home went beneath it by turning. The next step leaves the 29 out.

### Added on December 29: two faults in the geometry, and the study repeated without them

Planning the [way from a start to the cut](EVAL_PROTOCOL_APPROACH_2026-12-29.md) brought up two faults that this study had
as well. Both could only make its results look worse than they were.

- **Contacts that were none.** The library that measures distances asks one ray whether a point is inside a part of the arm,
  and a ray that meets an edge can answer wrongly. Single far points then read as deep in wood.
- **A picture of the hull.** The depth picture was cast against the convex hull of the target spur. In a bent spur the hull
  fills the bend, and a seed on it lies up to 9 mm beside the wood. It was counted as "not wood".

`tools/recheck_start_view.py` repeats the whole study with both corrected: same spurs, rule, map errors and judge
([evidence](evidence/start_view_recheck_2026-12-29.json)). **Every chosen start is the same, and the five statements still
hold.**

| | As registered | Corrected | Corrected, without the 29 beneath the ground |
|---|---|---|---|
| S1 a start | 83.0% | 83.0% | 85.1% |
| S2 clear | 100% | 100% | 100% |
| S3 a good seed | 91.6% [88, 95] | **94.2%** [91, 97] | 95.0% [92, 97] |
| S4 on wrong wood | 3.3% [1.9, 4.9] | **1.3%** [0.5, 2.3] | 1.3% [0.5, 2.4] |
| S5 good starts, chosen against home | 76% against 33%, +43 [35, 50] | 78% against 34%, +44 [36, 52] | 81% against 37%, +44 [35, 53] |

**One sentence above is wrong.** It says that 41 of the 1,736 seeds lay "on a wire or post". The judge only knew that no
wood was near, and the wire was my reading of that. 31 of the 41 lie on the right shoot once the picture shows the spur
itself, and one on another shoot. Nine still have no wood within 5 mm.

The contacts changed nothing that was decided. Six draws from the home pose had read as deeper than they are, and all six
are contacts either way. The simulator's own recordings do not use this geometry. The plan search of October does. There a
contact that is none can only have cost a spur its plan, so its count of spurs with a plan may be a little too low. That
search was not repeated.

### Added on December 29: three of the starts reach into the arm itself

The rule asks for room between the arm and the wood, the pedestal and the floor. It never asks whether the arm has room to
itself, and neither does the simulator, in which the arm may pass through itself. Looked at afterwards, 3 of the 217 chosen
starts put the last wrist part 25 mm into the upper arm: tree0 5150, 5210 and 14404, all three with the same turn of
45 degrees and tilt of 15. The other 214 keep 23 mm or more, as much as at home.

A real arm cannot take these three, so they are not starts. Counted as spurs without one, the five statements still hold:

| | As registered | Without the three | Corrected, without the three |
|---|---|---|---|
| S1 a start | 83.0% | 82.1% | 82.1% |
| S3 a good seed | 91.6% | 91.5% | 94.2% |
| S4 on wrong wood | 3.3% | 3.4% | 1.3% |
| S5 good starts, chosen against home | +43 [35, 50] | +42 [34, 50] | +43 [35, 51] |

S2 stays at 100%. The [way to the cut](EVAL_PROTOCOL_APPROACH_2026-12-29.md) now asks for 5 mm of room between the arm's own
parts, at the start and all along.
