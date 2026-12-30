# Protocol: from a start chosen on a map to the cut (December 29, 2026)

Roadmap P1.5 and P4.3, on a CPU. Written before the test group was looked at.

## The question

The simulator accepts a start chosen from a map, and the first picture from there finds the right shoot for 43 of 47 spurs
([result](EVAL_PROTOCOL_START_PREVIEW_2026-12-29.md#result-of-part-b)). The arm was only placed there. The cut has to be
reached from another side, past other wood, without losing sight of the spur, and the arm has to come back.
**For how many spurs is there a whole way from a start to the cut and back, and does it hold when the map is off?**

## The rule

`tools/plan_from_start.py`. All planning is done on the map, before the arm sees anything.

1. **The cut.** Up to 1,200 tool directions are tried at the spur. Jaws and camera stay on the tool as they are at home, so
   it is the whole tool that has to lie across the shoot. A direction fits if the tool keeps 10 mm to other wood, the open
   jaws 15 mm, and both range sensors read at least 70 mm. The gate stops the arm at 60 mm.
2. **The start.** For a direction that fits, the arm waits with the tool already turned that way, as far from the spur as
   at home, or 8 cm further back. It needs what the [start-view study](EVAL_PROTOCOL_START_VIEW_2026-12-28.md) asks for:
   35 mm of room, and at least half of the spur in view. Directions near the home pose are tried first.
3. **The way.** It is followed as the controller would go it: 4 mm a picture, to a point 6 or 10 cm before the cut, then
   straight in, and back. The arm has to keep 10 mm of room to wood and 5 mm between its own parts, and stay above the
   ground; the range sensors have to read 70 mm, and the spur has to be in sight on the way in. After a direction that
   fails, those within 15 degrees of it are passed over. At most twelve ways are followed.
4. **The rehearsal.** Such a way is then tried on the map with six random map errors, picture and all. All six have to end
   in a cut. The first way that passes is taken. If there is none, the spur gets none, and that counts against the rule.
5. **The picture.** One depth picture from the start gives the point to go to
   ([map-seed geometry](EVAL_PROTOCOL_MAP_SEED_2026-12-28.md)). If the wood there runs more than 15 degrees away from the
   map's direction, the arm does not go: the jaws lie across the map's direction, and 15 degrees is the cut check's own
   limit.

The fixed home pose gets the same planning and the same rehearsal, with up to twelve directions, if it has 5 mm of room.
There the tool turns on its way, at most 1.5 degrees a picture.

## How a way is judged

As in the start-view study the tree is moved by a random map error, 12 mm per axis, eight times for each spur. These are not
the errors of the rehearsal. The arm takes its picture and goes the planned way to the point it found. A draw ends as one of:

- **cut:** there and back. Nothing touched, both range sensors at 60 mm or more, the point in sight all the way in, the open
  jaws free of other wood, on the right shoot, and square to it within 15 degrees;
- **touched:** the arm, or an open jaw at the cut, is in wood, or the arm reaches into itself;
- **wrong:** it ends on other wood, or not square;
- **stopped:** a range sensor below 60 mm, the point hidden or out of the picture, out of reach, or below the ground;
- **refused:** no seed, or wood that runs another way.

A spur without a way counts as eight draws that are not a cut. Every shoot counts once, however many of its pieces are in the
group, and the intervals are drawn over shoots.

## Three faults found on the way

All three were in the start-view study as well. The first two made results look worse than they were, the third better.

- **Contacts that were none.** The library that measures distances asks a single ray whether a point is inside a part of the
  arm. A ray that meets an edge can answer wrongly. One far point of about 25,000 then read as deep in wood, up to 238 mm.
  In the four poses looked at, eleven rays or the part's own planes put no point inside. The sign now comes from the
  planes: all eleven parts of the arm are convex.
- **A picture of the hull.** For contact the planner replaces the target spur by its convex hull. The depth picture was cast
  against that hull too, and in a bent spur the hull fills the bend. A seed then lay up to 9 mm beside the wood and was
  counted as "not wood". The picture now shows the spur itself. Against the simulator's 49 recorded pictures the share of
  pixels around the spur that are off by more than 3 mm falls from 14.5% to 11.1% (median), and the seed is 2.0 mm from
  the simulator's instead of 2.9 mm.
- **An arm that reaches into itself.** Neither the study's rule nor October's planner asks for room between the arm's own
  parts, and in the simulator the arm may pass through itself. Three of the 217 chosen starts put the wrist 25 mm into the
  upper arm, and two of the first ways planned here put the tool's mount 45 mm into the forearm. Parts that are more than
  20 mm apart at home now have to keep 5 mm. In the 251 recorded runs, in every fifth frame, the parts are never closer than
  at home, 23 mm.

The start-view study and its preview have dated notes on what this changes
([study](EVAL_PROTOCOL_START_VIEW_2026-12-28.md#added-on-december-29-two-faults-in-the-geometry-and-the-study-repeated-without-them),
[preview](EVAL_PROTOCOL_START_PREVIEW_2026-12-29.md)). All their statements still hold.

## Development

The rule was settled in pilots on 93 spurs whose shoots have recorded runs, every second one of that group, with two to four
map errors each:

| | Spurs with a way | Draws that end in a cut, on those spurs |
|---|---|---|
| Fixed home pose | 23 | 97% |
| A start of the start-view study with a way from it | 32 | 97% |
| A start already turned to the cut | 36 | 97% |

- **The rehearsal is what makes a way reliable.** Before it, and before the first two faults were found, 75% of the draws
  from a chosen start ended in a cut.
- **Smaller margins find little more.** With 5 mm of room and 65 mm on the range sensors the second row has 34 spurs and not
  32, and more draws touch wood: 3.0% instead of 0.9%.
- The pilots did not ask for room between the arm's own parts yet.

Then the final code ran once over the whole group with eight map errors, as the test will
([evidence](evidence/approach_development_2026-12-29.json)): 185 spurs on 63 shoots. Half of them were in no pilot.

| | Spurs with a way | Shoots | Draws that end in a cut, on those spurs | Cuts, over all |
|---|---|---|---|---|
| Fixed home pose | 38 | 29% [19, 40] | 95.2% | 28% [18, 39] |
| **A start already turned to the cut** | **70** | **47%** [36, 59] | **98.1%** | **47%** [35, 58] |

- **What stops the others is wood.** For 34 of the 185 spurs no direction keeps the tool's and the jaws' room at the cut. For
  40 some do, but the arm has no place to wait there with room and a view. For 28 the arm itself has no room at the cut.
- **Where home overlaps the tree there is seldom a way at all:** for 12 of 91 such spurs, against 58 of the other 94.
- **The simulator accepts all 70 starts**, each with one map error, and the arm touches nothing there
  ([every start](evidence/planned_starts_arm_2026-12-29.json), job `22587555`, on a CPU).

## The test group

The 228 spurs, on 118 shoots, of the start-view study that are not beneath the orchard's ground. No way has been planned for
any of them. Their starts were scored in that study, and 49 of them were shown in the simulator. Those 49 pictures checked
that the corrected depth picture is right; the rule and its margins were not set on them. Eight map errors each, once, as one
job array of one spur per task. A task that is lost or runs out of time is run again with the same code and a longer limit:
nothing in it depends on when it runs. A spur that does not finish in 24 hours counts as one without a way.

## Statements

The test group has more spurs whose home pose overlaps the tree: 141 of 228, against 91 of 185. At the development group's
rates that gives a way for about 32% of the test group, and from the home pose for about 15%.

| | Statement | Development |
|---|---|---|
| A1 | There is a way for at least 25% | 47% |
| A2 | On spurs with a way, at least 90% of draws end in a cut | 98.1% |
| A3 | On spurs with a way, at most 3% of draws touch wood or the arm itself | 0.6% |
| A4 | On spurs with a way, at most 2% of draws end on wrong wood or not square | 0% |
| A5 | More cuts than from the home pose, over all spurs, interval above zero | +18.5 points [11, 26] |

A1 is the one I am least sure of.

- **All five hold:** the recorder learns to go on from such a start, and I ask for one simulator job on spurs that have a
  way and that the home pose cannot do. It has to show there what geometry cannot: the tracker on the way, sag and lag.
- **A2, A3 or A4 fails:** six rehearsals do not see what goes wrong. No recorded run is asked for before that is explained.
- **A1 fails:** the rule stays a study. A tool whose jaws turn on their own, or another place for the arm's base, would then
  come before any more planning.
- **A5 fails:** a chosen start is worth its picture and not a cut.

## What this cannot say

- Geometry only. The arm follows every command exactly; the simulated arm sags and lags, and it has a tracker that can lose
  the spur. A recorded run has to show the rest.
- The map's error is one shift of the whole tree. A map whose shoots have grown or bent is worse than that.
- The rehearsal draws its errors from the same spread as the judging, 12 mm per axis. The rule knows how good its map is.
- **No picture was taken from such a start in the simulator.** The preview job showed starts of the start-view study. These
  turn the tool further, and the wrist is sometimes the other way round. Only the arm was checked there, on the development
  group.
- The jaws lie across the map's direction, which is the true one here: the map is moved but not turned.
- How the arm gets to its start is not planned.
- The recorder takes a chosen start for previews only so far.

## Result

Job `22587948` at `2946795`, no GPU, once: all 228 spurs finished, the longest in 77 minutes on one core. None was run again.
[Every spur and every draw](evidence/approach_2026-12-29.json).

| | Statement | Measured | |
|---|---|---|---|
| A1 | There is a way for at least 25% | **59%** [51, 68] of shoots, 125 of 228 spurs | holds |
| A2 | On spurs with a way, at least 90% of draws end in a cut | **96.0%** [94.4, 97.4] | holds |
| A3 | On spurs with a way, at most 3% of draws touch wood or the arm itself | 0.4% [0.1, 0.9] | holds |
| A4 | On spurs with a way, at most 2% of draws end on wrong wood or not square | 0.5% [0.1, 1.0] | holds |
| A5 | More cuts than from the home pose, over all spurs, interval above zero | 57% against 16%, **+42 points** [33, 50] | holds |

- **97 spurs have a way that the home pose has not.** From home there is one for 31 spurs. Three of those have none from a
  chosen start.
- **Where home overlaps the tree** 74 of 141 spurs have a way, where it does not 51 of 87.
- **Of 1,000 draws 959 end in a cut.** 22 are stopped, most of them because the spur gets hidden or a range sensor reads
  under 60 mm. 10 are refused at the picture, because the wood there runs more than 15 degrees off the map's direction: nine
  times it is the right shoot, bent, and once a branch. 5 touch wood, by 4 mm at most. In 4 the jaws are not square to the
  shoot. No cut is on another shoot.
- **For 97 of the 125 all eight draws end in a cut,** and for none fewer than five.
- **What stops the other 103:** for 30 no direction keeps the tool's and the jaws' room at the cut, for 34 the arm has no
  place to wait, for 12 the arm itself does not fit at the cut, for 20 a rehearsal failed, and 7 fail on the way.

### Why the forecast was wrong

I had expected a way for 32% of the spurs, and it is 55%. The forecast took the development group's rate for spurs whose home
pose overlaps the tree, 12 of 91, and that group was not like this one. All of this was looked up after the result:

- **33 of the development spurs would have the arm beneath the orchard's ground.** The test group leaves such spurs out. I had
  not left them out of the development group. Without them development has a way for 69 of 152 spurs, and the forecast would
  have been 38%.
- **The rest of those development spurs are lower and nearly all on tree 1,** 70 of 75. Tree 1 is harder in both groups: in
  the test group 24 of 71 such spurs have a way there, and 50 of 70 on tree 0.
- With height, tree and the amount of wood around the spur taken into account, the group itself explains little more. Its
  weight in such a model is 0.44 with an interval from -0.01 to 1.08. So a part of the difference may be left unexplained.

Where the home pose is clear the two groups agree: 62% and 59%. The rule and its limits were fixed before, so the forecast
changes no statement. It does mean that 59% belongs to these spurs, on two trees, and is no rate for an orchard.

**What follows.** All five hold, so the recorder learns to go on from such a start, and I ask for one simulator job.

### Added on December 30: the simulator accepts all 125 starts

Checked after the result, with one map error each and on a CPU (job `22593201`,
[every start](evidence/planned_starts_arm_test_2026-12-30.json)). The arm waits where it was put and touches nothing. This was
the arm of all recorded runs, which carries 8 kg too much. How the corrected arm does, at the start and on the way, is the
subject of [another protocol](EVAL_PROTOCOL_WAYS_IN_PHYSICS_2026-12-30.md).
