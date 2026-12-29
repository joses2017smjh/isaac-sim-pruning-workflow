# Protocol: close on the middle of the jaws, part A, geometry (December 28, 2026)

Registered before the check looked at any spur it is judged on. Roadmap P1.6. CPU only.

## Why

The approach stops at the first pose the cut check accepts, up to 8 mm short of the tracked surface
point. On November 25 the branch then lay 8 to 11 mm ahead of the mouth's centre, near the jaw's
tips, and the segment through the centre crossed it in none of nine runs
([ROS2_SIL.md](ROS2_SIL.md)).

## What changes

`closing_point="middle"` in `sim/vision_demo_controller.py`, off by default. The planned approach
goes on, along the planned axis, until the mouth is half a branch radius beyond the tracked surface
point. Then the arm holds and the jaw closes as before.

- **Nothing in a gate changes.** The cut check still measures from the tracked point and still
  allows 8 mm. At the new end that distance is half a radius, 2 to 6 mm.
- **Half a radius, and not a whole one.** The camera looks from the side, so the point it tracks is
  not the one nearest the tool. On the seven development recordings the branch's axis was then
  within about 2 mm of the mouth's centre along the tool. A whole radius went 1.3 to 2.6 mm past
  it and left the cut check less room.
- **The jaw does not start on the way.** It needs four cycles below 25 mm/s. The recorded arm covers
  3.8 mm of each 4 mm step and coasts 1.6 and then 0.13 mm after a hold. With that response, and
  with arms 30% weaker to 20% stronger, the controller started the jaw within 1.0 mm of the end in
  all 625 made-up approaches, and moved at most 0.35 mm afterwards. The closure hold allows 0.5 mm.
  The furthest it went past the end on the way was 1.6 mm.

## Looked at already

Seven spurs: tree0 8175, 12261, 12321, 21386 and 28610, tree1 36786 and 14944. The rule was chosen on
one recording of each. They are not counted.

## Part A

`tools/check_closing_point.py` asks five questions at every pose from the first accepted one to
1.6 mm beyond the new end:

| Question | Limit |
|---|---|
| **middle** | the segment through the mouth's centre crosses the target at the new end, and 1 mm before and after it |
| **tof** | the nearest valid range stays at or above 60 mm, where the gate stops |
| **clearance** | the tool's collision hulls stay 3 mm or more from other wood and from the target |
| **ground** | nothing goes beneath the ground that is not there today |
| **view** | at least 140 of the 169 elements of the tracked patch are free of the robot's open jaws |

Two sets, on spurs outside the seven and without tree0 530, whose approach is not a physical scene:

- **recorded:** all 39 recorded cuts on tree1 15004, tree1 14884 and tree0 8235, from the pose and
  the tracked point at the first ready cycle.
- **planned:** the 22 other spurs with a recorded plan and a visible seed, at the planned orientation
  and the surface point under the seed pixel. None of them is in the
  [list of all 104 recorded cuts](evidence/recorded_cuts_2026-12-28.json).

**Predictions**

- **P1:** no question fails in any of the 39 recorded cuts.
- **P2:** at most 2 of the 22 planned spurs fail a question.
- **P3:** with the option left out, `tools/replay_through_controller.py` gives the answers it gave
  before the option existed, on all 63 recordings of the two tests in the
  [tracker protocol](EVAL_PROTOCOL_TRACKER_LIVE_2026-12-28.md).

**What follows.** If all three hold, part B, a simulator run on the spurs that reach a closure
today, may be written and its GPU time asked for. If P1 or P2 fails, the rule is not good enough for
the spurs it failed on, and no simulator time is asked for with it. A failed question on a planned
spur is reported as a cut this end would cost, whatever the totals say.

## What this cannot show

- Whether the tracker follows the point over the last 9 mm. No image exists from there. The jaws'
  shadow and the closer view may change it.
- Anything about the arm behind the tool. Only the tool's own hulls are moved.
- That a cut is better in the middle. The jaws are drawn and the release is a rule. What is checked is
  where the branch lies between them.

## Result of part A (December 28, 2026, at `3ddcb7b`)

**Part A fails, because P1 does.** [Evidence](evidence/closing_point_2026-12-28.json).

| | Prediction | Found |
|---|---|---|
| P1 | no question fails in 39 recorded cuts | **Refuted:** 6 fail, all on tree0 8235 |
| P2 | at most 2 of 22 planned spurs fail | Holds: 1 fails, tree1 19444 |
| P3 | the option left out changes nothing | Holds: 63 of 63 replays are the same |

**The branch is in the middle.** At the new end the segment through the mouth's centre crosses the
target in all 61 cases, 1 mm before and after it too. Where the jaw closes today it does so in none
of them.

**What stands in the way is other wood.** On 8235 the tool's body has 6 to 11 mm to other wood today.
The new end is 6 to 9 mm further in. In six of its eight recorded cuts less than 3 mm is left, in
three of these the hulls touch, and in one of them a range sensor also reads 59 mm. On the other
two recorded spurs at least 10 mm is left.

**What the failure says about the option.** All eight cuts on 8235 came from the straight approach,
and the option refuses to run with that one. The five recorded cuts here that came from the planned
approach, all on 15004, pass. That was knowable before the run: the recordings were put into P1
without checking which approach made them. P1 is not re-read because of it. By the rule above, no
simulator time is asked for with this option as it stands.

**The planned spur that fails** is one the jaw covers in today's end pose as well: no element of the
tracked patch is free in either. It counts as failed.

**Over the 22 planned spurs** the smallest range is 67 mm, the smallest distance to other wood 4.6 mm
and to the target 4.6 mm, all three on 19444. The medians are 80, 14 and 12 mm.

**What would have to change.** The approach knows nothing about the wood beside the tool. Either the
plan has to check the last 9 mm with a map, which a real orchard does not give, or the approach has
to stop going on when a range sensor comes near its limit. Neither is built.

### Also found: the mouth can be beside the seed along the branch

In 12 of the [104 recorded cuts](evidence/recorded_cuts_2026-12-28.json) the mouth was 12.5 to
15.3 mm from the surface point under the seed pixel when the jaw had closed: 7 on tree1 14944 and 5 on
tree0 21386. The distance is along the branch. Across it no cut was more than 7.7 mm off. So these
cuts are on the right branch, up to 14 mm further along it than was asked. The simulator's cut check
does not see this, because it measures from the tracked point, and the tracked point had slid.

## Addendum: three corrections and a pattern (December 28, 2026, evening)

The verdicts above do not change.

- **15004 had been looked at before.** One recording of it was among the nine runs of the November 25
  study, which already found the branch in the middle 10 mm further in. So "middle" was not a new
  question for its 20 cuts. It was for 14884, 8235 and the 22 planned spurs.
- **"The hulls touch" was too strong.** In those three cases the modelled distance is -0.2, -0.4 and
  -0.5 mm, and only at the furthest overshoot. At the new end itself it is 0.7 to 1.0 mm. The model's
  own contact threshold is 0.5 mm. What stands is that less than the registered 3 mm is left.
- **The seven slid cuts on 14944 are not ordinary cuts.** All seven are runs with delayed commands.
  The five on 21386 are its five recorded cuts with the old arm, without any delay. Its one cut with
  the corrected arm is 4.8 mm off along the branch.

**The later the commands, the further along the branch the cut.** On 14944, the distance along the
branch between the mouth and the asked point at the cut:

| Commands delayed by | Cuts | Along the branch |
|---|---|---|
| nothing, in the same live loop | 6 | 2.9 to 5.4 mm |
| 33 ms | 3 | 7.6 to 9.6 mm |
| 67 ms | 6 | 9.9 to 11.7 mm |
| 100 ms | 6 | 11.6 to 12.8 mm |

The 23 cuts outside that loop are 0.1 to 5.5 mm off. This was seen after the fact, on one spur, and
no test was registered for it. Why the point slides more when the arm is slower was not studied.
The graders passed these cuts, because they measure from the tracked point.
