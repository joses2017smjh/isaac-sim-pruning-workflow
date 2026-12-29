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
