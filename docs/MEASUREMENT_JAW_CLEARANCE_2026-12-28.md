# Measurement: would the jaws have hit other wood? (December 28, 2026)

Roadmap P2.5, the part that needs no simulator. **A measurement on known outcomes, not a test:** nothing was predicted
first.

## Why

The cutter's jaws are only drawn. They are two boxes of 6 x 25 x 30 mm that nothing in the simulator can touch, so a
recorded cut may have passed through a branch without anyone noticing. The arm's own body does collide.

## How

`tools/measure_jaw_clearance.py`. Where the jaws are in each recorded frame follows from the tool's pose and the closure
(`perception/jaw_self_mask.py`, the model that is checked against the pictures). They are set against the orchard's own
geometry, with wires and posts and without the piece that is cut:

- **every recorded run that closed on its spur**, 104 runs on 11 spurs, from 10 cm before the spur to the end of the
  closing;
- **the cut poses the known-map planner found**, for all 169 spurs (87 shoots) it found one for, open, half closed and
  closed.

A jaw *overlaps* when wood is 1 mm or more inside it. The boxes are 6 mm thick, so 3.0 mm is the most there can be: the wood
goes right through.

## Found

[Evidence](evidence/jaw_clearance_2026-12-28.json).

**In 10 of 104 cuts the jaws passed through other wood.** All ten are on two spurs, and on those two it is every cut.

| Spur | Runs | Overlap | With | Nearest wood of other shoots, wires, branches |
|---|---|---|---|---|
| tree0 8235 | 8 | **8** | another shoot and a branch | inside the jaw |
| tree0 8175 | 2 | **2** | another shoot | inside the jaw |
| tree0 530 | 4 | 0 | | 7 mm |
| tree1 14884 | 11 | 0 | | 37 mm |
| tree0 12261 | 3 | 0 | | 40 mm |
| tree1 36786 | 2 | 0 | | 60 mm |
| tree1 14944 | 44 | 0 | | 79 mm |
| tree0 21386, tree1 15004, tree0 12321, tree0 28610 | 30 | 0 | | 85 mm or more |

All ten are recorded as complete. **So of the eight spurs with a complete run, a real cutter of this
size would have had a free way to six.** The recorded outcomes are not changed: they say what the simulator did, and the
checks never asked about this.

**The jaw reading catches one of the two.** That rule looks across the gap between the jaws. On 8235 the gate held before
the jaw moved. On 8175 the other shoot is in the gap too, and one of the nine beams hits it. But it is 13 mm thick and 6 mm
off the middle, so the rule takes it for the spur and accepts the cut
([every beam](evidence/jaw_clearance_8175_beams_2026-12-29.json)). The rule's own
[protocol](EVAL_PROTOCOL_JAW_READING_2026-11-25.md) names this limit: it cannot tell other wood from the target when that
wood is thin and near the middle. This is a recorded cut in which that happened.

*Corrected on December 29.* This page first said that on 8175 the gap was free and the other shoot stood where the jaw has
to go. I had concluded that from the rule's answer and had not looked at the beams. The counts on this page do not change.

**A planned cut mostly fits.** At the planner's first pose the jaws are clear of all other wood for **155 of 169** spurs.
The planner keeps the arm's body away from wood. The jaws it only uses to know what they hide from the camera. Choosing
among the up to three poses it keeps helps two more.

| If the jaws were larger on every side by | 0 mm | 5 mm | 10 mm | 20 mm | 30 mm |
|---|---|---|---|---|---|
| Still clear at the first pose, of 169 | 155 | 149 | 146 | 136 | 127 |

The spur's own shoot is left out of that table, since the jaws have to be close to it. Counted by itself it is in the way
for 9 of the 169.

## What follows

- **A plan should be refused when the jaws do not fit.** This is a check on the map, before the arm moves. It would have
  refused 8235 and 8175.
- **Nothing that runs during a cut is sure to notice it.** The jaw reading can take other wood for the spur, and the
  contact sensors are on the arm. Where the map is wrong, the cut may go through.
- **Still open, and needs a GPU budget:** jaws that collide, so that a run stops by itself when they hit something.

## What this cannot show

- **A real cutter.** Its shape is not known here; the last table is a guess at how much a larger one would matter.
- **Wood that gives way.** A thin shoot may just bend aside.
- **How many spurs of an orchard can be reached.** The 169 are the ones the planner found a pose for, and that already asks
  for room around the arm.

## Added on December 29: such a plan is refused now

`tools/queue_vision_robustness.py` looks up the planned cut pose of every target in the numbers above and stops the
batch if the jaws have less than 15 mm of room to other wood. `--allow-tight-jaws` runs it on purpose. A pose that nobody
has measured is not refused, but the plan lists it as not checked.

- **On the recorded cuts it would have been right.** Ten of the eleven spurs with a recorded cut have a measured plan. It
  refuses 8175 and 8235, where the jaws went through other wood in every cut, and none of the other eight. This was looked
  up on known outcomes, so it is a check of the rule and not a test of it.
- **Why 15 mm.** A run does not end exactly where the plan does. Where other wood was within 5 cm, the recorded cuts had up
  to 11 mm less room than their plan. That is from four spurs, so the limit is a careful guess.
- **What it costs.** 141 of the 169 planned spurs pass, or 143 if the planner's other poses are used as well.
- **What it does not see:** wood that is missing from the map, and a run that ends far from its plan.
