# What this project calls a spur is a piece of one

**December 28, 2026.** Every target in this project is a connected component of the orchard mesh. The tree
generator draws a shoot as a row of separate cylinders, most of them 50 mm long. So a target is usually **one
cylinder of a longer shoot**, not a spur with a base and a tip. Nobody had checked this since the
[first target rule](EVAL_PROTOCOL_2026-09-23.md) of September 23. It came up while I compared the spurs of the
simulator with those of the generator, to make training pictures for a second branch finder.

Counted by [`tools/audit_spur_pieces.py`](../tools/audit_spur_pieces.py), which joins two pieces when an end of one
is within 2 mm of an end of the other ([numbers and every target](evidence/spur_pieces_2026-12-28.json)). The limit
does not matter: 678 of 709 pieces touch another within 2 mm, and for none is the gap between 2 and 10 mm.

| | Pieces, called "spurs" until now | Whole shoots |
|---|---|---|
| In the orchard | 709 | **239** |
| Recorded at least once | 88 | 63 |
| In the tracking benchmark | 56 | 40 |
| Benchmark targets that are a whole shoot | 0 of 56 | |

Tree1 14884, 14944 and 15004, with 90 of the 308 recorded runs, are three neighbours on one shoot.

## What it changes

**1. "N spurs" is not N independent spurs.** Any count or interval over spurs is over pieces. From here on, new
studies draw and split whole shoots.

**2. Two held-back halves were not fully held back.** The tracking benchmark and the jaw rule share a split. 10 of
its 24 held-back targets sit on a shoot that also has a development target. Both were judged again:

| Tracking benchmark, held-back half | Units | Good, today's | Good, chosen | Better / worse | p |
|---|---|---|---|---|---|
| As registered | 21 targets | 9.57 | 18.51 | 11 / 2 | 0.011 |
| Whole shoots | 18 | 7.98 | 15.59 | 11 / 2 | 0.011 |
| **Only shoots without a development target** | 11 | 4.67 | **9.75** | 6 / 0 | 0.016 |

| Jaw rule, held-back half | Wrong places accepted, at most 5% | Right places kept, at least 80% |
|---|---|---|
| As registered, 21 targets | 0.7% | 92.8% |
| **Only shoots without a development target**, 11 | 0.7% | 89.3% |

The three conditions of the benchmark hold in every row, and so do these two of the jaw rule. Its third condition
was not judged again. **Neither result is withdrawn.** The last row has 20 recordings, so it is the weaker test.

**3. The middle of a target can hardly be seen.** A picture does not say which piece of a shoot is meant, and where a
piece begins or ends shows at most as a slight bend. Both studies of a learned seed asked for a point within 8 mm of
that middle: the [branch finder](EVAL_PROTOCOL_BRANCH_FINDER_2026-12-16.md) and the
[branch network](EVAL_PROTOCOL_BRANCH_NETWORK_2026-12-28.md). Their hits stay as measured. But a low number there does
not show that a network cannot find spurs: they were asked for something that a picture hardly shows.

**4. A simulated cut is not a pruning cut.** It releases the 50 mm piece. The wood beyond it stays in the air, and the
wood below it stays on the tree. The approach, the closing and the safety checks are not affected. But "the spur was
cut" should be read as "a chosen 50 mm of the shoot was cut out".

## What it does not change

- **The tracker's truth.** It is a point in the world, the same for a piece and for a shoot.
- **The gate, the clearances and every recorded stop.** Wood is wood. The six failed clearances of the
  [closing point](EVAL_PROTOCOL_CLOSING_POINT_2026-12-28.md) on tree0 8235 were looked at again: the nearest wood
  is a branch there, not the next piece of the shoot.
- **The split of the branch finder.** It was by tree.

## How good a map has to be

If the target comes from a map, a finder has to pick the right wood near a point that is a little off. With perfect
eyes, and the piece nearest to that point taken:

| Map error, per axis | 5 mm | 10 mm | 15 mm | 20 mm | 30 mm | 50 mm |
|---|---|---|---|---|---|---|
| The right piece | 99.8% | 98.7% | 95.3% | 90.1% | 78.5% | 60.2% |
| The right **shoot** | 99.9% | 99.5% | 99.0% | 98.3% | 96.3% | 90.0% |

So the shoot can be found with a map that is 2 to 3 cm off, and most of what looked like picking the wrong spur is
the next piece of the right one. Occlusion is not in these numbers.

## What follows for the next branch finder

- Its target is the **shoot** that the map names, and a point **on its axis**, not the middle of a piece.
- *Where* along the shoot to cut is a pruning rule, for example a distance from the branch. Both the base and the
  branch can be seen.
- Its test splits by shoot.

## Added later the same evening: a bent piece is recorded as too thick

Found while a scorer was being checked: a target of ordinary wood had a recorded radius of 8.7 mm. The export takes
the radius of a piece as the distance of its farthest surface point from **one straight line** through the piece, and
the direction of that line as its axis. 447 of the 709 pieces are a single cylinder, and for them that is right. The
other **262 are rows of two to six cylinders, most of them bent**, and for them the "radius" holds the bend.
[The numbers](evidence/spur_shapes_2026-12-28.json) are from the end rings in the mesh.

- **Recorded targets:** 21 of 88 are such pieces (47 runs). Their recorded radius is too large by 2.0 mm in the
  median and 7.1 mm at most. A cylinder of the piece runs up to 15.5 degrees off the recorded axis.
- **Targets that were never offered:** 265 pieces count as too thick for the jaw's limit of 12 mm. 41 of them are thin
  enough everywhere.
- **Where the number goes:** the limit in the cut certificate, and how far the drawn jaws close (to twice the radius).
  A radius that is too large errs on the careful side of the limit. It closes the drawn jaws too little.
  The recorded axis goes into the certificate's check that the jaws stand across the wood, which allows 15 degrees.
- **What it does not touch:** the tracker, the gate, the clearances and the distance to the target do not use it.
- **Not changed.** Recorded runs keep the numbers they were made with. New studies take radius and direction from the
  cylinders. Correcting the export would add targets and change 21, so it needs a protocol of its own.
