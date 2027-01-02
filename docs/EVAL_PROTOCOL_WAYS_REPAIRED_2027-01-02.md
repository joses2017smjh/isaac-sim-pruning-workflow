# Protocol: two repairs for the planned ways, tried in the simulator's physics (January 2, 2027)

Written and pushed before the test ways are run with them. Processors only.

## What failed, and the two repairs

[In physics](EVAL_PROTOCOL_WAYS_IN_PHYSICS_2026-12-30.md#result) 25 of 125 planned ways failed their trial on the map. By
what their two trials ended in:

| | Ways |
|---|---|
| The arm is on its way back when the 200 pictures end, in one trial or both | 14 |
| A range sensor reads less than 60 mm after the arm has let go of the piece, in one trial or both | 8 |
| The arm reaches into itself, and is also late | 1 |
| A range sensor reads less than 60 mm before the cut | 1 |
| The cut is 21 degrees off square | 1 |

The first two have one reason each, and neither is a fault of the way.

1. **The 200 pictures are the length of a recording, not a limit of the arm.** Near some poses the arm is slow on purpose.
   Repair: a run may have **300 pictures**.
2. **After the cut the piece falls past the range sensors.** The gate then stops the arm in the tree. The sensors look ahead,
   and from the cut on the arm only goes back the way it came. Repair: **once the arm has let go, a reading that is too near
   no longer stops it.** Before the cut nothing changes. The rule for two missing sensors stays as it is, also after the cut.

Both are switches of `hpc/inner/check_start_pose.py` and are off unless asked for. The recorder and the safety gate are not
changed by this protocol. Whether the gate gets the second rule is a decision about safety and is not made here.

The other three ways are not repaired. The way that is off square lets go one piece further along a bent shoot, where the
wood runs another way. That belongs to the export's direction for bent pieces, which the
[audit](AUDIT_SPUR_PIECES_2026-12-28.md) found.

## Development

The eight development ways with a late run or a stop after the cut, all six starts each, with both repairs
([list and judge](evidence/ways_repaired_development_2027-01-02.json), 48 runs, corrected arm):

| Way | Before | With both repairs |
|---|---|---|
| `tree0_4438` | late in 6 of 6 | home after 213 to 246 pictures in 6 of 6 |
| `tree0_9649` | late in 6 of 6 | home after 278 to 293 pictures in 6 of 6 |
| `tree1_22825` | late in 6 of 6 | home after 207 to 237 pictures in 6 of 6 |
| `tree1_15184` | stopped after the cut in 2 | home in 6 of 6, one reading passed over in each of the 2 |
| `tree1_15359` | stopped after the cut in 1 | home in 6 of 6, three readings passed over |
| `tree1_19264` | stopped after the cut in 1 | home in 6 of 6, one reading passed over |
| `tree1_30046` | stopped after the cut in 3 | home in 6 of 6, one or two readings passed over in each of the 3 |
| `tree1_37083` | both sensors without a reading after the cut, in 3 | the same 3 stop as before |

All runs of the first seven ways are cuts by the judge, so seven of the eight now pass their trial. The largest force in any
of the 48 runs, at any physics step, is 0.23 N. `tree0_9649` leaves 7 pictures to spare.

## The test

The same 745 runs as on December 30: the 125 test ways, two trials on the map and four judged map errors each, on the
corrected arm, now with both repairs. Judge and sum are those of December 30, unchanged.

**These ways are not unseen.** The repairs were made for what they showed. So this says whether the repairs do what they are
for and nothing else. It says nothing about spurs nobody has looked at. That still needs the arm at another place in front of
the trees.

| | Statement | Forecast |
|---|---|---|
| V1 | In every run that was out of pictures (82 runs, 16 ways) the arm is home within 300 | all; the slowest near 265 |
| V2 | Every run that a near reading stopped after the cut (24 runs, 11 ways) comes home, with at most 5 N at any step | all |
| V3 | Of the 628 runs that ended in a cut, at most 6 end otherwise | 0 |
| V4 | At least 115 of 125 ways pass their trial | 122 |
| V5 | With the trial in front, at least 88% of the draws on all ways end in a cut, every shoot counted once | 91% |

A run that crashes while the simulator starts is run again once; about one launch in twenty does.

## What follows

- **All hold:** the next version of the rule has 300 pictures and the second repair. It is tested on a new layout before
  anything is claimed for it. The owner decides whether the safety gate gets the rule for readings after the cut.
- **V1 fails:** the limit is set from the pace calculation for each way, and not by one number.
- **V2 fails:** going on after the cut is not safe as it is. The falling piece is then a question for the gate alone.
- **V3 fails:** the simulator's physics is not repeatable enough on a CPU for counts like these, and that is looked at first.

## Result

January 2, 2027. Run once from `b8023b1`, jobs `22644363` to `22644367`, no GPU
([every run](evidence/ways_repaired_2027-01-02.json)). 27 of the 745 runs crashed while the simulator started and were run
again once. Two crashed again and have **no result**: `tree0_25238` in its second trial and `tree1_31588` in one draw.

| | Statement | Test | |
|---|---|---|---|
| V1 | Every run that was out of pictures (82) is home within 300 | **81 of 82**, the slowest after 260. One has no result | holds for all that ran |
| V2 | Every run that a near reading stopped after the cut (24) comes home, with at most 5 N at any step | **24 of 24**, at most 0.21 N, all cuts | holds |
| V3 | Of the 628 runs that ended in a cut, at most 6 end otherwise | 1, the one without a result | holds |
| V4 | At least 115 of 125 ways pass their trial | **121** (100 before) | holds |
| V5 | With the trial in front, at least 88% of the draws on all ways end in a cut | **92.2%** [87.8, 95.7] (76.3% before) | holds |

V1 cannot hold as written for a run that did not run, so it is not counted as shown in full. The five draws that geometry
refuses at the picture are in V5's count, as on December 30.

**Both repairs do what they are for, and nothing else moved.** Every run that ended in a cut before and ran again is a cut
again. On the 121 ways that pass, 95.4% of the draws end in a cut [93.3, 97.3], 0.6% touch something and 0.8% let go at a
wrong place or not square.

### The four ways that still fail

| Way | Why | |
|---|---|---|
| `tree0_14644` | A range sensor reads less than 60 mm before the cut, in the second trial | What the sensor is for |
| `tree0_21862` | The cut is 21 degrees off square in the first trial | The export's direction on a bent shoot |
| `tree1_22474` | The arm reaches into itself by up to 4 mm, in both trials. It comes home now | The plan had left it more than 5 mm |
| `tree0_25238` | No result in the second trial | The simulator did not start |

**Outside the count:** the two runs without a result were run a third time afterwards
([both](evidence/ways_repaired_extra_2027-01-02.json)). Both end in a cut, after 174 and 205 pictures. With them 122 ways
would pass, which was the forecast. The registered number stays 121.

### What this does not show

- **The ways are the ones the repairs were made for.** A way on a spur nobody has looked at may fail for a reason that is not
  in here.
- **The second repair is in the check and not in the safety gate.** A recorded run still stops when the piece falls past a
  range sensor. Changing the gate is the owner's decision. It has two implementations that must agree.
- **Two missing sensors after the cut** still stop the arm (`tree1_37083` in development). No test way has it.
- **300 pictures is one number for all ways.** The slowest test way needs 260 and the slowest development way 293.

### What follows

- The next version of the rule has 300 pictures and the second repair, and is tested on a new layout before anything is
  claimed for it.
- Recorded runs keep 200 pictures until then. The eight registered ones passed their trial within 200.

## The owner's decision on the safety gate (January 2, 2027)

Added later. Nothing above is changed.

Asked whether the safety gate should get the second repair, the owner of the project answered: "I'm fine with the safety
decision. Precautious." I read that as: the gate stays as it is. It stops the arm when a range reading is too near, also
after the cut. The rule that goes on after the cut stays a switch of the check on processors, off unless asked for.

### What the decision leaves of the result

The 121 of 125 rest on the second repair, and a recorded run will not have it. So the same 745 runs were counted once
more with no run repeated: where the check passed over a near reading after the cut, the run counts as stopped there, as
the gate would stop it ([the count](evidence/ways_repaired_gate_as_it_is_2027-01-02.json)). That leaves the first repair
alone, the 300 pictures.

| | December | 300 pictures, the gate as it is | Both repairs |
|---|---|---|---|
| Ways of 125 that pass their trial | 100 | **113** | 121 |
| Draws that end in a cut, the trial in front | 76.3% | **85.1%** [78.8, 90.6] | 92.2% [87.8, 95.7] |
| Draws on the ways that pass: cut | 94.0% | 94.3% [92.0, 96.5] | 95.4% |
| Draws on the ways that pass: stopped | | 3.1% [1.4, 4.9] | 2.2% |

- 24 of the 745 runs had a reading passed over, 10 of them in a trial, on 11 ways. Eight ways pass only with the second
  repair.
- The next rule for planned ways is to be tried with the gate as it is. 113 and 85% are what it starts from.
- The stop for missing range readings after the cut (`tree1_37083`) is the same matter, and stays as well.
- This is a count after the fact on the ways the repairs were made for. It registers nothing.
