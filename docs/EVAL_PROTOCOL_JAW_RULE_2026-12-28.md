# When may the tracker go on while the jaw covers the spur? — registered December 28, 2026

**Question.** Near the cut the robot's own jaw covers part of the patch by which the
tracker recognises the spur. The tracker then stops when fewer than 140 of the patch's
169 elements are visible. That number was set by hand. Can a limit set from data stop
less often, with a stated bound on how often it accepts the wrong thing?

CPU only, on recorded images. No new simulator run.

## The rule to be set

Go on while at least **30** elements are visible **and** those still match the frame
before by at least a **match limit**. The limit is the only number the data choose. The
30 was fixed first.

## The data

From every recording whose spur is visible at the start, followed by the tracker that was
[confirmed today](EVAL_PROTOCOL_TRACKING_BENCHMARK_2026-12-28.md#result-on-the-held-out-half--december-28-2026)
with no jaw rule. Every third frame is used in which the target was within 10 mm of the
truth, there and one frame before.

- **Right place:** the patch at the tracked pixel, compared with the frame before.
- **Wrong place:** the same earlier patch, compared with another surface near the spur,
  12 a frame, each at least 10 mm from the spur's point. That is what the tracker would
  see if something had come in front of it.
- **The cover:** a straight edge at a random angle, or two with a slit between them, over
  both patches, leaving 35 to 138 elements. The jaws are boxes, so over 13 pixels their
  outline is a straight edge or a slit. The cover is laid over the images afterwards:
  only 25 development runs were made with the jaw's mask, and in just four spurs did the
  count decide anything.

## The bound

**At most 5% of wrong places accepted, on average over spurs.** The limit is the lowest
at which

    (sum of the spurs' shares + 1) / (number of spurs + 1)  ≤  0.05

on the development half (conformal risk control). If the spurs are exchangeable, a new
spur's expected share is then at most 5%. The bound is per frame in which something comes
in front, and it counts this check alone. The tracker's other checks (motion, depth, the
target's jump) can only lower it. If no limit gives the bound, the count of 140 stays.

## The held-out half

The spurs are split as in the tracking benchmark. **Confirmed** if all three hold:

1. at most 5% of wrong places are accepted, averaged over the held-out spurs,
2. at least 80% of right places are kept. The count of 140 keeps none of these,
3. on the held-out recordings made with the jaw's mask, the tracker with this rule has at
   least as many good spurs as with the count, and is not wrong more often and accepts no
   more hidden frames.

**Also reported, without a condition:** both shares with the whole patch in view and the
tracker's own limit of 0.35, and how often the patch is accepted in the first frame in
which a real branch covers the spur.

## What I have seen

- **A first look at the development half,** with outlines of the real jaw. Wrong places
  were accepted about 26% of the time at 0.35, with the whole patch in view as well as
  with a few elements, and about 1% at 0.9. That look suggested this rule and the 30. It
  also makes the choice of the limit less than independent, which is why the held-out half
  decides.
- **On the held-out half** I have seen that the old tracker gets one more good spur with
  no jaw rule than with the count. So condition 3 has little to show.

## What this cannot show

- That a run would finish: that needs new runs.
- That the bound holds for other trees, cameras or light, or for a real picture.
- Anything about a wrong place nearer than 10 mm.

```bash
python tools/calibrate_jaw_rule.py sample --runs <development runs> --shard k/4 --output <part>
python tools/calibrate_jaw_rule.py choose --parts <parts> --output docs/evidence/jaw_rule_choice_2026-12-28.json
python tools/tracking_benchmark.py --runs <held-out runs with the mask> --combined <the chosen rule> \
    --trackers reference prior_dense_depth prior_dense_depth_count --output <replays>
python tools/calibrate_jaw_rule.py verdict --choice <choice> --parts <held-out parts> --replays <replays> \
    --output docs/evidence/jaw_rule_verdict_2026-12-28.json
```

---

# The choice, and what I expect — December 28, 2026, before the held-out half

**The match limit is 0.86** ([choice](evidence/jaw_rule_choice_2026-12-28.json)), from 28
spurs, 118 runs and 1,899 frames of the development half.

| Match limit | Wrong places accepted | Bound for a new spur | Right places kept |
|---:|---:|---:|---:|
| 0.35 (the tracker's own) | 27.3% | 29.8% | 99.6% |
| 0.70 | 7.1% | 10.3% | 93.8% |
| 0.85 | 1.7% | 5.1% | 89.4% |
| **0.86** | **1.5%** | **4.9%** | **89.0%** |
| 0.90 | 0.8% | 4.3% | 86.4% |

- Most of the bound is the price of having only 28 spurs: 1 in 29 is 3.4% by itself.
- With 35 elements visible the rule accepts 2.2% of wrong places, with 138 it accepts 0.7%.
- **Really covered spurs,** in three spurs of this half: never accepted at 0.86. At 0.35
  they were accepted in 20% and 75% of the covers on two of them.
- **With the whole patch in view the tracker's own limit accepts 25% of wrong places.**
  That is not about the jaw. It is a weak spot of the default tracker, and it is not
  changed here.

**What I expect on the held-out half.** Condition 1 holds, with 1 to 3% accepted.
Condition 2 holds, but not by much: two of these 28 spurs keep under a third of their right
places, and 21 held-out spurs average less evenly. Condition 3 holds with a gain of at most
one spur.

---

# Result on the held-out half — December 28, 2026

**Confirmed: all three conditions hold**
([verdict](evidence/jaw_rule_verdict_2026-12-28.json)). Run once, after the choice was
committed (`5a80204`): 21 spurs in 114 recordings.

| Condition | Needed | Held-out half |
|---|---|---|
| 1. wrong places accepted, averaged over spurs | at most 5% | **0.7%** |
| 2. right places kept | at least 80% | **92.8%** (the count of 140: none) |
| 3. good spurs of 14 in the recordings with the jaw's mask | at least the count's 10.2 | **12.1**, wrong and hidden no more often |

- **It gains three spurs and loses none** against the count: tree0 7049, 12321 and 21386.
  On 7049 and 12321 the count stops the tracker on the right place. On 21386 this rule
  also stops, at frame 67. In two of its five recordings the spur really is covered in
  that frame, and those count as good. In the other three it could have gone on.
- **It is not free.** With no jaw rule at all 13.0 spurs are good, but in one recording of
  21386 six frames are then accepted in which the spur is hidden.
- **The weakest spurs:** on tree0 16660 it accepts 5.3% of wrong places, above 5%. The
  bound is on the average and not on each spur. On tree1 17723 it keeps only 12% of the
  right ones.
- **A real branch in front of the spur** occurs on one held-out spur, 21386, and is never
  accepted at 0.86.
- **The whole patch at the tracker's own limit of 0.35:** 17.6% of wrong places accepted
  (25.4% on the development half). At 0.86 it would be 0.3%, and 5.5% of right places
  would be refused. Every refusal ends a run, so that is a question for another protocol.
- **My expectations:** 1 to 3% accepted was too high, "not by much" was too careful for
  condition 2, and "at most one spur" was too low for condition 3.

**The two repairs belong together.** The confirmed tracker sits closer to the branch and
sees more of the jaw. With the old count it stops on 21386 up to six frames earlier than
with this rule. The next simulator runs (P1.4) should switch on both, and the default
stays until then.

# Addendum (later on December 28, 2026): the spurs are pieces of shoots

This split is the tracking benchmark's, and 10 of its 24 held-back targets share a shoot with a development target
([audit](AUDIT_SPUR_PIECES_2026-12-28.md)). On the 11 held-back shoots without one, conditions 1 and 2 hold: 0.7% of wrong places accepted and
89.3% of right ones kept. Condition 3 was not judged again.
