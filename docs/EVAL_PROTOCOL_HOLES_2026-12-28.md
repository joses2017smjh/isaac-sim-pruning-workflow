# Protocol: a gate that passes over a bundle with a hole (December 28, 2026)

Follow-up of the [real-time study](EVAL_PROTOCOL_REAL_TIME_2026-12-28.md), which found that losing messages is worse than
getting them late: one message in a thousand lost ended 9 of 20 runs that nobody disturbed.

## Why one lost message ends a run

The gate decides on bundles: six messages with one time stamp. If one of them is missing it waits up to 0.25 s and then
holds for good. The arm's own watch waits exactly as long for the gate, and usually ends the run first. Meanwhile the next
bundle has been there for a while, complete, and nobody looks at it.

## The rule

A new switch of the gate, `pass_over_holes`, **off by default**. When it is on, a bundle with a hole is passed over as
soon as a later one is whole. Every topic keeps its order, so what is missing by then is lost and not late.

- **A bundle passed over moves nothing.** The gate sends no command for it. The arm ends the step it is in, and the jaw
  stays where it is. Whatever moves next was decided on a whole bundle.
- **What did come is still judged.** Contact above 5 N or wood within 60 mm stops the arm, also in a bundle with a hole.
- **Never two in a row.** After one, the next has to be whole, or the gate waits and holds as before.
- **A broken message is not a missing one.** With something malformed in it the bundle is not passed over.

The arm's own watch is not changed. At ten bundles a second it leaves room for one missing command and not for two, so
both limits say the same.

**What is given up:** for one bundle the gate does not see everything. If the lost message was the one that would have
stopped the arm, the stop comes one bundle later, here 0.1 s. In that time the arm ends a step of at most 8 mm.

## The bench

The one of the real-time study (`tools/rehearse_real_time.py --kind holes`): the C++ gate, the C++ arm controller, an arm
in memory and a made-up cut, on the wall clock. The same eleven networks, the same seeds, 20 runs each of

| | Nobody disturbs | Somebody presses stop |
|---|---|---|
| rule off | `undisturbed/gate` | `press/gate` |
| rule on | `undisturbed/pass` | `press/pass` |

880 runs. The rule-off runs are new ones and not those of the first study.

## Statements

| | Statement |
|---|---|
| H1 | At 0.1% loss at least 18 of 20 undisturbed runs finish with the rule on |
| H2 | At 1% loss at least 10 of 20 do, and at least 6 more than with the rule off |
| H3 | Without loss all 140 undisturbed runs finish with the rule on, as with it off |
| H4 | With the rule on, every run in which stop was pressed comes to rest |
| H5 | With the rule on, the median time from the press to rest is at no level without loss more than 30 ms longer |

**What I expect:** a run is about 100 bundles of 6 messages. At 1% loss 6 of 100 bundles have a hole, and two holes in a
row end about one run in three. At 5% every run still ends. This rule is for a network that loses a message now and then,
not for a bad one.

**Seen before this was written**, with other seeds and never scored: with one hole dug for certain, or two apart, the run
ends with the rule off and finishes with it on; two in a row end it either way. At 1% loss 5 of 8 runs finished with the
rule on. CI repeats the certain ones on every push, with a longer deadline at the arm, so that only the gate decides.

## What follows

- **All five hold:** I recommend the switch for anything on a real network. It stays off until the user decides.
- **H3, H4 or H5 fails:** the rule does harm where there was none, and it stays off.
- **H1 or H2 fails alone:** the reason is looked for in the gate's own log, and the rule stays off.

## What this cannot show

- **Losses are independent here.** Real networks lose several messages in a row, and against that this rule does nothing.
- **The transport is made up.** ROS sends a lost message again when it is asked to be reliable, which these topics are.
  Here a message is lost for good, as when a sensor's driver skips one.
- **An arm without mass, and no wood.** Nothing can be hit, so what a stop one bundle later costs is calculated above and
  not measured.

# Result — December 28, 2026

**Four of five statements hold, and H5 fails. By the rule above the switch stays off.** 880 runs, no errors, one job
(`22570896`, on `cn-e32`, CPU only) from a clean clone of `c737264`, the commit that registered this page
([evidence](evidence/holes_2026-12-28.json)).

| | Found | |
|---|---|---|
| H1 | At 0.1% loss **20 of 20** finish with the rule on, 11 with it off | holds |
| H2 | At 1% loss **14 of 20**, against 1 | holds |
| H3 | Without loss 140 of 140, with the rule on and off | holds |
| H4 | All 204 pressed runs came to rest | holds |
| **H5** | At six of seven levels at most 2.7 ms longer. With messages up to 200 ms late by chance: 806 against 764 ms, **42 ms longer** | **fails** |

| Undisturbed runs that finished, of 20 | Rule off | Rule on |
|---|---|---|
| 0.1% lost | 11 | **20** |
| 1% lost | 1 | **14** |
| 5% lost | 0 | 0 |
| 50 to 100 ms late and 0.1% lost | 10 | **20** |

All six runs that still ended at 1% were ended by the arm's deadline. That is what two holes in a row do.

**The rule does what it was built for**, for a network that loses a message now and then. At 5% it is no help, as
expected.

### Looked at afterwards, not registered

**The 42 ms do not seem to come from the rule.**

- In 13 of the 20 stops at that level it passed over nothing, so it did nothing. The three largest differences, 100, 140
  and 140 ms, are among those 13. In the 7 stops where it did pass over a bundle, the middle one is 0 ms longer.
- The [study before this one](EVAL_PROTOCOL_REAL_TIME_2026-12-28.md) ran the same level with the same seeds and no rule.
  Its median was 805 ms, and here it is 764, both without the rule. So two jobs with the same setting differ by 40 ms, and
  a single stop by up to 180 ms.

The limit of 30 ms was tighter than the bench can repeat at this level. I should have measured that before choosing it.
**The verdict stays as registered all the same.** A second test needs its own page: a limit taken from how well the bench
repeats itself, new seeds, and the same setting run twice as a control.
