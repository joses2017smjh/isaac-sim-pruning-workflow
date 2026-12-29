# Protocol: can a vision-language model point at the wood it is asked for? (December 28, 2026)

Roadmap P6.1, the offline part. Written before the model saw any picture of the test group.

## The question

A common design puts a large, slow model on top that chooses, and a fast classical loop below that moves. Here the model
would choose the shoot from a sentence, and the tracker, the servo and the safety gate would stay as they are. Before
anything moves: **does an open model point at the wood the sentence asks for?**

Reaching the exact place is not its job. From a rough point, [plain geometry](EVAL_PROTOCOL_MAP_SEED_2026-12-28.md) finds
the direction and the radius. Choosing the right piece is its job.

## What is asked

Three questions about each picture, in `tools/score_vlm_pointing.py`:

| | Asked for | Right is |
|---|---|---|
| middle | the thin side shoot closest to the middle | the shoot nearest to the middle, or at most 15 pixels further from it |
| left | the thin side shoot furthest to the left | the leftmost shoot, or one at most 15 pixels to its right |
| thick | the thickest wood, the trunk or a main branch | any pixel of trunk or branch |

What each pixel shows comes from the orchard's own geometry, for wood up to 1.5 m away. A shoot needs 40 pixels to be
asked for. An answer counts if it is within 6 pixels of the right wood in a picture of 480 by 320.

**The model:** [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct), Apache 2.0, revision `ebb281ec`,
nothing trained or tuned. It runs on a CPU, about 15 s an answer, and always gives the same answer. The camera hangs
upside down, so the model gets the picture turned upright, at twice its size. Everything the depth camera puts beyond 1.5 m
is painted grey, because the model cannot know which tree is meant. Its scale was measured and not assumed: on
eight drawn dots it answered on a scale of 0 to 1000, at most 4 pixels off at the size used here.

**The test group:** the 68 previews of 48 shoots that no recorded run used, the list of the map-seed study. A picture
without a thin shoot or without thick wood is left out and counted.

## Two controls

The pictures were taken by a camera aimed with the truth, so the target is usually near the middle. A model could look
good by finding any wood there. So each question is also answered

- by **somebody who does not read**: always the wood nearest to the middle;
- by **a rule without a model**: it finds wood in the depth picture and knows left from middle, but not thin from thick.
  It takes the wood nearest to the middle, or the leftmost wood.

Also given: the share of all wood pixels that would be right, which is what pointing at wood by chance gives.

## Statements

Means over pictures, intervals by drawing whole shoots again.

| | Statement | Pilot, 7 development pictures |
|---|---|---|
| V1 | on wood in at least 90% of all answers | 100% |
| V2 | middle: right in at least 50% | 71% |
| V3 | left: right in at least 50% | 57% |
| V4 | asked for a thin shoot it is on one at least 30 points more often than when asked for thick wood | 71 points |
| V5 | over all three, right more often than somebody who does not read, interval above zero | +38 points [24, 52] |
| V6 | over middle and left, right more often than the rule without a model, interval above zero | +7 points [-14, 29] |

V1 asks whether it sees wood, V2 and V3 whether it finds the one that was meant, V4 whether it knows thin from thick, V5
whether the sentence did anything at all, and V6 whether the model earns its 15 seconds.

I expect the first five to hold. V6 is open, and I would not be surprised if it fails.

**What the pilots changed.** In a first one, on 8 other development pictures with the background left in, a quarter of the
answers were on no near wood at all: the model pointed at the trees behind. The grey background, the 15 pixels and the 40
pixels come from looking at those. One of the 8 pictures of the second pilot showed no
trunk or main branch and was left out.

## What follows

- **All six hold:** a protocol for a live run with the model on top may be written. It needs a GPU budget.
- **V5 fails:** the sentence does not steer it, and it gets no say in which wood is cut.
- **Only V6 fails:** the model can follow the sentence, but for sentences this simple a few lines of geometry do as well.
  It would then have to show its worth on something the rule cannot do, before anything is run live.
- **Anything between:** reported as it is. The choice stays with the map, and the failing question says what is missing.

## What this cannot show

- **One small model.** Larger ones, and ones made for pointing such as Molmo2, may do better. This says what 4 billion
  parameters do on a robot's own computer.
- **Rendered pictures** of two bare trees with posts and wires. The model has seen photographs.
- **Three plain questions**, worded once after a pilot. Other words may work better.
- **Pointing is not knowing what to prune.** No question asks which shoot a grower would remove.

## Result — December 28, 2026

[Evidence](evidence/vlm_pointing_2026-12-28.json), code as in the commit that registered this page (`9bb2041`), 68 pictures
of 48 shoots, none left out. **Three of six statements hold. It sees the wood and knows thin from thick, but it does not
reliably point at the shoot that was asked for, and a rule without a model does better.**

| | Statement | Pilot | Found | |
|---|---|---|---|---|
| V1 | On wood in at least 90% | 100% | **92%** | holds |
| V2 | Middle: right in at least 50% | 71% | **44%** [32, 56] | **fails** |
| V3 | Left: right in at least 50% | 57% | **43%** [29, 56] | **fails** |
| V4 | Thin when asked for thin, 30 points more often than when not | 71 | **46 points** [35, 57] | holds |
| V5 | Ahead of not reading | +38 | **+18 points** [10, 26] | holds |
| V6 | Ahead of the rule without a model | +7 | **-13 points** [-24, -2] | **fails** |

| Right, of 68 | The model | Not reading | The rule | By chance |
|---|---|---|---|---|
| middle | 30 | 44 | 44 | 12% |
| left | 29 | 9 | 32 | 8% |
| thick | 54 | 24 | 24 | 63% |

**Where the wrong answers are.** Asked for the middle one, it is on another thin shoot in 21 and on thick wood in 14.
Asked for the left one, it is on thick wood in 19 and on another thin shoot in 13. So it often keeps one half of the
sentence and loses the other: it goes to the left, but to the leftmost branch.

**The labels are not beyond doubt.** I looked at twelve wrong answers afterwards. Most are plainly wrong. In three I would
not blame it: once hardly anything of the right shoot can be seen, and twice it chose a thin branch that the orchard
calls a branch and a person may call a shoot. The rule is judged by the same labels.

**The pilot promised too much.** Seven pictures said 71%, sixty-eight say 44%. The interval of the pilot would have said so,
and I gave it only for V5 and V6.

As registered for anything between, the choice stays with the map. **No live run with a language model on top is
proposed.** Three things could change that, each with its own protocol: a model made for pointing, a question that geometry
cannot answer, or a choice between numbered pieces instead of a free point.
