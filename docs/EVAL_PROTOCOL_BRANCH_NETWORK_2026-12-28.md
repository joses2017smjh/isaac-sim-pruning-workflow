# The sibling project's branch network on the wrist images: protocol, December 28, 2026

Registered before any held-back preview has been given to the network. CPU only, recordings only.

## Question

The depth project ([spur-depth-service](https://github.com/joses2017smjh/spur-depth-service)) has a trained network that
finds branches and spurs in one RGB-D image and gives each an axis and a radius. Its training images were rendered from
1 to 4 m. The wrist camera sees its target from about 0.4 m. **How much of what it can do is left on these images, with
nothing retrained?**

This is a measurement of a domain gap. The first branch finder of this repository
([protocol](EVAL_PROTOCOL_BRANCH_FINDER_2026-12-16.md)) was trained from scratch on 49 spurs and did not generalise. A
network that already knows branches would be the better start for a second one, if it sees anything here.

## What is run

- **Network:** the project's last one (v4, trained on isolated trees and whole orchards), checkpoint sha256
  `de5408fa…`, with that project's own code at `6cd4818` and the assembly settings it froze for its own tests. Its
  published spur IoU on its own test trees is 0.78 (v1).
- **Input:** the preview image and the simulator's exact depth. Exact depth is the best case.
- **Two ways of feeding it.** *Unchanged:* the image and its depth as they are. *Chosen:* the best of 18 ways on the
  development half: six image sizes (0.35 to 2 times) with the true depth, with the depth at which the training camera
  would see the same picture, or with none. The training camera has a focal length of 1,493 px and the wrist camera 320,
  so a spur 0.4 m from the wrist looks like one at 1.9 m there. Labels are always brought back to the original image and
  lifted with the true depth.
- **Spurs:** the halves of the tracker benchmark ([split](evidence/tracking_benchmark_split_2026-12-28.json)), previews
  whose target the recorder found visible: 30 development and 21 held-back spurs. The choice uses one preview per
  development spur. The held-back half uses every preview, and a spur counts when more than half of its previews do.
- **Not used:** the previews of never-recorded spurs from December 26 and 27. They stay unseen for a trained network.

## What is measured

Truth is the known spur in the orchard file: centre, axis and radius.

| Reading | How the part is chosen | What it says |
|---|---|---|
| nearest | Its axis comes closest to the true centre. This uses the truth. | Is the spur in what the network found? |
| picked | Labelled spur, and its middle is nearest to where targets usually are in the image (development mean). | Could its output be used as a seed? |

- **Found:** the nearest axis passes within 8 mm of the true centre. Also counted: found and within 15° (the jaw's own
  limit), and found and labelled spur.
- **Hit:** the branch finder's rule. The surface under the picked seed is within 8 mm of the surface under the true one.
- **The four errors of the roadmap:** seed (px), position (3D), axis angle, radius. Medians over spurs.
- **Two seeds that need no network**, on the same images: the usual pixel, and the nearest surface in a box around it.

## Registered expectations

- **D1.** Unchanged, the network hits fewer than 80% of the held-back spurs. That is the bar this repository set for a
  closed-loop run with a learned seed.
- **D2.** Fed the chosen way, it finds more held-back spurs than unchanged.

There is no pass or fail beyond these. If the chosen way meets the 80% bar, a closed-loop run may be *proposed*. If not,
the numbers are the baseline a fine-tuned network has to beat.

## What was seen before this was written

- The code was tried on two development spurs (tree0 11607, tree1 15004) in all 18 ways, and their labels were looked
  at. The network marks wood in both. It joins the spur to the branch it grows from, labels posts as wood, and
  labels parts of the drawn gripper.
- As a check of the wiring, the same function was run on four images of one of the network's own test trees. The spur
  IoU was 0.70 to 0.79 per image, in line with its published 0.78.
- **The network has not seen these two trees.** Its trees and the simulator's come from the same kind of generator, so
  this was checked: the best rigid match of the simulator's 310 and 399 spurs to any of the 200 generated trees puts 5%
  of them within 10 mm. A training tree, rotated, matches itself at 100%.

## What this cannot show

- Anything on real images, or with a real sensor's depth.
- Which spur to cut. "Picked" leans on the robot being placed by the map, as the branch finder did.
- That another network, or this one after training, would do as well or as badly.

Code: `tools/measure_branch_network.py`. It refuses the held-back half without the development half's choice.

## Result (December 28, 2026)

Run once at `85a481e` on 113 previews of 21 held-back spurs
([all previews](evidence/branch_network_previews_2026-12-28.json)).

| Held-back spurs, of 21 | Unchanged | Chosen (2 times the size, true depth) |
|---|---|---|
| Found | **16** | 12 |
| Found, within 15° | 10 | 5 |
| Found, labelled spur | 13 | 9 |
| **Hit** (seed picked without the truth) | **0** | 0 |
| Hit by the nearest surface, no network | 3 | 3 |
| Hit by the usual pixel, no network | 0 | 0 |

| Median error, unchanged | Of the found (chosen with the truth) | Of the picked |
|---|---|---|
| Seed | – | 39 px |
| Position | 2.8 mm to the axis | 57 mm |
| Axis angle | 12° | 42° |
| Radius | 3.1 mm too thin | 2.8 mm too thin |

- **D1 holds.** No held-back spur is hit. No closed-loop run is proposed.
- **D2 is refuted.** The way that was best on the development half (25 of 30 found, against 21 unchanged) finds fewer
  held-back spurs than unchanged. The gain did not carry over, and why was not tested. Feeding the depth of the training
  camera, which was the reason for trying other ways, was worse than the true depth at every size on the development
  half.

**What it means.** The network does see the wood at 0.4 m without any retraining: the true spur lies within 8 mm of an
axis it found for three spurs in four. What is missing is which part of that wood is the target, and where the spur
ends. The network often joins the spur to its branch, so the middle of the part is somewhere else. A second branch
finder should start from this network and learn those two things.

**The radius** compares unlike things. The known radius is the largest distance of the spur's surface from a straight
line, so a bent spur counts as thicker. The network's is half the visible width.

### Checked afterwards, not registered

"Found" is chosen with the truth, so it could be luck in a picture full of wood. One preview per spur, unchanged input
([numbers](evidence/branch_network_chance_2026-12-28.json)):

| Within 8 mm of a found axis | Development | Held-back |
|---|---|---|
| The true centre | 70% | 76% |
| A point 20, 30 or 50 mm beside it | 5%, 2%, 1% | 2%, 2%, 1% |
| A random surface 0.3 to 0.6 m away (wood, posts, wires) | 44% | 33% |

It is not luck of position. But a third of all other near surfaces pass as well, so "found" says that the network maps
the wood there. It does not say that the network singled the spur out.

### Correction (later on December 28, 2026): the pictures were upside down

The wrist camera hangs upside down on the tool. In all 32 development spurs with a recorded run, the top of
the picture points down (its upward part is −0.71 to −0.95). The network was trained on upright pictures, and
mirrored ones only from left to right. This was not noticed before the run above, so "unchanged" also meant
"upside down". The registered numbers stay as they are.

The development half was read again with the picture turned by 180°, in all 18 ways, and the answer turned
back ([numbers](evidence/branch_network_upright_2026-12-28.json)). The held-back half was not: it had been
read already, and the tool refuses it.

| Development spurs, of 30, true depth | As it came | Upright |
|---|---|---|
| Found, at 1 and 2 times the size | 21, 25 | 21, 25 |
| Found, labelled spur | 17, 20 | 21, 22 |
| The pixel of the target labelled spur | 16, 16 | 21, 19 |
| Hit | 1, 1 | 2, 0 |

Upright, the network says "spur" more often where there is one. It finds no more spurs and hits no more of
them. So the turn is not why it hits none, and the two conclusions stand. A network trained for this camera
should still be trained and used upright.

One more sentence of the result does not hold for upright pictures. As they came, the depth of the training
camera was worse than the true depth at every size. Upright and at 2 times the size, both find 25 of 30, with
2 and 0 hits. By the registered way of choosing, the training camera's depth would have been chosen there.

### Correction (later on December 28, 2026): the truth is the middle of a piece

A target is one piece, usually 50 mm long, of a shoot of about 200 mm ([audit](AUDIT_SPUR_PIECES_2026-12-28.md)). So the "true centre" is not the
middle of the spur that a person would see, and its ends show at most as a slight bend. This changes how the result has
to be read:

- "Where the spur ends" is **not** what the network lacks. It may well have found whole shoots, whose middle is
  somewhere else. "It often joins the spur to its branch" was not checked against the shoots, and it is withdrawn.
- A hit asked for a point that a picture hardly shows. The zero hits say little about the network.
- "Found" stays: the axis of the true piece was within 8 mm of an axis the network found, for 16 of 21.

A second finder should be asked for a point on the axis of the shoot that a map names, not for this middle.
