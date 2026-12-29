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
