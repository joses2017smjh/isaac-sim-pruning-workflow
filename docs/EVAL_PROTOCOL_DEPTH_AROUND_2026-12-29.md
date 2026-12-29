# When the tracked pixel has no depth, read the depth beside it

**Registered December 29, 2026, before the held-back recordings were followed.** The [study of sensor
errors](EVAL_PROTOCOL_SENSOR_ERRORS_2026-12-28.md) found that missing depth is what ends most runs: the confirmed tracker
wants a depth at the one pixel it follows. This is the next version it asked for. No arm moves, and no GPU is used.

## What is new

`perception/depth_around.py`. If the tracked pixel has no depth, the tracker looks at the pixels within 5 pixels of it. It
keeps those whose depth is within 12 mm of where its last accepted point should be now, and takes the median of the five
nearest. With fewer than three it stops, as before. The depth is measured, so there is no limit on how long this may go on.

## A mistake found on the way

The bridge of the earlier study fills a gap too, but it did not keep the filled depth for the next image. The tracker
predicts how its pixel moves from that depth. Without it the prediction was "not at all", so the pixel stood still while the
picture moved on, and the appearance check stopped the run one image later. That is the open question at the end of that
page. The mistake is in the study's code only: the tracker that runs use stops at once when its pixel has no depth. It is
corrected for both, and a test fails without the correction.

## Tried beforehand, on the development half only

122 recordings of 30 spurs, seeds 100 and 101. Circles of 3, 5 and 8 pixels, and 6 and 12 mm.

| Spurs followed, of 30 | Confirmed | Bridge, corrected | Around, 5 px |
|---|---|---|---|
| Clean images | 22.9 | 22.9 | 22.9 |
| Strip beside each edge (holes 1) | 20.9 | 20.9 | 22.9 |
| also 2% of the wood (holes 2) | 13.0 | 21.9 | 23.9 |
| also 10% of the wood (holes 3) | 5.1 | 21.2 | 23.5 |

5 and 8 pixels gave the same, 3 pixels gave less, and the 12 mm changed nothing. I took the smaller circle.

It was misled for 3 spurs at holes 1, against 2 on clean images and 1 for the confirmed tracker, which had stopped before.
One of them makes the same mistake on clean images. So D4 below compares with clean images, and in whole spurs, because one
of 14 is already 7%.

## The test

`tools/score_depth_around.py`, all 114 held-back recordings, five steps, seeds 10, 11 and 12. **Judged on the 14 held-back
spurs whose shoot has no development spur** (11 shoots). The other 10 are reported,
with intervals that take each of them as its own shoot. An interval draws the shoots again. A run is good when the tracker is never
more than 10 mm wrong, accepts no image in which the spur is hidden, and does not stop unless it is hidden.

| | Statement |
|---|---|
| D1 | With 2% of the wood missing it follows more spurs than the confirmed tracker, interval above zero |
| D2 | With the strip alone it follows no fewer |
| D3 | With 2% missing it still follows 90% of the spurs that the confirmed tracker follows on clean images |
| D4 | It is misled for at most one spur more than the confirmed tracker is on clean images, at holes 1 and 2 |
| D5 | On clean images both give the same answers, in every recording |

The confirmed tracker's and the bridge's results on these recordings are known from the earlier study, with other draws and
over all 51 spurs together.

## What follows

- **All hold:** it becomes a setting of the tracker, in Python and in C++, and may be part of the next named set for runs in
  the simulator. The default does not change.
- **D1 or D3 fails:** it stays a study.
- **D4 fails:** it stays a study, because a stop leaves the branch alone and a wrong point does not.
- **D5 fails:** there is a mistake in the code, and no other number counts.

## What this cannot show

- **More finished cuts.** A recording ends where the old run stopped.
- **A real camera.** The strip follows from geometry. The 2% and 10% are my assumptions, and real holes come in patches.
