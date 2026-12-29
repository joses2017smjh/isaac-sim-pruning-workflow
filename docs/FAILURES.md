# How the recorded runs ended

Written by `tools/failure_taxonomy.py` from
[the evidence file](evidence/failure_taxonomy_2026-12-28.json). Do not edit it by hand.

This page covers the 328 closed-loop runs recorded up to December 28, 2026. Each is in exactly one
category, by a committed script. A run that fits none is an error, not an "other".

![Where the spurs ended](demo/failure_taxonomy.svg)

**Of the 56 spurs whose runs got past the start check, 8 have at least one complete run.
34 ended because the spur could not be seen or followed, 11 because the path came too
close to something or touched it, and 3 at the cut.**

| Stage | Ending | What it means | Spurs | Runs |
|---|---|---|---:|---:|
| Before the start | Layout refused by the audit | the start check did not know this set of trees | 7 | 20 |
| Before the start | Robot would start in contact | the arm's start pose touches the orchard | 25 | 57 |
| Seeing the spur | Spur hidden at the start | the wrist camera does not see the spur | 6 | 14 |
| Seeing the spur | Tracking never started | too little texture around the spur's pixel | 2 | 2 |
| Seeing the spur | Tracking points lost | too few points match between two frames, or they disagree | 5 | 9 |
| Seeing the spur | Spur looks different | the patch no longer matches the first image | 2 | 19 |
| Seeing the spur | Depth unusable | the small depth window has holes or sees two surfaces | 11 | 24 |
| Seeing the spur | Jaw covers the spur | fewer than 140 of 169 patch elements are visible | 6 | 9 |
| Seeing the spur | Target jumped | the measured 3D position moved too far in one frame | 1 | 4 |
| Seeing the spur | Low confidence | every check passed, but the combined confidence was low | 1 | 3 |
| Moving to it | Too close to something | a range sensor read less than its minimum | 6 | 31 |
| Moving to it | Touched other wood | contact with something that is not the target | 5 | 24 |
| Cutting | Cut pose lost while closing | the certificate failed after the jaw started | 0 | 4 |
| Cutting | Other wood between the jaws | the jaw's own range reading refused the cut | 0 | 1 |
| Cutting | Cut, but the piece stayed | released, and it did not drop | 3 | 16 |
| Software | Gate's answer came late | the ROS 2 loop timed out | 0 | 0 |
| Done | Cut, recording ended early | the piece fell; the arm was still on its way home | 0 | 6 |
| Done | Complete | cut, the piece fell, the arm returned home | 8 | 82 |
| Tests of the stop itself | Stopped on purpose | a person held it, or the gate was killed as a test | 0 | 3 |
| | **All** | | **88** | **328** |

## How to read it

- **These are not success rates.** The spurs were not drawn at random, and many were
  run again because they had worked or because they had failed. The runs also used
  different trackers, paths and lighting.
- **Spurs and runs differ a lot.** A few spurs were run more than ten times, which is
  why the figure counts each spur once.
- **"Complete" is generous.** One complete run is enough, whatever the other runs of
  that spur did. `by_spur` in the evidence file lists every ending.
- **A stop of the tracker can be the right answer.** When something hides the spur, the
  tracker should refuse. This page says which check refused, not whether it had to.
- **Runs only.** Camera previews, in which the robot does not move, are not here.
- Every run is in the simulator.
