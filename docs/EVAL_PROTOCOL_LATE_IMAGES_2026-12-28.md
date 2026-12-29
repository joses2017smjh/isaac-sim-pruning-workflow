# Images that arrive late, and a camera that stalls

**Registered December 28, 2026, before the replays of part A.** The November runs delayed the
commands. Here the images are late. The robot's own state and the range sensors stay on time.

Every image carries the time it was taken. The gate refuses one that is more than 0.25 s old. In all
runs so far that age was zero, so the check has never had anything to do in a run. This is milestone
P2.2.

## The faults

One cycle is 0.1 s, and the arm goes 4 mm in it.

| Fault | What the controller is given |
|---|---|
| delay of 1, 2 or 3 cycles | every image that many cycles late |
| stall on the way | from the middle of the approach on, the same last image again and again |
| stall at the closure | the same, from the cycle in which the jaw starts to close |

Each comes with one of two stamps. The **true stamp** is the time and the camera pose the image was
taken with. The **wrong stamp** is the time and the camera pose of now. That happens when a driver
stamps an image on arrival, or hands out its last buffer again.

## A rule that may help

`same_picture_is_old`, off by default. A picture that equals the last one in every pixel is taken as
that picture, with its time, its camera pose and its jaw, whatever its stamp says. The age check then
does the rest. A camera has noise, so two real pictures are never equal. It cannot help against a
constant delay with a wrong stamp, because there every picture is a new one.

## Why recordings can answer this

The branch stands still, and the controller goes from where the arm is to where the branch is in the
world. As long as a late image gives the same command, the arm goes where it went and sees what was
recorded. The replay checks every command against the replay without a fault. Up to 1 mm apart
counts as the same. It speaks for a run only up to the first cycle in which they differ.

With a wrong stamp they do differ near the end. From there on the replay only says how wrong the
target is at the recorded poses. What the arm would do needs a live run.

## Part A: the replays (no simulator)

**Recordings.** The same 66 as in the closing-point test: 21 spurs, planned and straight approaches,
cuts and stops. In three of them the spur was hidden at the start, and they are skipped. No recording
is dropped after its result is seen.

**What I have seen.** Two pilot runs, 12261 and 36786 of December 16. Neither is among the 66, though
12261 has another recording there. In both, every statement below held. I also counted equal pictures
in all 251 recordings with images: none in 51,949 pairs, and in the closest pair 7% of the pixels
differ. So A5 is known for the pictures the arm saw then. Equal depth images are common (23,546 pairs),
because the simulator's depth has no noise. The rule looks at the picture only.

**Statements.** Each has to hold in every recording that can show it. A recording that ends by
itself before a stop is due cannot.

- **A0** Without a fault the replay is the recording.
- **A1** With a true stamp, 1 or 2 cycles late changes nothing: the same commands, the same end.
- **A2** With a true stamp, 3 cycles late, the run stops at once with `vision_stale_or_future`, and the
  arm never moves.
- **A3** A stall with a true stamp stops the run. On the way it takes three cycles, with
  `vision_stale_or_future`. At the closure it takes one, with `vision_frame_reused_during_closure`.
- **A4** A stall on the way with a wrong stamp is not noticed: nothing stops the run in the ten cycles
  after it.
- **A5** The rule changes nothing when the images are on time.
- **A6** With the rule, a stall with a wrong stamp stops the run in the same cycle and for the same
  reason as in A3.

The milestone's own prediction was that below the limit the tracking error grows with the delay.
**A1 says it does not**, as long as the stamp is true and the branch stands still.

**What follows.** The rule may be tried in live runs only if A0, A5 and A6 all hold. A1 to A4 are
findings either way.

```bash
python tools/replay_sensor_delay.py --runs <list> --shard k/4 --output <part>
python tools/replay_sensor_delay.py --parts <part>... --output docs/evidence/late_images_2026-12-28.json
```

## What this cannot show

- Whether the arm hits something after an unnoticed stall. No arm moves here.
- A branch that moves. Then an old image is wrong even with a true stamp.
- Delays that change from image to image, or single images that are lost.
- That the rule notices a real camera's stall. A driver may add noise or a counter to a frozen picture.
