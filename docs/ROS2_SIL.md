# ROS 2 software-in-the-loop — September 23, 2026

Updated October 6, 2026. The ROS 2 Humble node consumes timestamp-matched
RGB, optical-Z depth, camera intrinsics and tool poses from subscribed messages.
A tool-pose message triggers the decision for its recorded frame using the
preceding frame's camera bundle. It imports the existing `VisionPruningDemo`
visual controller; no perception or control law is reimplemented.

Target identity, camera world transforms and contact context remain recorded
capture metadata. ToF topics are telemetry in this ROS node; since November 5
the ToF and cut checks run in the C++ safety gate below.

**November 5, 2026.** The two stop-or-go checks now run in C++17 inside ROS 2:
[`safety_gate_node`](#november-5-c-safety-gate) sits between the controller and
the arm and forwards a command only when the time-of-flight clearance check and
the cut check both pass. It made the same call as the Python checks on all
**43,623** recorded control cycles of 217 captures and held the arm on all
**23** injected stopping faults. The same node then gated a live loop in which
ROS 2 drives the simulated UR5e
([protocol](EVAL_PROTOCOL_ROS2_LIVE_LOOP_2026-11-05.md)).

**This is software-in-the-loop. It is not hardware-in-the-loop.** No physical
VL53L8CX, camera or UR5e has been driven by anything here. In the replay below,
proposed commands are published and never actuated; in the live loop they move
only the simulated arm in Isaac Sim.

## Result

The September 23 controller-file replay of capture `21328323` reproduced the
recorded run. That harness calls the controller directly; it did not establish
subscribed-input graph behavior:

| Measure | Result |
|---|---|
| Frames compared | 199 of 200 |
| Decision-state agreement | **199 / 199** |
| Command delta error | median 0.07 mm, p95 0.68 mm, **max 1.995 mm** |
| Stated command tolerance | 2 mm |
| RGB-blackout control | 39 / 39 frames held, 0 approaches or releases |
| Depth-dropout control | 39 / 39 frames held, 0 approaches or releases |

Evidence: [`docs/evidence/ros2_sil_parity_2026-09-23.json`](evidence/ros2_sil_parity_2026-09-23.json),
which records every frame, not just the summary.

![ROS 2 SIL replay: recorded wrist frames with the node's proposed decision and its agreement with the recording](demo/ros2_sil_replay.gif)

The animation above is the replay running: each frame shows the recorded
decision state, the state this node proposed, and how closely the command delta
agreed, against the 2 mm tolerance bar.

The one frame not compared is frame 0, where the capture records
`controller_source_frame_index = -1`: no image had been observed yet. The node
publishes an explicit `hold` with reason `no_camera_observation` and **no pose**,
rather than inventing a command.

### October 6: subscribed-input graph validation

The original node stored received images but its explicit `step_frame` read
images from files; the launch had no callback that advanced the controller.
The repair makes tool-pose callbacks drive the graph from incoming messages.
It matches RGB, depth and intrinsics by capture timestamp, tolerates reordered
delivery, rejects malformed images and latches a no-pose hold when a required
source bundle remains incomplete for 250 ms. It never substitutes the latest
available image or falls back to image files. A new replay is needed after a
stream fault. Image decoding also respects padded rows and big-endian depth.

Validation used actual ROS 2 publishers and subscribers on the same 200-frame
capture, with the servo's image-file readers replaced by functions that fail:

| Measure | Result |
|---|---|
| Received graph decisions | 200, including frame 0's no-image hold |
| Decision-state agreement | **199 / 199** |
| Maximum command delta error | **1.995 mm**, within the unchanged 2 mm reporting tolerance |
| Published pose timestamps | 199 / 199 match capture time |
| Servo image-file reads / manual `step_frame` calls | **0 / 0** |
| Injected fault decisions held | **80 / 80**, zero authorized motion states or nonzero command deltas |
| ROS 2 package tests | **33 passed** in the existing Humble container |

Eight fault scenarios contributed 10 affected decisions each: RGB blackout,
depth dropout, negative depth, missing depth, wrong depth timestamp, wrong
optical frame, malformed depth payload and invalid intrinsics. Blackout and
invalid-depth tracker decisions publish a stationary hold pose; missing or
malformed source bundles publish the hold decision with no new pose.

Evidence: [per-frame graph and fault results](evidence/ros2_graph_parity_2026-10-06.json).
This validates the message path on one simulated capture, not robot deployment
or general target success. The September 23 file-replay result remains separate.

### November 5: C++ safety gate

`ros2/pruning_sil_cpp` now holds the two checks the Isaac recorder runs before
it lets the arm move, ported to C++17 and wrapped in a node every arm command
passes through:

- **ToF clearance** (`sensor_guard`): hold if any usable zone of either sensor
  reads under 6 cm, or if neither sensor has a usable zone for 4 cycles.
- **Cut check** (`evaluate_cut_gate`): hold unless the target is the selected
  branch, the vision is valid and at most 0.25 s old, there is no hazard contact
  (over 5 N), the branch radius is within the demo limit, and the geometry is
  finite. Mouth position (8 mm) and jaw alignment (15°) decide whether the jaw
  may close.

The node pairs each cycle's ToF range images, tool pose, contact wrench, target
estimate and controller proposal by stamp. If both checks pass it forwards the
proposal; otherwise it commands the measured pose and publishes why
(`pruning_sil_msgs/SafetyDecision`). A hold latches for the run, as in the
recorder. Precedence follows the recorder too: operator, then ToF, then the cut
check. Rules that exist only in the node also hold the arm: a missing input
after the timeout, a malformed or wrong-frame message, an operator hold, or the
jaw advancing on a cycle that is not ready to close. The nearest ToF return is
located with the existing C++ deprojection.

**Inputs from the recordings.** `tools/export_gate_parity.py` rebuilds every
cycle's gate inputs from `frames.json`: the fresh ToF grids, the tool pose, the
contact force and the tracker measurement. It runs the Python checks on them
(`isaaclab_pruning.task.safety_gate`) and checks them against what the runs
logged at the time. 217 of 302 captures are live vision runs with telemetry
(81 recorded no frames, 4 had no selected target).

| Rebuilt inputs vs the recordings | Result |
|---|---|
| Cut certificates (flags, reasons, distance, alignment, age) | **43,623 / 43,623** identical |
| First stop of each run | **217 / 217** agree (131 came from these two checks) |
| ToF missing-frame counter | 43,608 / 43,623; all 15 are after a frame-0 stop in Sept 9 job `21222710`, whose recorder stopped updating the counter once stopped |

**C++ against Python.** `tools/validate_safety_gate.py` starts the C++ node and
publishes every rebuilt cycle's six input messages over ROS 2, one cycle at a
time, then compares the node's decision with the Python verdict:

| Measure | Result |
|---|---|
| Cycles where the C++ node made the same call for the same reason | **43,623 / 43,623** (217 captures) |
| Held cycles, C++ / Python | 24,817 / 24,817 |
| Forwarding rule (pass → proposal, hold → measured pose, no jaw advance on a hold) | 0 violations |
| Stopping faults that held the arm from the expected cycle to the end | **23 / 23** |
| gtest parity on the committed 120-cycle fixture | passes (17 C++ tests) |

The 23 faults run on the replayed capture `21328323`, starting at cycle 60:

- **ToF:** both sensors dead or garbage (holds at the 4th cycle, as specified), a 3 cm obstacle.
- **Vision:** 300 ms stale, 50 ms in the future, vision lost.
- **Cut check:** wrong target, not a branch, a 20 mm branch, NaN target, 12 N contact.
- **Malformed or wrong-frame messages:** ToF, tool pose, contact and target.
- **Dropped messages:** a ToF image, the proposal or the target.
- **Other:** a jaw advance without readiness, and an operator hold.

After the first hold, no fault run commanded motion. One case is reported
because it does **not** stop: with only one dead sensor the arm carries on,
because the Python rule pools both sensors. That is a limitation of the rule as
recorded, kept unchanged. (Since December 26 a
[per-sensor rule](#december-26-an-optional-per-sensor-tof-rule) stops it. It
was an option that morning and has been
[the gate's default](#december-26-afternoon-the-per-sensor-rule-becomes-the-default) since that afternoon.)

Evidence: [C++ vs Python and faults](evidence/cpp_safety_gate_parity_2026-11-05.json)
· [rebuilt inputs vs recordings](evidence/safety_gate_input_rebuild_2026-11-05.json),
both produced at `025c1d4` (CPU job 22039665).

**Frame labels.** Recorded tool poses and controller commands are world-frame
values (the UR5e root is 0.7 m up on the bench). Until November 5 the replay
labelled them `base_link`. The replay now labels them `world`, publishes
`world → base_link` from the recorded root pose, and the RViz fixed frame is
`world`.

### November 5: ROS 2 drives the simulated arm

With `PRUNING_ROS2_LOOP=1` the Isaac recorder keeps rendering, stepping and
grading as before, but the controller and the safety gate run as ROS 2 nodes
in this container. The simulated UR5e moves **only** on
`/pruning/gated/command_pose`:

```
Isaac Sim ──RGB, depth, ToF, contact, tool pose, joints──► live_controller ──proposal, target──► safety_gate_node (C++)
    ▲                                                                                                  │
    └──────────────────────────── /pruning/gated/command_pose, /pruning/gated/jaw ◄────────────────────┘
```

Isaac Sim joins the graph through its bundled ROS 2 Humble `rclpy` (standard
messages only). The loop is lockstep: the simulator waits for each gated
command, so transport time never becomes simulated time. Message delay is
modelled in simulated time instead, as described in the
[protocol](EVAL_PROTOCOL_ROS2_LIVE_LOOP_2026-11-05.md).

**Smoke run (exploratory).** On the known target (14944, source light,
baseline controller), the first ROS 2-driven run passed all 17 sequence checks.
The piece dropped 0.809 m and the arm returned within 0.25 µm of home. Every
frame carried a gate decision, and frames 1–199 applied exactly the gated
command (frame 0's answer was not recorded by that revision). The median
round trip from sensor publish to gated command was 1.9 ms. The registered
delay sweep and the panel Hold run are in the protocol.

#### Live-loop rehearsal on CPU

`tools/rehearse_ros2_loop.py` drives the same bridge class Isaac Sim uses, on
CPU, with a recorded capture's bundles in the recorder's causal order. This is
open loop (recorded poses do not respond), so it checks the message path, not
control. On the 14944 baseline repeat at `f0d57a2`:

- all 201 bundles were answered;
- the ROS 2 controller matched the recorded in-process decision state, motion
  phase and cut phase on **200/200** cycles;
- the gate held none.

With the operator panel running and clicking its own Hold button after 60
decisions (`da918c5`), the gate held the next cycle with reason `operator_hold`.
No passing decision followed the press. The panel showed 201/201 decisions and
received 201/201 wrist frames.
[Evidence](evidence/ros2_live_loop_rehearsal_2026-11-05.json) ·
[panel](OPERATOR_PANEL.md).

### Where the small disagreement comes from

The evidence reports two errors, because they mean different things. The
tracker's estimated branch position differs from the recording by a median of
**2.7 mm**, while the proposed command differs by a median of **0.07 mm** — the
measurement error is the larger of the two.

That ordering is the interesting part. The tracker is iterative: its feature set
evolves from frame 0, so any floating-point difference between this host and the
recording host accumulates in the position estimate. The command is a *bounded*
step toward that estimate, so the bound attenuates the accumulated perception
difference rather than passing it through. A command error larger than its
measurement error would have pointed at the control path; it does not.

Two hypotheses were tested and rejected. Rebuilding with OpenCV 4.11.0, the
version the capture was recorded with, produced **identical** numbers, so the
OpenCV version is not the cause. Decision states agree exactly in every frame,
so the divergence never changes a decision.

### November 22: what the November 5 numbers contain

Three limits found on re-reading the November 5 work. None changes a
registered verdict. [Evidence](evidence/gate_evidence_audit_2026-11-22.json),
written by `tools/audit_gate_evidence.py` at `2da51ce`.

**How many parity cycles carried a decision.** A hold latches for the run, so
once a run has held, every later cycle is a hold whose outcome was already
fixed. Of the 43,623 matching cycles:

| Cycles | Count |
|---|---|
| Passing, before any hold | 18,806 |
| The first hold of a run | 145 (87 vision invalid, 30 ToF clearance, 24 hazard contact, 4 lost during closure) |
| **Cycles where the gate had a decision to make** | **18,951** |
| After a latch | 24,672 |

72 of the 217 captures never held. The recordings contain only those four
first-hold reasons; every other rule is covered by the 23 injected faults alone.

**The freshness check never fired in the live loop.** The gate holds when
vision is more than 0.25 s old. In all 2,613 decisions of the 13 registered
live-loop runs the age was 0 s. The controller stamps each target estimate with
the capture time of its own frame (`vision_timestamp_s=float(time_s)` in
`VisionPruningDemo.observe`), and the modelled delay held back arm commands,
not images. The check is exercised by two injected faults (300 ms stale, 50 ms
in the future) and has not fired in closed loop.

**Which gate inputs are independent of the controller.**

| Input | Comes from | Independent of the controller |
|---|---|---|
| ToF ranges | the simulator's sensors | yes |
| Tool pose | the simulator's arm state | yes |
| Contact force | the simulator's contact sensing | yes |
| Target position, vision valid, vision time | the controller's tracker | no |
| Target id, label, axis, radius | configuration, passed through the controller | no: the id and label checks compare a configured value with itself |
| Cut phase and detached flag | the controller's own report | no |

So the gate catches a controller that crashes, goes silent, sends malformed or
wrong-frame messages, or reports a lost or stale track. It cannot catch a
tracker that confidently reports the wrong place, because the mouth-distance
check compares the measured pose with the controller's own estimate. The
October 6 sweep's 530 control shows the case: during closure the tracked target
drifted about 5.5 mm while the tracker still reported tracking and the
recorded piece pose did not move
([result](EVAL_PROTOCOL_HOLD_SWEEP_2026-10-06.md#result--november-22-2026)).
That drift pushed the mouth distance past 8 mm and the cut stopped; had it
stayed inside the tolerance, nothing in the gate could have told. The next step
is an input the controller does not produce.

**A correction made here on November 25 was wrong and is withdrawn.** It said
the ToF sensors cannot see the jaw mouth because they sit 144 mm along the
pruner's axis and the mouth is at 70 mm. Those two offsets are in different
frames. The sensor sites are 144 mm from `mock_pruner__base`
(`TOF_SITE_OFFSETS_M`); the mouth is 70 mm from the control-tool frame
(`DEMO_MOUTH_OFFSET_TOOL_M`), and that frame is itself 160 mm from the same base
(`ur5e_pruner.yaml`). In one frame the mouth is 86 mm **ahead** of the sensors
and 47 mm to the side of each: about 29° off each sensor's axis, at the inner
edge of its field of view (24° half-width, 32.5° on the diagonal). The recorded
sensor positions confirm it.

### November 25: what could witness the target in the mouth (exploratory)

`tools/study_mouth_evidence.py` re-casts candidate sensor readings on the CPU at
recorded tool poses, and at poses displaced from them, against the exported
orchard ([evidence](evidence/mouth_evidence_study_2026-11-25.json), at
`b144d6c`). Eleven runs that reached closure, nine distinct targets.
Exploratory: no threshold here is final, and nothing in the gate changed.

**Two of the eleven runs are not physical scenes.** Both are on target 530. That
spur lies in the orchard's ground relief, and in both runs the wrist camera, the
tool point and the jaw mouth are beneath the ground surface: the ground is
5.9 and 6.6 mm above the mouth and about 161 mm above the camera. The
simulation does not react to it: the relief is drawn and nothing collides with
it, and the simulated ToF sensors cast against the trees only. In the other
nine runs the ground is 350 mm or more below the mouth. The counts below
are for those nine runs (8 distinct targets, 333 poses); the two 530 runs are
described separately.

**The offline caster reproduces the simulated ToF sensors.** Its criterion was
fixed before the first run. Re-cast at the recorded sensor poses against the
trees, the two ToF grids agreed on validity in 110,207 of 110,208 zones, and
all 29,350 zones valid in both agreed within 1 mm (the largest difference was
0.03 mm).

**The depth image agrees in all eleven runs once the ground is in the mesh
set.** Around the pixel the mouth centre projects to, a 9 × 9 pixel patch of the
recorded depth image was compared with casts through the pixel centres. With
the trees alone, nine runs agreed on all 81 pixels and the two on target 530
agreed on 2 and 36. With the ground relief added, all eleven agree on all 81.
That is how the ground was found.

**Truth, from geometry only.** Nine segments cross the jaw gap. *Between the
jaws*: any of them intersects the target. *At the mouth centre*: the middle one
does. The second definition alone was the first pass; both are reported because
of what it showed, so neither is a registered definition.

At the frame the cut became ready, in the nine runs:

| | Result |
|---|---|
| Target between the jaws | 9 of 9 |
| Target on the segment through the mouth centre | **0 of 9** |
| Where the target centre was | 9.4 to 12.8 mm ahead of the mouth centre along the tool axis, toward the jaw tips |
| ToF: a first return inside the mouth box | 9 of 9, from 1 to 3 zones, all but one of them on the target |
| Beam grid: any beam blocked | 9 of 9 |
| Camera: the surface along the ray through the mouth centre is in the mouth box | 7 of 9 |

Then the whole tool was displaced from that pose along the jaw's three axes:

- **The cut closes near the jaw tips.** The tool advances about another 2 mm
  before the jaws start to move, which leaves the target centre 7.7 to
  11.1 mm ahead of the mouth centre; the closest spur has a 4.5 mm radius.
  Across all 54 recorded closing frames the target was between the jaws in every
  one and on the centre segment in none. From the ready pose, moving the tool
  10 mm forward puts the target on the centre segment in 9 of 9 (2 at 5 mm,
  8 at 15 mm, 0 at 20 mm, where it has passed the centre). Moving it 5 mm back
  leaves the target between the jaws in 6 of 9, and 10 mm back in 0.
- **The ToF sensors are a weak witness.** They see the target at closure only
  because it sits ahead of the mouth centre. With the tool 15 and 20 mm forward
  they report a return in the mouth box in 2 and 1 of 9 runs, although the
  target is between the jaws in 8 and 9. The likely cause is that the mouth
  centre lies in the strip between the two fields of view; that was not tested
  separately. With the tool 10 mm back they still report one in 7 of 9, where
  the target is between the jaws in 0.
- **A beam grid across the gap follows the geometry**, as it must: it is the same
  nine segments against every mesh. It reported the target in all 203 poses
  that had it between the jaws. In 11 of the 130 poses that did not, a beam was
  blocked by other wood. A single beam through the mouth centre would have
  refused every recorded cut.
- **One camera ray is fragile.** It agreed in 115 of the 203 poses with the
  target between the jaws. At the ready pose it says in for 7 of 9; shift the
  tool 5 mm along the closing axis and that becomes 9 of 9 one way and 1 of 9
  the other. It also shares the camera with the tracker.

**Target 530.** With the ground in the mesh set, every channel on 530 reads the
ground as well as the spur: two of the nine beams are blocked by ground at the
ready pose in both runs, the camera ray through the mouth centre ends on ground
in both, and the nearest usable ToF return would be the ground at the sensor's
30 mm minimum range, where the trees-only sensor recorded 70 to 71 mm. The gate's clearance limit is 60 mm, so
a ToF sensor that saw the ground would have stopped the arm before the cut.
In control 530's failed closure the target was between the jaws from frame 68 to
the stop at frame 76, and at least one ToF zone returned from it inside the
mouth box in every one of those frames, while the tracker's mouth distance rose
from 6.0 to 9.7 mm. The spur did not move relative to the jaws; the measurement
did. So that stop came from the tracker, and a second witness that can only
veto would not have changed the run. What an approach from beneath the ground
means for earlier results that used 530 as the control has not been assessed
(see [PENDING.md](PENDING.md)).

**The case a second witness is for** is a confident track with nothing between
the jaws. No recording contains one, so it has to be injected.

**Limits.** Nine usable runs and one family of approach poses. The displacements
are pure translations. The jaws are in no mesh set, so a real sensor may also
see its own jaws. The depth thresholds (0.5 mm, 95% of the patch) were chosen
after seeing the data. Depth is exact. Counts, not rates.

*How this section changed on November 25.* The first version (`64aa8c5`) pooled
all eleven runs, cast against the trees alone, and blamed a silhouette edge for
the depth mismatch on target 530; that reason was never tested and was wrong.
The second (`7c5673a`) reported the mismatch as an unidentified surface. This
version identifies it as the ground relief and separates the two 530 runs. The
caster validation and the truth tables for the nine runs did not change.

### November 25: a jaw-presence input for the gate (replay)

The gate gained one optional input the controller does not produce: how many
beams of a nine-beam grid across the jaw gap are blocked. It is off by default.
With `jaw_presence_min_beams` above 0, closure is authorized only while that
many beams are blocked, and a closure that continues with fewer stops. Nothing
in the simulation publishes the reading yet; `tools/cast_jaw_beams.py` computes
it offline at recorded tool poses. The predictions were registered before the
replay ([protocol and result](EVAL_PROTOCOL_JAW_PRESENCE_2026-11-25.md#result--november-25-2026)).

| | Result |
|---|---|
| Off: the node against the November 5 verdicts | 43,623 of 43,623 cycles; 23 of 23 faults as before |
| On, recorded-pose reading: recorded cuts changed | 0 of 205 captures (42,001 cycles) |
| On, every beam clear: closures stopped before the jaw moved | 87 of 87 |
| On, tool 20 mm short of the spur: closures refused | **82 of 87** (registered prediction: all; refuted) |
| A dropped or malformed reading holds | 3 of 3 |

The refuted row matters most. In 5 captures, all on target 8235, other wood
crossed a beam with the jaw 20 mm short of the spur, and the gate let the
recorded closure through. One blocked beam says something is in the gap, not
that it is the target.

A second rule was then designed on half of the recordings and tested on the
other half, registered first ([protocol and result](EVAL_PROTOCOL_JAW_READING_2026-11-25.md#result--november-25-2026)). It reads how far
across the gap each beam's obstruction is and asks for one centred spur and
nothing else. On held-out captures it refused 48 of 48 jaws that stopped short and
accepted 14 of 707 displaced poses without the target (the one-beam rule: 105).
It also stopped one recorded cut on a target other than 8235 (42 of 43 kept; the
prediction was all), and it refuses every recorded cut that has other wood between the
jaws. It is Python only and was not built into the gate. *(On December 16 it
was; see the next section.)*

The same cast put the ground relief in the mesh set and checked every capture:
in 28 of 233 the tool point is beneath the orchard's visual ground, on six
targets including 530. Those captures were set aside here and are listed in the
result. A fuller [audit](GROUND_AUDIT_2026-11-25.md) followed: it adds the arm's
links, checks every capture against its own depth images, and counts 29.

### December 16: the ranged jaw reading in the gate

The user decided that a cut with other wood between the jaws should be refused,
so the November 25 rule is now an optional input to both gates (`e54447a`),
off by default. With `jaw_reading_enabled`, the node reads
`/pruning/jaw/ranges`: the jaw gap and, for each beam, the range from each jaw
to the first surface (-1 when a side sees nothing). A beam blocked from both
sides counts as the spur when its obstruction is centred within the limit and
is no thicker than the target's diameter plus 2 mm; any other blocked beam is
foreign. Closure is authorized only with at least two spur beams and no foreign
beam. A closure that continues on any other reading stops and latches
(`jaw_reading_refused_during_closure`); a missing or non-finite reading holds
(`jaw_reading_missing`); a malformed message is an input fault
(`invalid_jaw_ranges`). The centre limit is a parameter. It was built with 6 mm,
the registered limit, as its default. Since the
[fresh-closure result](EVAL_PROTOCOL_FRESH_CLOSURES_2026-12-16.md#addendum--december-16-2026-evening-8-mm-is-now-the-default)
the default is 8 mm (see below).

| Check | Result |
|---|---|
| Off: the node against the verdicts stored on November 25 | 48,223 of 48,223 cycles over 237 captures; 23 of 23 faults held. Today's Python reference also reproduces all 48,223 (`tools/replay_reference_against_stored.py`) |
| The rule against recorded readings, Python and C++ | 363 of 363 fixture readings at 6 mm and at 8 mm; in Python, all 3,224 distinct readings give the exact answer |
| On: the node against the Python reference, recorded pose at 6 and 8 mm and tool 20 mm short | 53,733 of 53,733 cycles in 261 scenarios (87 closure captures × 3) |
| Same outcome per capture as the November 25 scorer (6 mm) | 87 of 87 closure captures |
| Tool 20 mm short: closures refused before the jaw moved | 48 of 48 held-out (as registered on November 25) and 39 of 39 on the design half |
| A dropped or malformed reading holds | 3 of 3 |

These are checks that the gate implements the rule, not new evidence that the
rule is right: both halves of the recordings had already been seen, and the
readings are cast offline with exact geometry. On recorded poses the gate stops
12 of 87 closures at 6 mm and 11 at 8 mm (the 8175 cut is kept at 8 mm). Those
counts pool both halves and are not a result.

**One difference from the registered code.** The gate compares its limits
inclusively with a 1 nm allowance. Casts round ranges to 0.1 mm, so many beams
sit exactly on the 6 mm limit; without the allowance, float rounding refused 131
readings at recorded poses that the registered millimetre code accepts. With it
the gate gives the exact answer on every recorded reading. The registered code
itself differs from the exact answer on one: a displaced open-jaw pose with the
target between the jaws, at exactly 6.0 mm, which it refused and the gate
accepts. Details and the per-capture reconciliation are in the
[protocol addendum](EVAL_PROTOCOL_JAW_READING_2026-11-25.md#addendum--december-16-2026-built-into-the-gate).

The first harness run (`22431185`) matched every jaw-reading cycle but failed
its jaw-presence part: in 2 of 261 presence scenarios one command was reported
missing while the decision and jaw had arrived. The node publishes the three on
separate topics and rclpy does not order callbacks across topics, so the harness
now fills in commands that arrive after the last cycle and counts them
(`late_commands`). The node did not change. In the rerun (`22431278`, `22431279`, at `ad89b04`)
one command arrived late in the parity sweep and none with the jaw readings on; every
check passed. Evidence: [reading off](evidence/jaw_reading_gate_off_2026-12-16.json),
[readings on](evidence/jaw_reading_gate_harness_2026-12-16.json),
[reconciliation](evidence/jaw_reading_gate_reconcile_2026-12-16.json).

**8 mm default, December 16, evening.** The fresh-closure protocol registered
that 8 mm would be the limit if its W1 to W3 held. They held, so all three
defaults moved from 6 mm to 8 mm together: `JawReadingConfig`, the C++
`JawReadingConfig`, and the node parameter `jaw_reading_centre_max_m`. The
reading stays off by default. The harness always passes both limits
explicitly, so its checks do not depend on the default. The tests that check
6 mm behaviour now set it themselves, and a test checks that the Python and
C++ defaults agree. The costs (a limit chosen after seeing the data, one more
false acceptance on the fresh casts, 0.9 mm of margin on 8175) are in the
[addendum](EVAL_PROTOCOL_FRESH_CLOSURES_2026-12-16.md#addendum--december-16-2026-evening-8-mm-is-now-the-default).
The container build, all 35 C++ tests and both harness runs were repeated at
`38af092`, and every count above came out the same. With the reading off,
48,223 of 48,223 cycles matched and 23 of 23 faults held (`22434017`). With it
on, 53,733 of 53,733 cycles matched, 87 of 87 short jaws were refused and 3 of
3 input faults held (`22434018`). Evidence:
[reading off](evidence/jaw_reading_gate_off_8mm_default_2026-12-16.json),
[readings on](evidence/jaw_reading_gate_harness_8mm_default_2026-12-16.json).
The earlier files are unchanged.

### December 26: a simulated sensor publishes the reading in a live run

Until now the readings were cast offline at poses a finished run had recorded.
At `963d872` and `5ec2f7d` the simulation can produce them while it runs, so
the gate can act on one in closed loop. The gate, the rule, the controller and
the grader did not change.

```
Isaac recorder: jaw-range sensor (nine beams, from each jaw face)
    │  std_msgs/String, JSON           /pruning/sim/jaw_ranges_raw
    ▼
pruning_sil.jaw_range_relay (its own process)
    │  pruning_sil_msgs/JawRanges      /pruning/jaw/ranges
    ▼
safety_gate_node (C++), started with jaw_reading_enabled and its three limits
```

- **The sensor** (`isaaclab_pruning.sensors.jaw_range_sensor`) casts the grid
  against the exported orchard meshes, placed as the run placed them, at the
  measured tool pose, the jaw closure drawn in that frame and the measured pose
  of the selected piece. Ranges are rounded to 0.1 mm. It is exact geometry
  computed in the recorder's process, an ideal sensor, not a rendered one.
- **Why a relay.** Isaac Sim's bundled ROS 2 can only load standard messages,
  so the reading leaves it as JSON on a string topic. The relay turns it into
  the typed message the gate already reads. It is a separate process that
  imports nothing from the controller, because the reading exists to be an
  input the controller cannot touch. It drops a malformed reading, so the gate
  then holds on a missing input, and it waits for the gate's subscription
  before it publishes anything.
- **No default limit in a run.** The recorder refuses the jaw-reading switch
  without a centre limit, the gate is started with all three limits on its
  command line, and the launcher's configuration check compares the recorder's
  report, the limits sent and the gate's own first decision.

Checked on CPU before any simulator run:

| Check | Result |
|---|---|
| The sensor against the stored offline casts, at every recorded cycle of 243 captures | 900,017 of 900,018 beam sides identical in 50,001 readings; one differs by 0.1 mm; the rule's answer is the same on every reading at 6 and 8 mm |
| The same with the tool 20 mm short or displaced | 7 of 973,242 sides differ by 0.1 mm; no answer changes |
| The recorder's mesh loader against the offline tool's | the same 24 meshes |
| Rehearsal on a recorded 14944 run, real relay and gate, 8 mm | 201 of 201 bundles answered; the gate never holds; the reading is accepted on 12 cycles from frame 66; the jaw reaches 1.0 |
| Rehearsal on a recorded 8235 run | first hold on frame 72's bundle, `jaw_reading_refused_during_closure`, three spur beams and three foreign; the jaw stays at 0.0 |
| The relay, in both rehearsals | 201 readings received, 201 relayed, none rejected |

Evidence: [sensor](evidence/jaw_range_sensor_check_2026-12-26.json),
[14944](evidence/jaw_reading_live_rehearsal_14944_2026-12-26.json),
[8235](evidence/jaw_reading_live_rehearsal_8235_2026-12-26.json), all from a
clean clone of `5ec2f7d`. The rehearsals are open loop, so they test the message
path and the gate's answer to those readings, not what the arm does next.

The first run of the sensor comparison, at `963d872`, reported 400 changed
answers at 8 mm. The sensor was right and the comparison was wrong: it built one
sensor per placed scene, but the sensor also depends on the jaw's roll and the
spur's radius, which differ between captures of one spur. That output is marked
void and is cited nowhere. `5ec2f7d` builds a sensor per roll and radius, with a
test.

Two live runs, one cut the rule keeps and one it refuses, are registered in the
[protocol](EVAL_PROTOCOL_JAW_READING_LIVE_2026-12-26.md).

**Result (December 26).** Both ran in Isaac Sim on an A40 from the frozen
`60c3c2c`, and all five registered predictions are supported
([result](EVAL_PROTOCOL_JAW_READING_LIVE_2026-12-26.md#result--december-26-2026),
[verdicts](evidence/jaw_reading_live_verdicts_2026-12-26.json)):

| | Kept: tree1 14944 | Refused: tree0 8235 |
|---|---|---|
| Bundles with a reading, and decisions with the reading on | 201 / 201 | 201 / 201 |
| What the gate did | never held; accepted the reading on 12 cycles | held on frame 72's bundle, `jaw_reading_refused_during_closure`, three spur beams and three foreign |
| Gated jaw | reached 1.0 | 0.0 in every cycle |
| The piece | released after frame 77 | at its starting pose in 200 of 200 frames |
| The arm after the decision | cut, retreated, home | motionless from frame 73 (`stopped_failure`) |
| Grader | 17 of 17 | fails, as it must: no detachment |
| Node against the Python reference, live cycles | 0 of 200 differ | 0 of 200 differ |
| Published readings against the offline cast, beam sides | 1,404 of 1,404 before the release | 3,600 of 3,600 |
| Sensor read time, median | 8.5 ms | 9.7 ms |

One run per spur, both spurs seen before, with a sensor that reads the
simulator's own meshes exactly. It shows the path works in closed loop in
simulation. It is not a success rate, not a test of the 8 mm limit, and not a
hardware result.

### December 26: an optional per-sensor ToF rule

Since November 5 the fault table has carried one fault that does not stop the
arm: a single dead ToF sensor. The clearance check pools both sensors, so a
cycle only counts as blind when neither has a usable zone. With one sensor
gone, half the field of view is unguarded and no reason says so.

At `156a0e7` the gate has a second, optional counter. With
`tof_sensor_missing_frames` above 0 it counts each sensor on its own and holds
with `tof_left_missing` or `tof_right_missing` once one of them has had no
usable zone for that many cycles in a row. The reason sits directly after the
pooled ToF reason in the precedence, and it latches like any other hold.
**It was off by default when this section was written, and has been
[on by default](#december-26-afternoon-the-per-sensor-rule-becomes-the-default) since that afternoon.** At 0 no counter runs and
the decision is the one the gate made before. The Python reference, the C++ gate and the node parameter
changed together; the decision's JSON mirror carries the limit and both
counters.

From a clean clone of `156a0e7` (CPU job `22519129`), the node was rebuilt and
driven over ROS 2 as on November 5:

| Measure | Result |
|---|---|
| Rule off (the default): cycles where the node made the reference's call for the same reason | **51,623 / 51,623** (254 captures); 25,197 held cycles in both |
| Rule off: stopping faults held from the expected cycle to the end | **23 / 23**; one dead sensor still does not stop the arm |
| Rule on at 4 cycles: one sensor dead, or reporting garbage, from cycle 60 | held at cycle 63 with that sensor's reason, **3 of 3**, to the end of the run |
| Rule on: one sensor silent for 3 cycles | not held, as specified |
| Rule on: the six recordings with a cycle where one sensor alone was blind | node and reference agree on every compared field in **6 of 6**; no first hold moves |
| C++ tests in the container | 40, none failing (35 before; the five new ones are for this rule) |

**What the rule would cost on recordings.** The Python reference was replayed
with the rule off and on over 254 stored captures, 51,623 cycles
([file](evidence/tof_per_sensor_replay_2026-12-26.json)). One sensor alone was
blind in 51 cycles (36 left, 15 right) spread over six captures; both were
blind together in 15.

| Limit (cycles in a row) | Captures whose first hold changes | Of those, runs the gate otherwise never stops |
|---|---|---|
| 1 | 6 | 2 |
| 2 | 4 | 1 |
| 3 | 1 | 1 |
| 4 | 0 | 0 |
| 5, 6, 8 | 0 | 0 |

**The margin at 4 is one cycle.** The longest silence of one sensor in a run
the gate lets finish is three cycles (the right sensor in the October 6 sweep
run on tree1 36786, a run that passed). The harness uses 4 because it is the
pooled rule's limit, and that number was kept after these counts had been
seen, so the table measures a cost on known data. It predicts nothing.

What this does not show:

- **Recordings are of working, ideal sensors.** How often a real 8×8 sensor
  returns nothing on thin wood is not known here, and 4 may be too tight on
  hardware.
- **No simulator run has had the rule on.** Every number above is a replay or
  an injected fault on CPU. (One has since, that afternoon:
  [result](EVAL_PROTOCOL_TOF_PER_SENSOR_LIVE_2026-12-26.md#result--december-26-2026).)
- **The two live runs of December 26 are not in the 254.** They were still
  recording when this ran.
- **The harness compares the node's decision, not the mirrored counters.**
- **Whether it becomes the default is not decided.** That is a change to what
  stops the arm, and it is the user's call. (Decided that afternoon: the user
  asked for it, on a condition registered before the run that met it.)

Evidence: [replay](evidence/tof_per_sensor_replay_2026-12-26.json) ·
[node harness](evidence/tof_per_sensor_harness_2026-12-26.json).

### December 26, afternoon: the per-sensor rule becomes the default

On December 26 the user was shown the open decision "per-sensor ToF rule as
the default" and asked for it. The condition was registered before the run
that tested it
([protocol](EVAL_PROTOCOL_TOF_PER_SENSOR_LIVE_2026-12-26.md#what-the-result-does-to-the-default)):
the default changes only if one live simulator run with the rule on is its
row, is not stopped by the rule, and makes its cut. It did
([result](EVAL_PROTOCOL_TOF_PER_SENSOR_LIVE_2026-12-26.md#result--december-26-2026)).

**What changed.** A gate that is given no limit now runs the rule at 4 cycles.

- **One number in three places.** The C++ gate and the node's parameter take
  it from `kTofSensorMissingFramesDefault`; the Python reference has
  `TOF_SENSOR_MISSING_FRAMES_DEFAULT`. A test pins them to each other and to
  the copy the runner keeps.
- **0 is still off, and has to be stated.** `tof_sensor_missing_frames:=0` on
  the node, or `tof_sensor_missing_frames=0` on the reference.
- **A live run can state a limit, state 0, or state nothing.** Stated, the
  limit travels to the gate's command line as before. Unstated, the gate runs
  its default, and the runner counts the run as its row only if the gate's
  own first decision carries that default.
- **Recorded runs are replayed as they were.** `tools/gate_replay.py` still
  replays with the rule off unless a limit is passed, and
  `tools/export_gate_parity.py` states 0: its verdict is the gate's base
  rules, the baseline the harness reports changes against. A score of a
  stored run must not move when a default does.
- **The harness runs the node at its default.** `tools/validate_safety_gate.py`
  compares the node with the reference at the same default on every recorded
  cycle, checks that every decision logged that limit, and counts what the
  default changes against the exported verdict. One dead sensor is now among
  the stopping faults. The old expectation, that it does not stop, is kept as
  a scenario with the rule switched off by an explicit 0.
- **The in-process recorder is unchanged.** It runs without ROS, calls the
  pooled check directly and has no per-sensor rule.

From a clean clone of `da897f4` (CPU job `22525038`, dgxh-3, 12:13), before
that commit was pushed, the node was rebuilt and driven over ROS 2 with no
limit stated, so with its default. The cycles are the morning's export, reused
and checked by hash: the same 254 captures, none of them from that
afternoon.

| Measure | Result |
|---|---|
| Default on: cycles where the node made the reference's call for the same reason | **51,623 / 51,623** (254 captures); 25,197 held cycles in both, as with the rule off |
| Decisions that logged the default limit of 4 | 51,623 / 51,623 |
| Recorded cycles where the default turns a pass into a hold, or a hold into a pass | **0** |
| Recorded cycles where only the reason's name changes | 20, all on cycles that were already held |
| Stopping faults held from the expected cycle to the end | **24 / 24**; one dead sensor is now among them and holds at its fourth cycle with `tof_left_missing` |
| Both sensors dead | still `both_tof_missing_4_frames`: the pooled reason comes first |
| One dead sensor with the rule switched off by an explicit 0 | not held, and every decision logged limit 0 |
| The live graph rehearsed on the stored 14944 run with no limit stated | 201 of 201 decisions logged limit 4; no hold, both counters at 0 |
| Tests in the container | 39 Python and 41 C++, none failing |

Evidence: [node harness, default on](evidence/tof_per_sensor_default_harness_2026-12-26.json)
(sha256 `ec6a8b90…`). The 20 renamed cycles are all in
`artifacts/isaac_render/job_21222710`, a capture of 60 cycles that is held
from its first cycle with the rule off as well.

What this does not show:

- **The rule catching a dead sensor in the simulator.** The simulated sensors
  do not fail and the live loop has no switch to make one fail. In the live
  run no sensor was blind in any cycle. The catch is shown on CPU only, with
  injected faults.
- **That 4 cycles suits hardware.** The margin on recorded runs is one cycle,
  the limit was kept after those recordings had been seen, and the recordings
  are of ideal sensors. A real 8×8 sensor that returns nothing on thin wood
  for four cycles in a row would now stop the arm.
- **More than one live run.** One spur, run many times before.

### December 26: what the arm side does when the gate dies

Since November 5 the gated command is the only command the simulated arm
obeys. That leaves a question the gate cannot answer about itself: what
happens when the gate stops answering. The simulator's arm side
(`RosControllerProxy` in `hpc/inner/ros2_loop_bridge.py`) already had an
answer. No test touched it, and no gate had ever been killed.

**What the code does.** For each sensor bundle the arm side waits for the
gate's command, jaw command and decision, and for the controller's evidence.
If any is missing when the wait ends (`PRUNING_ROS2_WAIT_S`; 120 s when this
was written, 30 s since that afternoon, see the end of this section), it stops
for the rest of the run:

- the command it returns is the pose the arm is measured at, with the reason
  `ros2_loop_timeout`;
- it publishes no further bundle, so nothing can answer it again;
- the jaw command stays where the gate last put it.

A graph that never connects fails earlier. The recorder waits for the
controller and the gate before it builds the arm side
(`PRUNING_ROS2_GRAPH_WAIT_S`, 900 s). A failure there ends the run as a
runtime failure before its frame loop, the only place a controller or gate
command is applied. The simulation has stepped before that point only to
settle: 120 steps that hold the arm at its default joint positions.

In the recorder the hold is applied on every remaining frame, and it follows
the measurement: each frame it commands the pose measured at that frame, not
one latched pose. This is read from the recorder's code; the rehearsal below
drives the arm side's classes and does not run the recorder.

**Tests.** `tests/test_ros2_loop_gate_loss.py` pins this with a fake bridge
and no ROS 2:

- an unanswered bundle gives a hold at the measured pose;
- the hold is latched, and nothing more is published even if answers resume;
- the jaw command is frozen;
- a gate that refuses is passed on with the gate's own reason, not as a
  timeout.

**A rehearsal with a real gate death.** `tools/rehearse_gate_loss.py` runs
three scenarios in the SIL container on CPU, on the first 90 frames of the
recorded capture of the known cut (14944). Each scenario has its own
controller and C++ gate, and is driven through the two classes the simulator
uses. CPU job `22520817`, from a clean clone of `4157bc0`:

| Scenario | What happened |
|---|---|
| Nothing killed | The gate answered 91 of 91 bundles, and its jaw command went on to fully closed |
| The gate killed after 77 decisions, with the jaw two thirds closed | The bring-up killed its own gate child (SIGKILL, return code −9). The next bundle went unanswered. The arm side waited its 60 s and then stopped: all 14 commands from there on were the measured pose (offset 0), with `ros2_loop_timeout`. It had published 78 bundles and published no more. The jaw command stayed at 0.667 |
| No gate at all | The graph did not connect within 30 s: one controller, no gate. No bundle was published |

All nine of the tool's checks hold. Up to the kill, the gate answered the 77
bundles as it did with nothing killed: the same decisions, and commands that
differ by 0.

**The kill switch.** `live_bringup --kill-gate-after-decisions N` is fault
injection, and it is off at its default of 0. With N above 0 the bring-up
kills the gate child it started, by its handle, once N decisions are logged,
and its summary says when. The live job passes the flag only for a run whose
plan names `gate_kill_after_decisions`. No design does, so no live run can
turn it on today.

What this does not show:

- **Not an arm standing still.** The rehearsal replays recorded poses, which
  do not respond to commands, and no physics runs. It shows what the arm side
  is told to do.
- **The hold follows the measurement.** It commands the pose measured at each
  frame. If the arm drifted, the hold would drift with it. A live test would
  have to measure how far the tool travels after the hold.
- **Not a real-time bound.** The loop is lockstep: no simulated time passes
  while the arm side waits. So "it stops on the first unanswered bundle" is
  true by construction. The wait itself is wall-clock time, 120 s in a live
  run and 60 s here, and a real arm would spend it with no fresh command.
- **The wait is long against what has been recorded.** In the 23 stored live
  runs that recorded timing (5,222 answered bundles), the slowest answer took
  1.63 s, on a run's first bundle. No stored run has timed out. A shorter wait
  is a change to what stops the arm, and it is not made here.
- **Not a watchdog on the actuator side.** This is the simulator's own wait.
  A real driver needs its own deadline, and the gate is neither
  lifecycle-managed nor behind a standard control interface. None of that is
  built. *(Since [December 28](#december-28-the-arms-own-side-a-deadline-that-needs-nobody-else)
  it is, for an arm in memory.)*
- **Only the gate's death was rehearsed.** The wait covers a missing answer
  from either node. A dead controller, a dead relay and a gate that hangs
  without dying were not run.
- **No simulator run.** Killing the gate in a live run needs GPU time that
  has not been approved.

Evidence: [rehearsal](evidence/gate_loss_rehearsal_2026-12-26.json).

**Changed later on December 26: the wait is 30 s.** The user asked for the
open decisions to be acted on, and this was one of them. `ANSWER_WAIT_S` in
`hpc/inner/ros2_loop_bridge.py` is now 30 s. It was 120 s in everything
above. 30 s is about eighteen times the slowest recorded answer.

- **What it changes.** A silent gate now costs 30 s of wall-clock time before
  the hold, and an answer slower than 30 s now stops the run with
  `ros2_loop_timeout`. The simulation is paused while the arm side waits, so
  no simulated behaviour changes.
- **What it risks.** A slow answer that is not a dead gate, for example a
  stalled file system under the controller, would now end a run that the
  longer wait would have let finish. None of the recorded answers came near
  it, and such a stop is labelled.
- **How a run states it.** The report carries the wait it ran with
  (`ros2_loop.answer_wait_s`), and a plan row can pin it (`answer_wait_s`).
  `PRUNING_ROS2_WAIT_S` still overrides it for one run.
- **Where the count comes from.** `tools/live_round_trips.py` recounts the
  recorded answers from the stored runs. Run from a clean clone of `0b7cb1b`
  (job `22524550`, CPU), it gives the same numbers as the count the wait was
  chosen from: 23 live runs, 5,222 answered bundles, slowest 1.63 s on a
  run's first bundle, none over the limit and no time-out. After a run's
  first bundle the slowest answer took 0.034 s; the median is 3.3 ms.
  [Evidence](evidence/live_round_trips_2026-12-26.json). It is a recount, not
  a test: the 30 s was picked after these numbers had been seen.

Two live runs were wired the same afternoon: the December 26 row on 14944
with the per-sensor ToF rule on (`tof_per_sensor`), and the same row with the
gate killed mid-approach (`gate_kill`). The per-sensor limit travels from the
plan row to the gate's command line like the jaw limits do. The first ran and
was scored that afternoon: all six predictions supported
([result](EVAL_PROTOCOL_TOF_PER_SENSOR_LIVE_2026-12-26.md#result--december-26-2026)).
The second ran that evening, after three hours in the queue: all eight
predictions supported
([result](EVAL_PROTOCOL_GATE_KILL_LIVE_2026-12-26.md#result--december-26-2026)).
The gate was killed after 40 decisions, in the approach. The arm side waited
its 30 s, then held in all 160 remaining frames and published nothing more.
The tool travelled 2.13 mm after its last commanded frame and came to rest,
and the jaw never closed. Its gate ran with the per-sensor rule off, as
registered: the batch was frozen before the default changed. The loop is
lockstep, so this is not a real-time bound, and the hold is the simulator's
own.

### December 28: recorded runs as regression tests for the gate

The parity check replays 217 captures from a data store that CI does not have. So a change
to a gate limit could pass CI if no unit test held that number. Now 16 small bags are in
the repository ([`ros2/pruning_sil_cpp/test/bags`](../ros2/pruning_sil_cpp/test/bags), 0.6
MB, MCAP). CI starts the gate node, publishes each bag's messages to it, and compares all
586 verdicts with the recorded ones. A difference names the bag, the cycle, and both
verdicts:

```text
CHANGED near_minimum_clearance_m_higher at cycle 43: was go, now stop (tof_minimum_clearance)
```

**How the bags were chosen.** I moved each limit up and down in small steps over all 217
captures and kept the run that noticed the smallest change. Three limits had no such run:
in every recording the branch was well within the angle limit and the picture was fresh, and
no branch was too thick. For those, and for a dead sensor and a person's hold, a recorded
approach was changed by hand. Those bags are named `injected_` and say what was changed.

**Does it notice?** Each limit was changed on its own, in both directions
([evidence](evidence/gate_bags_sensitivity_2026-12-28.json)):

| Limit | Value | Changes noticed | By |
|---|---:|---|---|
| Clearance to any surface | 60 mm | 59.4 and 60.6 mm | recorded runs |
| Distance from the mouth to the cut | 8 mm | 7.92 and 8.08 mm | recorded runs |
| Contact force | 5 N | 4.95 and 5.05 N | a recorded run |
| Angle to the branch | 15° | 14.7 and 15.3° | an injected case |
| Branch radius | 12 mm | 11.8 and 12.2 mm | an injected case |
| Age of the picture | 0.25 s | 0.235 and 0.265 s | an injected case |
| Cycles a range sensor may be blind | 4 | 3 and 5 | injected cases |

All 14 changes were noticed, and with the limits as they are no verdict differs. CI also
makes one of these changes on purpose and fails if nothing notices.

**What this does not show.** A bag says that the gate still decides as it did, not that the
decision was right. The three limits of the jaw's own range reading are not covered: one
bag has that reading, and it was not chosen to be near them.

**A live run can record its own bag.** With `--record-bag` the bring-up writes `gate_bag`
into the run's folder: what the gate read, what it decided and what it let through,
without pictures. `tools/gate_bags.py check --bags <run>/gate_bag` replays it. It was
tested with a recorded run played into the live graph, not yet in a simulator run:

- **First try: the first 3 of 201 cycles were missing.** The recorder found the
  simulator about three seconds late. Now the gate starts only when the recorder listens.
  The simulator waits for the gate, so nothing is sent before.
- **Second try:** all 201 cycles, 0.4 MB, and every replayed verdict as recorded. With the
  mouth limit at 4 mm, 133 cycles differ, the same number as the Python reference gives.
- A bag with a missing cycle in the middle is refused.

The recorder is off by default, so runs under a registered protocol stay as they are.

### December 28: the point tracker in C++

The tracker that follows the spur in the wrist camera's pictures was Python only.
[`ros2/pruning_tracker_cpp`](../ros2/pruning_tracker_cpp) now has it in C++17: a library, a
ROS 2 node, and a plain C interface through which the comparison calls it. It has three
versions of the tracker: the one in use, the one [confirmed on
recordings](EVAL_PROTOCOL_TRACKING_BENCHMARK_2026-12-28.md#result-on-the-held-out-half--december-28-2026),
and that one with the [rule for the jaw's
cover](EVAL_PROTOCOL_JAW_RULE_2026-12-28.md#result-on-the-held-out-half--december-28-2026).
No live run uses it yet.

**Is it the same tracker?** `tools/tracker_parity.py` gives both the same recorded pictures
and compares every answer: state, reason, number of points, target, pixel, match and
confidence ([evidence](evidence/tracker_parity_2026-12-28.json)).

| Compared | Recordings | Answers | Differences |
|---|---:|---:|---:|
| The library, three versions | 237 | 42,711 | **0** |
| The running node, two versions, the pictures sent as ROS messages | 32 | 4,386 | **0** |

The tolerance is 0.01 mm for the target. The largest difference found in the library is
smaller than a nanometre, because both call the same OpenCV 4.5.4. 14 more recordings have
no start, because the spur was not visible. The jaw's mask is given to the library only.
Two older variants are not in C++: the similarity motion model and the CLAHE contrast step.
28 of the 237 recordings were made with one of them, and both trackers replay those without
it.

**A small input change can show.** The node first seemed to differ on one recording, by 0.16
mm in one frame. A ROS message carries the camera's direction as a quaternion, and the
recorded matrix is off a pure rotation by 3 parts in 10 million. Given the pose as the
message carries it, Python gives the node's number exactly. So a rounding error in the
input can move this tracker's answer by a sixth of a millimetre in a single frame. It also
matters for a live comparison: the Python controller takes the full matrix from the
simulator's cycle message, and the node takes the quaternion.

**How long it takes.** One frame, one thread, Intel Xeon Silver 4114 at 2.2 GHz, four
comparisons running side by side. A new picture comes every 100 ms:

| Tracker | | Median | 95% | 99% | Longest |
|---|---|---:|---:|---:|---:|
| In use | Python | 3.1 ms | 7.5 ms | 8.1 ms | 70.6 ms |
| | C++ | 1.5 ms | 5.3 ms | 5.7 ms | 8.4 ms |
| Confirmed on recordings | Python | 4.7 ms | 9.5 ms | 10.9 ms | 12.4 ms |
| | C++ | 2.0 ms | 6.1 ms | 7.0 ms | 8.3 ms |

- **Python was fast enough already.** Both stay far below 100 ms, so speed is no reason to
  switch. The slow frames are the ones that look for new points: 97% of the slowest 5% in
  eight recordings.
- In the node, from the last part of a bundle to the estimate, the longest frame took 30 ms.
- **These are measured times on a shared computer, not a worst case**, and no camera driver
  or network is in them.

**The node.** It reads the picture, the depth, the calibration and the camera's pose, and
measures a bundle when all four parts with one stamp are there. It drops an incomplete
bundle once a later one is complete, and measures none twice. If one part stops coming, it
keeps ten bundles and says which part is missing. A picture it cannot use gives an estimate
marked invalid. It asks for reliable delivery and for `/pruning/wrist/camera_pose`, which the
live simulator bridge sends and the replay player does not. It publishes on `/pruning/perception/target_cpp`, beside the
Python controller's estimate, and not on the topic the gate reads. It starts on one spur,
given as a pixel, and does not start again on its own.

**In CI:** the unit tests, the same comparison on two made-up scenes, and a sweep that
changes each of the 30 settings in the C++ tracker alone. All 30 changes are noticed.
A 31st setting, `exclude_jaw_pixels`, came later the same day and is off by default. It has
been compared on the made-up scenes only, not on the recordings.
The live runs' image has no OpenCV headers, so their build leaves this package out.

### December 28: a learned model in C++, through ONNX Runtime

The branch network of the sibling depth project labels every pixel as background, trunk, branch,
shoot or spur ([what it sees in the wrist images](EVAL_PROTOCOL_BRANCH_NETWORK_2026-12-28.md)).
[`ros2/pruning_branch_net_cpp`](../ros2/pruning_branch_net_cpp) runs it without Python: a library,
a C interface and a node. The node takes the wrist picture and its depth and publishes a label
picture. **Nothing listens to the labels.** They do not steer the arm, and the gate does not read
them.

`tools/branch_net_parity.py` compares it with PyTorch on 55 pictures: the first preview of each of
the 51 spurs with a visible target, and four 1920 by 1080 renders the network was tested on. The
tolerance was in the code before the first comparison.

| | Limit | Measured ([evidence](evidence/branch_net_parity_2026-12-28.json)) |
|---|---|---|
| Prepared input | the same in every bit | the same in all 55 |
| Largest difference of a class logit | 0.001 | 0.0006 |
| Pixels with the same label | 99.99% | 100% in every picture |
| Labels of the running node, 51 wrist pictures | 99.99% | no picture outside |
| The same check with red and blue swapped | has to be noticed | noticed in all 55 |

**It is too slow for the control loop on this processor.** One 480 by 320 picture, from picture to
labels, on an Intel Xeon Silver 4114 (2017) of the cluster:

| Threads | Median | 95% | 99% |
|---|---|---|---|
| 1 | 1,234 ms | 1,235 ms | 1,235 ms |
| 4 | 325 ms | 326 ms | 327 ms |

The node asks for a reliable connection, which is what the bridge of a live run offers. The replay
player and many camera drivers offer best effort only. With them the node gets nothing until it is
started with `reliable_pictures:=false`, and then some pictures are lost: 3 of 24 pairs on one
machine, because a picture and its depth are 1 MB together.

A cycle is 100 ms. The node answers the newest pair of pictures and counts what it leaves out, so
it could give a seed at the start. It could not follow the spur. There is no GPU, TensorRT or
embedded figure here, because none has been measured.

ONNX Runtime is not a ROS or Debian package. The build takes the folder of its unpacked release
(`-DONNXRUNTIME_ROOT=`, 1.23.2 here). Without it this package is left empty and the others still
build. The exported network (98 MB) is not in the repository. The tests use a model of 5 kB with
the same names and planes that has learned nothing.

### December 28: the arm's own side, a deadline that needs nobody else

On December 26 the arm stopped because the simulator's own wait ran out. A robot has no such
wait. Something next to the motors has to notice that the gate has gone quiet, and it must not
need another process to be told.

```
sensors ─► gate ─► /pruning/gated/command_pose ─► controller ─► arm
                   /pruning/gated/jaw               100 Hz        │
                                                     ▲            │
                                                     └── measured ┘
                                          /pruning/arm/status, every update
```

**`ros2/pruning_arm_control`** is a [`ros2_control`](https://control.ros.org) controller. The
rule is a small class without ROS in it, `CommandWatch`, with 9 unit tests:

| State | When | What the arm is told |
|---|---|---|
| waiting | no command since the controller started | stay where you were at the start |
| following | usable commands arrive | the newest one |
| held | 0.25 s without a usable command; or one that is not a number, or that goes back in time | stay where you are now, whatever arrives later |

- **0.25 s:** the gate answers every 0.1 s, so two answers may be missed and the third stops
  the arm. It is chosen from that rate and not from measured gaps.
- **An answer to an old measurement does not count.** Without this a gate that wakes up and
  works through its queue would look alive.
- **Held means held** until a person starts the controller again.

**`managed_safety_gate_node`** is the same gate as a lifecycle node. It is silent until it is
configured and activated, and cannot be activated twice: a new gate does not know the holds of
the old one. Silence is safe only because the arm's side stays still without a command. The
usual `safety_gate_node` is unchanged.

`tools/rehearse_arm_side.py` runs real processes and kills, freezes, restarts or delays them.
The arm behind the controller is a pose in memory (`ArmInMemory`), 100 updates a second.

**Result:** [registered first](EVAL_PROTOCOL_ARM_SIDE_2026-12-28.md), ten scenarios with ten
seeds each, **100 of 100 as registered**
([evidence](evidence/arm_side_rehearsal_2026-12-28.json)).

- **The gate is killed, frozen, stopped or restarted, 50 runs:** held 25 or 26 updates after
  the last command, 0.26 s at most. Then neither arm nor jaw moved.
- **Started in the wrong order, 20 runs:** nothing moved until the gate was active and the
  controller was running.
- **The control, 10 runs without the deadline:** the restarted gate moved the arm by 24 to 92 mm.

**The first version of the restart test was too weak**, and the control showed it in a trial. A
new gate first answers the measurements that waited for it, often before the arm's controller has
found its topic. Of the first 15 answers the arm had obeyed 0 to 5. "It stayed held" could then be
true with no command arriving. The test now goes on for 3 s, and the control's arm has to obey at
least 10 commands.

**The control is what makes this a test.** The arm is told *where* to go and not how fast, so
without any deadline it also stops, at the last target. The deadline changes three things. It
stops the arm on the way, which saves only about 1.4 mm here. It stops the jaw. And it keeps a
gate that somebody restarts from moving the arm, which is what matters most.

**What this does not show:**

- **How far a real arm travels.** The arm in memory has no mass and never coasts. The simulator
  measured 2.13 mm in one run on December 26.
- **A guarantee.** The times are measured on a shared Linux computer without a real-time kernel.
- **A driver.** The controller commands the tool's pose through interfaces that I named myself.
  A UR5e takes joint commands, so inverse kinematics or a Cartesian controller has to stand in
  between.
- **A run in Isaac Sim.** Its loop waits for each answer, and its clock stands still meanwhile.

```bash
sbatch hpc/slurm/arm_side_rehearsal.sbatch <clean clone> <output folder>
python3 tools/rehearse_arm_side.py --join <output folder>/part_*.json --output <evidence file>
```

### December 28: how long a stop takes when nothing waits for an answer

In the live loop the simulator waits for each verdict, so a late message only makes the run slower. A real arm does not
wait. Here the arm's controller, the gate and the servo ran on a wall clock, with a relay between them that delays or
loses messages ([protocol and result](EVAL_PROTOCOL_REAL_TIME_2026-12-28.md)).

- **Through the gate** a stop took 131 ms (median) with messages on time and 1,035 ms with messages 200 ms late. The gate
  has no message for "stop". It holds by sending the pose from the bundle it has just judged, which is where the arm was.
- **At the arm:** with `stop_at_the_arm: true` the controller also listens to `/pruning/operator/hold` and
  `/pruning/safety/decision`, and stops where it stands. That took the button's own delay and at most 11 ms more. **On by
  default since December 29, 2026**, as the user decided. A hold that was pressed before the start counts, and only a new
  start of the controller ends it. In the simulator's own loop nothing changes: it does not use this controller.
- **One lost message in a thousand** ended 9 of 20 undisturbed runs, because the gate waits for it exactly as long as the
  arm waits for the gate.
- **With `pass_over_holes: true`** the C++ gate goes on past one incomplete bundle when a later one is whole
  ([protocol and result](EVAL_PROTOCOL_HOLES_2026-12-28.md)). Then 20 of 20 runs finish at one lost message in a
  thousand, and 14 of 20 at one in a hundred. It never passes over two in a row, and a contact or a short range that did
  arrive still holds. It is off by default: one registered statement about the stop time failed.

```bash
sbatch hpc/slurm/real_time_rehearsal.sbatch <clean clone> <output folder>
python3 tools/rehearse_real_time.py --join <output folder>/part_*.json --output <evidence file>
```

## Running it

Everything runs in an Apptainer image built from the official ROS 2 Humble
`ros-base`, defined in [`ros2/containers/pruning_sil_humble.def`](../ros2/containers/pruning_sil_humble.def):

```bash
export APPTAINER_CACHEDIR=/nfs/hpc/share/$USER/apptainer-cache
export APPTAINER_TMPDIR=/nfs/hpc/share/$USER/apptainer-tmp
apptainer pull ros-humble-ros-base.sif docker://ros:humble-ros-base
apptainer build --fakeroot pruning_sil_humble.sif ros2/containers/pruning_sil_humble.def
```

Home directories on this cluster are small, hence the cache and temp overrides.

Export a capture to a bag, then replay it as a graph:

```bash
# Capture -> rosbag2. MCAP is the default storage.
python3 -m pruning_sil.export_rosbag2 \
  --capture-dir artifacts/isaac_render/job_21328323 \
  --output /scratch/$USER/sil-bag

# Player publishes recorded sensors; the servo node proposes commands from them.
ros2 launch pruning_sil sil_replay.launch.py \
  capture_dir:=artifacts/isaac_render/job_21328323

# Reproduce the parity evidence above.
python3 -m pruning_sil.parity \
  --capture-dir artifacts/isaac_render/job_21328323 \
  --output docs/evidence/ros2_sil_parity_<date>.json

# Exercise actual subscribed messages and eight sensor-fault controls.
python3 tools/validate_ros_stream.py \
  --capture-dir artifacts/isaac_render/job_21328323 \
  --output docs/evidence/ros2_graph_parity_<date>.json

# C++ safety gate: rebuild every recorded cycle (Python, no ROS), then drive the
# node with them and with the faults (inside the container, workspace sourced).
python3 tools/export_gate_parity.py --roots artifacts \
  --cycles-out /scratch/$USER/cycles.jsonl.gz --summary-out /scratch/$USER/rebuild.json
python3 tools/validate_safety_gate.py --cycles /scratch/$USER/cycles.jsonl.gz \
  --gate install/pruning_sil_cpp/lib/pruning_sil_cpp/safety_gate_node \
  --output docs/evidence/cpp_safety_gate_parity_<date>.json
```

On this cluster `hpc/slurm/ros2_gate_check.sbatch` builds the packages in
node-local scratch, runs the pytest and gtest suites and then the harness.

The live loop's ROS 2 side can be rehearsed on CPU with the jaw reading on. The
container has no USD reader, so the readings for a recorded capture are written
on the host first:

```bash
python3 tools/export_jaw_readings.py --capture <capture> --output readings.json
REHEARSE_CAPTURE=<capture> REHEARSE_OUT=rehearsal.json \
  REHEARSE_ARGS="--jaw-readings readings.json --jaw-centre-max-mm 8" \
  sbatch hpc/slurm/ros2_gate_check.sbatch - unused.json
```

The per-sensor ToF rule has its own harness section and a replay that needs no
ROS. Since the afternoon of December 26 the node runs the rule by default;
`-p tof_sensor_missing_frames:=0` switches it off:

```bash
python3 tools/replay_tof_per_sensor.py --cycles /scratch/$USER/cycles.jsonl.gz \
  --output replay.json --seen "<what had been looked at before this run>"
GATE_HARNESS_ARGS="--tof-per-sensor" \
  sbatch hpc/slurm/ros2_gate_check.sbatch /scratch/$USER/cycles.jsonl.gz harness.json
```

An RViz2 layout is at [`ros2/pruning_sil/config/pruning_sil.rviz`](../ros2/pruning_sil/config/pruning_sil.rviz):
wrist RGB, wrist depth, TF, and the recorded and proposed command poses side by
side. The proposed pose is labelled advisory in the display name, because a
viewer should never mistake it for something the robot executed.

## Interface

### Topics, types and frames

| Topic | Type | Frame | QoS |
|---|---|---|---|
| `/pruning/wrist/image_raw` | `sensor_msgs/Image` (`rgb8`) | `mock_pruner__wrist_camera_optical_frame` | sensor data |
| `/pruning/wrist/depth` | `sensor_msgs/Image` (`32FC1`, metres, optical-Z) | same | sensor data |
| `/pruning/wrist/camera_info` | `sensor_msgs/CameraInfo` | same | sensor data |
| `/pruning/tof/{left,right}/distance` | `std_msgs/Float32MultiArray` (8×8, metres) | `mock_pruner__tof{0,1}` | sensor data |
| `/pruning/tof/{left,right}/valid` | `std_msgs/UInt8MultiArray` (8×8) | same | sensor data |
| `/joint_states` | `sensor_msgs/JointState` | — | reliable |
| `/pruning/tool_pose` | `geometry_msgs/PoseStamped` | `world` → `mock_pruner__tool0` | reliable |
| `/tf`, `/tf_static` | `tf2_msgs/TFMessage` | — | reliable |
| `/pruning/recorded/command_pose` | `geometry_msgs/PoseStamped` | `base_link` | reliable |
| `/pruning/recorded/release` | `std_msgs/String` (JSON) | — | reliable |
| `/pruning/proposed/command_pose` | `geometry_msgs/PoseStamped` | `world` | reliable |
| `/pruning/proposed/decision` | `std_msgs/String` (JSON) | — | reliable |
| `/pruning/tof/{left,right}/range_image` | `sensor_msgs/Image` (`32FC1` 8×8, metres, NaN = no usable zone) | `mock_pruner__tof{0,1}` | reliable |
| `/pruning/contact/wrench` | `geometry_msgs/WrenchStamped` (largest arm contact force) | `world` | reliable |
| `/pruning/perception/target` | `pruning_sil_msgs/TargetEstimate` | `world` | reliable |
| `/pruning/wrist/camera_pose` | `geometry_msgs/PoseStamped`, the camera's optical frame in the world; sent in live runs only | `world` | reliable |
| `/pruning/perception/target_cpp` | `pruning_sil_msgs/TargetEstimate`, from the C++ tracker; nothing reads it yet | `world` | reliable |
| `/pruning/perception/branch_labels` | `sensor_msgs/Image` (`mono8`: 0 background, 1 trunk, 2 branch, 3 shoot, 4 spur), from the branch network; nothing reads it yet | the camera's | reliable |
| `/pruning/proposed/proposal` | `pruning_sil_msgs/ControllerProposal` | `world` | reliable |
| `/pruning/jaw/presence` | `pruning_sil_msgs/JawPresence` (nine beam flags); read only when `jaw_presence_min_beams` is above 0 | `mock_pruner__tool0` | reliable |
| `/pruning/jaw/ranges` | `pruning_sil_msgs/JawRanges` (gap and per-beam near and far ranges, metres, -1 = no return); read only when `jaw_reading_enabled` is true. In a live run `pruning_sil.jaw_range_relay` publishes it | `mock_pruner__tool0` | reliable |
| `/pruning/sim/jaw_ranges_raw` | `std_msgs/String` (JSON: stamp, gap, near and far ranges); the simulated jaw-range sensor's reading as it leaves Isaac Sim, whose bundled ROS 2 cannot load `JawRanges`. Only the relay reads it | — | reliable |
| `/pruning/safety/decision` | `pruning_sil_msgs/SafetyDecision` (+ `decision_json` mirror) | — | reliable |
| `/pruning/gated/command_pose` | `geometry_msgs/PoseStamped`, the only command the simulated arm obeys | `world` | reliable |
| `/pruning/gated/jaw` | `sensor_msgs/JointState` (`mock_pruner__jaw_closure`, 0–1) | — | reliable |
| `/pruning/operator/hold` | `pruning_sil_msgs/OperatorHold` | — | reliable, transient local |
| `/pruning/arm/status` | `pruning_sil_msgs/ArmStatus`, from the arm's own controller in every control update | `world` | reliable |

In the replay graph images and time-of-flight grids use sensor-data QoS (best effort,
depth 5), so a slow subscriber drops samples rather than stalling the pipeline. In a
live run the simulator's bridge sends them reliably, because it waits for the answer to
every frame. Commands and
decisions are reliable: losing a `hold` decision is not an acceptable failure
mode, even in replay.

Depth is `32FC1` in metres along the optical Z axis, not ray length, and not
millimetres. Non-hits stay non-finite rather than becoming a plausible range.

Images, camera info, poses, joint states and TF retain capture timestamps.
The ToF `MultiArray` messages have no header and are telemetry only in this
node; this graph does not certify ToF freshness or synchronization.

### Mapping to the real rig

The pinned packages are in `third_party/sources.yaml` and fetched under
`third_party/src/branch_detection_system`. Their repository root is
`NOASSERTION` and their integration is `fetch_only`, so this package **maps** to
their interface rather than vendoring it, and builds without them.

| This package | Real rig | Note |
|---|---|---|
| `/pruning/tof/{left,right}/distance`, `Float32MultiArray`, metres | `/microROS/vl53l8cx/distance`, `vl53l8cx_msgs/Vl53l8cx8x8`, int32 **millimetres** | The real packet is unstamped and carries both sensors; the filtered stream `/vl53l8cx/distance_filtered` is `Vl53l8cx8x8Filtered` with a header and float64. Upstream also exposes `tof0_filtered` / `tof1_filtered`. |
| `/joint_states`, `sensor_msgs/JointState` | `/joint_states`, `sensor_msgs/JointState` | Same topic and type. |
| `/pruning/proposed/command_pose`, `PoseStamped` | `/servo_node/delta_twist_cmds`, `geometry_msgs/TwistStamped` | The rig is driven through MoveIt Servo, which takes a **velocity**. This node proposes a bounded position delta per frame; a bring-up divides by the control period. At the recorded 10 Hz that divisor is 0.1 s. **This conversion is not exercised here.** |
| `/pruning/wrist/image_raw` | rig-specific camera driver | The simulated wrist camera is a simulation-defined mount with no hardware calibration, so no real topic is claimed. |

One deliberate divergence: `vl53l8cx_msgs/Row8x8` declares `stride 8` and
`Column8x8` declares `stride 1`, because their stride is the step between
elements. `std_msgs/MultiArrayDimension` defines stride as the number of elements
the dimension spans, which is 64 and 8. Labels and sizes are copied exactly;
both strides differ. Copying their values would produce a `MultiArray` that every
standard consumer reads wrongly, so a bridge must translate. Both conventions are
recorded in `pruning_sil/topics.py` as `TOF_STRIDES_REAL` and `TOF_STRIDES_ROS`.

The VL53L8CX firmware evidence records continuous 8×8 operation at **15 Hz** in
raw millimetres. The replayed captures run at their own **10 Hz** capture rate.
Those are different numbers and neither is a latency claim.

## What would change for hardware

- **Sensor rate.** 15 Hz sensor against a 10 Hz replay. Freshness gates are
  written against capture time and would need real timestamps and a real clock.
- **Command type.** Position delta to `TwistStamped`, divided by the true control
  period, through MoveIt Servo with its own limits and collision checking.
- **Depth.** RTX optical-Z ground truth becomes a real depth sensor with noise,
  dropout, multipath and its own validity semantics.
- **Camera calibration.** The wrist mount is simulation-defined. Identifying the
  physical camera model and its calibrated optical transform is an open roadmap
  gate, not something this package supplies.
- **Target identity.** Branch identity, axis and radius come from scene metadata
  through `capture_dir`. On a rig that input must come from a perception stage,
  and this repository has no learned branch recognition.
- **Safety.** Nothing here is actuated. Anything driving hardware needs an
  authority model, an e-stop path and contact limits that this replay does not
  implement.

## What is not claimed

- Not hardware-in-the-loop, and never described as such.
- No physical sensor or robot has been driven.
- In the replays, proposed commands are advisory and never actuated. In the
  November 5 live loop the gated command moves the simulated arm in Isaac Sim;
  nothing here drives hardware.
- Replay timings are replay timings, not latency or real-time guarantees.
- The October 6 graph parity is against **one** capture, `21328323`; the
  November 5 gate parity covers 217 captures. Neither says anything about
  captures it has not replayed.
- Agreement of a replay with its own recording is reproducibility, not evidence
  that either is correct.
- The jaw-presence input is a gate rule tested on readings computed offline. No
  simulated or physical sensor produces it, and no live run has used it.
- The jaw reading (ranges) has been [published by a simulated sensor in a live
  run](#december-26-a-simulated-sensor-publishes-the-reading-in-a-live-run). That
  sensor casts rays on exact geometry. Its limits were chosen on recordings, not
  on hardware, and no physical sensor has produced it.

## C++ component

The point tracker is a package of its own, described [above](#december-28-the-point-tracker-in-c).
So is the [arm's own side](#december-28-the-arms-own-side-a-deadline-that-needs-nobody-else).

`ros2/pruning_sil_cpp` holds two C++17 parts, built with `ament_cmake` and
tested with gtest: the safety gate above (`safety_gates`, `safety_gate_node`)
and the time-of-flight deprojection
(`isaaclab_pruning.baselines.tof_servo.deproject_tof`), which the gate uses to
locate the nearest return. Neither drives hardware.

The parity test is the point. `test/tof_parity_fixture.json` holds reference
points produced by the **Python** implementation on real recorded 8×8 grids from
`21328323` — five frames × two sensors, 232 valid zones — and the C++ test
compares against those to 1e-9 m. The port is checked against what it claims to
reproduce, not against itself.

Invalid zones produce NaN, and a test asserts they never become the sensor
offset. A gate has to be able to tell "no measurement" from "a measurement at
the origin"; silently substituting a number erases that difference.

## Continuous integration

[`.github/workflows/ros2.yml`](../.github/workflows/ros2.yml) runs `colcon build`
and `colcon test` on all packages in a `ros:humble-ros-base` container.
`ros-base` rather than `ros:humble`, because rosbag2 is not in the core image.

Tests run against the procedural fixture in `ros2/pruning_sil/test/fixture.py`,
which builds its own textured scene. No orchard mesh, bark texture, mock-pruner
CAD or recorded picture exists on a clean runner, and the capture-dependent
parity test skips itself. A final step fails the build if any 3D asset appears in
the workspace, so a licensed asset cannot reach CI unnoticed.
