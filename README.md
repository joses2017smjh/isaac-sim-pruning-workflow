# Vision-Guided Pruning in Isaac Sim

**A simulated UR5e that tracks a branch, gates its approach and release, and records enough evidence to check what happened.**

I built the RGB-D controller, dual-ToF/contact gates, recording pipeline, and independent sequence grader, then moved the gates into a C++17 ROS 2 safety node that every arm command passes through and added a Qt/QML operator panel to watch and stop the loop. Controlled lighting and occlusion studies expose where the system works and where it stops.

<p align="center">
  <a href="docs/OPERATOR_PANEL.md"><img src="docs/demo/operator_panel_timeline_wide.png" width="49%" alt="Qt/QML operator panel, Timeline page: both time-of-flight sensors' nearest return against the 6 cm stop line, the mouth-to-target distance closing under the 8 mm tolerance, and the list of safety-gate decisions"></a>
  <a href="docs/OPERATOR_PANEL.md"><img src="docs/demo/operator_panel_live_wide.png" width="49%" alt="Qt/QML operator panel, Live page: wrist camera, PASS banner from the C++ safety gate, 8x8 time-of-flight zone heatmaps and nearest-return bars against the 6 cm stop line, and the Hold button"></a>
</p>
<p align="center"><em>Qt/QML operator panel with a C++ ROS 2 backend, reviewing a recorded run in which ROS 2 drove the simulated arm. Left, Timeline: both ToF sensors close to about 8 cm and never cross the 6 cm stop line; the jaw closes within 8 mm of the branch, then cuts; every safety-gate decision is listed. Right, Live: the wrist camera, the gate's pass/hold call, and each sensor's 8×8 zones. The panel's Hold button stopped the arm within one control cycle. <a href="docs/OPERATOR_PANEL.md">Panel, layouts and tests</a></em></p>

<p align="center">
  <a href="https://github.com/joses2017smjh/isaac-sim-pruning-workflow/releases/download/isaac-vision-2026-09-13/isaac_two_trees_vision_sequence.mp4"><img src="docs/demo/isaac_two_trees_vision_sequence.gif" width="900" alt="UR5e approach, surrogate spur release, fall, and return in Isaac Sim"></a>
</p>
<p align="center"><em>Selected 20-second simulation: one known target, 17/17 sequence checks. Release uses a discrete rigid-piece surrogate; the jaws do not model wood fracture.</em></p>

[Replay studio](https://joses2017smjh.github.io/isaac-sim-pruning-workflow/) · [Visual case study](https://jose-sanchez-portfolio-com.vercel.app/projects/isaac-pruning-workflow/) · [Wrist-camera video](https://github.com/joses2017smjh/isaac-sim-pruning-workflow/releases/download/isaac-vision-2026-09-13/isaac_two_trees_vision_sequence_wrist.mp4) · [Detailed results](docs/RESULTS.md)

## Problem and contribution

A thin branch can disappear behind a closing tool. Low-sun shadows can also look like tracking failure even when the branch stays still. A convincing animation alone cannot establish whether the robot used valid observations or released at the right moment.

This workflow links perception, bounded commands, release gates, and recorded telemetry. A separate grader checks the sequence instead of trusting the renderer's success label. Robot and orchard assets are pinned upstream inputs; [NOTICE.md](NOTICE.md) records their provenance.

## Evidence at a glance

| Experiment | Recorded result | What it establishes |
| --- | --- | --- |
| Selected baseline sequence | **17/17 checks**, 68 vision commands, release at 7.8 s | Inspectable behavior on one known target. [Artifact](docs/evidence/two_tree_summary_2026-09-14.json) |
| Low-sun agreement variant — Oct. 4 | Target 14944 passed **4/4** trials; jaw/wire occlusion controls still stopped | Depth-consistent shadows can be accepted under this modified confidence gate. [Protocol](docs/EVAL_PROTOCOL_AGREEMENT_ARM_CLOSED_LOOP_2026-10-03.md) |
| Closure hold on new targets — Oct. 5 | **0/9** runs reached closure | The known-target pass did not establish generalization. [Protocol](docs/EVAL_PROTOCOL_HOLD_GENERALIZATION_2026-10-04.md) |
| Closure-hold sweep over the planner's targets — Oct. 6, scored Nov. 22 | **4/28** targets passed **17/17**; 6 reached closure and all 6 detached under the hold; control 530 failed (tracker drift during closure) | Labelled variant (known-map plan, jaw self-mask, closure hold), one run per target. Perception stopped 19 of the 25 initialized targets before closure. [Result](docs/EVAL_PROTOCOL_HOLD_SWEEP_2026-10-06.md#result--november-22-2026) |
| Control rerun on a spur reached from above the ground — Nov. 25 | Target 21386 passed **17/17** in **3/3** repeats; the hold engaged on the same frames each time; nothing beneath the ground in any frame | Same labelled variant, on one spur it had already passed once: not a success rate, not pooled, and not a replacement for control 530. One more run, with the ToF sensors also casting against the ground, passed 17/17 on 14944. All six registered predictions supported. [Protocol and result](docs/EVAL_PROTOCOL_CONTROL_RERUN_2026-11-25.md#result--november-25-2026) |
| A jerk term in the reward, on a toy task — Dec. 16 | Five seeds: the sampled policy **less than half as jerky** as sparse fine-tuning, **4.8 points** less success; command at the step limit on **81%** of cycles; without its noise **5×** rougher than the starting policy. Jerk and action-rate terms tied on success (J4 refuted) | The term was satisfied by saturating and filtering the command, not by smoother intent. A CPU toy with exact positions, inspired by SmoothVLA; no vision-language-action model. [Protocol and result](docs/EVAL_PROTOCOL_JERK_REWARD_2026-12-16.md#result--december-16-2026) |
| Jerk measured before the command limit, same toy — Dec. 16 | Five new seeds: the command at the limit on **39%** of cycles (81% with the term after the limit); without noise, jerk **0.063** against 0.126 after the limit and 0.055 for sparse; same **5-point** success cost. K1 refuted on its band (it saturated less than sparse) | Measured before the limit, the term no longer pushes the command to the limit beyond what sparse fine-tuning does (the starting policy: 21%); the policy still filters its own noise. A toy, not Isaac, not a VLA. [Result](docs/EVAL_PROTOCOL_JERK_BEFORE_LIMIT_2026-12-16.md#result--december-16-2026) |
| Jerk measured on the mean action, same toy — Dec. 26 | Five new seeds: the command at the limit on **78%** of cycles again (40% before the limit); without noise, jerk **0.118** against 0.055 for sparse and 0.064 before the limit; **12.7 points** less success than sparse. All seven predictions supported; they were set from a pilot that had shown the pattern | Measuring the term on the mean is not the fix here: it brings the saturation back and leaves the noise-free policy rougher than no smoothness term at all. A toy, not Isaac, not a VLA. [Result](docs/EVAL_PROTOCOL_JERK_MEAN_ACTION_2026-12-26.md#result--december-26-2026) |
| Fresh closures with the ToF ground on, and the 530 ground stop — Dec. 16 | **10/10** predictions supported. 530 stopped at **frame 0** on the clearance check; **10/10** fresh runs reached closing, **7/10** passed 17/17 (the other 3 failed the one check every earlier run of those spurs failed); the ground moved no gate decision. The **8 mm** jaw-reading limit kept **9/9** real cuts and refused the short jaw and other wood | Same ten spurs, new runs: not new geometry, not a success rate. 6 mm would have stopped one real cut (8175, 7.1 mm off centre). [Result](docs/EVAL_PROTOCOL_FRESH_CLOSURES_2026-12-16.md#result--december-16-2026) |
| A learned seed for the cut point, offline — Dec. 16 | Trained on one tree, tested on the other: **1/25** and **1/23** held-out targets within 8 mm; the 80% bar for a closed-loop run **not met**. A baseline that learns nothing hit 2/23 in one fold (L2 refuted) | The network fitted the spurs it trained on (within a pixel or two) and missed most held-back spurs, even of its own tree. [Result](docs/EVAL_PROTOCOL_BRANCH_FINDER_2026-12-16.md#result--december-16-2026) |
| Previews of never-recorded spurs, a measurement — Dec. 26 | One 30-minute job started **23** of the 305 spurs no recording has used: **9** gave a preview, all 9 usable, and **14** were refused at start-up for robot contact | Sizes a second branch finder; not graded, nothing trained. At that rate 68 to 181 of the 305 would give a preview (95% interval). The cheaper preview-only mode did not get a run: the first two spurs were refused, and the fallback recorded 30 frames each. **Corrected Dec. 27:** a check committed on October 4, the known-map planner's home-pose clearance, puts all 14 refused spurs in overlap and none of the 9 that started, and the list was drawn without it. It expects 130 of the 305 to start. [Result](docs/MEASUREMENT_PREVIEW_SWEEP_2026-12-26.md#result--december-26-2026), [correction](docs/MEASUREMENT_PREVIEW_SWEEP_2026-12-26.md#correction--december-27-2026) |
| A second preview sweep, a measurement — Dec. 27 | One 32-minute job, each spur's expected start-up outcome written down first: 66 spurs started, **47** previews at about **31 s** each, **36** usable, 19 refused | The preview-only mode works: 54 s of GPU time per usable preview, against 200 s before. The home check agreed with the simulator on **60 of 66**; its one miss among clear spurs starts inside wood the arm then sags clear of. Not graded, nothing trained. [Result](docs/MEASUREMENT_PREVIEW_SWEEP_2_2026-12-27.md#result--december-27-2026) |
| A third preview sweep, a measurement — Dec. 27 | One 27-minute job on the spurs left that are clear and visible in the model: **40** started, none refused, **36** usable. Never-recorded spurs now have **81** usable previews | A usable preview cost 45 s of GPU time. Fewer spurs ran than the 50 expected: about 40 s each on an RTX 8000, against 31 s on an A40 before. The model expected all 40 seeds to be visible; 4 were hidden. The list was chosen by the check, so this is not a rate. Nothing trained. [Result](docs/MEASUREMENT_PREVIEW_SWEEP_3_2026-12-27.md#result--december-27-2026) |
| The PPO runner's step response, a measurement — Dec. 27 | At one copy the tool settles at **0.20 to 0.27** of each commanded step, and a zero output lets a moving tool coast. The 16-copy process then crashed while it was being built | A policy on this interface tops out near 1 cm/s along an axis, not the 4 cm/s intended; the controller's gains predict the shares. My own build profiler most likely caused the crash, and whether each copy gets its own command is still open. Nothing kept or evaluated. [Result](docs/MEASUREMENT_STEP_RESPONSE_2026-12-27.md#result--december-27-2026) |
| How all recorded runs ended, a count — Dec. 28 | **328** runs, each in exactly one category by a committed script. Of the **56** spurs that got past the start check, **34** ended because the spur could not be seen or followed, 11 on the path, 3 at the cut; 8 have a complete run | Not success rates: neither the spurs nor the repeats were drawn at random. It says where to work next. [Page](docs/FAILURES.md) |
| The safety gate's rules, traced — Dec. 28 | **22** requirements, each with a hazard and a test. **46 of 46** rule-and-test pairs fail once the rule is deleted, in Python and C++. The first pass found one rule that no Python test guarded; now one does | Structured like a safety case, no standard claimed, no hardware. [Page](docs/SAFETY_REQUIREMENTS.md) |
| The corrected arm, and the step version to train with, a measurement — Dec. 27 | A copy of the robot without the extra 8 kg, under a new name. By a rule committed first, **`HeldSteps` is the choice**: it covers **0.97 to 1.02** of a step and stops within **2.6 mm**. The old version covers 0.20 to 0.28 | Four runs of the simulator on a **CPU**, one copy each, two poses, free space. The same test of the old arm matched its GPU record to 0.001 mm. A [GPU check](docs/MEASUREMENT_CORRECTED_ARM_2026-12-27.md#gpu-check-result--december-27-2026) at 1 and 16 copies then **confirmed** it. Training is set to use both; recorded runs keep the old arm. Nothing is trained. [Result](docs/MEASUREMENT_CORRECTED_ARM_2026-12-27.md#result--december-27-2026) |
| Two step versions through the PPO runner, a measurement — Dec. 27 | Every copy follows its own command: **224 of 224** at 256 copies, both versions. Adding each step to the last target instead of the measured position covers **0.99 to 1.22** of a step, against 0.20 to 0.24. All **8 of 8** expectations, committed first from a model of the arm, held | The faster version runs up to 22% over the intended 4 cm/s, goes on for up to 5 mm after a zero command and swings back 3.5 mm, so the old one stays the default for now. One pose, free space, no episode ended, nothing kept or evaluated. [Result](docs/MEASUREMENT_STEP_VERSIONS_2026-12-27.md#result--december-27-2026) |
| What the simulated arm weighs, a finding — Dec. 27 | About **8 kg too much at the wrist** in every recorded run: eight empty frames were imported as bodies of 1 kg each. The gravity torques of **249** finished runs fit 1.0000 kg per frame, and the simulator's own masses agree | It slows the arm and lowers its start pose by about 30 mm, which explains at most 1 of 65 refused start-ups. Five recorded layouts were then repeated on a corrected arm: **three ended as before, two did not**, one of them because the tracker lost the spur just before the cut ([repeats](docs/EVAL_PROTOCOL_ARM_REPEATS_2026-12-28.md#result--december-28-2026), one run each). A corrected arm now exists under a new name; this one stays the default, so recorded runs stay comparable. [Finding](docs/FINDING_EXTRA_ARM_MASS_2026-12-27.md) |
| Speed of the training environment, a measurement — Dec. 26 | **7,583** environment steps per second at 256 copies on one A40, 34 at one copy; a control step costs 30 to 34 ms at every count. **1,024 copies were not built** in 9 minutes: 256 took 476 s | An upper bound for a trainer: no policy and no update in the loop, no episode ended, and the sensors saw little wood at the hold pose. The build, not stepping, is what stops the protocol's 1,024 copies. [Result](docs/MEASUREMENT_ENV_SPEED_2026-12-26.md#result--december-26-2026) |
| The PPO runner's loop on the training environment, a timing — Dec. 26 | With a zero policy output the tool moved at most **19 µm** and did not turn, at 1, 64 and 256 copies. Then rsl_rl's collect-and-update loop ran: **6,508** environment steps per second at 256 copies, about 1.2 s per iteration at every count | A zero step holds the tool and the trainer's loop runs in the simulator. The recorder already drives the same environment with absolute tool poses, so the hold shows the runner reads the tool's pose in the action's frame and quaternion order. How closely a small non-zero step is tracked was not measured. Nothing was learned, kept or evaluated: 3 and 10 iterations, no episode ended, no checkpoint, and the training entry point still refuses. [Result](docs/MEASUREMENT_RUNNER_SPEED_2026-12-26.md#result--december-26-2026) |
| ROS 2 software replay | **199/199** recorded decision states reproduced; max command delta **1.995 mm** | Agreement on recorded simulation, not hardware validation. [Method](docs/ROS2_SIL.md) |
| ROS 2 drives the simulated arm — Nov. 5 | Known target passed **17/17** checks in **3/3** runs through ROS 2; with modelled message delay **3/3** at 33 ms, **0/3** at 67 and 100 ms (cut made every time; episode ran out during the retreat) | ROS 2 and the C++ gate in the loop in Isaac Sim, lockstep, delay modelled in simulated time; not hardware. [Protocol and result](docs/EVAL_PROTOCOL_ROS2_LIVE_LOOP_2026-11-05.md) |
| Longer episode at the two failing delays — Nov. 25 | **6/6** passed 17/17 with a 30 s episode at 67 and 100 ms; home at frames 233 and 277, as registered | The Nov. 5 delay failures were the 20 s episode running out, not a latency limit. Command delay only; one target. [Protocol and result](docs/EVAL_PROTOCOL_DELAY_EPISODE_2026-11-25.md#result--november-25-2026) |
| Jaw-presence input for the gate, replayed offline — Nov. 25 | Off: **43,623/43,623** cycles unchanged. On: **0/205** recorded captures changed, and an empty jaw stopped **87/87** closures before the jaw moved. With the jaw 20 mm short of the spur the gate refused **82/87**; the registered prediction was all 87 | An optional gate input the controller does not produce: blocked beams across the jaw gap, cast offline at recorded poses. One blocked beam does not prove the target is there: other wood let 5 closures through. A ranged follow-up rule, tested on held-out captures, refused 48/48 short jaws but stopped 1 of 43 recorded cuts (built into the gate, off by default, on Dec. 16). No sensor publishes either reading yet. [Protocol and result](docs/EVAL_PROTOCOL_JAW_PRESENCE_2026-11-25.md#result--november-25-2026) |
| Ranged jaw reading built into the gate — Dec. 16 | Both gates give the rule's answer on **363/363** recorded readings; the node matched the Python reference on **53,733/53,733** cycles with the reading on, and matched the stored verdicts on **48,223/48,223** with it off; short jaws refused on all **48** held-out closures, as registered, and all 39 design-half ones | Optional input, off by default; a cut with other wood between the jaws is refused, as the user decided. Checks of the implementation on recordings already seen, not new evidence for the rule. No sensor publishes the reading yet. [Section](docs/ROS2_SIL.md#december-16-the-ranged-jaw-reading-in-the-gate) |
| The jaw reading in a live run — Dec. 26 | **5/5** predictions supported. A simulated jaw-range sensor published the reading inside Isaac Sim, through ROS 2, to the C++ gate at 8 mm: the known cut on 14944 passed **17/17**, and on 8235 the gate held before the jaw moved (`jaw_reading_refused_during_closure`) with the arm motionless from the next frame. Node and reference agreed on **400/400** live cycles; the published readings matched the offline cast on **5,004/5,004** beam sides | The rule now acts in closed loop in simulation. One run per spur, both spurs seen before, an ideal sensor reading the simulator's own meshes: not a success rate, not a test of 8 mm, not hardware. [Protocol and result](docs/EVAL_PROTOCOL_JAW_READING_LIVE_2026-12-26.md#result--december-26-2026) |
| Optional per-sensor ToF rule in the gate — Dec. 26 | Off (the default that morning): node and reference agree on **51,623/51,623** recorded cycles, **23/23** faults held. On at 4 cycles: one dead or garbage sensor stops the arm at its fourth cycle, **3/3**; no first hold moves on **254** recordings | Closes the one documented fault that did not stop the arm, as an option. Replay and injected faults on CPU; the margin is one cycle and the limit was kept after seeing the recordings; no simulator run that morning. It became the default that afternoon (next row). [Section](docs/ROS2_SIL.md#december-26-an-optional-per-sensor-tof-rule) |
| The per-sensor ToF rule in a live run — Dec. 26 | **6/6** predictions supported. With the rule on at 4 cycles, the gate held in **0** of 201 cycles on the known cut at 14944, both counters stayed at 0, and the run passed **17/17** with every phase starting on the control's frame. With the rule then made the default, node and reference agree on **51,623/51,623** recorded cycles and **24/24** stopping faults hold, one dead sensor among them | One simulator run, on a spur run many times, with ideal sensors. It shows the rule does not stop a known cut. No sensor was blind, so it does not show the rule catching anything; that is shown on CPU only. By the registered rule it became the gate's default at 4 cycles the same afternoon ([what changed](docs/ROS2_SIL.md#december-26-afternoon-the-per-sensor-rule-becomes-the-default)). [Result](docs/EVAL_PROTOCOL_TOF_PER_SENSOR_LIVE_2026-12-26.md#result--december-26-2026) |
| What the arm side does when the gate dies — Dec. 26 | Gate killed mid-closure in a CPU rehearsal: the next bundle went unanswered, then **14/14** commands were holds at the measured pose and no further bundle was published. With no gate at all: **0** bundles published | Tests and a rehearsal of a hold that was already in the code. Open loop and lockstep, so not an arm standing still and not a real-time bound; the wait was 120 s of wall-clock time in a live run then, and is 30 s now. No simulator run that morning; one ran that evening (next row). [Section](docs/ROS2_SIL.md#december-26-what-the-arm-side-does-when-the-gate-dies) |
| The gate killed in a live run — Dec. 26 | **8/8** predictions supported. The gate's process was killed after 40 decisions, in the middle of the approach on 14944. The arm side waited its 30 s, then held in all **160** remaining frames and published nothing more; the tool travelled **2.13 mm** (limit 3.0 mm) and came to rest, and the jaw never closed | One run, one spur, one kill point, the gate's death only. Lockstep, so no simulated time passes during the wait and it is not a real-time bound; the hold is the simulator's own, not a deadline in a driver. The limit was set from 79 stored holds, so a pass was expected. Its gate ran with the per-sensor rule off, as registered. [Protocol and result](docs/EVAL_PROTOCOL_GATE_KILL_LIVE_2026-12-26.md#result--december-26-2026) |
| Qt/QML operator panel — Nov. 5 | Hold stopped the arm within **1** control cycle; panel showed **201/201** decisions | Responsive Qt/QML with a C++ ROS 2 backend, review mode and 18 gtests. [Panel](docs/OPERATOR_PANEL.md) |
| C++17 safety gate in ROS 2 — Nov. 5 | Same pass/hold call as the Python checks on **43,623/43,623** recorded cycles (217 captures); **23/23** injected faults held the arm | The ToF and cut checks now run as the C++ node every arm command passes through; recorded and injected inputs, not hardware. [Method](docs/ROS2_SIL.md#november-5-c-safety-gate) |

Population failures remain published: the original 40-trial study had no completions, including 20 invalid registrations. Later studies passed 2/7 listed targets and 1/30 seeded targets; those populations and modified gates are not pooled. [All results and visual comparisons](docs/RESULTS.md).

**October 6 sweep scored — November 22:** the frozen S1–S7 scorer ran on the grades written on October 6, committed unopened first. S1 and S3–S6 are supported, S2 is untested and S7 is refuted (control 530). The eight flagged captures the [October 14 audit](docs/ARTIFACT_AUDIT_2026-10-14.md) left open are the eight runs that stopped at frame 0, where the arm never moved. [Result](docs/EVAL_PROTOCOL_HOLD_SWEEP_2026-10-06.md#result--november-22-2026). The ROS 2 node source evaluated by the October 6 DDS receipt is public (October 15 update). Neither establishes hardware performance.

**Ground audit — November 25:** the orchard's ground relief is drawn but collides with nothing, and neither the ToF sensors nor the planner cast against it. Each selected spur is moved to a fixed point in the workspace and the ground moves with it, so for a spur near the ground the surface ends up above the robot. In **29 of 233** recorded captures part of the robot is beneath that surface in every frame, and in 28 of them the robot's base link is too. The targets are 530 (15 captures), 590 (7), 3721 (3), 3433, 3493, 3673 and 4438. That includes all 15 recorded captures on the positive control 530, among them the October 2 3/3 result and the October 6 sweep's control. Every affected capture was checked against its own recorded depth images. No registered verdict has been edited; each affected result carries a dated note. The other 204 captures have nothing beneath the ground. A registered rerun the same day repeated that arm's control on a spur the robot reaches from above the ground (3/3 on 21386, table above). [Audit](docs/GROUND_AUDIT_2026-11-25.md)

## Watch the control decisions

### Same evening target: stop, then depth-agreement pass

![Target 14944 stops under the earlier appearance-confidence gate](docs/demo/isaac_tree1_v14944_evening_vision_invalid.gif)

![Target 14944 completes with the depth-agreement confidence variant](docs/demo/isaac_tree1_v14944_evening_agreement_pass.gif)

*October 4 study, target 14944: the modified gate accepts a depth-consistent shadow; genuine occlusion controls still stop. These selected clips use simulator ground-truth depth. The four targeted passes are not a population success rate. [Protocol and controls](docs/EVAL_PROTOCOL_AGREEMENT_ARM_CLOSED_LOOP_2026-10-03.md).*

### Keep the closure failure visible

![Separate baseline attempt stops during closure without releasing the spur](docs/demo/isaac_two_trees_closure_failure.gif)

*Separate recorded attempt: tracking is lost during closure, and release is withheld. This is not the same-target lighting comparison above.*

## How it works

```mermaid
flowchart LR
  A[Wrist RGB-D] --> B[Seeded LK tracking and backprojection]
  B --> C[Bounded Cartesian commands]
  C --> D[IK and UR5e joint drives]
  E[Dual ToF, contact, freshness, geometry] --> F[Approach and release gates]
  F --> D
  A --> G[Recorded frames and telemetry]
  D --> G
  G --> H[Independent sequence grader]
```

Initial branch identity, axis, and radius come from mesh metadata. Tracking then uses classical Lucas–Kanade and simulator optical-Z depth. Dual 8×8 ray-cast ToF sensors and contact checks condition approach and surrogate release.

| Source | Responsibility |
| --- | --- |
| [Environment](source/isaaclab_pruning/isaaclab_pruning/sim/pruning_env.py) | Scene, robot, sensors, and surrogate release |
| [Controller](source/isaaclab_pruning/isaaclab_pruning/sim/vision_demo_controller.py) | Vision commands and control state |
| [Capture](hpc/inner/render_pruning_workflow.py) / [grader](tools/validate_vision_sequence.py) | Record evidence; check ordering, commands, closure, motion, retreat, and return |
| [Depth check](source/isaaclab_pruning/isaaclab_pruning/perception/depth_appearance.py) / [jaw model](source/isaaclab_pruning/isaaclab_pruning/perception/jaw_self_mask.py) | Separate surface changes from lighting and known jaw occlusion |

## Engineering decisions and tradeoffs

- **Retain failed runs.** Stop reasons and raw telemetry remain part of the evaluation record.
- **Check depth consistency before relaxing appearance.** This helps with shadows but currently depends on privileged simulator depth.
- **Report modified gates separately.** Known-map plans, exact jaw poses, and closure holds change available information. Holds waive freshness and frame-reuse checks on held frames.
- **Evaluate learned depth independently.** Offline lighting training improved rendered-tree depth, but Isaac wrist-camera error remained above 0.5 m. Learned depth does not drive this controller. [Study](docs/EVAL_PROTOCOL_LIGHTING_TRAINING_2026-09-27.md) · [Renderer control](docs/EVAL_PROTOCOL_RENDER_GAP_2026-09-30.md).

## Run the portable CPU demo

Requires Git, Python 3.10+ with `venv`, and Linux or macOS. This demo uses ideal tool motion and synthetic sensors; it does not reproduce the Isaac footage.

```bash
git clone --branch develop https://github.com/joses2017smjh/isaac-sim-pruning-workflow.git pruning
cd pruning
python3 -m venv .venv
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -e 'source/isaaclab_pruning[demo,dev,render]'
.venv/bin/python tools/run_pruning_demo.py --output-dir demo-output
```

Open `demo-output/pruning_demo.html` to inspect the replay and sensor frames. Keep its generated HTML, GIF, and JSON together. [CPU demo guide](docs/DEMO.md).

```bash
.venv/bin/python -m pytest -q -m 'not isaacsim_ci'
```

[CPU CI](.github/workflows/foundation.yml) runs lint, formatting, tests, and demo generation. To run the same lint and format checks before each commit, enable the tracked hook with `git config core.hooksPath .githooks`. [ROS 2 CI](.github/workflows/ros2.yml) builds the ROS 2 packages and runs their tests, including the C++ gate's parity fixture. Neither certifies a fresh GPU setup or physical operation.

## Isaac setup and scope

GPU captures require the pinned Isaac Sim 6.0.0.1 / Isaac Lab 3.0.0b2 stack and external robot/orchard assets. Follow the [capture guide](docs/ISAAC_RENDER.md), [stack lock](docs/ISAAC_STACK.md), and [HPC guide](docs/HPC.md). The repository also publishes the replay studio through [GitHub Pages](.github/workflows/pages.yml).

This is a simulation study. Branch recognition is seeded, cutting mechanics are absent, and targeted passes do not establish orchard-wide reliability or continuous contact safety. Next work is broader target evaluation, layout/collision planning, and physical sensor calibration. [Current work](docs/PENDING.md).

**Stack:** Python, OpenCV, NumPy, Isaac Sim / Isaac Lab, USD / PhysX, ROS 2 Humble, C++17, Blender, PyTorch for offline studies, Slurm / Apptainer, pytest, and GitHub Actions.

Jose Sanchez · [Portfolio](https://jose-sanchez-portfolio-com.vercel.app/) · [GitHub](https://github.com/joses2017smjh)
