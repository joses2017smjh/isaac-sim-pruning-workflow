# Implementation gates

September 20 update: the six-task lighting pilot and two earlier full daylight
runs are complete and independently pass. The next priority is the
[Envy/UFO + lighting + learned-depth research audit](RESEARCH_AUDIT_2026-09-20.md),
starting with checkpoint exposure and storage. Its experiments are not queued.
The counts and milestone descriptions below retain their original dates.

This turns the research plan into falsifiable gates. A checked item means code
and evidence exist in this repository; it does not mean the entire phase is
complete.

September 14: the two-tree sequence in `21328323` passes all 17 independent
checks: live approach, gated surrogate release, 809.49 mm measured drop and
<0.001 mm final home error. Both original source trees participate in collisions
and ToF queries; only one known spur is selected. Local tests: **489 passed**,
one simulator-only test deselected, including ten daylight tests.

September 19 audit: morning/evening probes `21329420` / `21329421` each
contain 30 frames and pass capture validation. Their three-second duration
cannot establish release or return. The next bounded batch is the
[six-sequence lighting/tracker pilot](RESEARCH_EXPERIMENTS_2026-09-19.md);
see the [job ledger](../SLURM_JOBS.md) for submission status.
[Recording](ISAAC_RENDER.md) · [aggregate results](evidence/two_tree_summary_2026-09-14.json).
A local uncommitted browser-studio prototype now exists; it was preserved and
not evaluated as part of this experiment checkpoint.

## Phase 0 — contracts and compute

- [x] Preserve the now-unavailable upstream Isaac Lab harness at `5701a77` in
      Jose's fork history.
- [x] Record immutable revisions for external robot/orchard sources.
- [x] Implement OpenCV `T_wc` plus legacy Blender-Euler annotation output.
- [x] Add an analytic three-view 1 m cube reconstruction test.
- [x] Distinguish planar z-depth from Euclidean camera range in code and tests.
- [x] Run the cube/plane test in Isaac Sim on an RTX node (job `21077170`, A40 `cn-r-4`).
- [x] Pin the working stack: `bhl.sif` sha256 `d427d9c3…9bcac29` + `venv-isaac60` (Isaac Sim 6.0.0.1 / Lab 3.0.0b2).

Hard gate for Blender comparison: cube/plane in Isaac (job `21077170`) is
green. The remaining millimetre check is Phase 1 (one Blender pose, trunk
median < 2 mm).

## Phase 1 — trees and orchard

- [x] Add validated L-Py `cylinder_data` and full-world-sidecar loaders.
- [x] Add direct `UsdGeom.Cylinder` authoring with collision LOD.
- [x] Add trunk/branch collision LOD and active-cut neighbourhood support.
- [x] Author V-trellis posts, wires, ground, and lighting as ASCII USDA.
- [x] Record debug trees `00000`–`00009` and held-out `00042` / `00065`.
- [x] Add batch metadata→USD conversion that skips held-out trees by default.
- [x] Convert and validate Envy `00000`–`00009` through Isaac (`pxr`, 1798 cylinders on `00000`, metres, Z-up).
- [x] Match one Blender pose at median trunk error below 2 mm
      (`docs/evidence/blender_trunk_mm_lpy_envy_00000.json`: Envy `00000` shot 1,
      orchard tilt −17.143°, median trunk **0.00055 mm**).
- [x] Convert all 100 Envy + 100 UFO assets
      (`docs/evidence/trees_converted_manifest.json`: ASCII USDA + `bark_brown_02`,
      1798 cylinders on Envy `00000`, 2960 on UFO `00000`, held-out Envy included as assets).
- [x] Bind `bark_brown_02` as UsdPreviewSurface (tree USDA `Looks/bark_brown_02` and
      orchard Looks; hydra still needs a light, same as Gate 0).
- [x] Render a procedural finite-cylinder tree fixture and backdrop beside the
      original UR5e in Isaac (`21208215`). This demonstration scene is authored
      in USD; it is not a Blender PLY import or a held-out orchard evaluation.
- [x] Export the original `orchard_template.blend` meshes, UVs, six bark/soil
      maps, posts, wires, and Sun through USD; render them beside the original
      robot in job `21247873`. This is not a PLY import. Source/export hashes
      and presentation overrides are recorded; procedural sky, displacement,
      and ground-collision parity with Blender are not established.

Why cylinders, not capsules: the Blender generator uses finite cylinders.
Capsules change each end by a radius and cannot pass a millimetre depth check.

## Phase 2 — robot and sensors

- [x] Record the two reviewed mock-pruner ToF offsets and their source parent
      `mock_pruner__base` separately from control EEF `mock_pruner__tool0`.
- [x] Add batched range noise, status, random dropout, and thin-target dropout.
- [x] Encode UR5e joint names, limits, and actuators (`ur5e__`). Slider is
      documented on the real machine and is **not** spawned in v1
      (`joint_names_expr` is arm-only; imported USD has no slider).
- [x] Place versioned legacy mouth/failure proxy AABBs in the EEF frame.
- [x] Fit OBBs from binary STL (run `tools/fit_cutter_boxes.py` after fetch).
- [x] Inverse-variance depth fusion for variant D.
- [x] Wrist-camera extrinsic *candidates* with geometric ray-cast scoring
      (cylinder colliders + jaw AABB; no renderer).
- [x] Prove the tracked BDS generated snapshot imports to USD (job `21077217`,
      no slider). This snapshot has stale ToF/tool fixed transforms.
- [x] Mark the stale snapshot non-runtime and reject default articulation spawn;
      retain an explicit diagnostic-only override.
- [x] Resolve package mesh paths and author `ArticulationCfg` against that USD.
- [x] Replace nominal cutter boxes with fitted STL AABBs (`docs/evidence/cutter_boxes_fitted.json`).
- [x] Select and document wrist-camera extrinsics
      (`docs/evidence/camera_offset_raycast.json`: `close_lateral` `[0, -0.06, 0.10]` m,
      1259/1478 cuts visible). This is a simulation candidate, not the physical
      BDS camera0 frame. The inspection renderer uses a separate fixed exterior
      mount and toe-in; this ray-cast candidate is not its camera calibration.
- [x] Generate URDF from pinned BDS Xacro/config and selected UR5e calibration;
      record source/calibration/generated-file/mesh hashes and fixed transforms
      (`docs/evidence/urdf_generation_ur5e_mock_pruner_bdsdfede4c0_ur18e6f603_calib_3941312424972580002_urdf6b02ce9330be.json`).
- [x] Import that fresh URDF and promote the exact content-addressed root
      (`docs/evidence/urdf_import_21136450.json`: `status: complete`, `ok: true`,
      six UR joints, no slider, provenance-verified fixed transforms).
- [x] GPU-validate the implemented pair of live 8x8
      `MultiMeshRayCasterCamera` sensors. They track `mock_pruner__base` with
      the reviewed `mock_pruner__tof0/tof1` offsets. The short
      [smoke `21208215`](evidence/smoke_21208215.json) records median range changes
      of 3.961 / 3.800 mm over 64 shared finite pixels per sensor after a
      controlled 5 mm tool command. Noise was disabled.
- [x] Render overview, close-up and wrist RGB plus simulator depth on the pinned
      stack. [Job `21208215`](evidence/render_21208215.json) records 140 frames
      and a fixed simulation-defined wrist-camera transform.
- [ ] Identify the physical camera model and calibrated optical transform.
- [ ] Validate the camera with the separate 30 cm rectangle depth gate.

Hardware gate: the BDS Xacro has a camera0 translation and its CAD archive has a
RealSense-named mount, but model/optical calibration remain unknown. This does
not block a simulation-defined camera. The inspection RGB now works; camera
feeds into the training policy remain unfinished.

## Phase 3 — task and baselines

- [x] Add batched mouth/failure OBB intersection and perpendicularity gates.
- [x] Add a ground-truth cut-point oracle ordered by radius then neighbourhood.
- [x] Add all-nearby-wood failure-zone broad phase.
- [x] Add dense reward with an alignment-weight ablation hook.
- [x] Add radius/neighbourhood curriculum (thick branch → thin spur).
- [x] Add scripted ToF pan/pitch/roll/approach (original reimplementation).
- [x] Transform reviewed base-frame ToF points to `mock_pruner__tool0` in the
      scripted baseline and regression-test the 8 cm standoff. The short smoke
      now validates the control-tool pose and live sensor motion response;
      it does not measure the scripted baseline's task success rate.
- [x] Add CuRobo UR5e placeholder spheres and a not-yet-configured status.
- [x] Instrument all 20 rigid bodies with PhysX contact reporting and verify
      exact-name coverage in [smoke `21208215`](evidence/smoke_21208215.json).
      The previous one-body tensor missed approximately 180 N of floor force
      at `mock_pruner__base`, exposed by [job `21201622`](evidence/smoke_21201622.json).
      The passing fixture elevates the base by 0.70 m; it does not declare the
      original floor-level fixture fixed. Historical failures remain in the
      [job ledger](../SLURM_JOBS.md).
- [x] Pass the unchanged 5 mm hold gate in the raised fixture. Six hold steps
      recorded zero drift at output precision; a 5 mm command ended 0.360 mm
      from its target. Control uses bounded SVD damped least squares and
      measured gravity compensation.
- [ ] Validate long-duration holding, contact response and collision avoidance
      across poses and environments. Instrumentation and a no-contact
      inspection episode do not establish those properties.
- [ ] Integrate reset-time tree-oracle/curriculum selection and nearby-wood
      tensors into the training environment; its target remains a smoke fixture.
- [ ] Implement blade actuation and validated cutting/wood-severing mechanics.
- [x] Configure the CuRobo UR5e oracle on the imported USD
      (`docs/evidence/curobo_spheres.json`: link bounding spheres from
      pybullet-tree-sim collision STLs). Runtime still needs an Isaac job.
- [ ] Run both baselines on live sensor observations in Isaac
      (`hpc/slurm/baselines.sbatch`). The short environment gate is now green,
      but the inspection trajectory is not this baseline evaluation and the
      current CuRobo path reports readiness without executing a plan.
- [ ] Execute a CuRobo plan to the pre-cut standoff. **Blocked on the pinned
      stack (time-boxed probe, September 23):** CuRobo is not installed in
      `venv-isaac60`, and installing it means compiling CUDA extensions against
      torch 2.11 + CUDA 13.0 into, or alongside, a venv that also serves the
      separate Humanoid_Lite project, then a GPU allocation to execute.
      Upstream is compatible in principle (Python >= 3.10, torch >= 2.9 for
      CUDA 13). Nothing was installed or modified. The PyPI name
      `nvidia-curobo` is an unrelated placeholder and must not be used.
      [Probe and path forward](evidence/curobo_feasibility_2026-09-23.json).

Hard gate: do not report a learned policy without scripted and oracle baselines.
`tools/train.py` refuses to start if those flags are unset.

## Phase 4 — policies and the robustness ladder

- [x] Observation builders/contracts A flow / B ToF / C metric-student / D fused.
- [x] Five-seed protocol (`0..4`) and 20 run IDs.
- [x] skrl PPO config sized for the pruning task.
- [x] Continuous ladder `d ∈ [0, 1]` with the plan's randomization axes.
- [x] Injected cut-point error for the perception-sensitivity sweep.
- [x] Variant A/B/C observation widths must differ; C/D match at 8×8
      (`observation_width()`, `PruningEnvCfg.__post_init__`).
- [x] Pass a one-environment v60 smoke in job `21208215`: import `rsl_rl`, build
      A-D configs, construct the B environment, assert A-D observation widths
      150/278/86/86, step, verify 20 contact bodies and sensor transforms, and
      measure a controlled geometry-response delta. This is not four trained
      policies or batched throughput evidence; `skrl` was unavailable in that run.
- [ ] Close all live policy observation feeds. Dual ToF has passing GPU
      evidence; flow is still zero and metric-student depth is constant in the
      training environment. The separate Blender demo now uses live classical
      RGB-D tracking for control, but does not close these training feeds.
      Farneback flow remains an offline diagnostic; RTX depth is simulator
      ground truth, not a learned metric-student prediction.
- [ ] Validate the actual PPO trainer/dependency integration. The successful
      environment smoke does not make `tools/train.py` a training runner.
      **December 26:** a runner for rsl_rl 5.0.1 is written
      (`policies/rsl_rl_runner.py`): the skrl numbers carried over, a policy
      output defined as a bounded Cartesian step, and rsl_rl's environment
      interface. Its collect-and-update loop ran on a CPU against a stand-in
      environment ([evidence](evidence/rsl_rl_runner_cpu_check_2026-12-26.json)).
      It has not run on the simulated environment, and `tools/train.py` still
      refuses. How fast that environment steps at 1 to 1,024 copies is being
      measured first ([plan](MEASUREMENT_ENV_SPEED_2026-12-26.md), job
      `22525805`).
      **Corrected the same evening (`558bf11`):** that first version named
      three skrl settings with no counterpart in rsl_rl, and the list was
      incomplete. The runner now accounts for all 53 settings of the skrl
      file: 14 carried over, 25 that must keep their value, 14 not carried
      (among them the bound on the log standard deviation and the seed), and
      it refuses a setting in none of the groups. A hold check was added: a
      zero policy output through the runner's own interface, measuring how
      far the tool moves and turns
      ([second check](evidence/rsl_rl_runner_cpu_check_2026-12-26_second.json),
      against the stand-in, which cannot show the quaternion order is right).
      The rules of a [timing run in the simulator](MEASUREMENT_RUNNER_SPEED_2026-12-26.md)
      were committed before the ladder ran. PPO updates run in it for
      timing; nothing is kept or evaluated.
      **Measured the same evening (job `22525805`):** the environment
      finished at 1, 4, 16, 64 and 256 copies, 34 to 7,583 environment steps
      per second with a hold command and no policy, 30 to 34 ms per control
      step at every count. Building 256 copies took 476 s, and 1,024, the
      protocol's number, were not built in the rung's 9 minutes
      ([result](MEASUREMENT_ENV_SPEED_2026-12-26.md#result--december-26-2026)).
      The one-copy rung finished, so the timing run was submitted as job
      `22526655` at 1, 256 and 64 copies. One number of its rules was amended
      after the ladder and before submission (`85a8f53`): a rung's time limit,
      15 minutes instead of 9.
      **Run the same evening:** all three rungs finished. With a zero policy
      output the tool moved at most 19 µm and no turn was measured, which is
      what a correct frame and quaternion order give. rsl_rl's loop then ran
      with PPO updates in it: 6,508 environment
      steps per second at 256 copies, about 1.2 s per iteration at every
      count ([result](MEASUREMENT_RUNNER_SPEED_2026-12-26.md#result--december-26-2026)).
      Still open, so this box stays unchecked: how closely a non-zero step
      is tracked was not measured; no episode ended, so a reset and a
      time-out have not passed through the runner; nothing was learned, kept
      or evaluated; the learning rate reached a bound of its schedule in
      every rung; and `tools/train.py` still refuses.
      **Measured December 27 (job `22542736`), at one copy only:** the tool
      settles at 0.20 to 0.27 of each commanded step, which the drive gains
      and the damped IK predict, so a policy on this interface tops out near
      1 cm/s along an axis. A zero output lets a moving tool coast. The
      16-copy process then crashed while it was being built, most likely
      because of a profiler in the job
      ([result](MEASUREMENT_STEP_RESPONSE_2026-12-27.md#result--december-27-2026)).
      Before training: choose how the runner commands motion, and show that
      each copy gets its own command. Most of the build time is the ToF
      sensors loading each copy's identical tree again; a one-mesh tree is
      the thing to try.
      **Answered the same evening (job `22543978`), at 1 to 256 copies:** every
      copy follows its own command. A second step version, which adds each
      step to the last target, covers a whole step and swings up to 3.5 mm
      after a stop; the first is still the default
      ([result](MEASUREMENT_STEP_VERSIONS_2026-12-27.md#result--december-27-2026)).
      Before training: decide whether to correct the simulated arm, which is
      about 8 kg too heavy at the wrist
      ([finding](FINDING_EXTRA_ARM_MASS_2026-12-27.md)), and then which step
      version to use.
      **Decided the same night:** a corrected arm exists under a new name, and
      on it the second version, `HeldSteps`, is the one to train with. It
      covers a whole step and stops within 2.6 mm, on a CPU with one copy
      ([result](MEASUREMENT_CORRECTED_ARM_2026-12-27.md#result--december-27-2026)).
      **Confirmed on a GPU** with 16 copies ([result](MEASUREMENT_CORRECTED_ARM_2026-12-27.md#gpu-check-result--december-27-2026)),
      and the policy is shown the target the steps are added to. The training
      protocol names both choices.
      **Repeated on the corrected arm, December 28:** three of five recorded
      layouts ended as before. On one the tracker now loses the spur just before
      the cut ([result](EVAL_PROTOCOL_ARM_REPEATS_2026-12-28.md#result--december-28-2026)).
      **Found and fixed the same day:** the environment's only target was out
      of the arm's reach, all copies shared it, and what it called a success was
      not a cut. It now has real spurs within reach, the cut rule of the recorded
      runs (measured to the piece of spur, not to its centre), and a policy that
      is told a map point instead of the truth
      ([measurement](MEASUREMENT_TRAINING_ENV_2026-12-28.md)). A script that
      remembers its range readings cut 48 of 48, as many as with the truth, so
      this scene leaves a policy nothing to win. It can also be learned by heart.
      No training is proposed on it. Still open: a scene whose targets move and
      that needs more than a straight way in.
- [ ] Evaluate a native Lab 3 port before adding further compatibility shims.
      The current pinned-stack smoke passes with the existing surface shims;
      it is not evidence of compatibility with arbitrary future Lab releases.
- [ ] Train variants A–D × 5 seeds on ray-cast ToF, only after the live env
      smoke and both baseline gates pass.
- [ ] Per-axis ladder sensitivity.

The protocol places DA2-ft once at episode start, outside PPO. That inference
integration and the trainer remain unfinished; `da2_in_ppo_loop: false` is a
tested configuration contract, not evidence of a running model.

## Portable demo — completed 2026-09-05

- [x] Procedural scene, exact finite-cylinder ToF ray casts, configured noise,
      scripted servo, bounded insertion, and geometric cut/stop decisions.
- [x] Measured clear-approach, blackout, and nearby-wood scenarios with strict
      JSON replay, 18-second GIF, poster, and offline sensor-frame scrubber.
- [x] Correct lateral feedback direction, roll axis, invalid-depth fusion,
      and test these through the complete CPU loop.
- [x] Verify installation and demo generation in an isolated environment and
      GitHub Actions. The September 5 checkpoint passed 133 local CPU tests;
      this is a historical count, not the current suite size.

This uses ideal tool motion and an explicitly synthetic metric estimate.
It closes the portable demonstration path, not the remaining Isaac/PPO gates.
See [capture instructions](DEMO.md) and [reviewer gaps](REVIEWER_NOTES.md).

## Isaac inspection demo — completed 2026-09-07

- [x] Render the original UR5e/mock-pruner under physical joint drives in a
      procedural USD tree scene, without a trained policy or robot substitution.
- [x] Capture 140 frames at 10 fps with RTX RGB/depth, two changing live ToF
      grids, measured joint/tool state, and contact coverage.
- [x] Observe approach and retreat: maximum tool displacement 247.37 mm,
      closest target distance 96.07 mm, return error 1.65 mm.
- [x] Publish the recording with offline CV overlays and a labelled display-only
      median filter; retain raw inputs, measurements, source/stack fingerprints,
      and the earlier failed rendering.
- [x] Validate capture completeness and demonstrate that extra RTX render
      updates do not advance physics.

Outcome: `approach_inspect_retreat_no_cut`. The known-geometry trajectory uses
a live ToF stop gate; it is not driven by the CV overlays. ToF noise is disabled,
and the stop gate is a diagnostic guard, not a validated hardware safety system.
This milestone closes the requested robot/environment/sensor visualization,
not the full autonomous pruning workflow. [Video and reproduction](ISAAC_RENDER.md).

## Blender/live-vision demo — one two-tree sequence validated

- [x] Load the original textured orchard and select an existing spur component
      without editing the source `.blend` or substituting the robot.
- [x] Capture overview, close-up, wrist RGB, optical-Z depth, dual live ToF,
      measured PhysX robot state, and contact data with path tracing and OptiX
      denoising. No compositor median filter is applied to this recording.
- [x] Seed a branch pixel once and issue bounded Cartesian commands from fresh
      pyramidal-LK RGB-D measurements. Job `21247873` applied 60 vision commands;
      final tracking retained four features at confidence 0.9894.
- [x] Separate proposed from physically applied commands, hold on invalid
      tracking, and test fresh ToF/contact guards before detachment. The
      earlier contact and occlusion failures remain preserved, not relabelled.
- [x] Implement a visual jaw surrogate and discrete rigid-piece release with
      fresh-vision, geometry, stability, and hazard gates; cover the logic with
      CPU tests. This is not actuated blade CAD or simulated material fracture.
- [x] Record all 60 requested frames with ten capture checks passing. The
      six-second recording shows a 230.08 mm maximum tool displacement and
      final 35.01 mm mouth-to-tracked-target distance. Both ToF streams changed;
      valid-ray fractions were 33.54% / 33.28%, with noise disabled.
- [x] Independently validate approach, surrogate release, measured fall and
      home return in `21328323`: all 17 sequence checks pass for one target.
- [x] Keep both distinct original Blender trees in collision and ToF queries.
- [x] Add ten tests for morning/noon/evening world-space sunlight presets.
- [x] Revalidate the saved morning/evening 30-frame lighting probes; capture
      completeness passes, while full-sequence release/return remains unestablished.
- [x] Regrade completed array `21360571`: six raw/CLAHE source/morning/evening
      runs pass 17/17 checks on the same tree0 spur; historical failures remain.
      No CLAHE advantage or population generalization is established.
- [x] Publish the lighting pilot and decide the CLAHE candidate. All six planned
      tasks are accounted for with zero incomplete, regenerated by
      `tools/summarize_lighting_pilot.py` into
      [pilot results](evidence/lighting_pilot_results_2026-09-23.json). CLAHE is
      **dropped** as a rejected diagnostic: it changed no task outcome and no
      tracking continuity, failing the pre-registered comparison. Morning raw
      reached the tracker's own `min_features` floor of 4 while still completing.
- [x] Learned-depth offline and live-shadow gates: **both FAIL**. Stage A
      (`21370005`, Isaac RTX): 0 of 234 target frames within 20 mm, +0.4–0.6 m
      systematic overestimate. Live shadow (`21370047`): target read ~2.4× too
      far, RTX depth in control throughout. Learned control stays gated.
      [Stage A](evidence/stage_a_depth_2026-09-23.json) ·
      [execution record](RESEARCH_EXECUTION_2026-09-20.md#results-written-up--september-23-2026).
- [x] Paired Envy/UFO lighting pilot, one tree per family (`21370039`): evening
      raises DA2 tree-mask error 6.1× (Envy) and 7.9× (UFO); DINO adds nothing.
      Not a family or population claim at N = 1.
      [Evidence](evidence/family_pilot_depth_2026-09-23.json).
- [x] Eight-tree Envy/UFO × four-light matrix (`21402687` / `21402688`, all 8
      trees scored, ~8 GPU-min of 120 reserved). Lighting effect **replicated in
      8 of 8 trees** (evening 6.1–8.4× source). UFO worse than Envy under every
      light with no overlap between families, as a larger constant offset rather
      than a worse shape; part of the Envy advantage may be validation-split
      exposure. All gates fail, as registered. The spur target was invisible for
      3 of 8 trees, so target-level numbers rest on 5.
      [Protocol and result](EVAL_PROTOCOL_FAMILY_LIGHTING_2026-09-23.md#result--september-23-2026) ·
      [evidence](evidence/family_matrix_depth_2026-09-23.json).
- [x] Zero-GPU anchoring analysis, registered before running: one metric range
      at the target fixes UFO daylight (0.19 → 0.06 m) but not Envy (spur error
      is not the frame error; a many-point affine fit would, ceiling 0.04–0.06 m);
      nothing fixes evening (ceiling 0.10–0.13 m) or Isaac (ceiling 0.21–0.24 m on
      tree pixels; the published 0.37–0.46 m was full frame with the tool, corrected
      September 27).
      P1 refuted, P2 and P4 supported, P3 half refuted, all on the record.
      [Protocol and result](EVAL_PROTOCOL_DEPTH_ANCHORING_2026-09-23.md) ·
      [evidence](evidence/depth_anchoring_2026-09-23.json).
- [x] Many-zone anchoring (exploratory, ground-truth zone ranges, no sensor
      model): an 8×8 fit reaches the affine ceiling in every Blender cell and
      turns the close-range target error from 0.4–0.55 m into 0.006–0.02 m;
      on Isaac the ceiling itself is the limit (target 0.57 → 0.16 m).
      [Follow-up](EVAL_PROTOCOL_DEPTH_ANCHORING_2026-09-23.md#follow-up--many-zone-fit-september-23-2026-exploratory).
- [ ] The same fit on the two recorded 8×8 ToF grids (zone-to-pixel
      registration through the recorded poses; the simulation chain is fully
      recorded, the hardware extrinsic is not).
- [x] Single-axis generalization controls, registered with seven predictions
      before submission and judged on September 23 (P1 half, P2 and P3 and P7
      supported, P4 family-dependent, P5 supported with two misses, P6 refuted
      at frame level; the close-range shape is right in Cycles and wrong in
      Isaac, so the renderer control is now necessary): evening brightness against shadow structure
      (`evening_x2.6`, `overcast`, `overcast_div2.6`, four fixed test-time
      normalizations), the Isaac wrist camera model at matrix distance, close
      and 39.7°-pitched rigs at 0.16–0.39 m, an eight-distance sweep, and the
      public relative DA2 head through an all-GT disparity-affine ceiling on the
      controls, the matrix and Isaac Stage A. Frozen launcher
      `tools/queue_generalization_controls.py`; 180 GPU-minutes reserved.
      [Protocol and result](EVAL_PROTOCOL_GENERALIZATION_CONTROLS_2026-09-23.md#result--september-23-2026) ·
      [evidence](evidence/generalization_controls_2026-09-23.json).
- [x] Renderer control for Stage A: the original orchard tree in Cycles at the
      recorded wrist poses (mapping verified to 1e-6 m), two barks. Cycles
      reproduces the Isaac over-estimate (+0.41 m signed, target 0.45 m) from
      the same tree and poses; bark has no effect. Corrected September 27: on
      the tree pixels both renders share the ceiling is 0.17–0.18 m in Cycles
      and 0.21–0.24 m on Isaac, so RTX costs 5–6 cm of shape in daylight and
      the rest is the tree and the upward view; the published 0.18 vs 0.46 m
      compared a tree mask with a full frame that includes the tool.
      [Protocol and result](EVAL_PROTOCOL_TREE0_REPLAY_2026-09-23.md#result--september-23-2026) ·
      [evidence](evidence/tree0_replay_2026-09-23.json).
- [x] Re-fine-tune with photometric jitter against a control arm (repository-
      local trainer, warm start, 6 epochs on the 6,270 surviving frames, about
      3 h per arm on an A40): the jitter cuts Envy evening error to a third
      and fixes the darkness cell in both families, but helps UFO evening by
      only 14–18% and leaves the evening shape ceiling unchanged; the control
      arm changes nothing. Source cost 0.005–0.024 m.
      [Protocol and result](EVAL_PROTOCOL_FINETUNE_2026-09-23.md#result--september-24-2026) ·
      [evidence](evidence/finetune_family_matrix_2026-09-24.json).
- [x] Re-fine-tune with rendered lighting variation (sun angle, colour, sky):
      11 of 11 predictions supported. Evening error falls 0.88 → 0.05 m (Envy)
      and 1.44 → 0.09 m (UFO, unseen), and the evening shape ceiling falls 60%.
      Source error also fell 35–45%, so the gain is not specific to low sun.
      Isaac Stage A is barely helped.
      [Result](EVAL_PROTOCOL_LIGHTING_TRAINING_2026-09-27.md#result--september-30-2026).
- [x] Separate the render gap from lighting: the 8 matrix trees re-rendered
      with the training renderer, scored at matrix resolution (Matched) and at
      1920×1080 (Native). The low-sun gain is lighting: B/C Envy evening is
      0.08–0.11. The source gain shrinks to 10–20% (G1 partly supported) and
      is gone at full resolution. G3 is refuted: every model does worse on
      training-renderer frames shrunk to matrix size, by 1.4–2.7× at source.
      [Result](EVAL_PROTOCOL_RENDER_GAP_2026-09-30.md#result--october-1-2026).
- [ ] Vision-guided controller on an Envy or UFO tree in Isaac. No path exists:
      `RenderEnv` presents the Blender orchard export, and the L-Py cylinder USDs
      have no spur-selection route into it. Needs target selection over cylinder
      metadata, a spawn path, and its own registration.
- [x] Labelled approach strategies on the registered tree0 targets (tool-axis
      standoff, horizontal standoff, fine step; gates untouched): 0 of 40, every
      target failing as before; the mouth's path is not what fails. Next levers:
      collision-aware approach planning for the body and arm, and the tracker's
      depth window at spur edges, each its own registration.
      [Protocol and result](EVAL_PROTOCOL_STRATEGIES_2026-09-23.md#result--september-24-2026) ·
      [evidence](evidence/strategies_2026-09-24.json).
- [x] Tree1 from the export manifest's own listed candidates (7 spurs, no
      sampling): 2 of 7 pass, the first recorded passes on a registered target;
      a third reached closure and the piece did not fall.
      [evidence](evidence/tree1_listed_2026-09-24.json).
- [ ] Collision-aware approach path from the home pose (the pruner body and
      the upper arm hit wood on the way in on two of ten tree0 targets). A
      known-map swept model reproduces all seven contact and ToF stops; only
      re-orienting the tool clears any, and only for 530 and 19444. That
      known-map plan was run on September 30: 530 reached alignment at 0 N
      in 3 of 3 (the geometry clears), but no planned target passed. The
      remaining stops are the robot's own jaw in its camera's view.
      [Diagnosis](evidence/contact_diagnosis_2026-09-27.json) ·
      [result](EVAL_PROTOCOL_PLANNED_APPROACH_2026-09-27.md#result--september-30-2026).
- [x] Jaw in the camera's view, run as a registered experiment with a jaw
      self-mask from known kinematics and a closure hold. Contact target 530
      passed 17/17 in 3 of 3 runs, the first pass of any contact target, by
      the registered mechanism: an explained loss at the jaw's first closing
      frame, then a hold of 0.5 s to detachment. 19444 stops explicitly on the
      final leg, and both controls pass. Verdicts:
      - P2–P6 and P8 supported;
      - P7 partly supported: the replayed baseline drifted in one run and lost
        tracking in two;
      - P1 refuted, by one pixel on the jaw's outline (its centre within
        1.5e-5 px of it) on 130 of 1,200 frames.

      Label: *known-map plan; jaw self-mask; closure hold with freshness and
      frame-reuse checks waived on held frames*.
      [Result](EVAL_PROTOCOL_JAW_IN_VIEW_2026-10-01.md#result--october-2-2026) ·
      [verdicts](evidence/jaw_in_view_verdicts_2026-10-02.json).
- [x] Test the closure hold for generalization: run October 4, a negative
      result. The rebuilt known-map planner passed its acceptance test and
      selected 3 targets with no checked jaw-free plan, but none reached
      closure in 9 runs, so the hold was not exercised (H1 refuted, H2–H5
      untested). Each target failed on one of the planner's perception
      predictions:
      - 3721: the seed is occluded at home;
      - 36196: the open jaw covered the patch on the approach;
      - 18143: tracking was lost during the re-orientation.

      The controls passed, and H6/H7 are supported.
      [Result](EVAL_PROTOCOL_HOLD_GENERALIZATION_2026-10-04.md#result--october-5-2026).
- [x] Perception-side target selection, tried on the CPU (October 5–6): only
      the home visibility check is reliable (174 of 174 recorded
      initializations reproduced). The jaw margin does not discriminate, and
      the tracking study is unfinished, so no selection is made.
- [x] Closure-hold sweep: the arm, unchanged, once on each of the 28 remaining
      planner-qualified targets plus the two controls (30 runs, 702 of 1,350
      GPU-minutes used). Scored November 22 with the frozen scorer: 4 of 28
      passed 17/17; 6 reached closure and the hold carried all 6 to
      detachment; 19 of the 25 initialized targets stopped on the tracker
      first. S1 and S3–S6 supported, S2 untested, S7 refuted (530 failed on
      tracker drift during closure).
      [Protocol and result](EVAL_PROTOCOL_HOLD_SWEEP_2026-10-06.md#result--november-22-2026).
- [x] Control rerun on a spur reached from above the ground (November 25),
      after the [ground audit](GROUND_AUDIT_2026-11-25.md) found the robot
      beneath the visual ground in every recording of control 530. The same
      arm passed 17/17 in 3 of 3 repeats on 21386, and one run on 14944 with
      the ToF sensors casting against the ground passed 17/17. R0–R5
      supported; 102 of 180 reserved GPU-minutes used. One spur, not a success
      rate, not pooled.
      [Protocol and result](EVAL_PROTOCOL_CONTROL_RERUN_2026-11-25.md#result--november-25-2026).
- [x] Fresh closures with the ToF ground on (registered and run December 16):
      all ten predictions supported. 530 stopped at frame 0 on the
      clearance check, as the replay said; all ten fresh runs reached closing
      and seven passed 17/17 (the other three failed only the check that
      every earlier run of those spurs failed); the ground moved no gate
      decision. The 8 mm centre limit kept 9 of 9 real cuts and refused the
      short jaw and other wood. 6 mm would have stopped 8175's real cut again
      (spur 7.1 mm off centre). Same spurs, new runs; not new geometry.
      [Protocol and result](EVAL_PROTOCOL_FRESH_CLOSURES_2026-12-16.md#result--december-16-2026).
- [x] Whether the drawn jaws would have hit other wood (December 28, CPU):
      in 10 of 104 recorded cuts, all on tree0 8235 and 8175. The planner's cut
      poses leave them clear for 155 of 169 spurs
      ([measurement](MEASUREMENT_JAW_CLEARANCE_2026-12-28.md)). Jaws that
      collide are still open.
- [x] A ground check for planned paths (December 26, CPU), the item the
      ground audit left open. `tools/check_path_ground.py` follows the
      planner's straight path for all 444 pool spurs and its planned path
      for all 34 search candidates, frame by frame. None goes beneath the
      ground unless the robot starts beneath it (63 and 4, all already
      known), so the home screen misses nothing on those 478 paths. Modelled
      paths, not recorded motion. Wired into the launcher the same afternoon,
      as the user decided: a path that fails is refused, a path the check did
      not model is listed as not checked. It refuses nothing today.
      [Section](GROUND_AUDIT_2026-11-25.md#december-26-a-ground-check-for-planned-paths).
- [x] 8 mm is the gate's default centre limit (December 16, evening), as the
      fresh-closure protocol registered once W1 to W3 held: Python, C++ and
      the node parameter together. The reading itself stays off by default.
      [Addendum](EVAL_PROTOCOL_FRESH_CLOSURES_2026-12-16.md#addendum--december-16-2026-evening-8-mm-is-now-the-default).
- [x] The ranged jaw reading built into the gate (December 16), as the user
      decided: a cut with other wood between the jaws is refused. Optional
      input in the Python reference and the C++ node, off by default, centre
      limit a parameter. Held to 363 recorded readings in both languages. With
      the reading on, the node matched the reference on every replayed cycle;
      with it off, the node and today's reference both reproduced all 48,223
      stored verdicts. Not yet fed by a simulated sensor.
      [Section](ROS2_SIL.md#december-16-the-ranged-jaw-reading-in-the-gate).
- [x] Publish the jaw-range reading from the simulated tool, so a live run can
      use the gate's new input (registered and scored December 26). A
      simulated sensor casts the nine beams inside the running simulation and
      a relay hands them to the C++ gate. Two runs at 8 mm: 14944 passed
      17/17, and 8235 was held before the jaw moved, with the arm motionless
      from the next frame. All five predictions supported, 50 GPU-minutes.
      One run per spur, both seen before, an ideal sensor.
      [Result](EVAL_PROTOCOL_JAW_READING_LIVE_2026-12-26.md#result--december-26-2026).
- [x] An optional per-sensor ToF rule (December 26): one dead sensor can stop
      the arm, where the pooled rule lets it carry on. Off by default that
      morning and the gate's default since that afternoon; on at 4 cycles it
      changes no recorded first hold, by a margin of one cycle.
      CPU replay and injected faults only.
      [Section](ROS2_SIL.md#december-26-an-optional-per-sensor-tof-rule).
- [x] Decide whether the per-sensor ToF rule becomes the default, and run it
      once in the simulator if so. The user asked for it on December 26. The
      registered run on 14944 with the rule on at 4 cycles supported all six
      predictions: no hold, both counters at 0, 17 of 17, the control's phase
      starts. By the registered rule it became the gate's default at 4
      cycles the same afternoon ([what changed](ROS2_SIL.md#december-26-afternoon-the-per-sensor-rule-becomes-the-default)).
      [Result](EVAL_PROTOCOL_TOF_PER_SENSOR_LIVE_2026-12-26.md#result--december-26-2026).
- [x] What the arm side does when the gate dies (December 26, CPU): tests
      for a hold that was already there, a kill switch in the bring-up that
      is off by default, and a rehearsal with a real gate death. The arm
      side held at the measured pose from the first unanswered bundle and
      published nothing more. Open loop and lockstep: not an arm standing
      still, and not a real-time bound.
      [Section](ROS2_SIL.md#december-26-what-the-arm-side-does-when-the-gate-dies).
- [x] Kill the gate in a live simulator run (registered and scored December
      26): on tree1 14944 the gate's process was killed after 40 decisions,
      in the middle of the approach. All eight predictions supported. The arm
      side waited 30 s, held in all 160 remaining frames and published
      nothing more; the tool travelled 2.13 mm (limit 3.0 mm) and came to
      rest; the jaw never closed. That meets this milestone's pass test in
      simulation, for the gate's death, at one point of one approach. Lockstep,
      so not a real-time bound, and the hold is the simulator's own.
      [Protocol and result](EVAL_PROTOCOL_GATE_KILL_LIVE_2026-12-26.md#result--december-26-2026).
- [ ] The rest of that hardening is not started: a deadline on the actuator
      side, a lifecycle-managed gate, a standard control interface.
- [x] A learned seed (registered and scored December 16): a small network
      finds the cut point in the first wrist image, trained on one tree's
      recordings and tested offline on the other's. It hit 1 of 25 and 1 of
      23 held-out targets, short of the 80% bar, so no closed-loop run. It
      beat the fixed pixel by one target per fold (L1) and lost to the wide
      nearest-surface box in one fold (L2 refuted). An unregistered side check
      found it within 6.5 px on 18 of 18 and 12 of 19 of the spurs it trained
      on, and on 1 of 5 and 1 of 6 held-back spurs of its own tree.
      [Protocol and result](EVAL_PROTOCOL_BRANCH_FINDER_2026-12-16.md#result--december-16-2026).
- [ ] A learned seed that generalises: a clean test needs spurs that have not
      been seen, since both trees have now been test folds. Not registered;
      new scenes need GPU time.
      **Sizing, December 26:** 130 spurs on tree0 and 175 on tree1 have never
      been in a recording plan. The user approved one 35-minute job that
      records previews of them, to measure what a preview costs and how many
      are usable ([plan](MEASUREMENT_PREVIEW_SWEEP_2026-12-26.md)). Submitted
      as job `22525766`. Nothing is trained on it.
      **Measured the same evening:** 23 spurs started, 14 refused at start-up
      for robot contact, 9 previews, all 9 usable: 22% to 59% (95% interval),
      so 68 to 181 of the 305. The preview-only mode did not get a run,
      because the first two spurs were refused and the fallback took over;
      as run a usable preview cost 200 s of GPU time
      ([result](MEASUREMENT_PREVIEW_SWEEP_2026-12-26.md#result--december-26-2026)).
      Open before a second finder is registered: what the preview-only mode
      costs, and whether a refusal can be predicted without the simulator.
      **Corrected December 27:** a refusal could already be predicted. The
      known-map planner's home-pose clearance, committed October 4, puts all
      14 refused spurs in overlap and none of the 9 that started; the list
      was drawn without it. Over every earlier run it agrees on 100 of 109
      spurs and expects 130 of the 305 to start
      ([correction](MEASUREMENT_PREVIEW_SWEEP_2026-12-26.md#correction--december-27-2026)).
      A [second sweep](MEASUREMENT_PREVIEW_SWEEP_2_2026-12-27.md) is planned
      with each spur's expected outcome written into its plan first.
      **Measured December 27** (job `22541543`): the preview-only mode works
      at about 31 s a spur. 66 started, 19 refused, 47 previews, 36 usable,
      54 s of GPU time per usable preview. The check agreed on 60 of 66
      ([result](MEASUREMENT_PREVIEW_SWEEP_2_2026-12-27.md#result--december-27-2026)).
      With the first sweep's 9 that is 45 usable previews. Of the 216 spurs
      left, 57 are clear and visible in the model.
      **A third sweep** ran on those the same evening (job `22543879`): 40
      started, none refused, 36 usable, so 81 usable previews in all
      ([result](MEASUREMENT_PREVIEW_SWEEP_3_2026-12-27.md#result--december-27-2026)).
      17 of the 57 are left. No second finder is registered.
      **December 28, by geometry:** the fixed start pose is the reason most
      spurs cannot be started. A start chosen from the map works in 76% of draws
      against 33% on 257 spurs without a recorded run
      ([result](EVAL_PROTOCOL_START_VIEW_2026-12-28.md#result--december-28-2026)).
      **December 29, in the simulator:** it accepts 196 of 197 such starts, and
      45 of 49 first pictures find the right shoot
      ([result](EVAL_PROTOCOL_START_PREVIEW_2026-12-29.md#result-of-part-b)).
      Three of the accepted starts reach into the arm itself, which the
      simulator does not notice. Without them: 193 of 197, and 43 of 47.
      **The way to the cut, by geometry:** there is one for 125 of 228 spurs,
      against 31 from the fixed pose, and 96% of draws on those end in a cut
      ([result](EVAL_PROTOCOL_APPROACH_2026-12-29.md#result)).
      **December 30, the same ways in the simulator's physics, on a CPU:** 100
      of the 125 pass a trial on the map, and 94% of draws on those end in a
      cut. Two of five statements failed, because most of the others run out of
      the recording's 200 pictures
      ([result](EVAL_PROTOCOL_WAYS_IN_PHYSICS_2026-12-30.md#result)).
      **January 2, 2027, two repairs on a CPU:** with 300 pictures and a range
      reading that no longer stops the arm after the cut, 121 of the 125 pass
      and 92% of all draws end in a cut
      ([result](EVAL_PROTOCOL_WAYS_REPAIRED_2027-01-02.md#result)). These are
      the ways the repairs were made for.
      **January 2, 2027, the first run with camera and tracker from such a
      start** stopped at its first picture: the tracker refused a first point
      on the edge of the shoot. That is repaired, and no scored run has gone
      yet ([what happened](EVAL_PROTOCOL_CHOSEN_START_LIVE_2027-01-02.md)).
- [x] A jerk term in the reward, on a toy (registered and run December 16):
      a small policy on a fast cut-approach task with exact positions, cloned
      from a scripted demonstrator and fine-tuned with a group-relative update
      on sparse success, success scaled by a jerk term, and success scaled by
      an action-rate term. Five seeds: the jerk term halved the sampled jerk
      for 4.8 points of success, by pinning the command at the limit and
      repeating the last command; without noise the policy was rougher. Jerk
      and action rate tied on success (J4 refuted). Borrows the shape of the
      SmoothVLA experiment only.
      [Protocol and result](EVAL_PROTOCOL_JERK_REWARD_2026-12-16.md#result--december-16-2026).
- [x] Whether an open vision-language model can point at the shoot a sentence
      asks for (registered and run December 28, CPU): three of six statements
      failed. It sees the wood, but a rule without a model picks the right shoot
      more often, so no live run is proposed
      ([result](EVAL_PROTOCOL_VLM_POINTING_2026-12-28.md#result--december-28-2026)).
- [x] Jerk measured before the command limit, on the same toy (registered and
      run December 16, CPU only, seeds 201–205). Its command sat at the limit
      on 39% of cycles: below sparse fine-tuning (50%), far below the term
      after the limit (81%), above the starting policy (21%). Without its noise it was nearly as
      smooth as sparse fine-tuning (mean-action jerk 0.063 against 0.055 and
      0.126), for the same five points of success. K1 refuted on its band
      (it saturated less than sparse, not about as often); K0, K2–K6
      supported. It still repeats its previous command.
      [Protocol and result](EVAL_PROTOCOL_JERK_BEFORE_LIMIT_2026-12-16.md#result--december-16-2026).
- [x] The smoothness term measured on the mean action, the next lever on the
      same toy (registered and run December 26, CPU only, seeds 301–305).
      It is not the fix. The command sat at the limit on 78% of cycles
      (before the limit: 40%), the noise-free policy was the roughest of
      the three (mean-action jerk 0.118 against 0.055 and 0.064), and it
      cost 12.7 points of success against 5.5. M0–M6 supported; they were
      set from a pilot that had shown the pattern.
      [Protocol and result](EVAL_PROTOCOL_JERK_MEAN_ACTION_2026-12-26.md#result--december-26-2026).
- [ ] Less noise for the policy to filter, or a smoothness term in the loss
      on the mean itself: the levers the December 26 result leaves. As a
      reward, a term read on a noise-free rollout cannot work with this
      update: it is one number for every rollout of a scene and cancels in
      the advantage. Not registered.
- [x] Amended mask-fidelity check for future runs: pixels within 0.01 px of
      the jaw's outline are not judged. The user approved it on October 2,
      and it is registered in the
      [protocol](EVAL_PROTOCOL_JAW_IN_VIEW_2026-10-01.md#registered-for-future-runs--october-2-2026).
      The October 2 P1 verdict stays refuted.
- [x] Tracker drift and camera side, as labelled experiments (similarity
      motion model, mirrored mount when end-on): 590's drift and 8353's and
      19264's perception failures are gone, each exposing a contact or ToF stop
      behind it; no pass count rose. Six of eight predictions supported; P4
      refuted (the two fixes do not compose on 8353) and P6 refuted (below).
      [Protocol and result](EVAL_PROTOCOL_PERCEPTION_2026-09-26.md#result--september-28-2026) ·
      [verdicts](evidence/perception_round_verdicts_2026-09-28.json).
- [x] Diagnose the low-sun appearance stops on the recorded frames (post hoc).
      All three coincide with the low-sun shadow of the visual jaw surrogate
      crossing the tracker's 13×13 appearance patch. The tracker compares the
      right bark (≤ 0.38 px); the shadow's exit at 67 brightens a flat patch,
      and in the morning the closing jaw shadows the lit sliver. No arm, pruner
      or orchard caster is involved.
      [Diagnosis](EVAL_PROTOCOL_PERCEPTION_2026-09-26.md#corrections-and-diagnosis-of-the-light-dependent-stops--september-28-2026-post-hoc) ·
      [evidence](evidence/appearance_loss_diagnosis_2026-09-28.json).
- [x] Counterfactual for the jaw shadow: with only the jaw surrogate's shadow
      removed, 6 of 6 low-sun appearance stops became passes; with it kept,
      6 of 6 recurred at the same frames. J1-J5 supported.
      [Result](EVAL_PROTOCOL_JAW_SHADOW_2026-09-30.md#result--october-1-2026).
- [x] Depth-aware appearance check (the user's suggestion), held-out
      replay: H1–H4 supported. On the 12 counterfactual recordings the depth
      test accepts all 6 shadow events. Across 141 recordings it accepts no
      real occlusion and keeps all 22 jaw, wire and mixed-surface stops.
      D_strict + J would have continued past 4 of the 6 held-out stops.
      [Result](EVAL_PROTOCOL_DEPTH_APPEARANCE_HELDOUT_2026-10-01.md#result--october-1-2026).
- [x] Closed-loop test of D_strict + J: C0–C6 all hold (C0 passed, C1–C6
      supported).
      - 4 of 4 low-sun 15004 runs pass where the unchanged gate stopped.
      - Evening 14944 still stops on low confidence, as predicted.
      - The jaw and wire controls are rejected and stop.
      - Source light is unchanged.
      - Live equals offline in all 10 runs.

      Label: *depth-aware appearance check D_strict + J; changes the 0.35
      appearance gate's rule; simulator depth*.
      [Result](EVAL_PROTOCOL_DEPTH_APPEARANCE_CLOSED_LOOP_2026-10-01.md#result--october-2-2026) ·
      [verdicts](evidence/depth_loop_verdicts_2026-10-02.json).
- [x] Evening 14944 under the registered agreement arm, in closed loop:
      A0–A5 hold (A0 passed, A1–A5 supported). It passed 17/17 in 4 of 4
      runs, after stopping at frame 67 in all 5 earlier shadowed runs.
      - The depth test accepted the shadow event, and the agreement arm kept
        tracking where D_strict's confidence fell to 0.00–0.07.
      - The closing jaw's shadow lowered the patch correlation to 0.50–0.57
        but never failed the 0.35 check.
      - The jaw and wire controls stopped; live equals offline in 6 of 6.

      Label: *agreement arm of the depth-aware appearance check (+ J);
      changes the confidence gate's input; simulator depth*.
      [Result](EVAL_PROTOCOL_AGREEMENT_ARM_CLOSED_LOOP_2026-10-03.md#result--october-4-2026) ·
      [verdicts](evidence/agreement_loop_verdicts_2026-10-04.json).
- [ ] Repeat any single-run class change on a target near a tracker floor: the
      RGB render differs run to run (0 of 69 same-scene frame-0 pairs identical;
      depth and pose identical in all), and 22988 flipped class on it.
- [x] Ship a replay studio: a static page that plays recorded runs frame by frame
      with camera video, tracker confidence and feature count, both 8x8
      time-of-flight grids with validity, gate states and proposed against
      applied commands. Three runs are published: the `21328323` success, the
      `21317409` closure failure and a success-rate sweep failure that stopped on
      hazard contact. Every displayed value is read from a capture file; there is
      no browser physics and no policy. Published payload is 1.3 MB against a
      12 MB budget, and CI fails if a restricted asset reaches it.
- [ ] Decide the fate of the earlier uncommitted browser scene-viewer prototype
      (`studio/src`). It animates a synthetic joint loop rather than a recording,
      and its asset exporter copies mock-pruner CAD, so it is not published.
- [x] Measure a task-success rate over pre-registered targets. Result:
      **0 / 40** (Wilson 95% 0–0.088) over 20 seeded spurs × source and
      morning light, with a failure taxonomy from recorded stop reasons.
      [Protocol and result](EVAL_PROTOCOL_2026-09-23.md#result--september-23-2026) ·
      [evidence](evidence/eval_2026-09-23.json). Only tree0 was actually
      measured; see the next gate. No collision-avoidance claim is made.
- [x] Evaluate tree1 targets. The resolver now takes any tree1 component from
      the hash-verified export. Listed seven: 2/7 in all five source-light
      batches. Seeded ten: 0/10 (7 layout refusals). Seeded thirty: 1/30
      (Wilson 0.006–0.17; 21 layout refusals, as predicted, since canonical
      placement puts most interior tree1 spurs inside the robot).
      [Per-batch evidence](evidence/perception_round_2026-09-28/).

The latest recorded outcome is `vision_guided_simulated_detachment_and_retreat`. Known mesh metadata
provides branch identity, axis, and radius; classical image tracking supplies
position updates. This demonstration does not implement learned recognition,
learned depth, PPO training, CuRobo execution, calibrated physical cameras,
blade mechanics, or wood fracture. Those remain separate gates above.

## Phase 5 — evaluation

- [x] Episode metrics: success, cut error, perpendicularity, collisions, steps.
- [x] Success vs injected cut-point error bins.
- [x] 30 cm camera-rect helper (`CAMERA_RECT_DEPTH = 0.30`).
- [x] Synthetic ranking-inversion unit test (not Isaac-vs-PyBullet results).
- [ ] Held-out Envy `00042` / `00065` and untouched UFO rollouts in Isaac.
- [ ] PyBullet sim2sim numbers.
- [ ] 30 cm box rendered in Isaac and compared to Blender.
- [x] ROS 2 **software**-in-the-loop: the perception-to-control loop runs as a
      ROS 2 Humble graph on recorded sensor streams, wrapping the existing
      tracker, bounded command and gates rather than reimplementing them.
      Replaying `21328323` reproduces **199/199 recorded decision states**, with
      command deltas agreeing to a 2 mm stated tolerance (median 0.07 mm).
      RGB-blackout and depth-dropout controls hold on 39/39 frames and never
      authorize approach or release. [Notes](ROS2_SIL.md) ·
      [evidence](evidence/ros2_sil_parity_2026-09-23.json).
      A C++ port of the time-of-flight deprojection is checked against the
      Python original on recorded grids (`ros2/pruning_sil_cpp`, gtest).
- [ ] ROS 2 **hardware**-in-the-loop demo: pending hardware. Requires a physical
      VL53L8CX pair, a calibrated wrist camera and a UR5e driver. The interface
      mapping and the list of what would change are in
      [ROS2_SIL.md](ROS2_SIL.md#what-would-change-for-hardware); none of it has
      been exercised on a rig.

## Authorized research execution (2026-09-20)

Implementation and jobs are now in progress; the preceding audit-only snapshot is historical. Frozen DA2 offline evaluation job **21370005** submitted, no dependencies. The one-frame CPU accuracy gate failed; learned control remains conditional. Checkpoint-specific leakage corrections, current job/result states and storage are tracked in the [execution record](RESEARCH_EXECUTION_2026-09-20.md) and `docs/evidence/research_execution_2026-09-20.json`.
