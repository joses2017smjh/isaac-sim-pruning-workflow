# What the safety gate promises, and how each promise is checked

Written by `tools/check_requirements.py page` from
[`safety/requirements.json`](safety/requirements.json). Do not edit it by hand.

This page is **structured like** a safety case, with hazards, requirements, tests and
evidence that point to each other. It does not claim compliance with any safety
standard, and nothing here has been checked on a real machine.

**All 60 pairs of a rule and its named test were checked by deleting the rule: 60 tests
then failed, as they should.** ([Result](evidence/requirements_mutation_2026-12-28.json)) CI repeats this for
the Python gate on every push. A stop reason that is added to either gate or to the
arm's side without a requirement and a test fails the build.

## Hazards

| | What could go wrong |
|---|---|
| H1 | The tool or arm hits wood, wire or a post |
| H2 | The cutter closes on the wrong wood |
| H3 | The arm moves toward something it no longer sees |
| H4 | The cutter closes on air or on part of the branch |
| H5 | The branch is too thick for the cutter |
| H6 | A sensor is blind and nobody notices |
| H7 | The arm keeps moving when it should be stopped |
| H8 | A broken number becomes a motion |

## Requirements

"Runs stopped" counts the recorded closed-loop runs in the simulator that ended with
this rule's reason ([how the runs ended](FAILURES.md)).

| | The gate's promise | Hazard | Tests that need the rule | Recorded evidence | Runs stopped |
|---|---|---|---|---|---:|
| SR-01 | **Contact.** The arm stops on contact with anything but the target, before and after the cut. | H1 | `test_simulated_cut.py::test_unsafe_target_latches_stop_without_event`<br>`test_safety_gate.py::test_after_detachment_only_contact_stops`<br>`CutGate.PassesAGoodObservationAndListsEveryFailure`<br>`SafetyGate.AfterDetachmentOnlyContactStops` | [eval_2026-09-23](evidence/eval_2026-09-23.json) | 24 |
| SR-02 | **Clearance.** The arm stops when a range sensor reads less than 60 mm. | H1 | `test_safety_gate.py::test_sensor_guard_is_the_recorders`<br>`test_safety_gate.py::test_tof_stops_before_the_cut_check_and_latches`<br>`SensorGuard.MatchesThePythonCases` | [eval_2026-09-23](evidence/eval_2026-09-23.json) | 31 |
| SR-03 | **Both range sensors blind.** The arm stops after 4 cycles in which neither range sensor has a usable reading. | H6 | `test_safety_gate.py::test_four_cycles_without_a_usable_zone_stop`<br>`SensorGuard.MatchesThePythonCases` | [tof_per_sensor_harness_2026-12-26](evidence/tof_per_sensor_harness_2026-12-26.json) | 0 |
| SR-04 | **One range sensor blind.** The arm stops after 4 cycles in which either range sensor has no usable reading. | H6 | `test_tof_per_sensor.py::test_one_dead_sensor_stops_at_the_limit_and_latches`<br>`SafetyGate.OneDeadSensorStopsAtTheLimitAndLatches` | [tof_per_sensor_harness_2026-12-26](evidence/tof_per_sensor_harness_2026-12-26.json) | 0 |
| SR-05 | **Lost sight of the target.** The arm stops when the tracker reports that it has lost the spur. | H3 | `test_simulated_cut.py::test_unsafe_target_latches_stop_without_event`<br>`CutGate.PassesAGoodObservationAndListsEveryFailure` | [eval_2026-09-23](evidence/eval_2026-09-23.json) | 70 |
| SR-06 | **Old or future picture.** The arm stops when the target estimate is older than 0.25 s or comes from the future. | H3 | `test_simulated_cut.py::test_unsafe_target_latches_stop_without_event`<br>`CutGate.FutureVisionAndNanGeometryFailClosed` | [cpp_safety_gate_parity_2026-11-25](evidence/cpp_safety_gate_parity_2026-11-25.json) | 0 |
| SR-07 | **Unknown source of the target.** The arm stops when the target estimate does not say where it comes from. | H3 | `test_simulated_cut.py::test_an_unknown_vision_source_stops`<br>`CutGate.ClosureHoldListsWaivedChecks` | tests only | 0 |
| SR-08 | **Another target.** The arm stops when the estimate is of another branch than the one selected. | H2 | `test_simulated_cut.py::test_unsafe_target_latches_stop_without_event`<br>`CutGate.PassesAGoodObservationAndListsEveryFailure` | [cpp_safety_gate_parity_2026-11-25](evidence/cpp_safety_gate_parity_2026-11-25.json) | 0 |
| SR-09 | **Not a branch.** The arm stops when the target is a trunk, post or anything else but a branch or spur. | H2 | `test_simulated_cut.py::test_unsafe_target_latches_stop_without_event`<br>`CutGate.PassesAGoodObservationAndListsEveryFailure` | [cpp_safety_gate_parity_2026-11-25](evidence/cpp_safety_gate_parity_2026-11-25.json) | 0 |
| SR-10 | **Too thick.** The arm stops when the branch's radius is above the demo limit of 12 mm. | H5 | `test_simulated_cut.py::test_unsafe_target_latches_stop_without_event`<br>`CutGate.PassesAGoodObservationAndListsEveryFailure` | [cpp_safety_gate_parity_2026-11-25](evidence/cpp_safety_gate_parity_2026-11-25.json) | 0 |
| SR-11 | **No usable radius.** The arm stops when the branch's radius is zero, negative or not a number. | H8 | `test_simulated_cut.py::test_unsafe_target_latches_stop_without_event`<br>`CutGate.EachClosureConditionIsNamed` | tests only | 0 |
| SR-12 | **Broken geometry.** The arm stops when a position or direction is missing or not a number. | H8 | `test_simulated_cut.py::test_unsafe_target_latches_stop_without_event`<br>`CutGate.FutureVisionAndNanGeometryFailClosed` | [cpp_safety_gate_parity_2026-11-25](evidence/cpp_safety_gate_parity_2026-11-25.json) | 0 |
| SR-13 | **Branch not in the mouth.** The jaw does not close while the target is more than 8 mm from the middle of the cutter's mouth. | H4 | `test_safety_gate.py::test_the_arm_may_go_on_but_the_jaw_may_not_close`<br>`CutGate.EachClosureConditionIsNamed` | [safety_gate_fixture](../ros2/pruning_sil_cpp/test/safety_gate_fixture.txt) | 0 |
| SR-14 | **Branch not across the jaw.** The jaw does not close while the branch is more than 15 degrees from square to it. | H4 | `test_safety_gate.py::test_the_arm_may_go_on_but_the_jaw_may_not_close`<br>`CutGate.EachClosureConditionIsNamed` | [safety_gate_fixture](../ros2/pruning_sil_cpp/test/safety_gate_fixture.txt) | 0 |
| SR-15 | **Cut pose lost while closing.** A jaw that has started to close stops when a condition for closing no longer holds. | H4 | `test_safety_gate.py::test_losing_readiness_while_closing_stops`<br>`SafetyGate.LosingReadinessDuringClosureStops` | [hold_sweep_verdicts_2026-11-22](evidence/hold_sweep_verdicts_2026-11-22.json) | 4 |
| SR-16 | **No beam count.** With the beam-count rule on, the arm stops when the jaw's sensor gives no count. *Optional, off by default.* | H6 | `test_safety_gate.py::test_a_required_reading_that_is_absent_holds`<br>`SafetyGate.ARequiredJawReadingThatIsAbsentHolds` | tests only | 0 |
| SR-17 | **Nothing between the jaws.** With the beam-count rule on, a closing jaw stops when too few beams are blocked. *Optional, off by default.* | H4 | `test_safety_gate.py::test_closing_on_an_empty_jaw_stops_and_latches`<br>`SafetyGate.ClosingOnAnEmptyJawStopsAndLatches` | [jaw_reading_verdicts_2026-11-25](evidence/jaw_reading_verdicts_2026-11-25.json) | 0 |
| SR-18 | **No jaw ranges.** With the jaw-reading rule on, the arm stops when the jaw's sensor gives no complete reading. *Optional, off by default.* | H6 | `test_jaw_reading_gate.py::test_a_required_reading_that_is_missing_or_unusable_holds`<br>`SafetyGateJawReading.AMissingOrUnusableReadingHolds` | tests only | 0 |
| SR-19 | **Other wood between the jaws.** With the jaw-reading rule on, a closing jaw stops unless the ranges show one centred spur and nothing else. *Optional, off by default.* | H2 | `test_jaw_reading_gate.py::test_closing_on_other_wood_stops_and_latches`<br>`SafetyGateJawReading.ClosingOnOtherWoodStopsAndLatches` | [jaw_reading_live_verdicts_2026-12-26](evidence/jaw_reading_live_verdicts_2026-12-26.json) | 1 |
| SR-20 | **A person's hold.** The arm stops when a person holds it, whatever else is true. | H7 | `test_safety_gate.py::test_operator_hold_wins`<br>`SafetyGate.OperatorHoldWinsAndLatches` | [ros2_live_loop_rehearsal_2026-11-05](evidence/ros2_live_loop_rehearsal_2026-11-05.json) | 1 |
| SR-21 | **Stops stay stopped.** After the first stop the gate does not let the arm move again, even if the cause is gone. | H7 | `test_safety_gate.py::test_tof_stops_before_the_cut_check_and_latches`<br>`SafetyGate.LatchesTheFirstHoldWithTheRecorderPrecedence` | tests only | – |
| SR-22 | **The gate itself is silent.** The arm's side holds the measured pose when the gate's answer does not come in time. | H7 | `test_ros2_loop_gate_loss.py::test_the_arm_side_holds_at_the_measured_pose_when_no_gated_command_arrives` | [gate_kill_live_verdicts_2026-12-26](evidence/gate_kill_live_verdicts_2026-12-26.json) | 2 |
| SR-23 | **A lost message.** With the switch for it on, a bundle that lost a message is passed over only when a later one is whole, never two in a row, and not when what did come shows contact or wood inside the clearance. Nothing is commanded for it. *Optional, off by default.* *C++ only: The Python gate is handed whole bundles and never waits for a message.* | H6 | `HoleRule.NeverTwoInARow`<br>`HoleRule.ContactThatDidComeStillStops`<br>`HoleRule.ARangeThatDidComeStillStops`<br>`HoleRule.NotPastABrokenMessage` | [holes_2026-12-28](evidence/holes_2026-12-28.json) | – |

SR-07, SR-11, SR-16, SR-18 have never acted in a recorded run. Only their tests have
exercised them. SR-13 and SR-14 hold the jaw and do not stop the arm, so no run ends
with them; their evidence is recorded cycles in which they held it.

## The arm's own side

What the arm does with the gate's commands, and without them. It is a `ros2_control`
controller of its own ([`ros2/pruning_arm_control`](../ros2/pruning_arm_control)), in C++
only. It has run in front of an arm in memory, not in the simulator and not on a robot, so
no recorded run ended with one of these ([protocol](EVAL_PROTOCOL_ARM_SIDE_2026-12-28.md)).

| | The promise | Hazard | Tests that need the rule |
|---|---|---|---|
| AR-01 | **Silence.** The arm is held when no usable new command has come for 0.25 s. | H7 | `CommandWatch.HoldsWhereTheArmIsOnceTheDeadlineHasPassed` |
| AR-02 | **A late answer.** A command that answers a measurement older than 0.35 s is not obeyed and does not count as a sign of life. | H7 | `CommandWatch.AnOldCommandDoesNotCountAsOne` |
| AR-03 | **Not before the start.** A command from before the arm's side was started is not obeyed. | H7 | `CommandWatch.ACommandFromBeforeTheStartIsNotObeyed` |
| AR-04 | **Back in time.** The arm is held when a command is older than one already obeyed. | H7 | `CommandWatch.ACommandThatGoesBackInTimeHolds` |
| AR-05 | **A broken command.** The arm is held when a command has a value that is not a number, no direction, another frame, or a jaw outside open to closed. | H8 | `CommandWatch.AnUnusableCommandHolds` |
| AR-06 | **An arm that is lost.** The arm is held when its own measured pose cannot be used. | H8 | `CommandWatch.AnArmThatCannotSayWhereItIsIsHeldAtTheLastTarget` |
| AR-07 | **Where it is, not where it was sent.** A hold is at the pose the arm has reached, not at the last target. | H7 | `CommandWatch.HoldsWhereTheArmIsOnceTheDeadlineHasPassed` |
| AR-08 | **A hold lasts.** Nothing that arrives later ends a hold. Only a new start of the arm's side does. | H7 | `CommandWatch.NothingThatArrivesLaterEndsAHold` |
| AR-09 | **Asked to stop.** With the switch for it on, the arm is held as soon as a person asks for it or the gate decides to hold, whatever command comes with it. | H7 | `CommandWatch.AskedToStopItStopsWhereTheArmIsAndNotWhereACommandSays`<br>`CommandWatch.AStopBeforeTheFirstCommandCounts` |

A gate that has not been activated is silent, and one that has been stopped cannot be
activated again (`managed_safety_gate_node`). These two are checked by the rehearsal with real
processes, not by deleting a rule.

## What can fail, and what then happens

| What fails | How it is noticed | What happens | Covered |
|---|---|---|---|
| A range sensor dies | No usable reading for 4 cycles | Stop (SR-03, SR-04) | yes |
| The tracker loses the spur and says so | The tracker's own checks | Stop (SR-05) | yes |
| The camera or its topic freezes | The target estimate grows old | Stop after 0.25 s (SR-06) | yes |
| A message to the gate is lost | The bundle stays incomplete | The gate holds after 0.25 s, and the arm's own watch usually first (AR-01). With the switch for it on, one such bundle is passed over (SR-23) | yes |
| The gate's process dies | No answer in time | The arm's side holds: in the simulator after its wait (SR-22), on the arm's own controller after 0.25 s (AR-01) | yes |
| A new gate is started after the old one died | Not needed | The arm stays held, in the simulator (SR-22) and on its own controller (AR-08) | yes |
| A person sees something wrong | The hold button | Stop (SR-20) | yes |
| The tracker follows the wrong wood and is sure of it | Only by the jaw's own ranges, and only at the cut | The jaw does not close (SR-19), if that rule is on | partly: the rule is off by default |
| Wood is near the arm but outside both range sensors' view | Not before contact | Stop on contact (SR-01) | partly: after the touch |
| The robot's joint readings are wrong | Not detected | Nothing | no |
| The arm does not follow a hold command | Not detected by the gate | Nothing. A real robot has its own protective stop for this | no |
| A person's hand is in the workspace | Not detected | Nothing, unless a range sensor happens to see it | no |

## Not on this page

- The cutter's own rules about time, such as three steady frames before closing. They
  are in `task/simulated_cut.py` and have their own tests.
- Whether the limits are right. They are the ones the recorded runs used, for a demo,
  and not ratings of any hardware. `check` compares them with the code.
