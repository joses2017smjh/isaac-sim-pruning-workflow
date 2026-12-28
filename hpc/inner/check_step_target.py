"""Is the policy shown the right target? The training environment on a CPU, one copy of the robot PRUNING_USD names.

Known steps go through the runner's interface with ``HeldSteps``. At every step the command that was sent is worked out
again, in two ways:

  with the tool's movement over the last step, which this script keeps for itself. An exact match says that the shown
  target is the right one, read at the right moment. The policy does not see that movement.

  with the speed that follows from the joint velocities in the policy's own observation. How far that is off says how
  well the policy could know its own command.

Then the trainer runs two iterations on the same interface. Nothing is kept or evaluated.
Environment: PRUNING_ROOT, BENCH_OUT.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

#: Positions are 32-bit floats near 0.5 m, where one step of the number line is 0.06 micrometres.
COMMAND_TOLERANCE_M = 1.0e-6
#: Policy output and for how many control steps: along, stop, back at half speed, across.
LEGS = (((1.0, 0.0, 0.0), 30), ((0.0, 0.0, 0.0), 30), ((-0.5, 0.0, 0.0), 30), ((0.0, 0.7, -1.0), 30))
ITERATIONS = 2
#: Where the arm's joint velocities stand in the B_tof observation: after the goal (3) and the joint angles (6).
JOINT_VELOCITIES = slice(9, 15)

report = {"schema_version": 1, "ok": False, "phase": "launch", "asset_id": os.environ.get("PRUNING_ASSET_ID")}


def _flush():
    Path(os.environ["BENCH_OUT"]).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


_flush()

from isaaclab.app import AppLauncher  # noqa: E402

simulation_app = AppLauncher(headless=True, device="cpu").app

try:
    sys.path.insert(0, str(Path(os.environ["PRUNING_ROOT"]) / "source/isaaclab_pruning"))

    import torch

    from isaaclab_pruning.policies import rsl_rl_runner as runner
    from isaaclab_pruning.sim.lab3_compat import apply as apply_lab3
    from isaaclab_pruning.sim.pruning_env import make_pruning_env_cls
    from isaaclab_pruning.sim.pruning_env_cfg import PruningEnvCfg

    apply_lab3()
    cfg = PruningEnvCfg(observation_variant="B_tof")
    cfg.num_envs = cfg.scene.num_envs = 1
    cfg.sim.device = "cpu"
    cfg.robot_cfg.init_state.pos = (0.0, 0.0, 0.70)
    report["phase"] = "construct"
    _flush()
    env = make_pruning_env_cls()(cfg=cfg)
    vector = runner.PruningVecEnv(env, actions=runner.HeldSteps(control_dt_s=float(env.step_dt)))
    actions, dt = vector.actions, float(env.step_dt)
    sent, plain = [], env.step

    def step(command):
        sent.append(command[:, :3].clone())
        return plain(command)

    env.step = step
    report["phase"] = "known steps"
    _flush()
    observations = vector.get_observations()
    before = env._control_tool_pose_b()[:, :3].clone()
    legs, count, largest_miss, largest_without, seen, speeds_apart = [], 0, 0.0, 0.0, [], []
    for output, steps in LEGS:
        output = torch.tensor([output], dtype=torch.float32)
        largest = 0.0
        for _ in range(steps):
            shown, position = observations[runner.STEP_TARGET_GROUP], env._control_tool_pose_b()[:, :3].clone()
            joint_speed = observations[runner.OBSERVATION_GROUP][:, JOINT_VELOCITIES].clone()
            jacobian = env._last_control_step["tool_jacobian_b"][:, :3].clone() if count else None
            observations, _, dones, _ = vector.step(output)
            assert not bool(dones.any()), "an episode ended"
            count += 1
            if count > 2:  # the first two commands of an episode do not use the target
                move, speed = output * actions.max_step_m, (position - before) / dt

                def command(target, speed=speed, move=move, position=position):
                    ahead = runner._within(target + move, actions.reach_m)
                    return position + runner._within(ahead + actions.brake_s * (move / dt - speed), actions.reach_m)

                miss = (command(shown * actions.reach_m) - sent[-1]).abs().max()
                without = (command(torch.zeros_like(shown)) - sent[-1]).abs().max()
                own_speed = (jacobian @ joint_speed.unsqueeze(-1)).squeeze(-1)
                seen.append(float((command(shown * actions.reach_m, own_speed) - sent[-1]).abs().max()))
                speeds_apart.append(float((own_speed - speed).abs().max()))
                largest_miss, largest_without = max(largest_miss, float(miss)), max(largest_without, float(without))
            before, largest = position, max(largest, float(shown.abs().max()))
        shown_last = observations[runner.STEP_TARGET_GROUP][0]
        legs.append(
            {
                "policy_output": output[0].tolist(),
                "steps": steps,
                "largest_share_shown": largest,
                "shown_at_the_end": [float(value) for value in shown_last],
            }
        )
    report["known_steps"] = {
        "steps": count,
        "legs": legs,
        "largest_miss_of_the_rebuilt_command_m": largest_miss,
        "largest_miss_if_the_target_were_not_shown_m": largest_without,
        "miss_with_the_speed_the_policy_sees_m": {"median": statistics.median(seen), "largest": max(seen)},
        "that_speed_against_the_movement_m_s": {
            "median": statistics.median(speeds_apart),
            "largest": max(speeds_apart),
        },
        "tolerance_m": COMMAND_TOLERANCE_M,
    }
    report["phase"] = "iterations"
    _flush()
    started = time.time()
    measured = runner.timed_iterations(vector, ITERATIONS)
    keys = ("count", "observation_widths", "actor_reads", "actor_first_layer_inputs", "actor_changed")
    report["iterations"] = {key: measured[key] for key in (*keys, "parameters_finite", "checkpoint_written")}
    report["iterations"]["wall_s"] = time.time() - started
    own = int(measured["observation_widths"][runner.OBSERVATION_GROUP])
    report["ok"] = bool(
        largest_miss <= COMMAND_TOLERANCE_M
        and own == int(cfg.observation_space)
        and measured["actor_first_layer_inputs"] == own + runner.ACTION_SIZE
        and measured["actor_changed"]
        and measured["parameters_finite"]
        and not measured["checkpoint_written"]
    )
    report["phase"] = "done"
except Exception as error:  # noqa: BLE001 - the failure is the result; keep it beside the phase it happened in.
    report["error"], report["traceback"] = repr(error), traceback.format_exc()
_flush()
print(json.dumps(report, indent=2), flush=True)
# Closing Kit without a graphics driver can hang; everything is on disk.
os._exit(0 if report["ok"] else 1)
