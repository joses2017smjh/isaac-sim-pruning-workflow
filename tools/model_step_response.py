#!/usr/bin/env python3
"""A small model of the arm, to say what a step version does before a GPU run says it. CPU only.

The runner's own code (``StepActions``, ``HeldSteps``, ``step_response``) runs here on a modelled arm in place of the
simulator. The model is six joints with the mass matrix of the robot description, the simulator's implicit joint
drives (stiffness 800, damping 40) and the environment's damped inverse kinematics, twice per control step. Gravity
is taken as compensated, as the environment does. Left out: Coriolis forces, contacts, joint limits and effort limits.

One number is not from the robot description. Eight frames after the wrist (the flange and the tool mounts' bases and
tips) are rigid bodies with no mass in the imported USD. The simulator warns about each and puts a default in. The
model gives each ``FRAME_MASS_KG`` = 1 kg. That value was chosen after seeing how the model compares with job 22542736:
with it the recorded steps are matched, and with none the modelled arm answers about twice as fast. So agreement with
that job is a fit of one number and not a test. What this tool says about a version nobody has run is a prediction.
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT / "tools", ROOT / "source/isaaclab_pruning"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import known_map_planner as planner  # noqa: E402
from predict_step_ratio import (  # noqa: E402
    DRIVE_DAMPING,
    IK_DAMPING,
    PHYSICS_DT_S,
    STIFFNESS,
    UPDATES_PER_CONTROL_STEP,
)

from isaaclab_pruning.policies import rsl_rl_runner as runner  # noqa: E402

RECORDED = "docs/evidence/step_response_2026-12-27.json"
FRAME_MASS_KG = 1.0
#: The rigid bodies of the imported robot that carry no mass, from the simulator's own warnings in job 22542736. The
#: ninth it names, ``ur5e__base_link``, is fixed to the world and moves nothing.
MASSLESS_FRAMES = (
    "ur5e__flange",
    "ur5e__tool0",
    "rotation_correction_plate__base",
    "rotation_correction_plate__tool0",
    "dovetail_male_mount__base",
    "dovetail_male_mount__tool0",
    "dovetail_female_mount__base",
    "dovetail_female_mount__tool0",
)
#: sim/pruning_env_cfg.py: ``ik_max_joint_delta_rad``.
MAX_JOINT_DELTA_RAD = 0.05
#: A solid ball of 10 cm for the default bodies' own inertia: 0.4 m r^2 at 1 kg. It is small beside m r^2 of the arm.
FRAME_BALL_RADIUS_M = 0.1


def link_inertials(text, frame_mass_kg=FRAME_MASS_KG):
    """``{link: (mass, centre of mass, inertia about it)}`` in link axes, the massless frames filled in."""
    links = {}
    for link in ET.fromstring(text).findall("link"):
        inertial = link.find("inertial")
        if inertial is None:
            continue
        origin, tensor = inertial.find("origin"), inertial.find("inertia")
        centre = np.array([float(v) for v in origin.get("xyz", "0 0 0").split()])
        turn = planner.rpy_to_R(*[float(v) for v in origin.get("rpy", "0 0 0").split()])
        i = {key: float(tensor.get(key)) for key in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")}
        matrix = [[i["ixx"], i["ixy"], i["ixz"]], [i["ixy"], i["iyy"], i["iyz"]], [i["ixz"], i["iyz"], i["izz"]]]
        links[link.get("name")] = (float(inertial.find("mass").get("value")), centre, turn @ np.array(matrix) @ turn.T)
    if frame_mass_kg > 0.0:
        own = 0.4 * frame_mass_kg * FRAME_BALL_RADIUS_M**2 * np.eye(3)
        for name in MASSLESS_FRAMES:
            if name in links:
                raise ValueError(f"{name} has a mass in the robot description")
            links[name] = (float(frame_mass_kg), np.zeros(3), own)
    return links


def mass_matrix(kinematics, links, joints, eps=1e-5):
    """The joint-space mass matrix at ``joints``, from the links' Jacobians by central differences."""

    def poses(q):
        out = {}
        for name, (_, centre, _) in links.items():
            pose = kinematics.link_transform(q, name)
            out[name] = (pose[:3, :3] @ centre + pose[:3, 3], pose[:3, :3])
        return out

    joints = np.asarray(joints, float)
    here, count = poses(joints), len(joints)
    linear = {name: np.zeros((3, count)) for name in links}
    angular = {name: np.zeros((3, count)) for name in links}
    for j in range(count):
        step = np.zeros(count)
        step[j] = eps
        ahead, behind = poses(joints + step), poses(joints - step)
        for name in links:
            linear[name][:, j] = (ahead[name][0] - behind[name][0]) / (2 * eps)
            spin = (ahead[name][1] - behind[name][1]) @ here[name][1].T / (2 * eps)
            angular[name][:, j] = [spin[2, 1], spin[0, 2], spin[1, 0]]
    total = np.zeros((count, count))
    for name, (mass, _, inertia) in links.items():
        turn = here[name][1]
        total += mass * linear[name].T @ linear[name] + angular[name].T @ turn @ inertia @ turn.T @ angular[name]
    return total


class ArmModel:
    """The members of the pruning environment ``step_response`` touches, over modelled arms at one start pose.

    Without ``start_joints`` that is the training environment's start, every joint at zero.
    """

    def __init__(self, copies=1, frame_mass_kg=FRAME_MASS_KG, start_joints=None):
        text = Path(planner.URDF_DEFAULT).read_text()
        self.kinematics = planner.Kinematics(planner.parse_urdf(text))
        self.start_joints = np.zeros(6) if start_joints is None else np.asarray(start_joints, float)
        self.mass = mass_matrix(self.kinematics, link_inertials(text, frame_mass_kg), self.start_joints)
        h = PHYSICS_DT_S
        # The drives are implicit: their force is taken at the end of the physics step.
        self.answer = np.linalg.inv(self.mass + (h * DRIVE_DAMPING + h * h * STIFFNESS) * np.eye(6))
        self.num_envs, self.device, self.max_episode_length = int(copies), "cpu", 10**9
        self.step_dt = UPDATES_PER_CONTROL_STEP * h
        self.cfg = SimpleNamespace(name="arm model")
        self.reset()

    def reset(self):
        self.joints = np.tile(self.start_joints, (self.num_envs, 1))
        self.speeds = np.zeros((self.num_envs, 6))
        self.start, self.held = self.kinematics.tool_pose(self.start_joints)
        self._pose = [self.kinematics.tool_pose(q) for q in self.joints]
        self.largest_joint_delta_rad = 0.0
        return {}, {}

    def _get_observations(self):
        return {"policy": torch.zeros((self.num_envs, 1))}

    def _control_tool_pose_b(self):
        """Position from the start point, so single precision keeps micrometres; orientation against the held one."""
        rows = []
        for position, turn in self._pose:
            half = self._turn(self.held.T, turn.T) / 2.0
            rows.append([*(position - self.start), np.sqrt(max(0.0, 1.0 - float(half @ half))), *half])
        return torch.tensor(np.array(rows), dtype=torch.float32)

    @staticmethod
    def _turn(wanted, turn):
        """The small rotation from ``turn`` to ``wanted``, as a vector."""
        d = wanted @ turn.T
        return 0.5 * np.array([d[2, 1] - d[1, 2], d[0, 2] - d[2, 0], d[1, 0] - d[0, 1]])

    def step(self, command):
        h = PHYSICS_DT_S
        for copy, wanted in enumerate(command[:, :3].double().numpy() + self.start):
            q, v = self.joints[copy], self.speeds[copy]
            for _ in range(UPDATES_PER_CONTROL_STEP):
                position, turn = self.kinematics.tool_pose(q)
                u, s, vh = np.linalg.svd(np.asarray(self.kinematics.jacobian_tool(q)))
                error = np.r_[wanted - position, self._turn(self.held, turn)]
                delta = vh.T @ (s / (s * s + IK_DAMPING**2) * (u.T @ error))
                largest = float(np.abs(delta).max())
                self.largest_joint_delta_rad = max(self.largest_joint_delta_rad, largest)
                delta *= min(1.0, MAX_JOINT_DELTA_RAD / max(largest, 1e-12))
                v = self.answer @ (self.mass @ v + h * STIFFNESS * delta)
                q = q + h * v
            self.joints[copy], self.speeds[copy] = q, v
            self._pose[copy] = self.kinematics.tool_pose(q)
        no = torch.zeros(self.num_envs, dtype=torch.bool)
        return {}, torch.zeros(self.num_envs), no, no.clone(), {}


class _Interface(runner.PruningVecEnv):
    """``PruningVecEnv`` without the trainer's observation container, which this Python may not have."""

    def _observations(self, observations):
        return observations


def respond(version, frame_mass_kg=FRAME_MASS_KG, copies=8, leg_steps=30, stop_steps=60, start_joints=None, **settings):
    """``step_response`` of ``version`` ("measured" or "held") on the modelled arm. Eight copies: one per pattern."""
    env = ArmModel(copies, frame_mass_kg, start_joints)
    make = {"measured": runner.StepActions, "held": runner.HeldSteps}[version]
    vector = _Interface(env, make(control_dt_s=env.step_dt, **settings))
    report = runner.step_response(vector, leg_steps, stop_steps=stop_steps)
    return {**report, "largest_joint_delta_rad": env.largest_joint_delta_rad}


def under_noise(version, frame_mass_kg=FRAME_MASS_KG, copies=4, steps=96, seed=0):
    """``MotionRecorder``'s figures when the policy is unit Gaussian noise, as it is before any learning."""
    env = ArmModel(copies, frame_mass_kg)
    make = {"measured": runner.StepActions, "held": runner.HeldSteps}[version]
    vector = _Interface(env, make(control_dt_s=env.step_dt))
    recorder, draw = runner.MotionRecorder(vector, steps), torch.Generator().manual_seed(seed)
    for _ in range(steps):
        output = torch.randn((copies, runner.ACTION_SIZE), generator=draw)
        recorder.before(output)
        recorder.after(vector.step(output)[2])
    report = recorder.report()
    keys = ("steps", "along_ratio_median_iteration", "path_length_per_copy_mean_m", "largest_distance_from_start_m")
    return {key: report[key] for key in keys}


def summary(report):
    """The figures a prediction is read by, one number per pattern."""
    out = {}
    for name, entry in report["patterns"].items():
        if "ratio_steady_out" not in entry:
            out[name] = {"moved_mm": 1e3 * entry["moved_m"]["max"]}
            continue
        out[name] = {
            "share_net_out": entry["ratio_net_out"]["median"],
            "share_last_third_out": entry["ratio_steady_out"]["median"],
            "share_30th_step": entry["ratio_per_step_median_copy"][report["leg_steps"] - 1],
            "share_net_back": entry["ratio_net_back"]["median"],
        }
        if report["stop_steps"]:
            out[name].update(
                after_zero_mm=1e3 * entry["after_zero_m"]["median"],
                swing_back_mm=1e3 * entry["swing_back_m"]["median"],
                steps_to_stop=entry["steps_to_stop"]["median"],
            )
    return out


def against_the_record():
    """The model on job 22542736's own sequence: one copy, no rest between patterns. The largest and typical miss."""
    recorded = json.loads((ROOT / RECORDED).read_text())["one_copy"]["step_response"]["patterns"]
    rows = {}
    for mass in (FRAME_MASS_KG, 0.0):
        env = ArmModel(1, mass)
        vector = _Interface(env, runner.StepActions(control_dt_s=env.step_dt))
        patterns = runner.step_response(vector, 30, settle_steps=0)["patterns"]
        misses = {
            name: np.array(entry["ratio_per_step_median_copy"]) - np.array(recorded[name]["ratio_per_step_median_copy"])
            for name, entry in patterns.items()
            if "ratio_per_step_median_copy" in entry
        }
        rows[f"{mass:g}_kg"] = {
            "rms_share_per_pattern": {name: float(np.sqrt(np.mean(miss**2))) for name, miss in misses.items()},
            "largest_miss_of_one_step": float(max(np.abs(miss).max() for miss in misses.values())),
            "zero_pattern_moved_mm": 1e3 * patterns["zero"]["moved_m"]["max"],
        }
    return {**rows, "recorded_zero_pattern_moved_mm": 1e3 * recorded["zero"]["moved_m"]["max"]}


def predictions():
    versions = {}
    for version in ("measured", "held"):
        report = respond(version)
        light = respond(version, frame_mass_kg=0.0)
        versions[version] = {
            "actions": report["actions"],
            "applied_in_every_copy": report["applied_in_every_copy"],
            "orientation_held": report["orientation_held"],
            "largest_turned_deg": report["largest_turned_deg"],
            "largest_joint_delta_rad": report["largest_joint_delta_rad"],
            "patterns": summary(report),
            "patterns_without_the_frame_masses": summary(light),
            "under_unit_noise": under_noise(version),
        }
    return versions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, help="Also write the predictions here; never overwritten")
    args = parser.parse_args(argv)
    if args.output is not None and args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    held = runner.HeldSteps(1.0 / 60.0)
    document = {
        "schema_version": 1,
        "label": "What a model of the arm says two step versions will do, written before they are run together.",
        "frame_mass_kg": FRAME_MASS_KG,
        "frame_mass_note": "chosen after seeing the comparison with job 22542736; the one number not from the robot "
        "description or the environment's settings",
        "massless_frames": list(MASSLESS_FRAMES),
        "held_settings": {"reach_m": held.reach_m, "brake_s": held.brake_s, "max_speed_m_s": held.max_speed_m_s},
        "leg_steps": 30,
        "stop_steps": 60,
        "against_job_22542736": against_the_record(),
        "predicted": predictions(),
    }
    text = json.dumps(document, indent=2, allow_nan=False)
    print(text)
    if args.output is not None:
        args.output.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
