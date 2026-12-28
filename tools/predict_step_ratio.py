"""How much of a small commanded step should the tool cover? Computed from the controller's settings, nothing fitted.

The runner commands "measured position plus a step" every control step. Twice per control step the environment turns
what is left of it into a joint target one damped least-squares step ahead of the measured joints, and each joint's
drive follows its target with stiffness K against damping D. Once the arm moves steadily the spring's push equals the
damping, so the tool covers, per control step of two updates of length h, the share

    ratio = 2 h K g / (D + K h (1 + g / 2))

of the step, where g is the damped solution's own gain along the commanded line: near 1 where the arm moves freely in
that direction, less near a singular pose. Inertia is left out, so this is where the ratio settles and not how fast.

Reads the robot description through tools/known_map_planner.py, which is not changed. CPU only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

#: sim/pruning_env_cfg.py: physics step, decimation and IK damping. robot/articulation.py: the drives' gains, which
#: the simulator prints for every joint. The training environment starts with every joint at zero.
PHYSICS_DT_S, UPDATES_PER_CONTROL_STEP, IK_DAMPING = 1.0 / 120.0, 2, 0.05
STIFFNESS, DRIVE_DAMPING = 800.0, 40.0


def steady_ratio(gain):
    """The share of a commanded step covered per control step once the arm moves steadily."""
    if UPDATES_PER_CONTROL_STEP != 2:
        raise ValueError("derived for two controller updates per control step")
    push = STIFFNESS * PHYSICS_DT_S
    return 2.0 * push * gain / (DRIVE_DAMPING + push * (1.0 + gain / 2.0))


def damped_gain(jacobian, damping=IK_DAMPING):
    """``J`` times the damped least-squares inverse: what one solution step gives of each requested motion."""
    square = jacobian @ jacobian.T
    return square @ np.linalg.inv(square + damping**2 * np.eye(len(square)))


def predict(joints=(0.0,) * 6):
    import known_map_planner as planner

    kinematics = planner.Kinematics(planner.parse_urdf(Path(planner.URDF_DEFAULT).read_text()))
    jacobian = np.asarray(kinematics.jacobian_tool(np.asarray(joints, float)))
    gains = damped_gain(jacobian)
    return {
        "joints_rad": [float(value) for value in joints],
        "jacobian_singular_values": [float(value) for value in np.linalg.svd(jacobian, compute_uv=False)],
        "along": {
            axis: {"damped_gain": float(gains[i, i]), "steady_ratio": float(steady_ratio(gains[i, i]))}
            for i, axis in enumerate("xyz")
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--joints", type=float, nargs=6, default=[0.0] * 6, help="Joint angles in radians")
    print(json.dumps(predict(parser.parse_args(argv).joints), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
