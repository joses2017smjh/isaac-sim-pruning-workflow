"""The parity tool's own parts: the names both trackers share, and what counts as a difference. No C++ is needed."""

import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source/isaaclab_pruning"))
pytest.importorskip("cv2")

from isaaclab_pruning.perception.tracker_repairs import RepairConfig  # noqa: E402
from isaaclab_pruning.perception.visual_servo import VisualServoConfig  # noqa: E402

PACKAGE = ROOT / "ros2/pruning_tracker_cpp"


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("tracker_parity", ROOT / "tools/tracker_parity.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_python_setting_has_a_cpp_field_with_the_same_default(tool):
    header = (PACKAGE / "include/pruning_tracker_cpp/point_tracker.hpp").read_text()
    struct = header[header.index("struct TrackerConfig") : header.index("void validate()")]
    fields = {name: value for name, value in re.findall(r"^  (?:int|double|bool) (\w+) = ([\w.]+);", struct, re.M)}
    cpp = {name: {"true": 1.0, "false": 0.0}.get(value) for name, value in fields.items()}
    cpp = {name: float(fields[name]) if value is None else value for name, value in cpp.items()}
    assert cpp == tool.settings(VisualServoConfig(), RepairConfig())
    assert set(tool.CHANGES) == set(cpp)  # the sweep changes every one of them
    by_name = (PACKAGE / "src/config_by_name.cpp").read_text()
    assert set(re.findall(r'\{"(\w+)", &TrackerConfig::\1\}', by_name)) == set(cpp)


def test_what_the_cpp_tracker_does_not_have_is_refused(tool):
    for config in (VisualServoConfig(photometric_normalization="clahe"), VisualServoConfig(motion_model="similarity")):
        with pytest.raises(ValueError, match="not in the C"):
            tool.settings(config, RepairConfig())


def answers(tool, **changes):
    python = {
        "state": "tracking",
        "reason": None,
        "feature_count": 9,
        "target_position_world_m": [0.1, 0.2, 0.3],
        "pixel_xy": [10.0, 20.0],
        "confidence": 0.9,
        "patch_correlation": 0.95,
    }
    cpp = tool.Seen(state=b"tracking", feature_count=9, has_target=1, confidence=0.9, patch_correlation=0.95)
    cpp.target_world_m[:], cpp.pixel[:] = [0.1, 0.2, 0.3], [10.0, 20.0]
    for name, value in changes.items():
        python[name] = value
    return python, cpp


def test_two_equal_answers_do_not_differ_and_each_field_is_looked_at(tool):
    assert tool.differences(*answers(tool)) == {}
    inside = {"target_position_world_m": [0.1, 0.2, 0.300009], "pixel_xy": [10.0009, 20.0]}
    assert tool.differences(*answers(tool, **inside)) == {}
    for field, value, name in (
        ("state", "tracking_lost", "state"),
        ("reason", "low_confidence", "reason"),
        ("flow_reason", "incoherent_motion", "detail"),
        ("feature_count", 8, "points"),
        ("target_position_world_m", [0.1, 0.2, 0.30002], "target"),
        ("target_position_world_m", None, "target"),
        ("pixel_xy", [10.0, 20.002], "pixel"),
        ("confidence", 0.90002, "confidence"),
        ("patch_correlation", 0.94998, "match"),
    ):
        assert list(tool.differences(*answers(tool, **{field: value}))) == [name], field


def test_a_pose_survives_the_way_through_a_message(tool):
    rng = np.random.default_rng(0)
    turns = [np.diag(d) for d in ([1.0, 1, 1], [1.0, -1, -1], [-1.0, 1, -1], [-1.0, -1, 1])]
    for _ in range(200):
        q, r = np.linalg.qr(rng.normal(size=(3, 3)))
        q = q * np.sign(np.diag(r))
        turns.append(q if np.linalg.det(q) > 0 else -q)
    for turn in turns:
        four = tool.quaternion(turn)
        assert np.sum(np.square(four)) == pytest.approx(1.0)
        assert np.abs(tool.rotation(four) - turn).max() < 1e-12


def test_the_live_runs_build_leaves_out_what_its_image_cannot_build():
    """Their image has neither OpenCV's headers nor ros2_control; one failed package would fail the whole job."""
    build = (ROOT / "hpc/slurm/ros2_ws_build.sbatch").read_text()
    assert "--packages-skip pruning_tracker_cpp pruning_arm_control --base-paths" in build
