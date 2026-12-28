"""Where a long call spends its time, from its stack sampled by a second thread."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source/isaaclab_pruning"))
sys.path.insert(0, str(ROOT / "tools"))

import check_stack_sampler  # noqa: E402

from isaaclab_pruning.sim import build_profile  # noqa: E402

SCRIPT = ("/batch/code/hpc/inner/measure_step_response.py", 140, "<module>")
OWN = ("/repo/source/isaaclab_pruning/isaaclab_pruning/sim/pruning_env.py", 91, "__init__")
BASE = "/opt/isaaclab/source/isaaclab/isaaclab/envs/direct_rl_env.py"
SCENE = ("/repo/source/isaaclab_pruning/isaaclab_pruning/sim/pruning_env.py", 102, "_setup_scene")
CLONE = ("/opt/isaaclab/source/isaaclab/isaaclab/scene/interactive_scene.py", 210, "clone_environments")
RESET = ("/opt/isaaclab/source/isaaclab/isaaclab/sim/simulation_context.py", 500, "reset")
SAMPLES = [
    {"seconds": 0.25, "stack": [SCRIPT, OWN, (BASE, 130, "__init__"), SCENE, CLONE]},
    # A call that held the interpreter: one late sample that stands for all of its seconds.
    {"seconds": 2.0, "stack": [SCRIPT, OWN, (BASE, 130, "__init__"), SCENE, CLONE, ("/opt/pxr/Usd.py", 9, "Flatten")]},
    {"seconds": 0.5, "stack": [SCRIPT, OWN, (BASE, 152, "__init__"), RESET]},
    {"seconds": 0.25, "stack": []},
]


def test_seconds_are_counted_by_what_was_on_the_stack():
    summary = build_profile.summarize(SAMPLES, root_file="direct_rl_env.py", own_file="pruning_env.py")
    assert (summary["samples"], summary["samples_without_a_stack"]) == (4, 1)
    assert summary["seconds_covered"] == 3.0 and summary["longest_gap_s"] == 2.0
    # The statement of the environment base class's __init__ that was running, and what it had called.
    assert summary["by_statement"] == [
        {"where": "direct_rl_env.py:__init__:130 -> pruning_env.py:_setup_scene", "seconds": 2.25},
        {"where": "direct_rl_env.py:__init__:152 -> simulation_context.py:reset", "seconds": 0.5},
    ]
    assert summary["by_own_method"] == [
        {"where": "pruning_env.py:_setup_scene", "seconds": 2.25},
        {"where": "pruning_env.py:__init__", "seconds": 0.5},
    ]
    assert summary["by_package"][0] == {"where": "interactive_scene.py:clone_environments", "seconds": 2.25}
    assert summary["by_innermost"][0] == {"where": "Usd.py:Flatten", "seconds": 2.0}
    assert len(summary["chains"]) == 3
    # A stack that never entered the root function is counted as outside it.
    outside = build_profile.summarize([{"seconds": 2.0, "stack": [["/x/a.py", 1, "f"]]}], root_file="direct_rl_env.py")
    assert outside["by_statement"] == [{"where": "(outside direct_rl_env.py:__init__)", "seconds": 2.0}]


def _busy(seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        sum(range(2000))


def test_a_running_call_is_seen_and_its_seconds_add_up(tmp_path):
    path = tmp_path / "stacks.jsonl"
    started = time.perf_counter()
    with build_profile.watch(path, 0.02) as watching:
        _busy(0.6)
    wall_s = time.perf_counter() - started
    assert watching["watching"] is True and "error" not in watching
    samples = watching["samples"]
    caught = [item for item in samples if any(frame[2] == "_busy" for frame in item["stack"])]
    assert len(caught) >= 5 and caught[0]["stack"][-1][0].endswith("test_build_profile.py")
    assert 0.4 < sum(item["seconds"] for item in samples) <= wall_s
    summary = build_profile.summarize(samples, root_file="test_build_profile.py", root_function="_busy")
    assert summary["by_statement"][0]["where"].startswith("test_build_profile.py:_busy:")
    # What is on disk is what was sampled, and the sampling stops with the block.
    assert [json.loads(line)["seconds"] for line in path.read_text().splitlines()] == [s["seconds"] for s in samples]
    count = len(samples)
    _busy(0.1)
    assert len(watching["samples"]) == count


def test_a_watch_that_cannot_run_or_write_never_stops_the_block(tmp_path, monkeypatch):
    ran = []
    with build_profile.watch(tmp_path / "missing" / "stacks.jsonl", 0.01) as watching:
        ran.append(_busy(0.05))
    assert len(ran) == 1 and watching["watching"] is True and "error" in watching  # sampled, but could not be written
    with build_profile.watch(tmp_path / "unused.jsonl", 0.01, enabled=False) as watching:
        ran.append(2)
    assert watching["watching"] is False and watching["samples"] == [] and not (tmp_path / "unused.jsonl").exists()

    def broken(thread_id):
        raise RuntimeError("no stack")

    monkeypatch.setattr(build_profile, "current_stack", broken)
    with build_profile.watch(tmp_path / "broken.jsonl", 0.01) as watching:
        ran.append(_busy(0.1))
    assert len(ran) == 3 and watching["error"] == "RuntimeError('no stack')"
    with pytest.raises(ValueError, match="mine"), build_profile.watch(tmp_path / "raises.jsonl", 0.01):
        raise ValueError("mine")


def test_the_sampler_survives_a_stack_that_keeps_changing_and_nothing_uses_the_one_that_did_not():
    # The load that crashes faulthandler.dump_traceback_later within a second (tools/check_stack_sampler.py).
    report = check_stack_sampler.run(methods=("sampler",), processes=1, seconds=2.0)
    (row,) = report["children"]
    assert row["exit_code"] == 0 and row["samples"] > 100
    for path in ("source/isaaclab_pruning/isaaclab_pruning/sim/build_profile.py", "hpc/inner/measure_step_response.py"):
        assert "import faulthandler" not in (ROOT / path).read_text()
