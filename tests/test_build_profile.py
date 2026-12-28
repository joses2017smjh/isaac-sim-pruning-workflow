"""Where a long call spends its time, read from the stacks Python's fault handler wrote while it ran."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source/isaaclab_pruning"))

from isaaclab_pruning.sim import build_profile  # noqa: E402

MAIN = "0x00007f00000000aa"
DUMPS = f"""Timeout (0:00:01)!
Thread 0x00007f00000000bb (most recent call first):
  File "/usr/lib/python3.11/threading.py", line 324 in wait
  File "/usr/lib/python3.11/threading.py", line 995 in run

Thread {MAIN} (most recent call first):
  File "/opt/isaaclab/source/isaaclab/isaaclab/scene/interactive_scene.py", line 210 in clone_environments
  File "/repo/source/isaaclab_pruning/isaaclab_pruning/sim/pruning_env.py", line 160 in _setup_robot_and_sensors
  File "/repo/source/isaaclab_pruning/isaaclab_pruning/sim/pruning_env.py", line 102 in _setup_scene
  File "/opt/isaaclab/source/isaaclab/isaaclab/envs/direct_rl_env.py", line 130 in __init__
  File "/repo/source/isaaclab_pruning/isaaclab_pruning/sim/pruning_env.py", line 91 in __init__
  File "/batch/code/hpc/inner/measure_step_response.py", line 140 in <module>

Timeout (0:00:01)!
Thread {MAIN} (most recent call first):
  File "/opt/kit/pxr/Usd.py", line 9 in Flatten
  File "/opt/isaaclab/source/isaaclab/isaaclab/scene/interactive_scene.py", line 210 in clone_environments
  File "/repo/source/isaaclab_pruning/isaaclab_pruning/sim/pruning_env.py", line 160 in _setup_robot_and_sensors
  File "/repo/source/isaaclab_pruning/isaaclab_pruning/sim/pruning_env.py", line 102 in _setup_scene
  File "/opt/isaaclab/source/isaaclab/isaaclab/envs/direct_rl_env.py", line 130 in __init__
  File "/repo/source/isaaclab_pruning/isaaclab_pruning/sim/pruning_env.py", line 91 in __init__
  File "/batch/code/hpc/inner/measure_step_response.py", line 140 in <module>

Timeout (0:00:01)!
Thread {MAIN} (most recent call first):
  File "/opt/isaaclab/source/isaaclab/isaaclab/sim/simulation_context.py", line 500 in reset
  File "/opt/isaaclab/source/isaaclab/isaaclab/envs/direct_rl_env.py", line 152 in __init__
  File "/repo/source/isaaclab_pruning/isaaclab_pruning/sim/pruning_env.py", line 91 in __init__
  File "/batch/code/hpc/inner/measure_step_response.py", line 140 in <module>

Timeout (0:00:01)!
Thread 0x00007f00000000bb (most recent call first):
  File "/usr/lib/python3.11/threading.py", line 324 in wait
"""


def test_each_dump_gives_the_watched_threads_stack_outermost_call_first():
    stacks = build_profile.parse(DUMPS, MAIN)
    assert len(stacks) == 4 and [len(stack) for stack in stacks] == [6, 7, 4, 0]
    assert stacks[0][0] == ("/batch/code/hpc/inner/measure_step_response.py", 140, "<module>")
    assert stacks[0][-1][2] == "clone_environments" and stacks[1][-1][2] == "Flatten"
    # Another thread's frames are never taken for the watched one's, and the name is matched whatever its case.
    assert all(frame[2] != "wait" for stack in stacks for frame in stack)
    assert build_profile.parse(DUMPS, MAIN.upper().replace("0X", "0x")) == stacks
    assert build_profile.parse("", MAIN) == []
    assert build_profile.thread_name(0xAA) == "0x00000000000000aa"


def test_the_dumps_are_counted_by_what_was_on_the_stack():
    summary = build_profile.summarize(
        build_profile.parse(DUMPS, MAIN), 1.0, root_file="direct_rl_env.py", own_file="pruning_env.py"
    )
    assert (summary["dumps"], summary["dumps_without_the_thread"], summary["seconds_covered"]) == (4, 1, 3.0)
    # The statement of the environment base class's __init__ that was running, and what it had called.
    assert summary["by_statement"] == [
        {"where": "direct_rl_env.py:__init__:130 -> pruning_env.py:_setup_scene", "dumps": 2},
        {"where": "direct_rl_env.py:__init__:152 -> simulation_context.py:reset", "dumps": 1},
    ]
    assert summary["by_own_method"] == [
        {"where": "pruning_env.py:_setup_robot_and_sensors", "dumps": 2},
        {"where": "pruning_env.py:__init__", "dumps": 1},
    ]
    assert summary["by_package"][0] == {"where": "interactive_scene.py:clone_environments", "dumps": 2}
    assert {"where": "Usd.py:Flatten", "dumps": 1} in summary["by_innermost"]
    assert len(summary["chains"]) == 3 and summary["chains"][0]["dumps"] == 1
    assert summary["chains"][0]["where"].endswith("interactive_scene.py:clone_environments:210")
    # A stack that never entered the root function is counted as outside it.
    outside = build_profile.summarize([[("/x/a.py", 1, "f")]], 2.0, root_file="direct_rl_env.py")
    assert outside["by_statement"] == [{"where": "(outside direct_rl_env.py:__init__)", "dumps": 1}]
    assert outside["seconds_covered"] == 2.0


def _busy(seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        sum(range(2000))


def test_the_fault_handler_of_this_python_writes_stacks_the_parser_reads(tmp_path):
    path = tmp_path / "stacks.txt"
    with build_profile.watch(path, 0.05) as watching:
        _busy(0.6)
    assert watching["watching"] is True and watching["thread"] == build_profile.thread_name(
        threading.main_thread().ident
    )
    stacks = build_profile.parse(path.read_text(), watching["thread"])
    assert len(stacks) >= 3
    caught = [stack for stack in stacks if any(frame[2] == "_busy" for frame in stack)]
    assert len(caught) >= 3 and all(Path(stack[-1][0]).name == "test_build_profile.py" for stack in caught)
    summary = build_profile.summarize(stacks, 0.05, root_file="test_build_profile.py", root_function="_busy")
    assert summary["by_statement"][0]["where"].startswith("test_build_profile.py:_busy:")
    # The dumps stop with the block.
    size = path.stat().st_size
    _busy(0.2)
    assert path.stat().st_size == size


def test_a_watch_that_cannot_start_never_stops_the_block(tmp_path):
    ran = []
    with build_profile.watch(tmp_path / "missing" / "stacks.txt", 0.05) as watching:
        ran.append(1)
    assert ran == [1] and watching["watching"] is False and "error" in watching
    with build_profile.watch(tmp_path / "unused.txt", 0.05, enabled=False) as watching:
        ran.append(2)
    assert ran == [1, 2] and watching["watching"] is False and not (tmp_path / "unused.txt").exists()
