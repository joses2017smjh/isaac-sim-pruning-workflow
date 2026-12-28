"""Where a long call spends its time, from its stack sampled by a second thread. No Isaac needed.

A daemon thread wakes every ``interval_s`` seconds, asks the interpreter for the main thread's current stack
(``sys._current_frames``) and notes the time. It is ordinary Python and runs under the interpreter's lock, so the
stack it reads cannot change while it reads it. The price is that a call which holds the lock delays the sample
until it returns, so each sample carries the seconds since the one before, and those are what is counted.

The first version used ``faulthandler.dump_traceback_later``, which reads another thread's stack without the lock.
In job 22542736 it crashed the process it was meant to watch, on December 27, 2026: the dump stops in the middle of
a line. ``tools/check_stack_sampler.py`` reproduces that on a CPU and runs this version under the same load.

  watch(path, interval_s)   sample around a block; the samples are also written to ``path``, one JSON line each
  summarize(samples, ...)   seconds by what was on the stack
"""

from __future__ import annotations

import contextlib
import json
import sys
import threading
import time
from collections import Counter
from pathlib import Path


def current_stack(thread_id):
    """The stack of a thread now, as ``(file, line, function)``, outermost call first; empty if it has none."""
    frame, stack = sys._current_frames().get(thread_id), []
    while frame is not None:
        stack.append((frame.f_code.co_filename, frame.f_lineno or 0, frame.f_code.co_name))
        frame = frame.f_back
    return stack[::-1]


@contextlib.contextmanager
def watch(path, interval_s, enabled=True):
    """Sample the calling thread's stack every ``interval_s`` seconds while the block runs.

    Yields what happened: ``{"watching": True, "samples": [...]}``, or the reason it could not start. A sample is
    ``{"seconds": since the one before, "stack": [...]}``. Neither a failure to start nor a failed sample nor an
    unwritable ``path`` stops the block; the block's own exceptions pass through.
    """
    state = {"watching": False, "interval_s": float(interval_s), "samples": []}
    done, watched, thread = threading.Event(), threading.get_ident(), None

    def sample():
        last = time.perf_counter()
        while not done.wait(float(interval_s)):
            try:
                stack = current_stack(watched)
            except Exception as error:  # noqa: BLE001 - the profile is optional
                state["error"] = repr(error)
                return
            now = time.perf_counter()
            state["samples"].append({"seconds": now - last, "stack": stack})
            last = now

    if enabled:
        try:
            thread = threading.Thread(target=sample, name="build-profile", daemon=True)
            thread.start()
            state["watching"] = True
        except Exception as error:  # noqa: BLE001 - the reason is the record
            state["error"] = repr(error)
    try:
        yield state
    finally:
        done.set()
        if state["watching"]:
            thread.join(timeout=10.0)
            try:
                Path(path).write_text("".join(json.dumps(item) + "\n" for item in list(state["samples"])))
            except OSError as error:
                state["error"] = repr(error)


def _name(frame, with_line=False):
    file, line, function = frame
    return f"{Path(file).name}:{function}:{line}" if with_line else f"{Path(file).name}:{function}"


def _top(counter, limit):
    return [{"where": where, "seconds": seconds} for where, seconds in counter.most_common(limit)]


def summarize(samples, *, root_file, root_function="__init__", own_file=None, package="isaaclab", limit=20):
    """The sampled seconds by what was on the stack.

    ``by_statement``   the line of ``root_function`` in ``root_file`` that was running, and what it had called:
                       the top-level split of the watched call. For an Isaac Lab environment that is
                       ``direct_rl_env.py``'s ``__init__``.
    ``by_own_method``  the innermost function of ``own_file`` on the stack: which of the environment's own
                       methods was running, if any.
    ``by_package``     the innermost function whose file path contains ``package``.
    ``by_innermost``   the innermost function of all.
    ``chains``         the most frequent whole stacks, innermost 25 calls.

    A part shorter than the sampling interval can be missed.
    """
    statements, own, in_package, innermost, chains = Counter(), Counter(), Counter(), Counter(), Counter()
    empty = 0
    for item in samples:
        stack, seconds = [tuple(frame) for frame in item["stack"]], float(item["seconds"])
        if not stack:
            empty += 1
            continue
        innermost[_name(stack[-1])] += seconds
        roots = [
            index for index, frame in enumerate(stack) if Path(frame[0]).name == root_file and frame[2] == root_function
        ]
        if roots:
            index = roots[-1]
            called = _name(stack[index + 1]) if index + 1 < len(stack) else "(itself)"
            statements[f"{_name(stack[index], with_line=True)} -> {called}"] += seconds
        else:
            statements[f"(outside {root_file}:{root_function})"] += seconds
        mine = [frame for frame in stack if own_file is not None and Path(frame[0]).name == own_file]
        own[_name(mine[-1]) if mine else f"(no call of {own_file} on the stack)"] += seconds
        packaged = [frame for frame in stack if package in frame[0]]
        in_package[_name(packaged[-1]) if packaged else f"(no {package} call on the stack)"] += seconds
        chains[" > ".join(_name(frame, with_line=True) for frame in stack[-25:])] += seconds
    return {
        "what": "the main thread's stack, sampled from a second thread while the copies were built; each sample "
        "stands for the seconds since the one before",
        "samples": len(samples),
        "samples_without_a_stack": empty,
        "seconds_covered": sum(float(item["seconds"]) for item in samples),
        "longest_gap_s": max((float(item["seconds"]) for item in samples), default=0.0),
        "by_statement": _top(statements, limit),
        "by_own_method": _top(own, limit),
        "by_package": _top(in_package, limit),
        "by_innermost": _top(innermost, limit),
        "chains": _top(chains, 12),
    }
