"""Where a long call spends its time, from stacks Python's fault handler wrote while it ran. No Isaac needed.

``faulthandler.dump_traceback_later(interval, repeat=True, file=...)`` writes every thread's stack to a file
each ``interval`` seconds, from a watchdog thread that does not need the interpreter. The call being watched
is not changed in any way. Each dump of the main thread stands for one interval of its time, so counting the
dumps by what was on the stack splits the call's seconds. It is a sample: a part shorter than the interval can
be missed, and a part's share is as coarse as the number of dumps.

  watch(path, interval_s)   start and stop the dumps around a block
  parse(text, thread_id)    the watched thread's stack in each dump, outermost call first
  summarize(stacks, ...)    the counts
"""

from __future__ import annotations

import contextlib
import faulthandler
import re
import threading
from collections import Counter
from pathlib import Path

HEADER = re.compile(r"^(?:Current thread|Thread) (0x[0-9a-fA-F]+)(?: \[[^\]]*\])? \(most recent call first\):\s*$")
FRAME = re.compile(r'^\s+File "(?P<file>.*)", line (?P<line>\d+) in (?P<function>.*?)\s*$')
#: A dump starts with this line when it comes from ``dump_traceback_later``.
TIMEOUT = re.compile(r"^Timeout \(")


def thread_name(thread_id):
    """A thread's id as the fault handler prints it."""
    return f"0x{int(thread_id):016x}"


@contextlib.contextmanager
def watch(path, interval_s, enabled=True):
    """Write every thread's stack to ``path`` each ``interval_s`` seconds while the block runs.

    Yields what happened: ``{"watching": True, ...}``, or the reason it could not start. A failure to start
    never stops the block; the block's own exceptions pass through after the dumps are stopped.
    """
    state = {"watching": False, "interval_s": float(interval_s), "thread": thread_name(threading.main_thread().ident)}
    stream = None
    if enabled:
        try:
            stream = open(path, "w", encoding="utf-8")  # noqa: SIM115 - kept open for the watchdog thread
            faulthandler.dump_traceback_later(float(interval_s), repeat=True, file=stream)
            state["watching"] = True
        except Exception as error:  # noqa: BLE001 - the profile is optional; the reason is the record
            state["error"] = repr(error)
    try:
        yield state
    finally:
        if state["watching"]:
            with contextlib.suppress(Exception):
                faulthandler.cancel_dump_traceback_later()
        if stream is not None:
            with contextlib.suppress(Exception):
                stream.close()


def parse(text, thread_id):
    """The stack of thread ``thread_id`` in each dump: a list of ``(file, line, function)``, outermost first.

    ``thread_id`` is the hexadecimal name the fault handler prints (``thread_name``). A dump in which that
    thread does not appear gives an empty stack, so the number of stacks is the number of dumps.
    """
    wanted = thread_id.lower()
    stacks, current, in_wanted = [], None, False
    for line in text.splitlines():
        if TIMEOUT.match(line):
            if current is not None:
                stacks.append(list(reversed(current)))
            current, in_wanted = [], False
            continue
        header = HEADER.match(line)
        if header:
            if current is None:  # a file that does not begin with a Timeout line is read as one dump
                current = []
            in_wanted = header.group(1).lower() == wanted
            continue
        frame = FRAME.match(line)
        if frame and in_wanted and current is not None:
            current.append((frame.group("file"), int(frame.group("line")), frame.group("function")))
    if current is not None:
        stacks.append(list(reversed(current)))
    return stacks


def _name(frame, with_line=False):
    file, line, function = frame
    return f"{Path(file).name}:{function}:{line}" if with_line else f"{Path(file).name}:{function}"


def _top(counter, limit):
    return [{"where": where, "dumps": count} for where, count in counter.most_common(limit)]


def summarize(stacks, interval_s, *, root_file, root_function="__init__", own_file=None, package="isaaclab", limit=20):
    """Count the dumps by what was on the stack.

    ``by_statement``   the line of ``root_function`` in ``root_file`` that was running, and what it had called:
                       the top-level split of the watched call. For an Isaac Lab environment that is
                       ``direct_rl_env.py``'s ``__init__``.
    ``by_own_method``  the innermost function of ``own_file`` on the stack: which of the environment's own
                       methods was running, if any.
    ``by_package``     the innermost function whose file path contains ``package``.
    ``by_innermost``   the innermost function of all.
    ``chains``         the most frequent whole stacks, innermost 25 calls.

    One dump stands for ``interval_s`` seconds.
    """
    statements, own, in_package, innermost, chains = Counter(), Counter(), Counter(), Counter(), Counter()
    empty = 0
    for stack in stacks:
        if not stack:
            empty += 1
            continue
        innermost[_name(stack[-1])] += 1
        roots = [
            index for index, frame in enumerate(stack) if Path(frame[0]).name == root_file and frame[2] == root_function
        ]
        if roots:
            index = roots[-1]
            called = _name(stack[index + 1]) if index + 1 < len(stack) else "(itself)"
            statements[f"{_name(stack[index], with_line=True)} -> {called}"] += 1
        else:
            statements[f"(outside {root_file}:{root_function})"] += 1
        mine = [frame for frame in stack if own_file is not None and Path(frame[0]).name == own_file]
        own[_name(mine[-1]) if mine else f"(no call of {own_file} on the stack)"] += 1
        packaged = [frame for frame in stack if package in frame[0]]
        in_package[_name(packaged[-1]) if packaged else f"(no {package} call on the stack)"] += 1
        chains[" > ".join(_name(frame, with_line=True) for frame in stack[-25:])] += 1
    return {
        "what": "stacks of the main thread, written by Python's fault handler while the copies were built; one "
        "dump stands for one interval of the build",
        "interval_s": float(interval_s),
        "dumps": len(stacks),
        "dumps_without_the_thread": empty,
        "seconds_covered": float(interval_s) * (len(stacks) - empty),
        "by_statement": _top(statements, limit),
        "by_own_method": _top(own, limit),
        "by_package": _top(in_package, limit),
        "by_innermost": _top(innermost, limit),
        "chains": _top(chains, 12),
    }
