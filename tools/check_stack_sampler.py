"""Does reading a busy interpreter's stack crash it? The two ways of sampling a build, under the same load on a CPU.

  faulthandler   faulthandler.dump_traceback_later: a watchdog thread that reads the stack without the interpreter's
                 lock. It crashed the 16-copy build of job 22542736 on December 27, 2026.
  sampler        sim/build_profile.py: a Python thread that holds the lock while it reads
  none           no sampling, as the control

Each child process recurses to a depth that keeps changing, so the interpreter keeps giving back the memory its
frames live in, and is sampled every ``--interval`` seconds. The report is each child's exit code; -11 is a
segmentation fault. The load is made to be hard: a run that survives it is not proof that no load can crash it.
"""

from __future__ import annotations

import argparse
import contextlib
import faulthandler
import importlib.util
import json
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("faulthandler", "sampler", "none")


def _numbers(count):
    yield from range(count)


def _recurse(depth):
    a = b = c = d = depth
    return sum(_numbers(3)) if depth == 0 else _recurse(depth - 1) + a - b + c - d


def _load(seconds):
    sys.setrecursionlimit(5000)
    end, calls = time.monotonic() + seconds, 0
    while time.monotonic() < end:
        _recurse(20 + (calls * 37) % 600)
        calls += 1
    return calls


def child(method, seconds, interval, path):
    if method == "faulthandler":
        with open(path, "w") as stream:
            faulthandler.dump_traceback_later(interval, repeat=True, file=stream)
            calls = _load(seconds)
            faulthandler.cancel_dump_traceback_later()
        samples = Path(path).read_text().count("Timeout (")
    elif method == "sampler":
        source = ROOT / "source/isaaclab_pruning/isaaclab_pruning/sim/build_profile.py"
        spec = importlib.util.spec_from_file_location("build_profile", source)
        profile = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(profile)
        with profile.watch(path, interval) as watching:
            calls = _load(seconds)
        samples = len(watching["samples"])
    else:
        calls, samples = _load(seconds), 0
    print(json.dumps({"calls": calls, "samples": samples}))


def run(methods=METHODS, processes=2, seconds=8.0, interval=0.0005):
    """Every child at once; one row per child."""
    with tempfile.TemporaryDirectory() as folder:
        started = []
        for method in methods:
            for index in range(1 if method == "none" else processes):
                path = Path(folder) / f"{method}_{index}.txt"
                command = [sys.executable, str(Path(__file__).resolve()), "--child", method, "--output", str(path)]
                command += ["--seconds", repr(float(seconds)), "--interval", repr(float(interval))]
                started.append((method, path, subprocess.Popen(command, stdout=subprocess.PIPE, text=True)))
        rows = []
        for method, path, process in started:
            out, _ = process.communicate()
            row = {"method": method, "exit_code": process.returncode}
            with contextlib.suppress(ValueError):
                row.update(json.loads(out))
            if process.returncode and path.exists():
                text = path.read_text(errors="replace")
                row.update(samples_before_the_crash=text.count("Timeout ("), file_ends_mid_line=not text.endswith("\n"))
            rows.append(row)
    return {"python": platform.python_version(), "seconds": seconds, "interval_s": interval, "children": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processes", type=int, default=2, help="Children per sampling method")
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--interval", type=float, default=0.0005)
    parser.add_argument("--output", type=Path, help="Also write the report here; never overwritten")
    parser.add_argument("--child", choices=METHODS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.child:
        child(args.child, args.seconds, args.interval, args.output)
        return 0
    if args.output is not None and args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    report = run(processes=args.processes, seconds=args.seconds, interval=args.interval)
    text = json.dumps(report, indent=2)
    print(text)
    if args.output is not None:
        args.output.write_text(text + "\n")
    return 0 if all(row["exit_code"] == 0 for row in report["children"] if row["method"] != "faulthandler") else 1


if __name__ == "__main__":
    sys.exit(main())
