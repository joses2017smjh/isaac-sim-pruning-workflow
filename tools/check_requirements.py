#!/usr/bin/env python3
"""Trace the rules of the safety gate and of the arm's own side.

Each goes to a requirement, a hazard, a test that needs it, and recorded evidence.

  check          every stop reason in the code is in docs/safety/requirements.json, and every test named there exists
  mutate         delete each rule from the Python code in turn: its named tests have to fail
  mutate-cpp     the same for the C++ gate and the arm's side; needs a compiler and GoogleTest's sources
  page           write docs/SAFETY_REQUIREMENTS.md

``check`` alone would accept a test that has the right name and tests nothing. ``mutate`` does not: a test counts only
if it passes with the rule and fails without it. No file is changed; the edited source exists in memory (Python) or in
a temporary folder (C++).
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT / "docs/safety/requirements.json"
PAGE = ROOT / "docs/SAFETY_REQUIREMENTS.md"
MUTATION = ROOT / "docs/evidence/requirements_mutation_2026-12-28.json"
TASK = "source/isaaclab_pruning/isaaclab_pruning/task"
GATE, CUT = f"{TASK}/safety_gate.py", f"{TASK}/simulated_cut.py"
CPP = "ros2/pruning_sil_cpp"
CPP_GATE, CPP_HEADER = f"{CPP}/src/safety_gates.cpp", f"{CPP}/include/pruning_sil_cpp/safety_gates.hpp"
#: The arm's own side, C++ only: what it does with the gate's commands and without them.
ARM = "ros2/pruning_arm_control"
ARM_WATCH = f"{ARM}/src/command_watch.cpp"
#: Reasons that do not come from the gate but from the arm's side of the loop.
OUTSIDE_THE_GATE = {"ros2_loop_timeout"}
#: Runs in a fresh interpreter: the named files are compiled from the edited text, everything else as it is.
RUNNER = """
import importlib.machinery as machinery, json, sys
edits = json.loads(sys.stdin.read())
original = machinery.SourceFileLoader.get_code
def get_code(self, name):
    path = self.get_filename(name)
    for file, text in edits.items():
        if path.endswith(file):
            return compile(text, path, "exec")
    return original(self, name)
machinery.SourceFileLoader.get_code = get_code
import pytest
sys.exit(pytest.main(["-q", "-x", "-p", "no:cacheprovider", *sys.argv[1:]]))
"""


def python_reasons(gate, cut):
    """Every reason the Python gate can give, read from its source."""
    found = set()
    for text in (gate, cut):
        tree = ast.parse(text)
        constants = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                values = node.value.elts if isinstance(node.value, ast.Tuple) else [node.value]
                texts = [v.value for v in values if isinstance(v, ast.Constant) and isinstance(v.value, str)]
                constants[node.targets[0].id] = texts

        def resolve(node, constants=constants):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                return [node.value]
            if isinstance(node, ast.Subscript):
                node = node.value
            return constants.get(node.id, []) if isinstance(node, ast.Name) else []

        if text is cut:
            tree = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "evaluate_cut_gate")
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "reason" for t in node.targets):
                found.update(resolve(node.value))
            elif isinstance(node, ast.Return) and isinstance(node.value, ast.Tuple):
                found.update(resolve(node.value.elts[0]))
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "append":
                if isinstance(node.func.value, ast.Name) and node.func.value.id == "reasons":
                    found.update(resolve(node.args[0]))
    return found


def cpp_reasons(source, header):
    named = dict(re.findall(r'(k\w+)\s*(?:=|\{|\[\]\s*=)\s*"([a-z0-9_]+)"', header + source))
    found = set(re.findall(r'reasons\.emplace_back\("([a-z0-9_]+)"\)', source))
    for value in re.findall(r"\breason = ([^;]+);", source):
        literal = re.fullmatch(r'"([a-z0-9_]+)"', value.strip())
        if literal:
            found.add(literal.group(1))
        elif value.strip() in named:
            found.add(named[value.strip()])
        elif value.strip().startswith("k"):
            raise ValueError(f"the C++ gate gives {value.strip()}, whose text was not found")
    return found


def test_names(path):
    """The tests of one file: functions for Python, Suite.Name for C++."""
    text = path.read_text()
    if path.suffix == ".cpp":
        return {".".join(pair) for pair in re.findall(r"^TEST\((\w+), (\w+)\)", text, flags=re.M)}
    return {node.name for node in ast.walk(ast.parse(text)) if isinstance(node, ast.FunctionDef)}


def limits_in_use():
    """The limits the recorded runs used. The cutter's library defaults are different ones."""
    sys.path.insert(0, str(ROOT / "source/isaaclab_pruning"))
    from isaaclab_pruning.sim.vision_demo_controller import demo_cut_config
    from isaaclab_pruning.task import safety_gate

    return {
        **vars(demo_cut_config("any")),
        "minimum_clearance_m": safety_gate.MINIMUM_CLEARANCE_M,
        "missing_frames": safety_gate.MISSING_FRAMES_LIMIT,
        "sensor_missing_frames": safety_gate.TOF_SENSOR_MISSING_FRAMES_DEFAULT,
    }


def wrong_limits(matrix, limits):
    out = []
    for one in matrix["requirements"]:
        limit = one.get("limit")
        numbers = re.findall(r"\d+(?:\.\d+)?", one["requirement"])
        if bool(limit) != bool(numbers):
            out.append(f"{one['id']}: its text and its limit do not both name a number")
        elif limit and (
            abs(limits[limit["setting"]] * limit["per_unit"] - limit["value"]) > 1e-9
            or limit["text"] not in one["requirement"]
            or numbers != [f"{limit['value']:g}"]
        ):
            out.append(f"{one['id']}: the code uses {limits[limit['setting']]} for {limit['setting']}")
    return out


def arm_problems(matrix, read, root):
    """The same for the rules of the arm's own side."""
    out, rules = [], matrix["arm_side"]
    tests = set().union(*(test_names(path) for path in sorted((root / ARM / "test").glob("*.cpp"))))
    for one in rules:
        name = one["id"]
        if one["hazard"] not in matrix["hazards"]:
            out.append(f"{name} names no known hazard")
        if not one["cpp_tests"] or not one["remove_cpp"]:
            out.append(f"{name} has no test, or does not say how to remove its rule")
        out += [f"{name}: C++ test {test} does not exist" for test in one["cpp_tests"] if test not in tests]
        for change in one["remove_cpp"]:
            if read(change["file"]).count(change["find"]) != 1:
                out.append(f"{name}: the text that removes its rule is not in {change['file']} exactly once")
        out += [f"{name}: {file} does not exist" for file in one["evidence"] if not (root / file).is_file()]
    given = set(re.findall(r"hold\(measured, Reason::(k\w+)\)", read(ARM_WATCH)))
    listed = {reason for one in rules for reason in one["reasons"]}
    out += [f"the arm's side can hold with {r}, which has no requirement" for r in sorted(given - listed)]
    out += [f"{r} has a requirement, and the arm's side never gives it" for r in sorted(listed - given)]
    if [one["id"] for one in rules] != [f"AR-{number:02d}" for number in range(1, len(rules) + 1)]:
        out.append("the arm's rules are not numbered in order")
    return out


def problems(matrix, sources=None, root=ROOT):
    """What is missing, as sentences. ``sources`` replaces files by text, for the checker's own tests."""
    sources = sources or {}

    def read(name):
        return sources[name] if name in sources else (root / name).read_text()

    out, listed = [], {}
    for requirement in matrix["requirements"]:
        name = requirement["id"]
        for reason in requirement["reasons"]:
            if reason in listed:
                out.append(f"{reason} is in both {listed[reason]} and {name}")
            listed[reason] = name
        if requirement["hazard"] not in matrix["hazards"]:
            out.append(f"{name} names no known hazard")
        if not requirement.get("only_in_cpp") and not (requirement["python_tests"] and requirement["remove"]):
            out.append(f"{name} has no Python test, or does not say how to remove its rule")
        for test in requirement["python_tests"]:
            file, function = test.split("::")
            if function not in test_names(root / file):
                out.append(f"{name}: {test} does not exist")
        outside = set(requirement["reasons"]) & OUTSIDE_THE_GATE
        if not outside and not (requirement["cpp_tests"] and requirement["remove_cpp"]):
            out.append(f"{name} has no C++ test")
        cpp_tests = set().union(*(test_names(path) for path in sorted((root / CPP / "test").glob("*.cpp"))))
        out += [f"{name}: C++ test {t} does not exist" for t in requirement["cpp_tests"] if t not in cpp_tests]
        for edit in requirement["remove"] + requirement["remove_cpp"]:
            if read(edit["file"]).count(edit["find"]) != 1:
                out.append(f"{name}: the text that removes its rule is not in {edit['file']} exactly once")
        for file in requirement["evidence"]:
            if not (root / file).is_file():
                out.append(f"{name}: {file} does not exist")
            elif not all(reason in (root / file).read_text() for reason in requirement["reasons"]):
                out.append(f"{name}: {file} does not mention its reason")
    out += arm_problems(matrix, read, root)
    in_python = python_reasons(read(GATE), read(CUT))
    in_cpp = cpp_reasons(read(CPP_GATE), read(CPP_HEADER))
    for language, found in (("Python", in_python), ("C++", in_cpp)):
        out += [f"the {language} gate can stop with {r}, which has no requirement" for r in sorted(found - set(listed))]
        missing = set(listed) - found - OUTSIDE_THE_GATE
        out += [f"{r} has a requirement, and the {language} gate never gives it" for r in sorted(missing)]
    ids = [requirement["id"] for requirement in matrix["requirements"]]
    if ids != [f"SR-{number:02d}" for number in range(1, len(ids) + 1)]:
        out.append("the requirements are not numbered in order")
    return out


def edited(edits):
    texts = {}
    for edit in edits:
        text = texts.get(edit["file"], (ROOT / edit["file"]).read_text())
        if text.count(edit["find"]) != 1:
            raise ValueError(f"{edit['find']!r} is not in {edit['file']} exactly once")
        texts[edit["file"]] = text.replace(edit["find"], edit["replace"])
    return texts


def run_python(edits, tests):
    """0 when the tests pass, 1 when one fails; anything else is an error of its own and is raised."""
    # One maths thread each: many small processes run at once, and some machines cap the threads of a user.
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "source/isaaclab_pruning"), env.get("PYTHONPATH")]))
    command = [sys.executable, "-c", RUNNER, *tests]
    done = subprocess.run(command, input=json.dumps(edited(edits)), text=True, capture_output=True, cwd=ROOT, env=env)
    if done.returncode not in (0, 1):
        raise RuntimeError(f"{tests}: pytest ended with {done.returncode}\n{done.stdout[-2000:]}{done.stderr[-2000:]}")
    return done.returncode


def mutate(matrix, jobs=4):
    """Per requirement and test: does it fail once the rule is gone?"""
    pairs = [(one, test) for one in matrix["requirements"] for test in one["python_tests"]]
    everything = sorted({test for _, test in pairs})
    if run_python([], everything) != 0:
        raise RuntimeError("the named tests do not all pass on the unchanged code")
    with ThreadPoolExecutor(jobs) as pool:
        codes = list(pool.map(lambda pair: run_python(pair[0]["remove"], [pair[1]]), pairs))
    return [
        {"id": one["id"], "test": test, "fails_without_the_rule": code == 1}
        for (one, test), code in zip(pairs, codes, strict=True)
    ]


def mutate_cpp(matrix, gtest, jobs=4):
    """The same with the compiled C++ code, one build of the changed source for each rule."""
    gate = {"gates": f"{CPP}/test/test_safety_gates.cpp", "jaw": f"{CPP}/test/test_jaw_reading.cpp"}
    arm = {"watch": f"{ARM}/test/test_command_watch.cpp"}
    rows = mutate_one_library(matrix["requirements"], CPP, CPP_GATE, gate, gtest, jobs)
    return rows + mutate_one_library(matrix["arm_side"], ARM, ARM_WATCH, arm, gtest, jobs)


def mutate_one_library(rules, package, library, test_files, gtest, jobs):
    include = ["-I", str(ROOT / package / "include"), "-I", str(gtest / "include"), "-I", str(gtest)]
    fixtures = f'-DPRUNING_SIL_CPP_FIXTURE_DIR="{ROOT / package}/test"'
    compile_ = ["g++", "-std=c++17", "-O0", "-pthread", *include, fixtures]
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        parts = {"gtest": gtest / "src/gtest-all.cc", "main": gtest / "src/gtest_main.cc"}
        parts.update({name: ROOT / file for name, file in test_files.items()})
        with ThreadPoolExecutor(jobs) as pool:

            def build(name, source):
                subprocess.run([*compile_, "-c", str(source), "-o", str(folder / f"{name}.o")], check=True)

            list(pool.map(lambda item: build(*item), parts.items()))

            def one(rule):
                name = rule["id"] if rule else "unchanged"
                source = folder / f"{name}.cpp"
                text = edited(rule["remove_cpp"])[library] if rule else (ROOT / library).read_text()
                source.write_text(text)
                build(name, source)
                objects = [str(folder / f"{part}.o") for part in (*parts, name)]
                subprocess.run(["g++", "-pthread", *objects, "-o", str(folder / name)], check=True)
                rows = []
                for test in rule["cpp_tests"] if rule else ["*"]:
                    done = subprocess.run(
                        [str(folder / name), f"--gtest_filter={test}"], capture_output=True, text=True
                    )
                    if done.returncode not in (0, 1) or "[==========] Running 0 tests" in done.stdout:
                        raise RuntimeError(f"{name} {test}: {done.returncode}\n{done.stdout[-1500:]}")
                    rows.append({"id": name, "test": test, "fails_without_the_rule": done.returncode == 1})
                return rows

            if one(None)[0]["fails_without_the_rule"]:
                raise RuntimeError("the C++ tests do not all pass on the unchanged code")
            changed = [rule for rule in rules if rule["remove_cpp"]]
            return [row for rows in pool.map(one, changed) for row in rows]


def stops_in_runs():
    """How many recorded closed-loop runs ended with each reason, from the failure taxonomy's evidence."""
    files = sorted((ROOT / "docs/evidence").glob("failure_taxonomy_*.json"))
    counts = {}
    for row in json.loads(files[-1].read_text())["rows"] if files else []:
        if row.get("stopped_reason"):
            counts[row["stopped_reason"]] = counts.get(row["stopped_reason"], 0) + 1
    return counts


def page(matrix, mutation, stops):
    failed = {(row["id"], row["test"]): row["fails_without_the_rule"] for row in mutation["python"] + mutation["cpp"]}
    lines = []
    for one in matrix["requirements"]:
        tests = [f"`{test.split('/')[-1]}`" for test in one["python_tests"]] + [f"`{t}`" for t in one["cpp_tests"]]
        evidence = ", ".join(f"[{Path(f).stem}]({os.path.relpath(f, 'docs')})" for f in one["evidence"]) or "tests only"
        count = sum(stops.get(reason, 0) for reason in one["reasons"])
        on = "" if one["in_force"] == "always" else " *Optional, off by default.*"
        on += f" *C++ only: {one['only_in_cpp']}*" if one.get("only_in_cpp") else ""
        lines.append(
            f"| {one['id']} | **{one['title']}.** {one['requirement']}{on} | {one['hazard']} | {'<br>'.join(tests)} "
            f"| {evidence} | {count if one['reasons'] else '–'} |"
        )
    arm = "\n".join(
        f"| {one['id']} | **{one['title']}.** {one['requirement']} | {one['hazard']} "
        f"| {'<br>'.join(f'`{test}`' for test in one['cpp_tests'])} |"
        for one in matrix["arm_side"]
    )
    hazards = "\n".join(f"| {key} | {text} |" for key, text in matrix["hazards"].items())
    modes = "\n".join(
        f"| {one['what']} | {one['detected']} | {one['then']} | {one['covered']} |" for one in matrix["failure_modes"]
    )
    never = [
        one["id"]
        for one in matrix["requirements"]
        if one["reasons"] and not one["evidence"] and not any(stops.get(reason) for reason in one["reasons"])
    ]
    return f"""# What the safety gate promises, and how each promise is checked

Written by `tools/check_requirements.py page` from
[`safety/requirements.json`](safety/requirements.json). Do not edit it by hand.

This page is **structured like** a safety case, with hazards, requirements, tests and
evidence that point to each other. It does not claim compliance with any safety
standard, and nothing here has been checked on a real machine.

**All {len(failed)} pairs of a rule and its named test were checked by deleting the rule: {sum(failed.values())} tests
then failed, as they should.** ([Result](evidence/{MUTATION.name})) CI repeats this for
the Python gate on every push. A stop reason that is added to either gate or to the
arm's side without a requirement and a test fails the build.

## Hazards

| | What could go wrong |
|---|---|
{hazards}

## Requirements

"Runs stopped" counts the recorded closed-loop runs in the simulator that ended with
this rule's reason ([how the runs ended](FAILURES.md)).

| | The gate's promise | Hazard | Tests that need the rule | Recorded evidence | Runs stopped |
|---|---|---|---|---|---:|
{chr(10).join(lines)}

{", ".join(never)} have never acted in a recorded run. Only their tests have
exercised them. SR-13 and SR-14 hold the jaw and do not stop the arm, so no run ends
with them; their evidence is recorded cycles in which they held it.

## The arm's own side

What the arm does with the gate's commands, and without them. It is a `ros2_control`
controller of its own ([`ros2/pruning_arm_control`](../ros2/pruning_arm_control)), in C++
only. It has run in front of an arm in memory, not in the simulator and not on a robot, so
no recorded run ended with one of these ([protocol](EVAL_PROTOCOL_ARM_SIDE_2026-12-28.md)).

| | The promise | Hazard | Tests that need the rule |
|---|---|---|---|
{arm}

A gate that has not been activated is silent, and one that has been stopped cannot be
activated again (`managed_safety_gate_node`). These two are checked by the rehearsal with real
processes, not by deleting a rule.

## What can fail, and what then happens

| What fails | How it is noticed | What happens | Covered |
|---|---|---|---|
{modes}

## Not on this page

- The cutter's own rules about time, such as three steady frames before closing. They
  are in `task/simulated_cut.py` and have their own tests.
- Whether the limits are right. They are the ones the recorded runs used, for a demo,
  and not ratings of any hardware. `check` compares them with the code.
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("check", "mutate", "mutate-cpp", "page"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--gtest", type=Path, default=Path("/opt/ros/humble/src/gtest_vendor"))
    parser.add_argument("--output", type=Path, help="mutate and mutate-cpp: add the result to this file")
    args = parser.parse_args(argv)
    matrix = json.loads(MATRIX.read_text())
    if args.command == "check":
        found = problems(matrix) + wrong_limits(matrix, limits_in_use())
        count = len(matrix["requirements"]) + len(matrix["arm_side"])
        print("\n".join(found) or f"{count} requirements, every rule traced")
        return bool(found)
    if args.command == "page":
        PAGE.write_text(page(matrix, json.loads(MUTATION.read_text()), stops_in_runs()))
        return 0
    cpp = args.command == "mutate-cpp"
    rows = mutate_cpp(matrix, args.gtest, args.jobs) if cpp else mutate(matrix, args.jobs)
    for row in rows:
        print("fails, as it should" if row["fails_without_the_rule"] else "STILL PASSES", row["id"], row["test"])
    if args.output:
        document = json.loads(args.output.read_text()) if args.output.exists() else {"schema_version": 1}
        document["kind"] = "requirements_mutation"
        document["cpp" if cpp else "python"] = rows
        args.output.write_text(json.dumps(document, indent=1) + "\n")
    return not all(row["fails_without_the_rule"] for row in rows)


if __name__ == "__main__":
    sys.exit(main())
