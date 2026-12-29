"""Every rule of the safety gate has a requirement and a test that needs it. A rule without one fails here."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("check_requirements", ROOT / "tools/check_requirements.py")
check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check)


@pytest.fixture
def matrix():
    return json.loads(check.MATRIX.read_text())


def test_every_rule_is_traced(matrix):
    assert check.problems(matrix) == []


def test_the_limits_in_the_text_are_the_ones_the_runs_used(matrix):
    limits = check.limits_in_use()
    assert check.wrong_limits(matrix, limits) == []
    assert "SR-10" in check.wrong_limits(matrix, {**limits, "max_branch_radius_m": 0.007})[0]
    matrix["requirements"][0]["requirement"] += " Within 5 s."
    assert "SR-01" in check.wrong_limits(matrix, limits)[0]


def test_every_named_test_fails_once_its_rule_is_deleted(matrix):
    rows = check.mutate(matrix)
    assert [row for row in rows if not row["fails_without_the_rule"]] == []
    in_python = [one for one in matrix["requirements"] if not one.get("only_in_cpp")]
    assert {row["id"] for row in rows} == {one["id"] for one in in_python}
    assert [one["id"] for one in matrix["requirements"] if one not in in_python] == ["SR-23"]


def test_a_new_stop_without_a_requirement_is_reported(matrix):
    gate, cut, cpp = ((ROOT / name).read_text() for name in (check.GATE, check.CUT, check.CPP_GATE))
    line = "            reason = OPERATOR_HOLD\n"
    literal = gate.replace(line, line + '            reason = "too_windy"\n')
    named = gate.replace(line, line + "            reason = TOO_WINDY\n") + '\nTOO_WINDY = "too_windy"\n'
    in_cut = cut.replace('reasons.append("vision_invalid")', 'reasons.append("vision_invalid"); reasons.append("fog")')
    in_cpp = cpp.replace("    reason = kOperatorHold;", '    reason = kOperatorHold;\n    reason = "too_windy";')
    for file, text, reason in (
        (check.GATE, literal, "too_windy"),
        (check.GATE, named, "too_windy"),
        (check.CUT, in_cut, "fog"),
        (check.CPP_GATE, in_cpp, "too_windy"),
    ):
        found = check.problems(matrix, {file: text})
        assert any(f"can stop with {reason}, which has no requirement" in line for line in found), (file, found)


def test_a_rule_that_is_gone_from_one_gate_is_reported(matrix):
    cpp = (ROOT / check.CPP_GATE).read_text().replace('reasons.emplace_back("target_not_branch");', "")
    found = check.problems(matrix, {check.CPP_GATE: cpp})
    assert any("the C++ gate never gives it" in line for line in found)


def test_the_arms_own_side_is_traced_too(matrix):
    watch = (ROOT / check.ARM_WATCH).read_text()
    more = watch + "hold(measured, Reason::kSomethingNew);"
    assert any(
        "kSomethingNew, which has no requirement" in line for line in check.problems(matrix, {check.ARM_WATCH: more})
    )
    settings = (ROOT / check.ARM / "config/controllers.yaml").read_text()
    for rule, setting in ((matrix["arm_side"][0], "deadline_s"), (matrix["arm_side"][1], "max_age_s")):
        value = settings.split(f"{setting}: ")[1].split()[0]
        assert f"{value} s" in rule["requirement"]
    matrix["arm_side"][0].update(cpp_tests=["CommandWatch.Imagined"], remove_cpp=[])
    found = check.problems(matrix)
    assert any("AR-01 has no test" in line for line in found) and any(
        "Imagined does not exist" in line for line in found
    )


@pytest.mark.parametrize(
    "change,message",
    [
        ({"python_tests": []}, "has no Python test"),
        ({"only_in_cpp": "a reason", "cpp_tests": []}, "has no C++ test"),
        ({"cpp_tests": []}, "has no C++ test"),
        ({"python_tests": ["tests/test_safety_gate.py::test_imagined"]}, "does not exist"),
        ({"hazard": "H99"}, "names no known hazard"),
        ({"evidence": ["docs/evidence/imagined.json"]}, "does not exist"),
    ],
)
def test_a_broken_entry_is_reported(matrix, change, message):
    matrix["requirements"][0].update(change)
    assert any(message in line for line in check.problems(matrix))


def test_the_recorded_deletions_cover_the_matrix_and_the_page_is_current(matrix):
    mutation = json.loads(check.MUTATION.read_text())
    for language, key in (("python", "python_tests"), ("cpp", "cpp_tests")):
        rules = matrix["requirements"] + (matrix["arm_side"] if language == "cpp" else [])
        expected = {(one["id"], test) for one in rules for test in one[key]}
        assert {(row["id"], row["test"]) for row in mutation[language]} == expected
        assert all(row["fails_without_the_rule"] for row in mutation[language])
    assert check.PAGE.read_text() == check.page(matrix, mutation, check.stops_in_runs())
