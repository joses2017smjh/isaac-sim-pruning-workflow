"""Scripts that run the simulator change some methods of the environment. A changed signature would break them, and only
on a GPU, after the scene is built. So the signatures are compared here, from the source text."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENT = ROOT / "source/isaaclab_pruning/isaaclab_pruning/sim/pruning_env.py"


def methods(path, class_name=None):
    """``{(class, method): argument names}`` of every class in a file, also of those inside functions."""
    return {
        (node.name, item.name): [a.arg for a in (*item.args.posonlyargs, *item.args.args, *item.args.kwonlyargs)]
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.ClassDef) and class_name in (None, node.name)
        for item in node.body
        if isinstance(item, ast.FunctionDef)
    }


BASE = {name: arguments for (_, name), arguments in methods(ENVIRONMENT, "PruningEnv").items()}
OVERRIDES = [
    pytest.param(name, arguments, id=f"{path.name}-{owner}.{name}")
    for path in sorted((ROOT / "hpc/inner").glob("*.py"))
    for (owner, name), arguments in methods(path).items()
    if owner.endswith("Env") and name in BASE and name != "__init__"
]


def test_the_recorders_own_target_is_among_them():
    assert "_ensure_target" in [one.values[0] for one in OVERRIDES]


@pytest.mark.parametrize("name, arguments", OVERRIDES)
def test_an_override_takes_what_the_environment_gives_it(name, arguments):
    assert arguments == BASE[name]
