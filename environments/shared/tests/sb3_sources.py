"""Inspect actual curriculum steps in isolation for the SB3 structural tests.

The behavioral fixtures supply their own small sets of fake artifacts and
callables. Exclude the method's input bindings and state exports when running
a step in those fixtures. Full sessions are exercised by test_marine_notebook.
"""

import ast
import textwrap
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CURRICULUM = ROOT / "notebook_support" / "sb3" / "curriculum.py"


@lru_cache
def steps() -> dict[str, str]:
    lines = CURRICULUM.read_text().splitlines()
    driver = next(node for node in ast.parse("\n".join(lines)).body if isinstance(node, ast.ClassDef))
    result = {}
    for method in driver.body:
        if not isinstance(method, ast.FunctionDef) or method.name in ("__init__", "train", "report", "node_budget"):
            continue
        # Bindings are the leading assignments from self and the trailing
        # assignments back to self. Preserve comments and nested control flow.
        start, end = method.lineno, method.end_lineno
        for stmt in method.body:
            if not isinstance(stmt, ast.Assign):
                break
            # Some bindings select a stage or operation from the session's MODE.
            if not ast.unparse(stmt.value).startswith("self."):
                break
            assert stmt.end_lineno is not None
            start = stmt.end_lineno
        for stmt in reversed(method.body):
            if not isinstance(stmt, ast.Assign) or not isinstance(stmt.targets[0], ast.Attribute):
                break
            assert ast.unparse(stmt.targets[0]).startswith("self.")
            end = stmt.lineno - 1
        result[method.name] = textwrap.dedent("\n".join(lines[start:end])).strip()
    return result


def step_source(method: str) -> str:
    return steps()[method]
