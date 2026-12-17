"""The two per-episode gates apply the same inclusive bounds to finite measurements."""

import ast
import math
from pathlib import Path

import pytest

from environments.shared.curriculum import gate_checks


def test_gate_checks_depend_only_on_math():
    tree = ast.parse(Path(gate_checks.__file__).read_text(encoding="utf-8"))
    imports = [node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))]
    assert all(isinstance(node, ast.Import) for node in imports)
    assert {name.name for node in imports for name in node.names} == {"math"}


@pytest.mark.parametrize(("direction", "outside", "operator"), [("min", 0.1, "<"), ("max", 0.9, ">")])
def test_inclusive_cutoffs_and_missing_measurements(direction, outside, operator):
    check = gate_checks.threshold_failure
    assert check("limit", "share", direction, 0.5, 0.5) is None
    assert check("limit", "share", direction, outside, 0.5) == f"limit: share {outside} {operator} 0.5"
    for value in (math.nan, math.inf, -math.inf):
        assert check("limit", "share", direction, value, 0.5) == f"limit: share is unmeasured ({value!r})"
