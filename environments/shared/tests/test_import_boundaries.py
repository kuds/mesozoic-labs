"""Import rules for the wheel and the public result bundle API."""

from __future__ import annotations

import ast
from importlib.util import resolve_name

from environments.shared import result_bundle
from environments.shared.paths import ENVIRONMENTS_ROOT, REPOSITORY_ROOT


def _violations(source: str, package: str) -> list[str]:
    """Resolve direct imports, including local ones and relative imports of siblings."""
    issues = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            names = [f"{module}.{alias.name}" for alias in node.names]
            if module.startswith(result_bundle.__name__ + ".") and not (
                package == result_bundle.__name__ or package.startswith(result_bundle.__name__ + ".")
            ):
                for alias in node.names:
                    if alias.name in result_bundle.__all__:
                        issues.append(f"{node.lineno}: import {alias.name} from {result_bundle.__name__}")
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        else:
            continue
        for name in names:
            parts = name.split(".")
            if parts[:2] == ["notebook_support", "sb3"]:
                continue  # The managed CLI's shared session is included in the wheel.
            if parts[0] in {"docs", "examples", "notebook_support", "notebooks", "tests"} or (
                parts[0] == "environments" and "tests" in parts
            ):
                issues.append(f"{node.lineno}: {name} is unavailable in the wheel")
    return issues


def test_runtime_import_boundaries() -> None:
    import tomllib

    project = tomllib.loads((REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "notebook_support.sb3" in project["tool"]["setuptools"]["packages"]["find"]["include"]
    issues = []
    for path in sorted(ENVIRONMENTS_ROOT.rglob("*.py")):
        relative = path.relative_to(REPOSITORY_ROOT)
        if "tests" in relative.parts:
            continue
        package = ".".join(relative.parent.parts)
        for message in _violations(path.read_text(encoding="utf-8"), package):
            issues.append(f"{relative}:{message}")
    assert not issues, "\n".join(issues)


def test_relative_aliases_and_local_imports_are_checked() -> None:
    source = """\
from ..result_bundle.hashing import sha256_file as digest
from .. import tests
def load():
    import examples.shared as shared
    from notebook_support.colab import install
    from notebook_support.sb3.cli import run
"""
    assert _violations(source, "environments.shared.reporting") == [
        "1: import sha256_file from environments.shared.result_bundle",
        "2: environments.shared.tests is unavailable in the wheel",
        "4: examples.shared is unavailable in the wheel",
        "5: notebook_support.colab.install is unavailable in the wheel",
    ]
    assert not _violations("from .hashing import sha256_file", "environments.shared.result_bundle")
    assert not _violations("from ..result_bundle import sha256_file", "environments.shared.reporting")
