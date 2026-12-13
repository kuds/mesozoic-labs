"""Check notebook imports, helper imports and startup in a clean Python process.

Each project import in a code cell or its Python helpers must resolve: the module
is a file or package directory of this repository, and each imported name is a
submodule, a runtime binding or a deferred package export with a real
binding in its source module. A library rename a notebook still imports otherwise surfaces
only in a Colab session. The check reads source, so it needs neither the
package's dependencies nor an import of the package.

CI's lint job parses every notebook code cell with ``notebook_cells.py``, run
by path on the standard library alone; the last two tests run it that way.
"""

from __future__ import annotations

import ast
import functools
import json
import subprocess
import sys
from pathlib import Path

import pytest

from . import notebook_cells
from .notebook_cells import REPO_ROOT, code_cells, strip_magics

NOTEBOOK_DIR = REPO_ROOT / "notebooks"
REQUIRED_NOTEBOOKS = {"sb3_training.ipynb", "google_drive_summary.ipynb"}
NOTEBOOKS = sorted(NOTEBOOK_DIR.glob("*.ipynb"))
HELPERS = sorted((REPO_ROOT / "notebook_support").rglob("*.py"))
NOTEBOOK_CELLS_PY = Path(__file__).with_name("notebook_cells.py")


def test_notebooks_directory_contains_only_notebooks():
    assert REQUIRED_NOTEBOOKS <= {path.name for path in NOTEBOOKS}
    unexpected = [
        path.name
        for path in NOTEBOOK_DIR.iterdir()
        if path.name not in {"__pycache__", ".ipynb_checkpoints"} and not (path.is_file() and path.suffix == ".ipynb")
    ]
    assert not unexpected, f"Keep Python helpers in notebook_support/. Unexpected entries in notebooks/: {unexpected}"


def _project_imports(path: Path) -> list[tuple[int, str, str | None]]:
    """Cell index (zero for modules), project module and name for each absolute project import."""
    imports: list[tuple[int, str, str | None]] = []
    sources = code_cells(path) if path.suffix == ".ipynb" else [(0, path.read_text(encoding="utf-8"))]
    for index, source in sources:
        if path.suffix == ".ipynb":
            source = strip_magics(source)
        for node in ast.walk(ast.parse(source)):
            pairs: list[tuple[str, str | None]]
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                pairs = [(node.module, alias.name) for alias in node.names]
            elif isinstance(node, ast.Import):
                pairs = [(alias.name, None) for alias in node.names]
            else:
                continue
            imports.extend(
                (index, module, name)
                for module, name in pairs
                if module.split(".")[0] in {"environments", "notebook_support", "notebooks", "examples"}
            )
    return imports


def _target_names(target: ast.expr) -> set[str]:
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        return {name for element in target.elts for name in _target_names(element)}
    if isinstance(target, ast.Starred):
        return _target_names(target.value)
    return set()


def _bound_names(body: list[ast.stmt]) -> set[str]:
    """Names *body* binds at run time, inside if/try/with/loop blocks too (not a def, a class or ``if TYPE_CHECKING:``)."""
    names: set[str] = set()
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(alias.asname or alias.name.split(".")[0] for alias in node.names if alias.name != "*")
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                names.update(_target_names(target))
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            names.update(_target_names(node.target))
        elif isinstance(node, ast.If) and ast.unparse(node.test) in ("TYPE_CHECKING", "typing.TYPE_CHECKING"):
            names.update(_bound_names(node.orelse))
            continue
        for block in ("body", "orelse", "finalbody", "handlers"):
            names.update(_bound_names(getattr(node, block, [])))
    return names


@functools.cache
def _module_names(source: Path) -> frozenset[str]:
    tree = ast.parse(source.read_text(encoding="utf-8"))
    names = _bound_names(tree.body)
    # Lazy packages resolve named exports through _lazy_exports.resolve_export.
    # Neither a TYPE_CHECKING import nor an __all__ entry proves that the
    # implementation still exists. Check the target module without loading it.
    if source.name == "__init__.py" and {"__getattr__", "_DEFERRED"} <= names:
        for node in ast.walk(tree):
            if isinstance(node, ast.AnnAssign) and node.value and ast.unparse(node.target) == "_DEFERRED":
                for module, exports in ast.literal_eval(node.value).items():
                    target = source.with_name(f"{module}.py")
                    if target.is_file():
                        names.update(_module_names(target).intersection(exports))
    return frozenset(names)


def test_deferred_names_need_both_a_mapping_and_a_runtime_definition(tmp_path):
    package = tmp_path / "__init__.py"
    package.write_text(
        "if TYPE_CHECKING:\n    from .tools import renamed\n"
        'else:\n    _DEFERRED: dict = {"tools": ("kept", "renamed"), "missing": ("gone",)}\n'
        "    def __getattr__(name): return resolve_export(globals(), _DEFERRED, name)\n",
        encoding="utf-8",
    )
    (tmp_path / "tools.py").write_text("kept = 1\nprivate = 2\n", encoding="utf-8")
    assert _module_names(package).intersection({"kept", "renamed", "gone", "private"}) == {"kept"}


def _unresolved(module: str, name: str | None) -> str | None:
    """Why ``from module import name`` (``import module`` when name is None) would fail; None when it resolves."""
    if module.split(".")[0] == "notebooks":
        return f"replace the legacy import from {module} with notebook_support"
    target = REPO_ROOT.joinpath(*module.split("."))
    source: Path | None
    if (target / "__init__.py").is_file():
        source = target / "__init__.py"
    elif (target.parent / f"{target.name}.py").is_file():
        source = target.parent / f"{target.name}.py"
    elif target.is_dir():
        source = None  # a namespace package: only its submodules import
    else:
        return f"no module {module}"
    if name is None:
        return None
    if target.is_dir() and ((target / f"{name}.py").is_file() or (target / name).is_dir()):
        return None
    if source is not None and name in _module_names(source):
        return None
    return f"{module} defines no {name}"


@pytest.mark.parametrize("path", [*NOTEBOOKS, *HELPERS], ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_every_project_import_in_the_notebooks_and_helpers_resolves(path):
    imports = _project_imports(path)
    if path.name in REQUIRED_NOTEBOOKS:
        assert imports, f"{path.name} has no project imports to check"
    problems = [f"cell {index}: {problem}" for index, module, name in imports if (problem := _unresolved(module, name))]
    assert not problems, f"{path.name} imports what the library does not define:\n" + "\n".join(problems)


def test_the_setup_helper_imports_before_any_third_party_packages_are_installed(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            "import sys; sys.path.insert(0, sys.argv[1]); from notebook_support.colab.setup import setup",
            str(REPO_ROOT),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_the_ci_notebook_check_names_a_repository_notebook_from_the_repository_root(tmp_path, monkeypatch, capsys):
    """CI's failure lines read ``notebooks/<name>.ipynb cell <index>``, as the inline script's did."""
    monkeypatch.setattr(notebook_cells, "REPO_ROOT", tmp_path)
    (tmp_path / "notebooks").mkdir()
    cells = [{"cell_type": "code", "metadata": {}, "source": "def broken(:\n"}]
    (tmp_path / "notebooks" / "broken.ipynb").write_text(json.dumps({"cells": cells}))
    assert notebook_cells.main([]) == 1
    header, failure = capsys.readouterr().err.splitlines()
    assert header == "notebook validation failed:"
    assert failure.startswith("notebooks/broken.ipynb cell 0: "), failure


def _run_notebook_cells(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run notebook_cells.py by path with -I -S: no repository, PYTHONPATH or site-packages on ``sys.path``."""
    return subprocess.run(
        [sys.executable, "-I", "-S", str(NOTEBOOK_CELLS_PY), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_ci_notebook_check_parses_the_notebooks_on_the_standard_library_alone(tmp_path):
    result = _run_notebook_cells(cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "all notebook code cells parse\n"


def test_the_ci_notebook_check_fails_on_a_code_cell_that_does_not_parse(tmp_path):
    cells = [
        {"cell_type": "markdown", "metadata": {}, "source": ["not python ("]},
        {"cell_type": "code", "metadata": {}, "source": ["!pip install x\n", "if True:\n", "    %time 1\n"]},
        {"cell_type": "code", "metadata": {}, "source": "def broken(:\n    pass\n"},
    ]
    notebook = tmp_path / "broken.ipynb"
    notebook.write_text(json.dumps({"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))
    result = _run_notebook_cells(str(notebook), cwd=tmp_path)
    assert result.returncode == 1
    header, *failures = result.stderr.splitlines()
    assert header == "notebook validation failed:"
    assert [failure.split(": ", 1)[0] for failure in failures] == [f"{notebook} cell 2"], result.stderr
