"""The lint tools and the SB3 typing environment are pinned once (CU-1).

Wherever ruff and mypy are pinned, they name the same versions: the CI lint
job (both tools), the SB3 job's mypy step (mypy), .pre-commit-config.yaml and
pyproject.toml's ``dev`` extra (both). Otherwise pre-commit formats what CI
rejects (it did, with ruff 0.4.4 against CI's unpinned ruff), or a tool
release turns an unrelated pull request red. The versions CI and Colab must
share are pinned once, in constraints.txt (mujoco as the plant contract and
pyproject.toml pin it, stable-baselines3 as the release MirrorKLPPO was copied
from, gymnasium as Colab trains with; never torch or numpy, which Colab
supplies). Every CI install of the project and the SB3 notebook's installer
(``notebook_support/colab/install.py``) use that file. Both workflow path filters
include every file read here, so a PR that edits just one of them still runs
these checks. Pre-commit's hooks never
touch the digest data files (the MJCF plant sources and meshes the plant
manifest records, the recipe TOMLs, the plant manifests, plant_versions.toml,
the recovery calibrations), and they still see every Python file: no digest
hashes a Python file's bytes, and the policy-interface digests hash function
tokens, which CI's pinned ruff keeps from changing.

The workflow's structure is pinned here too (CU-14a). The pull_request trigger
reuses the push trigger's path list by a YAML alias, so the two cannot drift.
The test matrix's suites run every directory of pyproject.toml's testpaths
exactly once, installing the ``test`` extra, under the check names
``test (<python>, <suite>)``. At reduced depth the SB3 job's integration step
leaves out exactly the compsognathus_longipes/robot parametrisations of
test_compsognathus_longipes_training.py (decision 10 (a)), which the nightly schedule, a
manual dispatch and the ``full-ci`` label run. Every test file that skips without
stable-baselines3 (``pytest.importorskip``) is named, by path or by glob, in a step of
the SB3 job: the test matrix's ``test`` extra brings no SB3, so no other job runs it.
A job on a real Windows checkout (``plant-identity (windows)``) loads every
model's plant identity, and .gitattributes checks text out with LF, since the
plant contract hashes checked-out bytes.
"""

from __future__ import annotations

import ast
import json
import re
import tomllib
from pathlib import Path

from packaging.requirements import Requirement

from .ci_workflow_helpers import CI_WORKFLOW, ci_code, ci_text, glob_matches, job_block, job_steps, path_filters
from .notebook_cells import code_cell_sources

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PRE_COMMIT_CONFIG = REPOSITORY_ROOT / ".pre-commit-config.yaml"
PYPROJECT = REPOSITORY_ROOT / "pyproject.toml"
SB3_NOTEBOOK = REPOSITORY_ROOT / "notebooks" / "sb3_training.ipynb"
CONSTRAINTS = REPOSITORY_ROOT / "constraints.txt"
COLAB_SETUP = REPOSITORY_ROOT / "notebook_support" / "colab" / "setup.py"
COLAB_INSTALL = REPOSITORY_ROOT / "notebook_support" / "colab" / "install.py"
PLANT_VERSIONS = REPOSITORY_ROOT / "configs" / "plant_versions.toml"
MIRROR_KL_PPO = REPOSITORY_ROOT / "environments" / "shared" / "mirror_kl_ppo.py"
COMPSOGNATHUS_LONGIPES_TRAINING = (
    REPOSITORY_ROOT / "environments" / "shared" / "tests" / "test_compsognathus_longipes_training.py"
)

_HOOK_REPOS = {
    "ruff": "https://github.com/astral-sh/ruff-pre-commit",
    "mypy": "https://github.com/pre-commit/mirrors-mypy",
}
PLANT_MANIFEST = REPOSITORY_ROOT / "configs" / "plant_manifest.generated.json"
#: Digest data files besides the plant sources (which come from the committed
#: plant manifest): recipe_sha256's TOMLs, the manifests, plant_versions.toml
#: and the recovery calibrations, as globs under the repository root, each
#: expected to match at least once.
_DIGEST_DATA_GLOBS = (
    "environments/*/data/*.json",
    "configs/plant_manifest.generated.json",
    "configs/plant_versions.toml",
    "configs/*/*/recovery_calibration.json",
    "configs/*/*/behaviors/*.toml",
)


def _ci_pins(tool: str) -> list[str]:
    return re.findall(rf'"{tool}==([0-9][0-9.]*)"', ci_text())


def _pre_commit_block(tool: str) -> str:
    """The text of *tool*'s ``- repo:`` block in .pre-commit-config.yaml."""
    text = PRE_COMMIT_CONFIG.read_text(encoding="utf-8")
    start = text.index(f"repo: {_HOOK_REPOS[tool]}")
    end = text.find("- repo:", start)
    return text[start : end if end != -1 else len(text)]


def _pre_commit_rev(tool: str) -> str:
    match = re.search(r"^\s*rev:\s*v?([0-9][0-9.]*)\s*$", _pre_commit_block(tool), flags=re.MULTILINE)
    assert match is not None, f"no rev for the {tool} hook repository in {PRE_COMMIT_CONFIG.name}"
    return match.group(1)


def test_every_ci_install_of_ruff_or_mypy_is_pinned_to_one_version() -> None:
    for line in ci_text().splitlines():
        if "pip install" not in line:
            continue
        unpinned = re.findall(r"(?<![\w.-])(ruff|mypy)(?![\w.-])(?!==)", line)
        assert not unpinned, f"python-ci.yml installs {unpinned} without a version: {line.strip()}"
    ruff_pins, mypy_pins = _ci_pins("ruff"), _ci_pins("mypy")
    assert len(set(ruff_pins)) == 1, f"python-ci.yml pins ruff as {ruff_pins}; expected one version"
    assert len(set(mypy_pins)) == 1, f"python-ci.yml pins mypy as {mypy_pins}; expected one version"
    # The lint job installs mypy, and so does the SB3 job's mypy step.
    assert len(mypy_pins) >= 2, f"python-ci.yml pins mypy {len(mypy_pins)} time(s); the lint and SB3 jobs both need it"


def test_pre_commit_hooks_run_the_ci_versions() -> None:
    for tool in ("ruff", "mypy"):
        (ci_version,) = set(_ci_pins(tool))
        assert _pre_commit_rev(tool) == ci_version, (
            f".pre-commit-config.yaml runs {tool} {_pre_commit_rev(tool)}, CI pins {ci_version}"
        )


def test_mypy_hook_uses_the_same_gymnasium_as_ci() -> None:
    (deps,) = re.findall(r"additional_dependencies: \[([^\]]+)\]", _pre_commit_block("mypy"))
    requirements = [Requirement(dep.strip()) for dep in deps.split(",")]
    (gymnasium,) = [req for req in requirements if req.name == "gymnasium"]
    assert str(gymnasium.specifier) == "==" + _constraints()["gymnasium"]
    assert "gymnasium numpy packaging -c constraints.txt" in job_block("lint")


def test_pre_commit_hooks_cover_the_same_sources_as_ci() -> None:
    # Only Ruff reads the .ipynb files. Both tools check their Python helpers.
    sources = "environments/ examples/ website/scripts/ notebook_support/ notebooks/ .github/scripts/ conftest.py"
    python_sources = " ".join(path for path in sources.split() if path != "notebooks/")
    assert f"ruff check {sources}" in ci_text()
    assert f"ruff format --check {sources}" in ci_text()
    assert ci_text().count(f"mypy {python_sources} --ignore-missing-imports") == 2
    with PYPROJECT.open("rb") as handle:
        assert tomllib.load(handle)["tool"]["ruff"]["format"]["exclude"] == ["*.ipynb"]

    block = _pre_commit_block("ruff")
    hooks = re.findall(r"^\s*- id:\s*(\S+)", block, flags=re.MULTILINE)
    assert hooks == ["ruff-check", "ruff-format"], hooks
    scope = "^(" + "|".join(re.escape(path) for path in sources.split()) + "$)"
    for hook in block.split("- id: ")[1:]:
        assert f"files: {scope}" in {line.strip() for line in hook.splitlines()}
        if hook.startswith("ruff-format"):
            assert "types_or: [python, pyi]" in hook
        else:
            assert "types_or:" not in hook
    assert f"entry: mypy {python_sources}" in _pre_commit_block("mypy")


def test_dev_extra_pins_the_ci_versions() -> None:
    with PYPROJECT.open("rb") as handle:
        dev = tomllib.load(handle)["project"]["optional-dependencies"]["dev"]
    for tool in ("ruff", "mypy"):
        (ci_version,) = set(_ci_pins(tool))
        assert f"{tool}=={ci_version}" in dev, f"pyproject.toml's dev extra must pin {tool}=={ci_version}: {dev}"


def _constraints() -> dict[str, str]:
    """constraints.txt as ``{name: pinned version}``: every line is one exact pin, with no marker or extra."""
    pins: dict[str, str] = {}
    for line in CONSTRAINTS.read_text(encoding="utf-8").splitlines():
        line = re.sub(r"(^|\s)#.*$", "", line).strip()
        if not line:
            continue
        requirement = Requirement(line)
        (specifier,) = requirement.specifier
        assert specifier.operator == "==" and not requirement.extras and requirement.marker is None, line
        assert requirement.name not in pins, f"constraints.txt pins {requirement.name} twice"
        pins[requirement.name] = specifier.version
    return pins


def test_constraints_pin_what_ci_and_colab_share_and_agree_with_the_code() -> None:
    pins = _constraints()
    assert set(pins) == {"mujoco", "stable-baselines3", "gymnasium"}, pins
    # Colab supplies its own CUDA torch and the numpy built for it; a pin would make Colab replace them.
    assert not {"torch", "numpy"} & set(pins)
    with PYPROJECT.open("rb") as handle:
        project = tomllib.load(handle)["project"]
    with PLANT_VERSIONS.open("rb") as handle:
        canonical_mujoco = tomllib.load(handle)["canonical_mujoco_version"]
    assert f"mujoco=={pins['mujoco']}" in project["dependencies"], project["dependencies"]
    assert pins["mujoco"] == canonical_mujoco, (
        f"constraints.txt pins mujoco {pins['mujoco']}, the plant contract {canonical_mujoco}"
    )
    (sb3_version,) = [
        str(node.value.value)
        for node in ast.parse(MIRROR_KL_PPO.read_text(encoding="utf-8")).body
        if isinstance(node, ast.Assign)
        and [ast.unparse(target) for target in node.targets] == ["SB3_VERSION"]
        and isinstance(node.value, ast.Constant)
    ]
    assert pins["stable-baselines3"] == sb3_version, (
        f"constraints.txt pins stable-baselines3 {pins['stable-baselines3']}; MirrorKLPPO was copied from {sb3_version}"
    )
    # Each pin is inside the range pyproject.toml declares for the package, so a constrained install resolves.
    declared = [Requirement(text) for text in project["dependencies"]]
    declared += [Requirement(text) for extra in project["optional-dependencies"].values() for text in extra]
    for name, version in pins.items():
        ranges = [requirement.specifier for requirement in declared if requirement.name == name]
        assert ranges, f"pyproject.toml does not declare {name}, which constraints.txt pins"
        assert all(specifier.contains(version) for specifier in ranges), (name, version, ranges)


def test_base_install_requires_gymnasiums_live_command_seed_api() -> None:
    # BaseDinoEnv._command_rng reads Env.np_random_seed even without the optional training dependencies.
    with PYPROJECT.open("rb") as handle:
        requirements = [Requirement(text) for text in tomllib.load(handle)["project"]["dependencies"]]
    (gymnasium,) = [req for req in requirements if req.name == "gymnasium"]
    assert "0.29.1" not in gymnasium.specifier


def test_every_ci_install_of_the_project_takes_the_constraints() -> None:
    installs = [line.strip() for line in ci_code().splitlines() if "pip install" in line and re.search(r"\s-e\s", line)]
    # plant-contract, plant-identity (windows), the test matrix and test-sb3.
    assert len(installs) >= 4, installs
    for line in installs:
        assert line.endswith(" -c constraints.txt"), (
            f"python-ci.yml installs the project without the constraints: {line}"
        )
    pip_lines = [line for line in ci_code().splitlines() if "pip install" in line]
    assert not any("stable-baselines3" in line for line in pip_lines), "constraints.txt pins stable-baselines3 for CI"


def test_the_sb3_notebook_and_ci_run_the_colab_installer() -> None:
    code = "".join(code_cell_sources(SB3_NOTEBOOK))
    assert "from notebook_support.colab.setup import setup" in code
    assert "setup(repo_root, in_colab=IN_COLAB)" in code
    code = COLAB_SETUP.read_text(encoding="utf-8")
    assert 'install_script = repo_dir / "notebook_support" / "colab" / "install.py"' in code
    assert "subprocess.run([sys.executable, str(install_script)], check=True)" in code
    job = job_block("colab-install")
    assert "\n    needs: lint\n" in job, job
    assert "notebook_support" in {line.strip() for line in job.splitlines()}
    assert "\n        run: python notebook_support/colab/install.py\n" in job, job
    assert '"gym==0.25.2"' in job and '"torch==2.13.0"' in job, job
    assert "current_plant_identity(model_id).model_id == model_id" in job, job


def test_every_file_these_checks_read_triggers_the_workflow() -> None:
    filters = path_filters()
    assert len(filters) == 2, f"expected the push and pull_request path filters, found {len(filters)}"
    for path in (
        CI_WORKFLOW,
        REPOSITORY_ROOT / ".github" / "scripts" / "verify_wheel.py",
        REPOSITORY_ROOT / "conftest.py",
        REPOSITORY_ROOT / "examples" / "__init__.py",
        REPOSITORY_ROOT / "examples" / "new_example" / "model.py",
        PRE_COMMIT_CONFIG,
        PYPROJECT,
        SB3_NOTEBOOK,
        CONSTRAINTS,
        COLAB_INSTALL,
        COLAB_SETUP,
        REPOSITORY_ROOT / "notebook_support" / "sb3" / "session.py",
        PLANT_VERSIONS,
        MIRROR_KL_PPO,
        COMPSOGNATHUS_LONGIPES_TRAINING,
    ):
        relative = path.relative_to(REPOSITORY_ROOT).as_posix()
        for patterns in filters:
            assert any(glob_matches(pattern, relative) for pattern in patterns), (
                f"{relative} is missing from a python-ci.yml paths filter, so a PR editing only it skips these checks"
            )


def _pre_commit_exclude() -> re.Pattern[str]:
    text = PRE_COMMIT_CONFIG.read_text(encoding="utf-8")
    match = re.search(r"^exclude:\s*'([^']+)'\s*$", text, flags=re.MULTILINE)
    assert match is not None, f"{PRE_COMMIT_CONFIG.name} needs a top-level exclude for the digest data files"
    return re.compile(match.group(1))


def _plant_source_paths() -> set[str]:
    """Every MJCF source and asset the committed plant manifest hashes (kept current by plant_contract --check)."""
    paths: set[str] = set()

    def walk(node: object) -> None:
        if isinstance(node, dict):
            if isinstance(node.get("logical_path"), str):
                paths.add(node["logical_path"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(json.loads(PLANT_MANIFEST.read_text(encoding="utf-8")))
    return paths


def test_pre_commit_never_rewrites_a_digest_data_file() -> None:
    exclude = _pre_commit_exclude()
    plant_sources = _plant_source_paths()
    assert any(path.endswith(".xml") for path in plant_sources), "the plant manifest records no MJCF source"
    for relative in sorted(plant_sources):
        assert exclude.search(relative), f"pre-commit hooks may rewrite the plant source {relative}"
    for pattern in _DIGEST_DATA_GLOBS:
        files = [path for path in REPOSITORY_ROOT.glob(pattern) if path.is_file()]
        assert files, f"no file matches {pattern}; update _DIGEST_DATA_GLOBS"
        for path in files:
            relative = path.relative_to(REPOSITORY_ROOT).as_posix()
            assert exclude.search(relative), f"pre-commit hooks may rewrite the digest data file {relative}"


def test_pre_commit_exclude_leaves_every_python_file_to_the_hooks() -> None:
    # The ruff and mypy hooks mirror CI's checks of environments/; an exclude
    # that caught Python files would switch them off there silently.
    exclude = _pre_commit_exclude()
    caught = [
        path.relative_to(REPOSITORY_ROOT).as_posix()
        for path in (REPOSITORY_ROOT / "environments").rglob("*.py")
        if exclude.search(path.relative_to(REPOSITORY_ROOT).as_posix())
    ]
    assert not caught, f"the pre-commit exclude hides Python files from the ruff and mypy hooks: {caught[:5]}"


def test_both_triggers_share_one_path_filter() -> None:
    # CU-14a: pull_request names push's anchored list by its alias, so a pattern added to one is in both.
    push, pull_request = path_filters()
    assert push, "python-ci.yml's push trigger filters on no path"
    assert push is pull_request, "the pull_request trigger must reuse the push trigger's paths (paths: *name)"


def test_the_test_matrix_runs_every_test_directory_once() -> None:
    # CU-14a: two suites per Python version, which together run each testpaths directory exactly once.
    with PYPROJECT.open("rb") as handle:
        testpaths = tomllib.load(handle)["tool"]["pytest"]["ini_options"]["testpaths"]
    job = job_block("test")
    listed = re.findall(r"environments/\w+/tests/", job)
    assert len(listed) == len(set(listed)), f"a test directory runs in two suites: {listed}"
    assert sorted(path.rstrip("/") for path in listed) == sorted(testpaths), (
        f"the test matrix's suites run {listed}; pyproject.toml's testpaths are {testpaths}"
    )
    # Each suite gets its `tests` from one include entry: a suite without one would run pytest on no path,
    # that is on every testpaths directory.
    (suites,) = re.findall(r"^\s+suite: \[([^\]]*)\]\s*$", job, re.MULTILINE)
    included = re.findall(r"^\s+- suite: (\S+)\s*\n\s+tests:", job, re.MULTILINE)
    assert sorted(included) == sorted(suite.strip() for suite in suites.split(",")), (suites, included)
    assert re.search(r"^\s+run: pytest \$\{\{ matrix\.tests \}\} ", job, re.MULTILINE), (
        "pytest must run the suite's tests"
    )
    assert 'pip install -e ".[test]"' in job, "the test matrix installs the test extra, not dev"
    # The check names a branch protection rule would require: `test (3.11, shared)` as before CU-14a.
    assert "\n    name: test (${{ matrix.python-version }}, ${{ matrix.suite }})\n" in job, (
        "the test job's explicit name keeps its check names `test (<python>, <suite>)`"
    )


#: The depth idiom of the SB3 job's -k selections: *value* at reduced depth, nothing at full depth.
_REDUCED_DEPTH_ONLY = re.compile(r"\$\{\{ env\.FULL_CI != 'true' && '([^']*)' \|\| '' \}\}")


def _selection_at_depth(selection: str, *, full: bool) -> str:
    rendered = _REDUCED_DEPTH_ONLY.sub(lambda match: "" if full else match.group(1), selection)
    assert "${{" not in rendered, f"an expression the depth idiom does not cover: {selection}"
    return rendered


def test_reduced_depth_leaves_out_only_the_robot_training_runs() -> None:
    # Decision 10 (a), CU-14a: pull requests and pushes skip the compsognathus_longipes/robot parametrisations of
    # test_compsognathus_longipes_training.py's training tests and keep the anatomical ones; the full depth runs
    # both. A bare `not compsognathus_longipes-robot` would also drop the robot's parameters in the step's other files.
    assert (
        "FULL_CI: ${{ github.event_name == 'schedule' || github.event_name == 'workflow_dispatch' "
        "|| contains(github.event.pull_request.labels.*.name, 'full-ci') }}"
    ) in ci_code()
    (step,) = [candidate for candidate in job_steps("test-sb3") if "name: Run SB3 integration tests\n" in candidate]
    assert "environments/shared/tests/test_compsognathus_longipes_training.py" in step
    # Either quote style; the selection holds no quote of its own kind.
    ((_, selection),) = re.findall(r"""^\s+-k (["'])(.*)\1 \\$""", step, re.MULTILINE)
    notebook = "not test_actual_notebook_training_stance_and_recovery_reports"
    assert _selection_at_depth(selection, full=True) == notebook
    assert _selection_at_depth(selection, full=False) == (
        f"{notebook} and not (test_compsognathus_longipes_training and compsognathus_longipes-robot)"
    )
    # The -k terms are the module's name and the robot's parameter id, `<species>-<embodiment>` inside the
    # `<algorithm>-<species>-<embodiment>` test ids, which the anatomical model's id does not contain. The module
    # parametrizes over its MODEL_IDS, a tuple of ModelId(species, embodiment) calls with literal arguments.
    (calls,) = [
        node.value.elts
        for node in ast.parse(COMPSOGNATHUS_LONGIPES_TRAINING.read_text(encoding="utf-8")).body
        if isinstance(node, ast.Assign)
        and [ast.unparse(target) for target in node.targets] == ["MODEL_IDS"]
        and isinstance(node.value, (ast.Tuple, ast.List))
    ]
    model_calls = [call for call in calls if isinstance(call, ast.Call) and ast.unparse(call.func) == "ModelId"]
    assert len(model_calls) == len(calls), calls
    model_ids = [tuple(ast.literal_eval(argument) for argument in call.args) for call in model_calls]
    assert model_ids == [("compsognathus_longipes", "anatomical"), ("compsognathus_longipes", "robot")], model_ids
    anatomical, robot = ("-".join(model_id) for model_id in model_ids)
    assert robot not in anatomical


def test_sb3_matrix_runs_distinct_modules_and_records_each_suite() -> None:
    job = job_block("test-sb3")
    assert "suite: [integration, curriculum]" in job
    assert "name: coverage-sb3-${{ matrix.suite }}" in job
    suites: dict[str, set[Path]] = {"curriculum": set(), "integration": set()}
    files = set()
    for step in job_steps("test-sb3"):
        if "COVERAGE_FILE:" not in step:
            continue
        (suite,) = re.findall(r"if: matrix.suite == '(\w+)'", step)
        (filename,) = re.findall(r"COVERAGE_FILE: (\S+)", step)
        assert filename not in files
        files.add(filename)
        for pattern in re.findall(r"environments/\S+?\.py", step):
            paths = set(REPOSITORY_ROOT.glob(pattern))
            assert paths, pattern
            suites[suite].update(paths)

    assert all(suites.values())
    assert suites["curriculum"].isdisjoint(suites["integration"])
    assert COMPSOGNATHUS_LONGIPES_TRAINING in suites["integration"]
    assert files == {
        ".coverage.sb3" + suffix for suffix in ("", "-curriculum", "-walks", "-behaviors", "-notebook", "-heading")
    }


def test_plant_revision_and_wheel_checks_cannot_use_a_missing_baseline_or_checkout() -> None:
    job = job_block("plant-contract")
    assert 'git show "${BASE_SHA}:configs/plant_manifest.generated.json"' in job
    assert "if git cat-file" not in job
    assert "python -m build --outdir" in job
    assert "--system-site-packages" not in job and "--no-deps" not in job
    assert '"$wheel_python" -m pip check' in job
    assert '"$wheel_python" -I "$GITHUB_WORKSPACE/.github/scripts/verify_wheel.py"' in job


#: A test module's skip without stable-baselines3, of the package or of one of its modules.
_SB3_IMPORTORSKIP = re.compile(r"""importorskip\(\s*["']stable_baselines3(?:\.[\w.]+)?["']""")


def test_every_test_file_that_skips_without_sb3_runs_in_the_sb3_job() -> None:
    # The test matrix installs the `test` extra, which brings no SB3, so it skips such a file; only a test-sb3
    # step, by path or by glob, runs it (test_gate_progress_resume.py was left out of every step).
    named = re.findall(r"environments/\S+?\.py", job_block("test-sb3"))
    assert named, "the SB3 job names no test file"
    unrun: list[str] = []
    for path in sorted(REPOSITORY_ROOT.glob("environments/*/tests/test_*.py")):
        relative = path.relative_to(REPOSITORY_ROOT).as_posix()
        if _SB3_IMPORTORSKIP.search(path.read_text(encoding="utf-8")) and not any(
            glob_matches(pattern, relative) for pattern in named
        ):
            unrun.append(relative)
    assert not unrun, f"these files skip without SB3 and no test-sb3 step runs them: {unrun}"


def test_a_windows_checkout_keeps_lf_and_every_plant_identity() -> None:
    # The plant contract hashes checked-out bytes: under Git for Windows' core.autocrlf=true a text=auto
    # checkout wrote CRLF and made every model's manifest stale, so .gitattributes forces LF and a job on a
    # real Windows checkout loads every model's plant identity.
    gitattributes = (REPOSITORY_ROOT / ".gitattributes").read_text(encoding="utf-8").splitlines()
    assert "* text=auto eol=lf" in gitattributes, ".gitattributes must check text out with LF on every platform"
    job = job_block("plant-identity-windows")
    assert "\n    name: plant-identity (windows)\n" in job, job
    assert "\n    runs-on: windows-latest\n" in job, job
    assert "\n    needs: lint\n" in job, job
    assert "['canonical_mujoco_version']" in job and '"mujoco==${MUJOCO_VERSION}"' in job, job
    assert "for model_id in model_ids():" in job, job
    assert "current_plant_identity(model_id).model_id == model_id" in job, job
