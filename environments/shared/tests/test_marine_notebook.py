"""Execute the marine notebook controls without installing Colab, IPython or running a long simulation."""

import ast
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.shared.swimming import BEHAVIORS, SPECIES
from notebooks import marine_training

from .notebook_cells import REPO_ROOT, code_cell

NOTEBOOK = REPO_ROOT / "notebooks" / "sb3_training.ipynb"


def _launch(namespace, **settings):
    source = ast.parse(code_cell(NOTEBOOK, "# Marine training settings and launch"))
    for node in source.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in settings:
                node.value = ast.Constant(settings.pop(name))
    assert not settings
    exec(compile(ast.fix_missing_locations(source), str(NOTEBOOK), "exec"), namespace)


def test_default_is_inert_and_the_two_paths_are_exclusive():
    ns: dict = {}
    _launch(ns)
    exec(code_cell(NOTEBOOK, "# Marine reports only"), ns)
    assert ns["MARINE_TRAINING"] == "off" and "MARINE_DIR" not in ns
    with pytest.raises(RuntimeError, match="Marine session"):
        exec(code_cell(NOTEBOOK, "# ===== SPECIES SELECTION ====="), {"MARINE_TRAINING": "train"})


@pytest.mark.parametrize("species", SPECIES)
@pytest.mark.parametrize("behavior", BEHAVIORS)
def test_launch_maps_all_free_swimming_tasks_and_protects_vm_results(tmp_path, monkeypatch, species, behavior):
    launch = code_cell(NOTEBOOK, "# Marine training settings and launch")
    for field, choices in [("MARINE_SPECIES", SPECIES), ("MARINE_BEHAVIOR", BEHAVIORS)]:
        line = next(line for line in launch.splitlines() if line.startswith(field + " ="))
        assert tuple(ast.literal_eval(line.split("# @param ")[1])) == choices
    calls = []
    monkeypatch.setattr(marine_training, "ensure_sources", lambda *a, **kw: None)
    monkeypatch.setattr(marine_training, "run_swimming", lambda *a: calls.append(a))
    ns = dict(repo_root=tmp_path, IN_COLAB=True, datetime=datetime, RUNS_ON_DRIVE=True)
    _launch(
        ns,
        MARINE_TRAINING="train",
        MARINE_SPECIES=species,
        MARINE_BEHAVIOR=behavior,
        MARINE_USE_DRIVE=False,
        MARINE_DECISIONS=0,
        MARINE_CHECKPOINT="/path with spaces/model.zip",
        MARINE_VIEW="stale",
    )
    [(root, output, args)] = calls
    assert root == tmp_path and output.parent == root / "logs" / "marine" / species / behavior
    assert output == ns["MARINE_DIR"] and args[:3] == [species, "--behavior", behavior]
    assert args[args.index("--timesteps") + 1] == "0" and "--record-forces" in args
    assert args[args.index("--checkpoint") + 1] == "/path with spaces/model.zip"
    assert ns["_RUN_ON_VM_DISK"] and not ns["RUNS_ON_DRIVE"]


def test_drive_launch_and_read_only_view_are_separate(tmp_path, monkeypatch):
    mounts, launches, shown = [], [], []
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(drive=SimpleNamespace(mount=mounts.append)))
    monkeypatch.setattr(marine_training, "ensure_sources", lambda *a, **kw: None)
    monkeypatch.setattr(marine_training, "run_swimming", lambda *a: launches.append(a))
    ns = dict(repo_root=tmp_path, IN_COLAB=True, datetime=datetime, Path=Path, _RUN_ON_VM_DISK=True)
    _launch(ns, MARINE_TRAINING="train")
    assert mounts == ["/content/drive"] and ns["_RUN_ON_VM_DISK"] is True
    assert ns["MARINE_DIR"].is_relative_to("/content/drive/MyDrive/mesozoic-labs/logs/marine")
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "summary.md").write_text("saved screen")
    (reports / "report.png").touch()
    # A fresh runtime can view the results without the swimmer assets, a checkpoint or a new run.
    view = dict(repo_root=tmp_path, IN_COLAB=False, Path=Path)
    _launch(view, MARINE_TRAINING="view", MARINE_VIEW=str(tmp_path))
    monkeypatch.setitem(
        sys.modules,
        "IPython.display",
        SimpleNamespace(Image=lambda filename, width: filename, Markdown=str, display=shown.append),
    )
    exec(code_cell(NOTEBOOK, "# Marine reports only"), view)
    assert shown == ["saved screen", str(reports / "report.png")] and len(launches) == 1


def test_colab_adds_only_missing_marine_assets_to_the_existing_checkout(tmp_path):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True)

    git("init", "-q")
    for path in (
        "notebooks/keep",
        "environments/keep",
        "examples/shared/still_seawater.xml",
        "examples/shared/train_marine.py",
        "examples/nanaimoteuthis_haggarti/model.xml",
        "examples/keuppia_levante/swim.py",
        "examples/keuppia_levante/model.xml",
        "excluded/other",
    ):
        target = tmp_path / path
        target.parent.mkdir(exist_ok=True, parents=True)
        target.touch()
    git("add", ".")
    git("-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "-qm", "fixture")
    git("sparse-checkout", "init", "--cone")
    git("sparse-checkout", "set", "notebooks", "environments")
    marker = tmp_path / "notebooks/keep"
    marker.write_text("local edit")
    with pytest.raises(RuntimeError, match="Missing swimmer files"):
        marine_training.ensure_sources(tmp_path, in_colab=False, species=SPECIES[0])
    for species in SPECIES:
        marine_training.ensure_sources(tmp_path, in_colab=True, species=species)
        assert (tmp_path / "examples" / species / "model.xml").is_file()
        assert (tmp_path / "examples/shared/still_seawater.xml").is_file()
        assert marker.read_text() == "local edit" and (tmp_path / "environments/keep").exists()
        assert not (tmp_path / "excluded/other").exists()
