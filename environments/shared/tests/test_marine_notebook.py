"""Execute the marine notebook controls without installing Colab, IPython or running a long simulation."""

import ast
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from environments.shared.model_id import ModelId
from environments.shared.species_names import model_ids
from environments.shared.stage_manifest import load_stage_manifest
from examples.shared.swimming import BEHAVIORS, SPECIES
from notebooks import marine_training

from .notebook_cells import REPO_ROOT, code_cell, code_cell_sources

NOTEBOOK = REPO_ROOT / "notebooks" / "sb3_training.ipynb"


CONFIG = "# ===== SPECIES SELECTION ====="
LAUNCH = "# Marine training settings and launch"
REPORT = "# Marine reports only"
STORAGE = "# Storage Configuration"


def _run(namespace, marker, **settings):
    source = ast.parse(code_cell(NOTEBOOK, marker))
    for node in source.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in settings:
                node.value = ast.Constant(settings.pop(name))
    assert not settings
    exec(compile(ast.fix_missing_locations(source), str(NOTEBOOK), "exec"), namespace)


def test_shared_form_precedes_launch_and_has_no_second_model_selection():
    sources = code_cell_sources(NOTEBOOK)
    config = code_cell(NOTEBOOK, CONFIG)
    assert [s for s in sources if any(m in s for m in (CONFIG, LAUNCH, REPORT, STORAGE))] == [
        config,
        code_cell(NOTEBOOK, LAUNCH),
        code_cell(NOTEBOOK, REPORT),
        code_cell(NOTEBOOK, STORAGE),
    ]
    params = [line.split()[0] for line in config.splitlines() if "# @param" in line]
    assert params[:3] == ["SPECIES", "EMBODIMENT", "BEHAVIOR"]
    line = next(line for line in config.splitlines() if line.startswith("BEHAVIOR ="))
    choices, _ = json.JSONDecoder().raw_decode(line.split("# @param ")[1])
    assert set(choices) == set(BEHAVIORS)
    for duplicate in ("MARINE_TRAINING", "MARINE_SPECIES", "MARINE_BEHAVIOR", "MARINE_SEED", "MARINE_USE_DRIVE"):
        assert duplicate not in "\n".join(sources)


@pytest.mark.parametrize("model", model_ids(), ids=str)
def test_land_models_keep_their_own_behavior_choices_without_running_a_swimmer(model):
    manifest = load_stage_manifest(model)
    ns = {}
    for behavior in BEHAVIORS:
        selection = dict(SPECIES=model.species, EMBODIMENT=model.embodiment, BEHAVIOR=behavior)
        if behavior not in {node.id for node in manifest.deliverables}:
            with pytest.raises(ValueError, match=behavior):
                _run(ns, CONFIG, **selection)
            assert ns["TRAINING_PATH"] is None
            continue
        _run(ns, CONFIG, **selection)
        assert ns["MODEL_ID"] == model and ns["SPECIES_CFG"] is not None and ns["TRAINING_PATH"] == "land"
        _run(ns, LAUNCH)
        _run(ns, REPORT)
        assert ns["MARINE_DIR"] is None


@pytest.mark.parametrize("species", SPECIES)
@pytest.mark.parametrize(
    "override",
    [
        {"EMBODIMENT": "robot"},
        {"BEHAVIOR": "unknown"},
        {"BEHAVIOR": "follow"},  # Land recipe alias, not a swimmer task.
        {"ALGORITHM": "sac"},
        {"CRITIC_PHASE": True},
    ],
)
def test_failed_reselection_cannot_launch_the_last_model(species, override):
    ns = {}
    _run(ns, CONFIG, SPECIES=species)
    ns["MARINE_DIR"] = Path("/earlier/report")
    with pytest.raises(ValueError):
        _run(ns, CONFIG, SPECIES=species, **override)
    assert ns["MARINE_DIR"] is None
    with pytest.raises(RuntimeError, match="valid model"):
        _run(ns, LAUNCH)
    with pytest.raises(RuntimeError, match="land model"):
        _run(ns, STORAGE)


@pytest.mark.parametrize("species", SPECIES)
@pytest.mark.parametrize("behavior", BEHAVIORS)
def test_launch_maps_all_free_swimming_tasks_and_protects_vm_results(tmp_path, monkeypatch, species, behavior):
    calls = []
    monkeypatch.setattr(marine_training, "ensure_sources", lambda *a, **kw: None)
    monkeypatch.setattr(marine_training, "run_swimming", lambda *a: calls.append(a))
    ns = dict(repo_root=tmp_path, IN_COLAB=True, datetime=datetime, RUNS_ON_DRIVE=True)
    _run(ns, CONFIG)
    _run(ns, CONFIG, SPECIES=species, BEHAVIOR=behavior, USE_GOOGLE_DRIVE=False, SEED=123)
    assert ns["MODEL_ID"] == ModelId(species, "anatomical") and ns["SPECIES_CFG"] is None
    _run(ns, LAUNCH, MARINE_DECISIONS=0, MARINE_CHECKPOINT="/path with spaces/model.zip", MARINE_VIEW="stale")
    [(root, output, args)] = calls
    assert output.parent == root / "logs" / "marine" / species / behavior and root == tmp_path
    assert output == ns["MARINE_DIR"] and args[:3] == [species, "--behavior", behavior]
    assert args[args.index("--timesteps") + 1] == "0" and "--record-forces" in args
    assert args[args.index("--seed") + 1] == "123"
    assert args[args.index("--checkpoint") + 1] == "/path with spaces/model.zip"
    assert ns["_RUN_ON_VM_DISK"] and not ns["RUNS_ON_DRIVE"]
    with pytest.raises(RuntimeError, match="land model"):
        _run(ns, STORAGE)
    assert not list(tmp_path.iterdir())
    _run(ns, CONFIG, SPECIES="triceratops_horridus", EMBODIMENT="robot")
    _run(ns, LAUNCH)
    _run(ns, REPORT)
    assert len(calls) == 1 and ns["MARINE_DIR"] is None and ns["_RUN_ON_VM_DISK"]


def test_drive_launch_and_read_only_view_are_separate(tmp_path, monkeypatch):
    mounts, launches, shown = [], [], []
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(drive=SimpleNamespace(mount=mounts.append)))
    monkeypatch.setattr(marine_training, "ensure_sources", lambda *a, **kw: None)
    monkeypatch.setattr(marine_training, "run_swimming", lambda *a: launches.append(a))
    ns = dict(repo_root=tmp_path, IN_COLAB=True, datetime=datetime, Path=Path, _RUN_ON_VM_DISK=True)
    _run(ns, CONFIG, SPECIES=SPECIES[0])
    _run(ns, LAUNCH)
    assert mounts == ["/content/drive"] and ns["_RUN_ON_VM_DISK"] is True
    assert ns["MARINE_DIR"].is_relative_to("/content/drive/MyDrive/mesozoic-labs/logs/marine")
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "summary.md").write_text("saved screen")
    (reports / "report.png").touch()
    # A fresh runtime can view the results without the swimmer assets, a checkpoint or a new run.
    view = dict(repo_root=tmp_path, IN_COLAB=False, Path=Path)
    _run(view, CONFIG, SPECIES=SPECIES[0])
    _run(view, LAUNCH, MARINE_MODE="view", MARINE_VIEW=str(tmp_path))
    monkeypatch.setitem(
        sys.modules,
        "IPython.display",
        SimpleNamespace(Image=lambda filename, width: filename, Markdown=str, display=shown.append),
    )
    _run(view, REPORT)
    assert shown == ["saved screen", str(reports / "report.png")] and len(launches) == 1


@pytest.mark.parametrize(
    "saved",
    [
        {"species": SPECIES[0], "behavior": "hold"},
        {"species": SPECIES[1], "behavior": "locomote"},
        {"screen_only": True},  # Original untagged fin Hold screen
    ],
)
def test_view_refuses_a_different_model_or_behavior(tmp_path, saved):
    ns = dict(repo_root=tmp_path, IN_COLAB=False, Path=Path)
    _run(ns, CONFIG, SPECIES=SPECIES[1], BEHAVIOR="hold")
    with pytest.raises(ValueError, match="completed run"):
        _run(ns, LAUNCH, MARINE_MODE="view", MARINE_VIEW=str(tmp_path))
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports/summary.md").write_text("saved screen")
    (tmp_path / "screen.json").write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="report is for"):
        _run(ns, LAUNCH, MARINE_MODE="view", MARINE_VIEW=str(tmp_path))
    with pytest.raises(RuntimeError, match="launch cell"):
        _run(ns, REPORT)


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
