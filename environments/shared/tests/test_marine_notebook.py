"""Exercise the shared SB3 notebook cells without a network, Colab or a training run."""

import ast
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from environments.shared import notebook_runtime
from environments.shared.model_id import ModelId
from environments.shared.species_names import model_ids
from environments.shared.stage_manifest import load_stage_manifest
from examples.shared.swimming import BEHAVIORS, SPECIES
from notebooks import marine_training, saved_reports, sb3_training

from .notebook_cells import REPO_ROOT, cell_sources, code_cell, code_cell_sources

NOTEBOOK = REPO_ROOT / "notebooks" / "sb3_training.ipynb"
CONFIG = "ADVANCED ="
SETUP = "TrainingSession("
RUN = "session.run()"
REPORT = "session.report()"
FINISH = "session.finish()"


def _select(ns, **settings):
    """Set the form values in place and execute the real session setup after installation."""
    source = ast.parse(code_cell(NOTEBOOK, CONFIG))
    for node in source.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in settings:
                node.value = ast.parse(repr(settings.pop(name)), mode="eval").body
    assert not settings
    exec(compile(ast.fix_missing_locations(source), str(NOTEBOOK), "exec"), ns)
    assert ns["session"] is None
    setup = code_cell(NOTEBOOK, SETUP)
    exec(setup[setup.index("from notebooks.sb3_training import ") :], ns)
    return ns["session"]


def _run(ns, *markers):
    for marker in markers:
        exec(code_cell(NOTEBOOK, marker), ns)


@pytest.fixture
def notebook(tmp_path, monkeypatch):
    monkeypatch.setattr(sb3_training, "_kernel", sb3_training.Runtime())
    calls = []
    drive = SimpleNamespace(mount=calls.append, flush_and_unmount=lambda: calls.append("flush"))
    runtime = SimpleNamespace(unassign=lambda: calls.append("disconnect"))
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(drive=drive, runtime=runtime))
    monkeypatch.setattr(notebook_runtime, "time", SimpleNamespace(sleep=lambda seconds: None))
    monkeypatch.setattr(marine_training, "ensure_sources", lambda *args, **kwargs: None)
    monkeypatch.setattr(marine_training, "run_swimming", lambda *args: calls.append(args))
    return dict(repo_root=tmp_path, IN_COLAB=True, REPO_REF="main"), calls


def test_one_form_and_workflow_for_every_model():
    assert code_cell_sources(NOTEBOOK) == [
        code_cell(NOTEBOOK, marker) for marker in (CONFIG, SETUP, RUN, REPORT, FINISH)
    ]
    assert all(code.startswith("# @title ") for code in code_cell_sources(NOTEBOOK))
    cells = "\n".join(cell_sources(NOTEBOOK)).lower()
    assert "marine" not in cells and "land training" not in cells
    config = code_cell(NOTEBOOK, CONFIG)
    params = [line.split()[0] for line in config.splitlines() if "# @param" in line]
    assert params[:3] == ["SPECIES", "EMBODIMENT", "BEHAVIOR"]

    def choices(name):
        line = next(line for line in config.splitlines() if line.startswith(f"{name} ="))
        return json.JSONDecoder().raw_decode(line.split("# @param ")[1])[0]

    assert set(choices("SPECIES")) == set(SPECIES) | {model.species for model in model_ids()}
    assert set(choices("EMBODIMENT")) == {model.embodiment for model in model_ids()}
    assert set(choices("BEHAVIOR")) == set(BEHAVIORS)


@pytest.mark.parametrize("model", model_ids(), ids=str)
def test_models_keep_their_own_behavior_choices(notebook, model):
    ns, calls = notebook
    manifest = load_stage_manifest(model)
    for behavior in BEHAVIORS:
        selection = dict(SPECIES=model.species, EMBODIMENT=model.embodiment, BEHAVIOR=behavior)
        if behavior not in manifest.recipe_labels:
            with pytest.raises(ValueError, match=behavior):
                _select(ns, **selection)
            continue
        session = _select(ns, **selection)
        assert session.model_id == model and session.species_config is not None
    assert not calls


@pytest.mark.parametrize("species", SPECIES)
@pytest.mark.parametrize(
    "override",
    [{"EMBODIMENT": "robot"}, {"BEHAVIOR": "unknown"}, {"ALGORITHM": "sac"}, {"ADVANCED": {"critic_phase": True}}],
)
def test_failed_reselection_cannot_launch_the_last_model(notebook, species, override):
    ns, calls = notebook
    _select(ns, SPECIES=species, USE_GOOGLE_DRIVE=False)
    _run(ns, RUN)
    assert ns["session"].run_dir is not None
    with pytest.raises(ValueError):
        _select(ns, SPECIES=species, **override)
    assert ns["session"].run_dir is None
    with pytest.raises(RuntimeError):
        _run(ns, RUN)
    with pytest.raises(RuntimeError):
        _run(ns, REPORT)
    assert len(calls) == 1


@pytest.mark.parametrize("species", SPECIES)
@pytest.mark.parametrize("behavior", BEHAVIORS)
def test_launch_maps_all_free_swimming_tasks_and_protects_vm_results(notebook, species, behavior):
    ns, calls = notebook
    session = _select(
        ns,
        SPECIES=species,
        BEHAVIOR=behavior,
        USE_GOOGLE_DRIVE=False,
        SEED=123,
        ADVANCED={"decisions": 0, "checkpoint": "/path with spaces/model.zip"},
    )
    assert session.model_id == ModelId(species, "anatomical") and session.species_config is None
    _run(ns, RUN)
    [(root, output, args)] = calls
    assert output.parent == root / "logs" / "marine" / species / behavior and root == ns["repo_root"]
    assert output == session.run_dir and args[:3] == [species, "--behavior", behavior]
    assert args[args.index("--timesteps") + 1] == "0" and "--record-forces" in args
    assert args[args.index("--seed") + 1] == "123"
    assert args[args.index("--checkpoint") + 1] == "/path with spaces/model.zip"
    assert session.runtime.vm_disk
    assert not list(root.iterdir())


def _save_screen(root, species, behavior):
    reports = root / "reports"
    reports.mkdir(parents=True)
    (reports / "summary.md").write_text("saved screen")
    (reports / "report.png").touch()
    (root / "screen.json").write_text(json.dumps({"species": species, "behavior": behavior}))


def test_view_rechecks_identity_without_launch_or_disconnect(notebook, monkeypatch):
    ns, calls = notebook
    root = ns["repo_root"]
    _save_screen(root, SPECIES[0], "hold")
    shown = []
    display = SimpleNamespace(
        display=lambda value, **kwargs: shown.append(value), Image=lambda filename, width: filename
    )
    monkeypatch.setitem(sys.modules, "IPython.display", display)
    selection = dict(MODE="view", REPORT_DIR=str(root), USE_GOOGLE_DRIVE=False)
    _select(ns, SPECIES=SPECIES[0], **selection)
    _run(ns, RUN, REPORT, FINISH)
    assert shown == [{"text/markdown": "saved screen"}, str(root / "reports" / "report.png")]
    _select(ns, SPECIES=SPECIES[1], **selection)
    with pytest.raises(ValueError, match="report is for"):
        _run(ns, RUN)
    with pytest.raises(RuntimeError):
        _run(ns, REPORT)
    assert not calls and len(shown) == 2


@pytest.mark.parametrize("auto", [False, True])
def test_drive_disconnect_only_after_reporting(notebook, monkeypatch, auto):
    ns, calls = notebook
    monkeypatch.setattr(saved_reports, "display_report", lambda *args: calls.append("report"))
    session = _select(ns, SPECIES=SPECIES[1], AUTO_DISCONNECT=auto)
    _run(ns, RUN)
    assert calls[0] == "/content/drive" and len(calls) == 2
    assert session.run_dir.is_relative_to("/content/drive/MyDrive/mesozoic-labs/logs/marine")
    with pytest.raises(RuntimeError, match="Review results"):
        _run(ns, FINISH)
    _run(ns, REPORT, FINISH, FINISH)
    assert calls[2:] == (["report", "flush", "disconnect"] if auto else ["report"])


def test_drive_mount_failure_cannot_silently_train_on_the_vm(notebook, monkeypatch):
    ns, calls = notebook
    session = _select(ns, SPECIES=SPECIES[1])

    def fail_mount(path):
        raise OSError("Drive unavailable")

    monkeypatch.setattr(sys.modules["google.colab"].drive, "mount", fail_mount)
    with pytest.raises(OSError, match="Drive unavailable"):
        _run(ns, RUN)
    assert session.run_dir is None and not calls and not list(ns["repo_root"].iterdir())


def test_failed_rerun_invalidates_the_previous_report(notebook, monkeypatch):
    ns, calls = notebook
    monkeypatch.setattr(saved_reports, "display_report", lambda *args: calls.append("report"))
    session = _select(ns, SPECIES=SPECIES[0])
    _run(ns, RUN, REPORT)

    def fail(*args):
        raise RuntimeError("trainer failed")

    monkeypatch.setattr(marine_training, "run_swimming", fail)
    with pytest.raises(RuntimeError, match="trainer failed"):
        _run(ns, RUN)
    assert session.run_dir is None
    with pytest.raises(RuntimeError, match="Review results"):
        _run(ns, FINISH)
    with pytest.raises(RuntimeError, match="Run the selected task"):
        _run(ns, REPORT)
    assert calls.count("report") == 1 and "disconnect" not in calls


def test_switching_to_robot_curriculum_keeps_earlier_local_results(notebook, monkeypatch):
    from notebooks.curriculum import Curriculum

    ns, calls = notebook
    monkeypatch.setattr(saved_reports, "display_report", lambda *args: calls.append("report"))
    _select(ns, SPECIES=SPECIES[0], USE_GOOGLE_DRIVE=False)
    _run(ns, RUN, REPORT, FINISH)

    def train(curriculum):
        calls.append(curriculum.model_id)
        assert curriculum.config.use_google_drive
        return curriculum.repo_root / "robot"

    monkeypatch.setattr(Curriculum, "train", train)
    monkeypatch.setattr(Curriculum, "report", lambda self: calls.append("robot report"))
    session = _select(ns, SPECIES="triceratops_horridus", EMBODIMENT="robot")
    assert session.run_dir is None
    _run(ns, RUN, REPORT, FINISH)
    assert session.runtime.vm_disk and session.run_dir == ns["repo_root"] / "robot"
    assert calls[1:] == ["report", ModelId("triceratops_horridus", "robot"), "robot report"]
    assert "disconnect" not in calls and "flush" not in calls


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


@pytest.mark.parametrize("report_error", [False, True])
def test_run_all_orders_the_curriculum_and_only_disconnects_after_bundle_verification(
    notebook, monkeypatch, report_error
):
    """Run the default cells and both dispatch methods, substituting only the expensive stages."""
    from notebooks.curriculum import Curriculum

    ns, calls = notebook

    def open_run(driver):
        calls.append("storage")
        driver.run_dir = driver.repo_root / "run"

    monkeypatch.setattr(Curriculum, "open_run", open_run)
    stages = [
        "resolve",
        "preflight",
        "baseline",
        "prepare_trainer",
        "prepare_plots",
        "train_chain",
        "evaluate_target",
        "show_plots",
        "show_videos",
        "verify_bundle",
    ]

    def record(step):
        def execute(driver):
            calls.append(step)
            if step == "verify_bundle" and report_error:
                raise RuntimeError("bundle incomplete")

        return execute

    for stage in stages:
        monkeypatch.setattr(Curriculum, stage, record(stage))
    _select(ns)
    if report_error:
        with pytest.raises(RuntimeError, match="bundle incomplete"):
            _run(ns, RUN, REPORT, FINISH)
        with pytest.raises(RuntimeError, match="Review results"):
            _run(ns, FINISH)
        assert calls == ["storage", *stages]
    else:
        _run(ns, RUN, REPORT, FINISH)
        assert calls == ["storage", *stages, "flush", "disconnect"]
