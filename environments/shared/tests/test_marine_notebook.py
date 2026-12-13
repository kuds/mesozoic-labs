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
SETUP = "setup(repo_root, in_colab=IN_COLAB)"
CONFIRM = "session.configure_form("
OPEN = "session.open_run()"
TRAIN = "session.train()"
REPORT = "session.evaluate()"
FINISH = "session.finish()"


def _exec_cell(ns, source, settings):
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in settings:
                node.value = ast.parse(repr(settings.pop(name)), mode="eval").body
    exec(compile(ast.fix_missing_locations(tree), str(NOTEBOOK), "exec"), ns)


def _select(ns, **settings):
    """Use every configuration form, leaving the checkout and installation to the fixture."""
    for source in code_cell_sources(NOTEBOOK)[1:]:
        _exec_cell(ns, source, settings)
        if CONFIRM in source:
            break
        assert ns["session"] is None
    assert not settings
    return ns["session"]


def _run(ns, *markers, **settings):
    """Execute individual actions or a complete section in real notebook order."""
    sources = code_cell_sources(NOTEBOOK)
    for marker in markers:
        if marker in (OPEN, REPORT):
            start = sources.index(code_cell(NOTEBOOK, marker))
            end = sources.index(code_cell(NOTEBOOK, REPORT if marker == OPEN else FINISH))
            for source in sources[start:end]:
                _exec_cell(ns, source, settings)
        else:
            _exec_cell(ns, code_cell(NOTEBOOK, marker), settings)
    assert not settings


def _stub_saved_report(monkeypatch, calls):
    for step in ("display_summary", "display_plots", "display_replays", "validate_report"):
        monkeypatch.setattr(saved_reports, step, lambda *args, step=step: calls.append(step))


@pytest.fixture
def notebook(tmp_path, monkeypatch):
    monkeypatch.setattr(sb3_training, "_kernel", sb3_training.Runtime())
    calls = []
    drive = SimpleNamespace(mount=calls.append, flush_and_unmount=lambda: calls.append("flush"))
    runtime = SimpleNamespace(unassign=lambda: calls.append("disconnect"))
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(drive=drive, runtime=runtime))
    monkeypatch.setattr(notebook_runtime, "time", SimpleNamespace(sleep=lambda seconds: None))
    monkeypatch.setattr(marine_training, "ensure_sources", lambda *args, **kwargs: None)
    monkeypatch.setattr(marine_training, "preflight", lambda *args, **kwargs: None)
    monkeypatch.setattr(marine_training, "baseline", lambda *args, **kwargs: None)
    monkeypatch.setattr(marine_training, "run_swimming", lambda *args: calls.append(args))
    return dict(repo_root=tmp_path, IN_COLAB=True, REPO_REF="main"), calls


def test_one_form_and_workflow_for_every_model():
    import re

    sources = code_cell_sources(NOTEBOOK)
    assert sources[0] == code_cell(NOTEBOOK, SETUP)
    assert all(code.startswith("# @title ") for code in sources)
    text = "\n".join(cell_sources(NOTEBOOK))
    assert re.findall(r"^## (\d+)\.", text, re.MULTILINE) == list("123456789")
    assert not re.search(r"marine|swim|land.training|TRAINING_PATH", text, re.IGNORECASE)
    for source in sources[1:]:
        assert not any(
            isinstance(node, (ast.If, ast.For, ast.While, ast.IfExp)) for node in ast.walk(ast.parse(source))
        )
        if CONFIG not in source:
            assert all(species not in source for species in SPECIES)
    assert [s.splitlines()[-1] for s in sources[-5:]] == [
        "session.evaluate()",
        "session.show_plots()",
        "session.show_replays()",
        "session.verify()",
        FINISH,
    ]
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
    _run(ns, OPEN)
    assert ns["session"].run_dir is not None
    with pytest.raises(ValueError):
        _select(ns, SPECIES=species, **override)
    assert ns["session"].run_dir is None
    with pytest.raises(RuntimeError):
        _run(ns, OPEN)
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
    _run(ns, OPEN)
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
    _run(ns, OPEN, REPORT, FINISH)
    assert shown == [{"text/markdown": "saved screen"}, str(root / "reports" / "report.png")]
    _select(ns, SPECIES=SPECIES[1], **selection)
    with pytest.raises(ValueError, match="report is for"):
        _run(ns, OPEN)
    with pytest.raises(RuntimeError):
        _run(ns, REPORT)
    assert not calls and len(shown) == 2


@pytest.mark.parametrize("auto", [False, True])
def test_drive_disconnect_only_after_reporting(notebook, monkeypatch, auto):
    ns, calls = notebook
    _stub_saved_report(monkeypatch, calls)
    session = _select(ns, SPECIES=SPECIES[1], AUTO_DISCONNECT=auto)
    _run(ns, OPEN)
    assert calls[0] == "/content/drive" and len(calls) == 2
    assert session.run_dir.is_relative_to("/content/drive/MyDrive/mesozoic-labs/logs/marine")
    with pytest.raises(RuntimeError, match="Review results"):
        _run(ns, FINISH)
    _run(ns, REPORT, FINISH, FINISH)
    assert calls[2:] == ["display_summary", "display_plots", "display_replays", "validate_report"] + (
        ["flush", "disconnect"] if auto else []
    )


def test_drive_mount_failure_cannot_silently_train_on_the_vm(notebook, monkeypatch):
    ns, calls = notebook
    session = _select(ns, SPECIES=SPECIES[1])

    def fail_mount(path):
        raise OSError("Drive unavailable")

    monkeypatch.setattr(sys.modules["google.colab"].drive, "mount", fail_mount)
    with pytest.raises(OSError, match="Drive unavailable"):
        _run(ns, OPEN)
    assert session.run_dir is None and not calls and not list(ns["repo_root"].iterdir())


def test_failed_rerun_invalidates_the_previous_report(notebook, monkeypatch):
    ns, calls = notebook
    _stub_saved_report(monkeypatch, calls)
    session = _select(ns, SPECIES=SPECIES[0])
    _run(ns, OPEN, REPORT)

    def fail(*args):
        raise RuntimeError("trainer failed")

    monkeypatch.setattr(marine_training, "run_swimming", fail)
    with pytest.raises(RuntimeError, match="trainer failed"):
        _run(ns, OPEN)
    assert session.run_dir is None
    with pytest.raises(RuntimeError, match="Review results"):
        _run(ns, FINISH)
    with pytest.raises(RuntimeError, match="Run the selected task"):
        _run(ns, REPORT)
    assert calls.count("display_summary") == 1 and "disconnect" not in calls


def test_switching_to_robot_curriculum_keeps_earlier_local_results(notebook, monkeypatch):
    from notebooks.curriculum import Curriculum

    ns, calls = notebook
    _stub_saved_report(monkeypatch, calls)
    _select(ns, SPECIES=SPECIES[0], USE_GOOGLE_DRIVE=False)
    _run(ns, OPEN, REPORT, FINISH)

    def open_run(curriculum):
        calls.append(curriculum.model_id)
        assert curriculum.config.use_google_drive
        curriculum.run_dir = curriculum.repo_root / "robot"

    monkeypatch.setattr(Curriculum, "open_run", open_run)
    for step in (
        "resolve",
        "preflight",
        "baseline",
        "prepare_trainer",
        "prepare_plots",
        "train_chain",
        "evaluate_target",
        "show_plots",
        "show_videos",
    ):
        monkeypatch.setattr(Curriculum, step, lambda driver: None)
    monkeypatch.setattr(Curriculum, "verify_bundle", lambda driver: calls.append("robot report"))
    session = _select(ns, SPECIES="triceratops_horridus", EMBODIMENT="robot")
    assert session.run_dir is None
    _run(ns, OPEN, REPORT, FINISH)
    assert session.runtime.vm_disk and session.run_dir == ns["repo_root"] / "robot"
    assert calls[1:] == [
        "display_summary",
        "display_plots",
        "display_replays",
        "validate_report",
        ModelId("triceratops_horridus", "robot"),
        "robot report",
    ]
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
            _run(ns, OPEN, REPORT, FINISH)
        with pytest.raises(RuntimeError, match="Review results"):
            _run(ns, FINISH)
        assert calls == ["storage", *stages]
    else:
        _run(ns, OPEN, REPORT, FINISH)
        assert calls == ["storage", *stages, "flush", "disconnect"]


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("preflight", ["open_run", "resolve", "preflight", "baseline"]),
        ("repair", ["open_run", "resolve", "prepare_trainer", "repair"]),
        ("publish", ["open_run", "resolve", "prepare_trainer", "publish"]),
        ("manual", ["open_run", "resolve", "preflight", "baseline", "prepare_trainer", "manual"]),
        (
            "resume",
            [
                "open_run",
                "resolve",
                "preflight",
                "baseline",
                "prepare_trainer",
                "prepare_plots",
                "resume",
                "train_chain",
                "evaluate_target",
                "show_plots",
                "show_videos",
                "verify_bundle",
                "flush",
                "disconnect",
            ],
        ),
    ],
)
def test_all_sections_respect_selected_mode(notebook, monkeypatch, mode, expected):
    """Run all action cells in order with the form values an operator would select."""
    from notebooks.curriculum import Curriculum

    ns, calls = notebook
    captured = {}

    def record(name):
        def step(driver):
            driver.run_dir = ns["repo_root"] / "selected"
            calls.append(name)
            captured[name] = driver.config

        return step

    for method in (
        "open_run",
        "resolve",
        "preflight",
        "baseline",
        "prepare_trainer",
        "prepare_plots",
        "resume",
        "train_chain",
        "repair",
        "publish",
        "manual",
        "evaluate_target",
        "show_plots",
        "show_videos",
        "verify_bundle",
    ):
        monkeypatch.setattr(Curriculum, method, record(method))
    _select(ns, MODE=mode, RUN_ID="selected", BEHAVIOR="locomote", N_ENVS=2, RUN_KIND="screen")
    _run(
        ns,
        OPEN,
        REPORT,
        FINISH,
        RESUME_STAGE="1",
        MANUAL_NODE="hold",
        MANUAL_TIMESTEPS=128,
        MANUAL_LOAD_PATH="model",
        MANUAL_VECNORM_PATH="norm.pkl",
        MANUAL_LOAD_MODE="resume_same_stage",
    )
    assert calls == expected
    assert captured["resolve"].n_envs == 2 and captured["resolve"].run_kind == "screen"
    if mode == "resume":
        assert captured["resume"].resume_stage == 1
    if mode == "manual":
        config = captured["manual"]
        assert (config.manual_node, config.manual_timesteps) == ("hold", 128)
        assert (config.manual_load_path, config.manual_vecnorm_path) == ("model", "norm.pkl")
        assert config.manual_load_mode == "resume_same_stage"


@pytest.mark.parametrize("mode", ["repair", "publish", "resume"])
def test_existing_run_actions_never_create_a_missing_run(notebook, mode):
    ns, calls = notebook
    ns["IN_COLAB"] = False
    _select(ns, MODE=mode, RUN_ID="mistyped", USE_GOOGLE_DRIVE=False)
    with pytest.raises(ValueError, match="existing RUN_ID"):
        _run(ns, OPEN)
    assert not calls and not list(ns["repo_root"].iterdir())


def test_checkpoint_resume_and_independent_report_cells(notebook, monkeypatch):
    ns, calls = notebook
    _stub_saved_report(monkeypatch, calls)
    _select(
        ns,
        SPECIES=SPECIES[1],
        MODE="resume",
        CHECKPOINT="/saved/policy.zip",
        DECISIONS=2048,
        EVAL_SEEDS="100 101",
        WORKERS=1,
        RECORD_FORCES=False,
        USE_GOOGLE_DRIVE=False,
    )
    with pytest.raises(RuntimeError, match="preceding sections"):
        _run(ns, TRAIN)
    _run(ns, OPEN)
    assert len(calls) == 1
    _, _, args = calls[0]
    assert args[args.index("--timesteps") + 1] == "2048"
    assert args[args.index("--checkpoint") + 1] == "/saved/policy.zip"
    assert "--record-forces" not in args
    with pytest.raises(RuntimeError, match="preceding sections"):
        _run(ns, TRAIN)
    _run(ns, "session.show_replays()", "session.show_plots()", "session.show_plots()", "session.verify()", FINISH)
    assert calls[1:] == ["display_replays", "display_plots", "display_plots", "validate_report"]


def test_preflight_never_launches_trainer_or_disconnects(notebook, monkeypatch):
    ns, calls = notebook
    monkeypatch.setattr(marine_training, "preflight", lambda root, config, **kw: calls.append("checked"))
    monkeypatch.setattr(marine_training, "baseline", lambda config: calls.append("baseline"))
    _select(ns, MODE="preflight", SPECIES=SPECIES[1])
    _run(ns, OPEN, REPORT, FINISH)
    assert calls == ["/content/drive", "checked", "baseline"]


def test_advanced_settings_cannot_override_the_selected_action_or_drive(notebook):
    ns, calls = notebook
    for override in ({"mode": "train"}, {"use_google_drive": False}, {"auto_disconnect": True}):
        with pytest.raises(ValueError, match="basic settings"):
            _select(ns, MODE="view", REPORT_DIR="/saved", ADVANCED=override)
        with pytest.raises(RuntimeError, match="Configure a valid"):
            _run(ns, OPEN)
    assert not calls
