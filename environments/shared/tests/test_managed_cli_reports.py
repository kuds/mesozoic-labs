"""Exercise the managed CLI on the same saved hold run the notebook opens."""

import sys
from pathlib import Path

import pytest

from environments.shared import plant_contract, train
from environments.shared.constants import PUBLICATION_SEED_START
from environments.shared.reporting import stage_artifacts
from environments.shared.result_bundle import validate_result_bundle
from environments.shared.run_layout import FINAL_EVIDENCE_CSV, SELECTED_EVIDENCE_CSV, RunLayout, stage_file
from notebook_support.sb3 import cli
from notebook_support.sb3.session import Runtime, TrainingConfig, TrainingSession

from .result_bundle_helpers import VELOCIRAPTOR_MONGOLIENSIS as MODEL
from .result_bundle_helpers import _rewrite_csv_column
from .test_publish_cell import _files, _initialize_run, _judged_run, _namespace, _plant, _publish, _run_dir


@pytest.fixture(autouse=True)
def _local_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "REPOSITORY_ROOT", tmp_path)


@pytest.fixture
def saved_hold(tmp_path: Path, stable_provenance) -> Path:
    run = _run_dir(tmp_path, MODEL)
    _initialize_run(run, MODEL)
    configs = _judged_run(run, MODEL, (1,))
    _publish(_namespace(run, MODEL, "hold", configs))
    return run


def _run(monkeypatch: pytest.MonkeyPatch, mode: str, *options: str, species: str = MODEL.species) -> None:
    args = ["--species", species, "--embodiment", MODEL.embodiment]
    args += ["run", "--mode", mode, "--behavior", "hold", *options]
    monkeypatch.setattr(sys, "argv", ["environments.shared.train", *args])
    train._main()


def test_publish_seals_an_interrupted_notebook_run_without_changing_stage_files(
    tmp_path, stable_provenance, monkeypatch
):
    # Use the synthetic plant and three-episode panel from the notebook's judged-run fixture.
    monkeypatch.setattr(plant_contract, "current_plant_identity", _plant)
    monkeypatch.setattr(stage_artifacts, "EVALUATION_PANEL_EPISODES", 3)
    run = _run_dir(tmp_path, MODEL)
    session = TrainingSession(tmp_path, display_inline=False)
    session.runtime = Runtime()
    session.configure(TrainingConfig(**MODEL.record(), behavior="hold", run_id=run.name))
    assert session.open_run() == run
    _judged_run(run, MODEL, (1,))
    layout = RunLayout(run)
    # Align the fixture's evaluation seed with the notebook's publication seed.
    for name in (SELECTED_EVIDENCE_CSV, FINAL_EVIDENCE_CSV):
        path = stage_file(layout.stages_dir / "01_hold", name)
        _rewrite_csv_column(path, field="evaluation_seed", value=str(PUBLICATION_SEED_START))
    before = _files(layout.stages_dir)
    assert not layout.manifest_path.exists()

    _run(monkeypatch, "publish", "--run-id", run.name)

    assert validate_result_bundle(run, require_complete=True)["status"] == "canonical-valid"
    assert layout.summary_path.is_file()
    assert _files(layout.stages_dir) == before


def test_view_prints_the_notebook_summary_and_media_without_writing(saved_hold, tmp_path, monkeypatch, capsys):
    layout = RunLayout(saved_hold)
    reports = layout.stage_reports(layout.stages_dir / "01_hold")
    plot = reports / "figures" / "training_curves.png"
    replay = reports / "replays" / "stage1_best.mp4"
    for path in (plot, replay):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"terminal view only needs the path")
    before = _files(tmp_path)

    session = TrainingSession(tmp_path, display_inline=False)
    session.configure(TrainingConfig(**MODEL.record(), mode="view", behavior="hold", report_dir=str(saved_hold)))
    session.run()
    session.report()
    expected = capsys.readouterr().out
    assert layout.summary_path.read_text(encoding="utf-8") in expected
    assert str(plot) in expected and str(replay) in expected
    assert f"Verified saved results: {saved_hold}" in expected

    _run(monkeypatch, "view", "--report-dir", str(saved_hold))

    assert capsys.readouterr().out == expected
    assert _files(tmp_path) == before


def test_view_refuses_a_run_from_another_model(saved_hold, tmp_path, monkeypatch, capsys):
    before = _files(tmp_path)
    with pytest.raises(SystemExit) as error:
        _run(monkeypatch, "view", "--report-dir", str(saved_hold), species="tyrannosaurus_rex")
    assert error.value.code == 2
    assert "provenance.json does not identify tyrannosaurus_rex/anatomical" in capsys.readouterr().err
    assert _files(tmp_path) == before


@pytest.mark.parametrize("relative", [False, True])
def test_view_requires_an_existing_absolute_directory(tmp_path, monkeypatch, capsys, relative):
    monkeypatch.chdir(tmp_path)
    path = Path(".") if relative else tmp_path / "missing"
    with pytest.raises(SystemExit) as error:
        _run(monkeypatch, "view", "--report-dir", str(path))
    assert error.value.code == 2
    expected = "absolute path" if relative else "existing absolute run directory"
    assert expected in capsys.readouterr().err
    assert not any(tmp_path.iterdir())
