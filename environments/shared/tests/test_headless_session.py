"""A terminal session saves and verifies the same evidence without a notebook display."""

import sys

import pytest

from environments.shared import plant_contract, reporting, result_bundle
from environments.shared.reporting import stage_layout
from environments.shared.run_layout import RunLayout
from notebook_support.sb3 import curriculum
from notebook_support.sb3.session import Runtime, TrainingConfig, TrainingSession

from .test_publish_cell import (
    FIXTURE_PROTOCOL,
    VELOCIRAPTOR_MONGOLIENSIS,
    _initialize_run,
    _judged_run,
    _plant,
    _run_dir,
)


@pytest.fixture
def headless(tmp_path, monkeypatch):
    def no_display(*args):
        pytest.fail("A headless session tried to open a display")

    monkeypatch.setitem(sys.modules, "IPython.display", None)
    monkeypatch.setattr(curriculum, "display_stage_videos", no_display)
    monkeypatch.setattr(curriculum.Curriculum, "prepare_plots", no_display)
    session = TrainingSession(tmp_path, display_inline=False)
    session.runtime = Runtime()
    return session


def test_view_prints_the_recorded_summary_and_paths_without_ipython(tmp_path, capsys, headless):
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports/summary.md").write_text("# Saved results")
    (tmp_path / "screen.json").write_text('{"species": "keuppia_levante", "behavior": "hold"}')
    chart = tmp_path / "reports/report.png"
    chart.touch()
    headless.configure(
        TrainingConfig(species="keuppia_levante", embodiment="anatomical", mode="view", report_dir=str(tmp_path))
    )
    headless.run()
    headless.report()
    output = capsys.readouterr().out
    assert "# Saved results" in output and str(chart) in output and "Verified saved results" in output


@pytest.mark.usefixtures("stable_provenance")
@pytest.mark.parametrize(("mode", "passed"), [("train", True), ("train", False), ("manual", False), ("publish", True)])
def test_headless_publication(tmp_path, monkeypatch, capsys, headless, mode, passed):
    """Use fixture checkpoints and evaluations. Keep the real chain, publication and verification."""
    model = VELOCIRAPTOR_MONGOLIENSIS
    run = _run_dir(tmp_path, model)
    if mode == "publish":
        _initialize_run(run, model)
        _judged_run(run, model, (1,))
    initialize = result_bundle.initialize_result_bundle
    save = reporting.save_result_bundle
    prepare = curriculum.Curriculum.prepare_trainer

    def train_stage(*, stage, **kwargs):
        assert mode != "publish"
        _judged_run(run, model, (stage,), failed=() if passed else (stage,))
        folder = RunLayout(run).stages_dir / "01_hold"
        verdict = result_bundle.read_gate_verdict(folder)
        result = verdict["stage_result"]
        result["gate_failures"] = verdict["failures"]
        return None, result["model_path"], None, folder, result["vecnorm_path"], result

    def prepare_trainer(driver):
        prepare(driver)
        driver.train_stage = train_stage

    def artifacts(*, stage_dir, stage_results, **kwargs):
        (stage_layout.figures_dir(stage_dir, create=True) / "training_curves.png").touch()
        (stage_layout.replays_dir(stage_dir, create=True) / "selected.mp4").touch()
        return stage_results

    monkeypatch.setattr(plant_contract, "current_plant_identity", _plant)
    monkeypatch.setattr(
        result_bundle, "initialize_result_bundle", lambda path, **kw: initialize(path, **{**kw, **FIXTURE_PROTOCOL})
    )
    monkeypatch.setattr(reporting, "save_result_bundle", lambda rows, **kw: save(rows, **{**kw, **FIXTURE_PROTOCOL}))
    monkeypatch.setattr(curriculum.Curriculum, "preflight", lambda driver: {})
    monkeypatch.setattr(curriculum.Curriculum, "baseline", lambda driver: {})
    monkeypatch.setattr(curriculum.Curriculum, "prepare_trainer", prepare_trainer)
    monkeypatch.setattr(curriculum, "generate_stage_artifacts", artifacts)
    monkeypatch.setattr(curriculum, "evaluate", lambda **kw: {"episodes": kw["n_episodes"]})
    headless.configure(TrainingConfig(**model.record(), mode=mode, run_id=run.name, trunk_from=""))
    if mode == "train" and not passed:
        with pytest.raises(RuntimeError, match="failed its curriculum gate"):
            headless.run()
    else:
        headless.run()
        headless.report(n_episodes=7)
    assert (run / "reports/summary.md").is_file()
    assert (run / "reports/index.json").is_file()
    report = result_bundle.validate_result_bundle(run, require_complete=passed)
    assert report["manifest_status"] == ("complete" if passed else "failed")
    if mode == "train" and passed:
        output = capsys.readouterr().out
        assert "7 episodes" in output and "Result bundle verified" in output
        assert str(run / "reports/01_hold/figures/training_curves.png") in output
        assert str(run / "reports/01_hold/replays/selected.mp4") in output
