"""Interactive evaluation returns the exact live or recorded measurements shown in section 8."""

import json
from unittest.mock import Mock

import pytest

from environments.shared.evaluation import DEFAULT_EVAL_SEED
from environments.shared.model_id import ModelId
from environments.shared.stage_manifest import load_stage_manifest
from notebook_support.sb3 import curriculum, saved_reports
from notebook_support.sb3.session import TrainingConfig, TrainingSession

ROBOT = ModelId("compsognathus_longipes", "robot")


@pytest.mark.parametrize("count", [3, 30])
def test_live_diagnostic_uses_the_certified_target_and_preserves_its_metrics(tmp_path, monkeypatch, count):
    session = TrainingSession(tmp_path)
    session.configure(TrainingConfig(species=ROBOT.species, embodiment=ROBOT.embodiment, behavior="locomote"))
    runner = curriculum.Curriculum(session)
    runner.target_node = load_stage_manifest(ROBOT).resolve_behavior("locomote")
    runner.node_handoff = {"hold": {"model": "wrong"}}
    runner.stage_configs = {}
    evaluate = Mock(return_value={"mean_total_reward": 5, "termination_counts": {"fallen": 1}})
    monkeypatch.setattr(curriculum, "evaluate", evaluate)
    with pytest.raises(RuntimeError, match="not certified"):
        runner.evaluate_target()
    runner.node_handoff["locomote"] = {"model": "selected"}
    for bad in (False, 0, -2, 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            runner.evaluate_target(n_episodes=bad)
    evaluate.assert_not_called()

    result = runner.evaluate_target(n_episodes=count) if count != 30 else runner.evaluate_target()
    evaluate.assert_called_once_with(
        species_cfg=runner.species_cfg,
        stage_configs=runner.stage_configs,
        stage=runner.target_node.reference,
        model_path="selected.zip",
        algorithm="ppo",
        render=False,
        n_episodes=count,
        seed=DEFAULT_EVAL_SEED,
    )
    assert result == {
        "source": "live",
        "checkpoint": "selected.zip",
        "seed": DEFAULT_EVAL_SEED,
        "n_episodes": count,
        "metrics": evaluate.return_value,
    }


def test_recorded_screen_uses_selected_instead_of_last_checkpoint(tmp_path, monkeypatch):
    model = ModelId("keuppia_levante", "anatomical")
    selection = {**model.record(), "behavior": "locomote"}
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "summary.md").write_text("Observed policy")
    selected = {"checkpoint": "previous.zip", "trials": 2, "passed_both": 2}
    summary = reports / "summary.json"
    summary.write_text(json.dumps({**selection, "selected": selected}))
    screen = tmp_path / "screen.json"
    screen.write_text(json.dumps({**selection, "checkpoint": "last.zip", "policy": {"trials": 2, "passed_both": 0}}))
    display = Mock()
    monkeypatch.setattr(saved_reports, "_show_summary", display)
    result = saved_reports.display_summary(tmp_path, model, "locomote")
    display.assert_called_once_with(reports / "summary.md", display_inline=True)
    assert result["source"] == "recorded" and result["checkpoint"] == "previous.zip"
    assert result["n_episodes"] is None and result["metrics"] == selected

    # A copied screen without the full report still carries its own measurements.
    summary.unlink()
    result = saved_reports.display_summary(tmp_path, model, "locomote")
    assert result["checkpoint"] == "last.zip" and result["metrics"]["passed_both"] == 0


def test_partial_run_does_not_report_its_certified_parent_as_the_target(tmp_path, capsys):
    (tmp_path / "training_summary.txt").write_text("Run summary")
    provenance = {
        **ROBOT.record(),
        "target_deliverable": "2",
        "run_id": "experiment",
        "primary_deliverable": "1",
        "selected_model_path": "01_hold/models/hold.zip",
        "selected_checkpoints": {"2": {"model_path": "02_locomote/models/selected.zip"}},
        "evaluation_episodes": 30,
        "seed_roles": {"publication_evaluation": 3042},
    }
    (tmp_path / "provenance.json").write_text(json.dumps(provenance))
    summary = tmp_path / "summary.json"
    metrics = {"stage_passed": False, "selected_model_reward": 18.5}
    contents = {**ROBOT.record(), "run_id": "experiment", "stages": {"1": {"stage_passed": True}, "2": metrics}}
    summary.write_text(json.dumps(contents))
    result = saved_reports.display_summary(tmp_path, ROBOT, "locomote")
    assert "Run summary" in capsys.readouterr().out
    assert result == {
        "source": "recorded",
        "checkpoint": "02_locomote/models/selected.zip",
        "n_episodes": 30,
        "seed": 3042,
        "metrics": metrics,
    }
    summary.write_text(json.dumps({**contents, "run_id": "other"}))
    with pytest.raises(ValueError, match="does not match"):
        saved_reports.display_summary(tmp_path, ROBOT, "locomote")
    summary.unlink()
    summary.symlink_to(tmp_path / "provenance.json")
    with pytest.raises(ValueError, match="linked"):
        saved_reports.display_summary(tmp_path, ROBOT, "locomote")
    assert not capsys.readouterr().out
