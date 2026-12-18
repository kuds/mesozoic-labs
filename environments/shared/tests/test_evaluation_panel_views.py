"""One episode panel must have the same meaning in every checkpoint role."""

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from environments.shared.file_io import sha256_file
from environments.shared.model_id import ModelId
from environments.shared.reporting.diagnostic_identity import diagnostic_identity
from environments.shared.reporting.formatting import stage_metric_values
from environments.shared.reporting.stage_artifacts import build_stage_results_from_eval_data
from environments.shared.reporting.text_summaries import write_stage_summary
from environments.shared.result_metrics import FINAL_METRICS, SELECTED_METRICS, evaluation_panel, selected_panel_metrics
from environments.shared.task_fingerprint import MODEL_TASK_ATTRIBUTE, stage_task_fingerprint

MODEL = ModelId("compsognathus_longipes", "robot")


def test_unequal_episode_durations_use_equal_weights_in_every_view():
    panel = evaluation_panel([3, 7], [1, 9], [-2, 4], [None, 1], [2, 6])
    assert panel == {
        "mean_reward": 5,
        "std_reward": 2,
        "mean_episode_length": 5,
        "std_episode_length": 4,
        "mean_forward_vel": 1,
        "std_forward_vel": 3,
        "mean_distance_traveled": 4,
        "course_eligible_starts": 1,
        "course_completions": 1,
        "mean_success_rate": 1,
    }
    selected = evaluation_panel([8, 10], [4, 6], [1, 3], [0, 1], [7, 9])
    result = {**panel, **selected_panel_metrics(selected)}
    summary = stage_metric_values(result, target="summary")
    csv = stage_metric_values(result, target="csv")
    assert summary["selected_model_reward"] == csv["selected_model_mean_reward"] == 9
    assert summary["final_eval_reward"] == csv["last_mean_reward"] == 5
    assert csv["mean_success_rate"] == 1 and csv["selected_model_success_rate"] == 0.5
    for metric in (*FINAL_METRICS, *SELECTED_METRICS):
        assert metric.summary is not None
        assert summary[metric.summary] == csv[metric.column] == result[metric.source]


def test_missing_data_does_not_become_a_zero_measurement():
    with pytest.raises(ValueError, match="aligned"):
        evaluation_panel([1, 2], [2], [1, 2], [], [3, 4])
    with pytest.raises(ValueError, match="forward_vel"):
        evaluation_panel([1], [1], [float("nan")], [], [0])
    unavailable = evaluation_panel([1], [1], [0], [None], [0])
    assert unavailable["course_eligible_starts"] == 0 and "mean_success_rate" not in unavailable
    absent = evaluation_panel([1], [1], [0], [], [0])
    assert "course_eligible_starts" not in absent and "mean_success_rate" not in absent


def test_reconstructing_training_history_does_not_invent_a_final_evaluation_or_clock(tmp_path):
    np.savez(tmp_path / "evaluations.npz", results=[[4, 6]], ep_lengths=[[10, 20]], timesteps=[200])
    (tmp_path / "metrics.json").write_text(
        json.dumps({"mean_forward_vel": 2.5, "quality_eval_checkpoint": "best_model"})
    )
    result = build_stage_results_from_eval_data(
        tmp_path, "hold", {"name": "Hold", "description": "Stand"}, timesteps=200
    )
    summary = stage_metric_values(result, target="summary")
    assert summary["avg_forward_vel"] is None and summary["final_eval_reward"] is None
    assert summary["best_eval_reward"] == 5
    text = write_stage_summary(tmp_path, result, MODEL, "ppo").read_text()
    assert "Last training screen at 200 steps (2 episodes)" in text
    assert "control interval unavailable" in text
    assert "Separate diagnostic panel (best_model)" in text
    assert "2.500 m/s" in text
    assert "Final eval:     not measured" in text


def test_offline_diagnostics_identify_loaded_pair_and_evaluated_task(tmp_path):
    model = SimpleNamespace()
    checkpoint, stats = tmp_path / "example.zip", tmp_path / "stats.pkl"
    checkpoint.write_bytes(b"file")
    stats.write_bytes(b"normalization")
    fingerprint = stage_task_fingerprint(MODEL, "hold")
    unverified = diagnostic_identity(MODEL, "hold", model, checkpoint, stats)
    assert "Training task unverified" in unverified
    assert sha256_file(checkpoint) in unverified and sha256_file(stats) in unverified
    setattr(model, MODEL_TASK_ATTRIBUTE, fingerprint)
    assert "Training task matches" in diagnostic_identity(MODEL, "hold", model, checkpoint, stats)
    changed = diagnostic_identity(MODEL, "locomote", model, checkpoint, None)
    assert f"Different training task  {fingerprint['task_sha256']}" in changed
    assert stage_task_fingerprint(MODEL, "locomote")["task_sha256"] in changed
    assert "disabled" in changed


def test_an_incomplete_screen_cannot_replace_the_peak_or_fill_the_last_point(tmp_path):
    from environments.shared.evaluation_history import recorded_mean_std

    rewards = np.array([[1, 5], [100, np.nan]])
    means, spreads = recorded_mean_std(rewards)
    assert (means[0], spreads[0]) == (3, 2)
    assert np.isnan(means[-1]) and np.isnan(spreads[-1])
    np.savez(tmp_path / "evaluations.npz", results=rewards, timesteps=[10, 20], control_dt_s=0.02)
    result = build_stage_results_from_eval_data(
        tmp_path, "hold", {"name": "Hold", "description": "Stand"}, timesteps=20
    )
    assert result["sim_dt"] == 0.02
    assert result["best_eval_reward"] == 3 and result["best_eval_length"] == ""
    assert result["last_training_screen"] is None


def _screen_exports(tmp_path, capsys):
    from environments.shared.scripts.compare_run_diagnostics import Run, compare
    from environments.shared.train_base import _record_stage_result, _report_hpt_metrics

    np.savez(tmp_path / "diagnostics.npz", timesteps=[10, 20, 30])
    config = {"name": "Hold", "description": "Stand", "env_kwargs": {}, "ppo_kwargs": {}}
    callback = SimpleNamespace(best_mean_reward=99.0)  # A stale callback cannot override the archive.
    _report_hpt_metrics(
        SimpleNamespace(model_id=MODEL),
        None,
        None,
        callback,
        tmp_path,
        tmp_path / "models",
        1,
        30,
        "ppo",
        post_eval_episodes=0,
    )
    _record_stage_result(MODEL, "ppo", "now", tmp_path, 1, config, {}, callback, tmp_path, 42, 1, 30, None)
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    with (tmp_path / "curriculum_results.csv").open(newline="") as handle:
        row = next(csv.DictReader(handle))
    # Neither CLI ran the separate final-model panel.
    for key in ("last_mean_reward", "last_mean_episode_length"):
        assert key not in metrics and row[key] == ""
    stage = build_stage_results_from_eval_data(tmp_path, 1, config, timesteps=30)
    compare([Run("probe", tmp_path)])
    return metrics, row, stage, capsys.readouterr().out


@pytest.mark.parametrize(
    ("rewards", "step", "complete"),
    [([1, 3.017], 30, True), ([100, np.nan], 30, False), ([100, 110], np.nan, False)],
    ids=["complete", "partial-last", "missing-step"],
)
def test_cli_exports_and_notebook_read_the_same_training_screens(tmp_path, capsys, rewards, step, complete):
    # The first two screens tie. Only the first one's lengths belong to the peak.
    np.savez(
        tmp_path / "evaluations.npz",
        results=[[10, 12.003], [10, 12.003], rewards],
        ep_lengths=[[10, 20], [30, 40], [60, 61]],
        timesteps=[10, 20, step],
    )
    metrics, row, stage, comparison = _screen_exports(tmp_path, capsys)
    assert "11.0 at 10 steps" in comparison
    assert stage["best_eval_timestep"] == 10
    assert metrics["best_mean_reward"] == stage["best_eval_reward"] == pytest.approx(11.0015)
    assert metrics["best_mean_episode_length"] == stage["best_eval_length"] == 15
    assert float(row["best_mean_reward"]) == 11 and float(row["best_mean_episode_length"]) == 15
    assert "mean_reward" not in stage  # No separate final-model panel was run.
    last = stage["last_training_screen"]
    if complete:
        assert "60.5 steps" in comparison
        assert metrics["last_screen_mean_reward"] == last["mean_reward"] == pytest.approx(2.0085)
        assert metrics["last_screen_mean_episode_length"] == last["mean_episode_length"] == 60.5
        assert float(row["last_screen_mean_reward"]) == 2.01 and float(row["last_screen_mean_episode_length"]) == 60.5
    else:
        assert last is None
        assert "60.5 steps" not in comparison and "nan" not in comparison
        for key in ("last_screen_mean_reward", "last_screen_mean_episode_length"):
            assert key not in metrics and row[key] == ""


@pytest.mark.parametrize("archive", [{}, {"results": [[np.nan]], "timesteps": [10]}], ids=["timing-only", "no-peak"])
def test_training_clock_does_not_supply_a_missing_measurement(tmp_path, capsys, archive):
    np.savez(tmp_path / "evaluations.npz", control_dt_s=0.02, **archive)
    metrics, row, stage, comparison = _screen_exports(tmp_path, capsys)
    assert stage["sim_dt"] == 0.02 and stage["last_training_screen"] is None
    assert stage["best_eval_reward"] == "" and "best mean reward" not in comparison
    for key in (
        "best_mean_reward",
        "best_mean_episode_length",
        "last_screen_mean_reward",
        "last_screen_mean_episode_length",
    ):
        assert key not in metrics and row[key] == ""


def test_overlong_episode_withholds_lengths_but_keeps_complete_screen_rewards(tmp_path, capsys):
    np.savez(
        tmp_path / "evaluations.npz", results=[[0, 4]], timesteps=[30], ep_lengths=[[10, 21]], max_episode_steps=20
    )
    metrics, row, stage, comparison = _screen_exports(tmp_path, capsys)
    assert stage["best_eval_length"] == "" and stage["last_training_screen"]["mean_episode_length"] is None
    assert "15.5 steps" not in comparison
    for role in ("best", "last_screen"):
        assert metrics[f"{role}_mean_reward"] == float(row[f"{role}_mean_reward"]) == 2
        assert f"{role}_mean_episode_length" not in metrics and row[f"{role}_mean_episode_length"] == ""
