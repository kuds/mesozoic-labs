"""Checks that screening, rollout and optimizer records use their own clocks and denominators."""

import json

import numpy as np
import pytest

from environments.shared.diagnostics import DiagnosticsCallback
from environments.shared.scripts.compare_run_diagnostics import Run, compare
from environments.shared.training_diagnostics import recorded_timing, termination_mix


@pytest.mark.parametrize(
    ("algorithm", "settings", "steps"),
    [
        ("PPO", dict(n_steps=8, batch_size=8, n_epochs=1), [8, 16, 24]),
        ("SAC", dict(learning_starts=8, train_freq=4, batch_size=4), [12, 16, 20, 24]),
    ],
)
def test_sb3_snapshot_is_after_each_update_including_the_last(tmp_path, algorithm, settings, steps):
    sb3 = pytest.importorskip("stable_baselines3")
    policy = getattr(sb3, algorithm)("MlpPolicy", "Pendulum-v1", seed=42, device="cpu", **settings)
    callback = DiagnosticsCallback(log_dir=tmp_path)
    policy.learn(24, callback=callback)
    with np.load(tmp_path / "diagnostics.npz") as data:
        # Pendulum does not supply any dinosaur-specific sensor keys.
        assert data["timesteps"].tolist() == list(range(steps[1] - steps[0], 25, steps[1] - steps[0]))
        assert data["algo_timesteps"].tolist() == steps
        assert data["algo_n_updates"].tolist() == list(range(1, policy._n_updates + 1))
        assert data["algo_post_update"].tolist() == [1] * len(steps)
        key = "std" if algorithm == "PPO" else "actor_loss"
        assert data["algo_" + key][-1] == policy.logger.name_to_value["train/" + key]
        assert ("algo_grad_norm" in data) == (algorithm == "PPO")


def test_callback_stop_partway_through_a_rollout_never_repeats_an_update(tmp_path):
    sb3 = pytest.importorskip("stable_baselines3")
    from stable_baselines3.common.callbacks import ConvertCallback

    policy = sb3.PPO("MlpPolicy", "Pendulum-v1", seed=42, n_steps=8, batch_size=8, n_epochs=1, device="cpu")
    callback = DiagnosticsCallback(log_dir=tmp_path)
    stop = ConvertCallback(lambda local, _global: local["self"].num_timesteps < 10)
    policy.learn(24, callback=[callback, stop])
    with np.load(tmp_path / "diagnostics.npz") as data:
        assert data["algo_timesteps"].tolist() == [8]
        assert data["algo_n_updates"].tolist() == [1]


def _stage(tmp_path, weights, lengths, **extra):
    (tmp_path / "stage_config.json").write_text(json.dumps({"reward_weights": weights}))
    np.savez(tmp_path / "diagnostics.npz", timesteps=[100, 200])
    np.savez(
        tmp_path / "evaluations.npz",
        timesteps=[200],
        results=np.zeros((1, len(lengths))),
        ep_lengths=[lengths],
        **extra,
    )
    return Run("sample", tmp_path)


@pytest.mark.parametrize(
    ("horizon", "lengths", "n"),
    [(80, [80] * 40, 40), (1250, [1001, 1250], 1), (2500, [1001], 0), (3000, [1001], 0)],
)
def test_screening_horizon_uses_saved_config_even_when_peak_reward_is_zero(tmp_path, capsys, horizon, lengths, n):
    weights = {"max_episode_steps": horizon, "timestep": 0.002, "frame_skip": 10}
    run = _stage(tmp_path, weights, lengths)
    assert run.full_horizon_share() == n / len(lengths)
    compare([run])
    output = capsys.readouterr().out
    assert f"{horizon} steps ({horizon * 0.02:g} s)" in output
    assert f"{n}/{len(lengths)} " in output
    assert "termination causes missing" in output


def test_reaching_the_limit_is_separate_from_surviving_it(tmp_path, capsys):
    run = _stage(
        tmp_path,
        {},
        [80, 80, 71],
        max_episode_steps=80,
        control_dt_s=0.02,
        termination_causes=[["truncated", "tilt", "tilt"]],
    )
    assert run.full_horizon_share() == pytest.approx(2 / 3)
    compare([run])
    text = capsys.readouterr().out
    assert "80 steps (1.6 s)" in text
    assert "2/3 (66.7%) by length" in text
    assert "1/3 (33.3%) without termination" in text


def test_comparison_names_the_drift_anchor_and_omits_a_difference_between_distinct_origins(tmp_path, capsys):
    np.savez(tmp_path / "diagnostics.npz", timesteps=[100], drift_distance=[1.0])
    config = tmp_path / "stage_config.json"
    config.write_text(json.dumps({"reward_weights": {"command_mode": "none"}}))
    hold = Run("hold", tmp_path)
    config.write_text(json.dumps({"task_fingerprint": {"command": {"mode": "heading"}}}))
    live = Run("live", tmp_path)
    compare([hold, live])
    output = capsys.readouterr().out
    assert "Drift anchor is spawn" in output and "Drift anchor is command event start" in output
    assert next(line for line in output.splitlines() if "mean drift" in line).endswith("n/a")


@pytest.mark.parametrize("bad", [None, -1, 0, True, "80", 80.2])
def test_no_horizon_guess_for_missing_or_bad_configuration(tmp_path, capsys, bad):
    run = _stage(tmp_path, {"max_episode_steps": bad} if bad is not None else {}, [1000])
    assert run.full_horizon_share() is None
    compare([run])
    text = capsys.readouterr().out
    assert "max_episode_steps" in text and "by length" not in text


def test_unknown_or_conflicting_timing_is_withheld_independently(tmp_path):
    config = {"reward_weights": {"max_episode_steps": 80, "frame_skip": 10}}
    (tmp_path / "stage_config.json").write_text(json.dumps(config))
    assert recorded_timing(tmp_path) == (80, None)
    assert recorded_timing(tmp_path, {"control_dt_s": [np.nan, 0.02]}) == (80, 0.02)
    assert recorded_timing(tmp_path, {"control_dt_s": [0.01, 0.02]}) == (80, None)
    assert recorded_timing(tmp_path, {"max_episode_steps": 3000, "control_dt_s": 0.02}) == (None, 0.02)
    assert recorded_timing(tmp_path, {"control_dt_s": [0.01]}, {"control_dt_s": 0.02}) == (80, None)
    np.savez(tmp_path / "diagnostics.npz", control_dt_s=[0.02])
    assert recorded_timing(tmp_path) == (80, 0.02)
    np.savez(tmp_path / "evaluations.npz", control_dt_s=0.01)
    assert recorded_timing(tmp_path) == (80, None)


def test_legacy_interval_only_from_a_matching_stage_report(tmp_path):
    identity = {"species": "compsognathus_longipes", "embodiment": "anatomical", "stage": 1}
    config = {**identity, "reward_weights": {"max_episode_steps": 80, "frame_skip": 10}}
    (tmp_path / "stage_config.json").write_text(json.dumps(config))
    report = {**identity, "horizon": 80, "control_dt": 0.02}
    saved = tmp_path / "hold_heading_report.json"
    saved.write_text(json.dumps(report))
    assert recorded_timing(tmp_path) == (80, 0.02)
    for change in ({"stage": 2}, {"embodiment": "robot"}, {"horizon": 1000}, {"plant_identity": {"nu": 7}}):
        saved.write_text(json.dumps({**report, **change}))
        assert recorded_timing(tmp_path) == (80, None)


def test_one_and_ninety_nine_events_give_one_and_ninety_nine_percent(tmp_path, capsys):
    np.savez(
        tmp_path / "diagnostics.npz",
        timesteps=[100, 500, 900, 1000],
        term_timesteps=[500, 900, 1000],
        term_tilt=[1.0, 1.0, 0.0],
        term_skull=[0.0, 0.0, 1.0],
        rollout_term_count_tilt=[900, 1, 0],
        rollout_term_count_skull=[0, 0, 99],
    )
    run = Run("sample", tmp_path)
    assert termination_mix(run.diag).counts == {"tilt": 901, "skull": 99}
    assert run.termination_shares() == {"tilt": 0.01, "skull": 0.99}
    compare([run])
    output = capsys.readouterr().out
    assert "1/100 (1.0%)" in output and "99/100 (99.0%)" in output


def test_sparse_rows_do_not_pull_old_events_or_metrics_into_the_last_fifth(tmp_path, capsys):
    np.savez(
        tmp_path / "diagnostics.npz",
        timesteps=[10, 20, 50, 500, 1000],
        term_timesteps=[10, 20, 50],
        rollout_term_count_tilt=[1, 2, 3],
        algo_timesteps=[20, 50],
        algo_std=[1.0, 3.0],
        tilt_angle=[0.1, 0.2, 0.3, np.nan, np.nan],
    )
    run = Run("sparse", tmp_path)
    assert run.termination_shares() == {}
    assert run.terminations.total == 0
    assert run.signal("algo_std", False) == (2.0, None)
    assert run.signal("tilt_angle", False) == (pytest.approx(0.2), None)
    np.savez(tmp_path / "diagnostics.npz", timesteps=[10, 1000])
    missing = Run("missing", tmp_path)
    assert missing.terminations.total is None
    compare([run, missing])
    output = capsys.readouterr().out
    assert "no events" in output and "counts unavailable" in output


def test_unmeasured_counts_in_a_resumed_series_cannot_be_treated_as_zeros():
    diag = {"timesteps": [100, 900, 1000], "term_timesteps": [100, 900], "rollout_term_count_tilt": [np.nan, 3]}
    assert termination_mix(diag).total is None
    assert termination_mix(diag, last_fraction=0.2).counts == {"tilt": 3}
    assert termination_mix({"timesteps": [100], "rollout_falls": [0]}).total == 0
    assert termination_mix({"timesteps": [100], "rollout_falls": [np.nan]}).total is None
