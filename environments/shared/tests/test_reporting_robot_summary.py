"""Notebook robot advisories read the two trainer summaries without re-ranking drives."""

import json

from environments.shared.reporting.robot_summary import render_robot_health_summary
from environments.shared.robot_eval import summarize_panel
from environments.shared.robot_rollout import RolloutSummary


def test_robot_advisory_preserves_sources_and_separates_exposure_from_rms(tmp_path):
    knee = dict(
        actuator="knee",
        episode=0,
        coverage="measured",
        outcome="failed",
        peak_fraction=1.0,
        peak_nm=10,
        rms_nm=3,
        longest_near_limit_ms=6,
        near_limit_ms=9,
    )
    hip = dict(knee, actuator="hip", peak_fraction=0.5, peak_nm=12, rms_nm=6, longest_near_limit_ms=0, near_limit_ms=0)
    evaluation = dict(summarize_panel([knee, hip], episodes=1), timesteps=256, recurring_drives=["knee"])
    rollout = RolloutSummary()
    rollout.add([hip, {}], timesteps=300, full_horizon=True)
    path = tmp_path / "progress.json"
    data = json.dumps({"robot_health": {"evaluation": evaluation, "training": rollout.summary()}})
    path.write_text(data)
    text = render_robot_health_summary(tmp_path)
    assert "advisory, progress.json" in text and "99%" in text
    assert "WARNING Evaluation at step 256 — 1/1 episodes measured, 1 near limit" in text
    assert "knee (episode 0) peak 10 N·m, max 100.0% of cap" in text
    assert "longest near limit 6 ms, 9 ms total" in text
    assert "Highest RMS hip 6 N·m" in text
    assert "Repeated near-limit exposure on knee" in text
    assert "Training rollout at step 300 — 1/1 episodes measured (incomplete coverage), 0 near limit" in text
    assert "hip (worker 0) peak 12 N·m" in text
    assert "Power and temperature" not in text and "vendor estimates" not in text
    assert path.read_text() == data


def test_power_advisory_preserves_signed_extremes_and_separates_vendor_estimates(tmp_path):
    knee = dict(
        actuator="knee",
        episode=0,
        coverage="measured",
        outcome="completed",
        rms_nm=2,
        near_limit_ms=0,
        phase_peak_a=12,
        case_peak_c=79,
        case_headroom_c=-4,
        reference_phase_rms_a=6,
        reference_copper_mean_w=5,
        reference_above_rated_speed_ms=0,
    )
    hip = dict(knee, actuator="hip", case_headroom_c=5, reference_copper_mean_w=8)
    bus = dict(
        episode=0,
        power_status="partial",
        power_reason="Missing winding calibration",
        peak_bus_a=9,
        peak_sag_v=0.5,
        energy_wh=-0.2,
    )
    evaluation = dict(summarize_panel([knee, hip], episodes=1, power=[bus]), timesteps=256)
    training = dict(evaluation, measured_episodes=1)
    (tmp_path / "progress.json").write_text(
        json.dumps({"robot_health": {"evaluation": evaluation, "training": training}})
    )
    text = render_robot_health_summary(tmp_path)
    assert "Power and temperature estimates partial, bus coverage 1/1 episodes — Missing winding calibration" in text
    assert "peak discharge 9 A (bus, ep. 0)" in text and "max net energy -0.2 Wh" in text
    assert "case headroom -4 °C (knee, ep. 0)" in text and "winding headroom" not in text
    assert "Provisional vendor estimates — phase RMS 6 A (knee, ep. 0)" in text
    assert "mean copper loss 8 W (hip, ep. 0)" in text and "above rated speed 0 ms" in text
    rollout = text.split("Training rollout")[1]
    assert "Power and temperature" not in rollout and "vendor estimates" not in rollout


def test_no_bench_calibration_keeps_power_unknown_even_without_drive_coverage(tmp_path):
    bus = dict(episode=0, power_status="unavailable", power_reason="No measured bench calibration")
    evaluation = dict(summarize_panel([], episodes=1, power=[bus]), timesteps=256)
    (tmp_path / "progress.json").write_text(json.dumps({"robot_health": {"evaluation": evaluation}}))
    text = render_robot_health_summary(tmp_path)
    assert (
        "Power and temperature estimates unavailable, bus coverage 0/1 episodes — No measured bench calibration" in text
    )
    assert "peak discharge" not in text and "headroom" not in text and "vendor estimates" not in text


def test_missing_drives_are_unknown_and_partial_data_survives(tmp_path):
    evaluation = dict(timesteps=500, episodes=4, measured=0)
    training = dict(
        timesteps=601,
        episodes=2,
        measured_episodes=1,
        affected_episodes=1,
        worst=dict(actuator="hip", worker=1, peak_nm=float("nan"), peak_fraction=None, near_limit_ms=3),
    )
    (tmp_path / "progress.json").write_text(
        json.dumps({"robot_health": {"evaluation": evaluation, "training": training}})
    )
    text = render_robot_health_summary(tmp_path)
    assert "0/4 episodes measured (incomplete coverage), near-limit exposure unknown" in text
    assert "WARNING Training rollout at step 601 — 1/2 episodes measured (incomplete coverage), 1 near limit" in text
    assert "hip (worker 1) peak n/a N·m" in text
    assert "longest near limit n/a ms, 3 ms total" in text


def test_old_runs_empty_or_malformed_progress_are_silent(tmp_path):
    assert render_robot_health_summary(tmp_path) == ""
    for progress in ("{", "{}", '{"robot_health": []}', '{"robot_health": {"evaluation": {}, "training": [1]}}'):
        (tmp_path / "progress.json").write_text(progress)
        assert render_robot_health_summary(tmp_path) == ""
