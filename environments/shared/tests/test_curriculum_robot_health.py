"""The robot report survives auto-reset and never changes the learned policy."""

from __future__ import annotations

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from environments.shared.curriculum.command_tracking_gate import CRUISE_FAMILY, STAND_FAMILY
from environments.shared.model_id import ModelId
from environments.shared.robot_eval import (
    ROBOT_CALIBRATION_FILENAME,
    ROBOT_FILES,
    ROBOT_HARDWARE_FILENAME,
    ROBOT_JOINT_FILENAME,
    ROBOT_LEDGER_FILENAME,
    ROBOT_PART_FILENAME,
    ROBOT_POWER_FILENAME,
    ROBOT_PROFILE_FILENAME,
    RobotEvaluation,
    summarize_panel,
)

TRIKE = ModelId("triceratops_horridus", "robot")


def test_advisory_repeats_by_drive_and_command_and_recovers(tmp_path):
    pytest.importorskip("mujoco")
    from environments.shared.species_registry import env_class

    health = RobotEvaluation(TRIKE, "locomote", tmp_path, 2042)
    trace = SimpleNamespace(
        dt=0.02,
        frame_skip=20,
        actuator_force_limits=np.tile([-10.0, 10.0], (12, 1)),
        actuator_force_substep=np.zeros((1, 20, 12)),
    )
    scalars = {}
    info = {"TimeLimit.truncated": True, "desired_speed": 0.14}
    with env_class(TRIKE)() as env:
        env.reset(seed=42)

        def panel(step, sample=trace):
            health.capture(sample, env, 0, 0, info, 1)
            health.publish(step, 1, SimpleNamespace(record=scalars.__setitem__))
            return health.latest

        trace.actuator_force_substep[0, 3, :2] = 10
        first = panel(1)
        assert first["worst"]["family"] == CRUISE_FAMILY
        assert first["affected"] == first["completed"]["affected"] == 1
        assert first["worst"]["first_near_limit_s"] == 0.003
        assert first["worst"]["panel_seed"] == 2042
        assert not first["recurring_drives"]
        assert len(panel(2)["recurring_drives"]) == 2
        panel(3)
        assert len(health.progress_warnings) == 2
        assert scalars["robot_eval/longest_near_limit_ms"] == 1
        # A new, shorter hit still names its drive alongside the persistent worst one.
        trace.actuator_force_substep[0, 3, 2] = 10
        assert panel(4)["worst"]["actuator"] == "fl_roll"
        assert "fl_flexion" in health.progress_warnings[-1]["message"]
        info["desired_speed"] = 0.08
        assert not panel(5)["recurring_drives"]
        assert panel(6, None)["measured"] == 0
        assert not panel(7)["recurring_drives"]
        trace.actuator_force_substep.fill(0)
        info["desired_speed"] = 0.0
        stopped = panel(8)
        assert stopped["affected"] == 0
        assert stopped["worst"]["family"] == STAND_FAMILY
        assert health.ledger.write()
    with (tmp_path / ROBOT_LEDGER_FILENAME).open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 8 * 12
    assert json.loads(rows[0]["event_nm_json"])[3] == 10
    assert rows[0]["settled_peak_nm"] == ""
    assert rows[0]["startup_peak_nm"] == "10.0"
    assert rows[0]["effective_upper_nm"] == "10.0"
    assert rows[0]["nominal_upper_nm"] == "21.0"
    assert summarize_panel(rows[:12], episodes=1)["worst"] == first["worst"]
    assert json.dumps(first, allow_nan=False)


def test_real_training_and_resume_robot_ledger(tmp_path, monkeypatch):
    pytest.importorskip("stable_baselines3")
    pytest.importorskip("mujoco")
    import torch
    from stable_baselines3.common.logger import Logger

    from environments.shared import train_base
    from environments.shared.config import load_all_stages
    from environments.shared.eval_diagnostics import StageAwareEvalCallback
    from environments.shared.species_registry import get_species_config

    from .test_curriculum_balance_telemetry import _instrument

    dumps = []
    original_dump = Logger.dump

    def capture_dump(self, step=0):
        if "robot_eval/measured" in self.name_to_value:
            dumps.append((step, self.name_to_value["robot_eval/measured"], "eval/mean_reward" in self.name_to_value))
        return original_dump(self, step)

    monkeypatch.setattr(Logger, "dump", capture_dump)

    def run(folder, enabled):
        with monkeypatch.context() as patch:
            patch.setattr(train_base, "_eval_episodes_for_stage", lambda config: 2)
            if not enabled:
                patch.setattr(StageAwareEvalCallback, "report_extensions", False)
                patch.setenv("MESOZOIC_ROBOT_ROLLOUTS", "0")
            record = {"rollout_add": [], "updates": [], "learn_end": None}
            _instrument(patch, record)
            configs = load_all_stages(TRIKE)
            cfg = configs[1]
            cfg["env_kwargs"]["max_episode_steps"] = 32
            cfg["ppo_kwargs"].update(n_steps=32, batch_size=32, n_epochs=1)
            cfg["curriculum_kwargs"]["hold_report_episodes"] = 1
            model = train_base.train(
                get_species_config(TRIKE),
                configs,
                1,
                total_timesteps=64,
                n_envs=1,
                eval_freq=32,
                save_freq=64,
                seed=42,
                verbose=0,
                output_dir=str(folder),
                use_tensorboard=False,
                post_eval_episodes=0,
            )
            stats = model.get_vec_normalize_env().obs_rms
            return record, stats.mean, stats.var

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        run_dir = tmp_path / "full"
        run_dir.mkdir()
        (run_dir / "provenance.json").write_text(json.dumps({"artifact_layout": "stages/v1"}))
        stage_dir = run_dir / "stages" / "01_hold"
        full = run(stage_dir, True)
        enabled = stage_dir / "training"
        off = run(tmp_path / "plain", False)
    finally:
        torch.set_num_threads(threads)
    assert dumps == [(32, 2, True), (64, 2, True)]
    assert full[0] == off[0]
    for a, b in zip(full[1:], off[1:]):
        np.testing.assert_array_equal(a, b)
    with np.load(enabled / "evaluations.npz") as a, np.load(tmp_path / "plain" / "evaluations.npz") as b:
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
    report = json.loads((enabled / "progress.json").read_text())["robot_health"]
    assert report["evaluation"]["measured"] == 2
    assert report["training"]["measured_episodes"] == 1
    power = report["evaluation"]["power"]
    assert power["status"] == "unavailable"
    assert power["drives_measured"] == power["bus_measured"] == 0
    assert power["peak_bus_a"] is power["case_peak_c"] is power["winding_peak_c"] is None
    assert not (enabled / ROBOT_CALIBRATION_FILENAME).exists()
    loads = report["evaluation"]["loads"]
    assert loads["reference_copper_mean_w"]["status"] == "provisional"
    assert loads["drives_measured"] == 24
    assert loads["joints_measured"] == 40
    assert loads["parts_measured"] == 28
    assert loads["parts_rated"] == 0
    assert loads["pushrod_peak_n"]["status"] == "estimated"
    assert loads["bearing_radial_peak_n"]["value"] > 0
    assert loads["bending_peak_nm"]["value"] > 0
    assert loads["part_headroom"] is loads["rolling_5s_headroom"] is None
    assert report["training"]["loads"]["rolling_1s_rms_nm"] is None
    assert report["training"]["loads"]["torque_squared_n2m2s"]["value"] > 0
    profile = json.loads((enabled / ROBOT_PROFILE_FILENAME).read_text())
    digest = profile["hardware_digest"]
    assert digest and digest == report["evaluation"]["hardware_digest"]
    assert digest in json.loads((enabled / ROBOT_HARDWARE_FILENAME).read_text())["profiles"]
    assert profile["drives"]["fl_flexion"]["component"] == "X6-60"
    assert "neck_pitch" in profile["unmodeled_servo_saturation"]
    path = enabled / ROBOT_LEDGER_FILENAME
    with path.open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2 * 2 * 12
    assert {r["run_dir"] for r in rows} == {"full"}
    assert {r["hardware_digest"] for r in rows} == {digest}
    assert all(r["coverage"] == "measured" for r in rows)
    assert all(r["demand_coverage"] == "verified" for r in rows)
    assert all(0 <= float(r["policy_clipped_fraction"]) <= 1 for r in rows)
    assert all(float(r["law_max_error_nm"]) < 1e-8 for r in rows)
    assert all(not r["peak_headroom"] for r in rows)
    assert rows[0]["effective_upper_nm"] != rows[12]["effective_upper_nm"]
    assert not any((tmp_path / "plain" / name).exists() for name in ROBOT_FILES)
    resumed = object.__new__(StageAwareEvalCallback)
    resumed.robot_health = RobotEvaluation(TRIKE, 1, enabled, None, run_dir=run_dir)
    resumed._ledger = SimpleNamespace(seed_prior=lambda *a, **kw: 0, write=lambda: False)
    resumed.seed_prior_record(enabled, max_timesteps=32)
    assert resumed.flush_records()
    assert not resumed.robot_health.progress_warnings
    with path.open() as file:
        assert list(csv.DictReader(file)) == rows[:24]
    for name, count in ((ROBOT_JOINT_FILENAME, 40), (ROBOT_PART_FILENAME, 28), (ROBOT_POWER_FILENAME, 2)):
        with (enabled / name).open() as file:
            kept = list(csv.DictReader(file))
        assert len(kept) == count
        assert {r["hardware_digest"] for r in kept} == {digest}
        assert {r["timesteps"] for r in kept} == {"32"}
        if name == ROBOT_PART_FILENAME:
            assert all(r["margin"] == "" and r["peak_load"] for r in kept)


def test_standing_load_can_trigger_an_advisory_below_the_simulation_cap(tmp_path):
    pytest.importorskip("mujoco")
    from environments.shared.species_registry import env_class

    health = RobotEvaluation(TRIKE, "locomote", tmp_path, 3042)
    trace = SimpleNamespace(
        dt=0.02,
        frame_skip=20,
        actuator_force_limits=np.tile([-21.0, 21.0], (12, 1)),
        actuator_force_substep=np.zeros((250, 20, 12)),
        actuator_velocity_substep=np.zeros((250, 20, 12)),
    )
    trace.actuator_force_substep[:, :, 1] = 9
    scalars = {}
    with env_class(TRIKE)() as env:
        env.reset(seed=42)
        for step, episode in enumerate((trace, trace, None, trace)):
            health.capture(episode, env, 0, 0, {"TimeLimit.truncated": True}, 0)
            health.publish(step, 1, SimpleNamespace(record=scalars.__setitem__))
    assert health.latest["affected"] == 0
    assert scalars["robot_eval/rolling_5s_headroom"] == pytest.approx(-0.2)
    assert scalars["robot_eval/rolling_5s_rms_nm"] == 9
    assert len([w for w in health.progress_warnings if "provisional 5 s RMS" in w["message"]]) == 2
    assert health.write()
    with (tmp_path / ROBOT_LEDGER_FILENAME).open() as file:
        drives = list(csv.DictReader(file))
    assert summarize_panel(drives[-12:], episodes=1)["loads"] == health.latest["loads"]
    # A less severe first hit on a second motor still warrants a warning.
    trace.actuator_force_substep[:, :, 0] = 8
    with env_class(TRIKE)() as env:
        env.reset(seed=43)
        health.capture(trace, env, 0, 0, {"TimeLimit.truncated": True}, 0)
        health.publish(4, 1, SimpleNamespace(record=scalars.__setitem__))
    assert health.latest["loads"]["rolling_5s_headroom"]["name"] == "fl_pitch"
    assert any(w["timesteps"] == 4 and "fl_roll" in w["message"] for w in health.progress_warnings)
    # A high-speed command may be within the continuous yardstick while exceeding the curve.
    trace.actuator_force_substep[:, :, :2] = (1, 5)
    trace.actuator_velocity_substep[:, :, :2] = (13, 11.5)
    with env_class(TRIKE)() as env:
        env.reset(seed=44)
        health.capture(trace, env, 0, 0, {"TimeLimit.truncated": True}, 0)
        health.publish(5, 1, SimpleNamespace(record=scalars.__setitem__))
    assert scalars["robot_eval/motoring_headroom"] < 0
    assert scalars["robot_eval/motoring_out_of_range"] == 1
    assert health.latest["loads"]["motoring_headroom"]["name"] == "fl_pitch"
    assert any("fl_roll" in w["message"] and "unknown" in w["message"] for w in health.progress_warnings)


def test_live_temperature_warning_and_profile_provenance(tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    from environments.shared import robot_calibration
    from environments.shared.species_registry import env_class
    from environments.shared.tests.robot_bench_fixture import bench_bundle

    fixture = bench_bundle()
    profile = robot_calibration.fit_calibration(fixture, TRIKE, 2)
    path = tmp_path / "synthetic.json"
    path.write_text(json.dumps(fixture))
    monkeypatch.setenv("MESOZOIC_ROBOT_BENCH", str(path))
    blocked = RobotEvaluation(TRIKE, "locomote", tmp_path, 2042)
    scalars = {}
    trace = SimpleNamespace(
        dt=0.02,
        frame_skip=20,
        actuator_force_limits=np.tile([-21.0, 21.0], (12, 1)),
        actuator_force_substep=np.full((2, 20, 12), 2.0),
        actuator_velocity_substep=np.full((2, 20, 12), 4.0),
    )
    log = SimpleNamespace(record=scalars.__setitem__)
    with env_class(TRIKE)() as env:
        env.reset(seed=44)
        blocked.capture(trace, env, 0, 0, {}, 0)
        blocked.publish(5, 1, log)
        assert blocked.latest["measured"] == 1
        assert blocked.latest["power"]["status"] == "unavailable"
        assert "Rejected" in blocked.latest["power"]["reason"]
        assert "robot_eval/power_peak_bus_a" not in scalars
        monkeypatch.setattr(robot_calibration, "load_bench", lambda *_, hardware: profile)
        live = RobotEvaluation(TRIKE, "locomote", tmp_path, 2042)
        live.capture(trace, env, 0, 0, {}, 0)
        live.capture(trace, env, 1, 1, {}, 0)
        live.publish(10, 2, log)
    power = live.latest["power"]
    assert power["status"] == "validated" and power["bus_measured"] == 2
    assert power["case_measured"] == power["winding_measured"] == 24
    assert scalars["robot_eval/power_peak_bus_a"] > 0
    assert scalars["robot_eval/power_case_headroom_c"] < 0
    assert any("case temperature" in w["message"] for w in live.progress_warnings)
    assert live.write()
    with (tmp_path / ROBOT_POWER_FILENAME).open() as file:
        first, second = list(csv.DictReader(file))
    assert first["energy_wh"] == second["energy_wh"]
    assert first["profile_id"] == second["profile_id"] == profile["profile_id"]
    assert first["evidence"] == "synthetic"
    archive = tmp_path / ROBOT_CALIBRATION_FILENAME
    snapshots = json.loads(archive.read_text())["profiles"]
    assert list(snapshots) == [profile["profile_id"]]
    assert "torque_nm" not in snapshots[profile["profile_id"]]["groups"][0]
    monkeypatch.delenv("MESOZOIC_ROBOT_BENCH")
    resumed = RobotEvaluation(TRIKE, "locomote", tmp_path / "resumed", 2042)
    resumed.seed_prior(tmp_path, 10)
    with env_class(TRIKE)() as env:
        env.reset(seed=45)
        resumed.capture(trace, env, 0, 0, {}, 0)
        resumed.publish(20, 1, log)
    assert resumed.latest["power"]["status"] == "unavailable"
    assert resumed.write()
    assert json.loads((tmp_path / "resumed" / archive.name).read_text())["profiles"] == snapshots


@pytest.mark.parametrize("damaged", ["{", "[]", '{"profiles":[]}', '{"profiles":{"old":NaN}}'])
def test_bad_calibration_archive_preserves_prior_episode_evidence(tmp_path, caplog, damaged):
    (tmp_path / ROBOT_CALIBRATION_FILENAME).write_text(damaged)
    (tmp_path / ROBOT_POWER_FILENAME).write_text(
        "timesteps,episode,env,power_status\n10,0,0,unavailable\n20,0,0,unavailable\n"
    )
    live = RobotEvaluation(TRIKE, "locomote", tmp_path, 2042)
    live.seed_prior(tmp_path, 10)
    assert "Ignoring invalid robot calibration archive" in caplog.text
    assert live.write()
    with (tmp_path / ROBOT_POWER_FILENAME).open() as file:
        assert [r["timesteps"] for r in csv.DictReader(file)] == ["10"]


def test_hardware_change_on_resume_keeps_old_evidence_and_splits_series(tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    from dataclasses import replace

    from environments.shared import robot_hardware
    from environments.shared.reporting import training_history
    from environments.shared.result_bundle.hashing import canonical_json_sha256
    from environments.shared.species_registry import env_class

    original = robot_hardware.resolve_hardware(TRIKE, 2)
    changed = replace(original, hardware_revision="new-mount")
    legacy = {"schema": "mesozoic.drive-ratings/v1", "drives": {"former": {}}}
    (tmp_path / ROBOT_PROFILE_FILENAME).write_text(json.dumps(legacy))
    (tmp_path / ROBOT_LEDGER_FILENAME).write_text(
        "timesteps,episode,env,actuator,coverage,outcome\n5,0,0,former,unavailable,failed\n"
    )
    trace = SimpleNamespace(
        dt=0.02,
        frame_skip=20,
        actuator_force_limits=np.tile([-10.0, 10.0], (12, 1)),
        actuator_force_substep=np.full((1, 20, 12), 10.0),
    )
    log = SimpleNamespace(record=lambda *_: None)
    calls = []

    def resolve(*args):
        calls.append(args)
        return (original, changed)[len(calls) - 1]

    monkeypatch.setattr(robot_hardware, "resolve_hardware", resolve)
    with env_class(TRIKE)() as env:
        env.reset(seed=42)
        for step, profile in ((10, original), (20, changed)):
            health = RobotEvaluation(TRIKE, "locomote", tmp_path, 2042)
            health.seed_prior(tmp_path, step - 5)
            health.bind_model(env.model)
            health.capture(trace, env, 0, 0, {}, 0)
            health.publish(step, 1, log)
            assert health.latest["hardware_digest"] == profile.digest
            assert not health.latest["recurring_drives"]
            assert health.write()
    assert calls == [(TRIKE, 2), (TRIKE, 2)]
    archive = json.loads((tmp_path / ROBOT_HARDWARE_FILENAME).read_text())
    assert archive["legacy_rating_profile"] == legacy
    assert set(archive["profiles"]) == {original.digest, changed.digest}
    assert all(canonical_json_sha256(data) == key for key, data in archive["profiles"].items())
    assert json.loads((tmp_path / ROBOT_PROFILE_FILENAME).read_text())["hardware_digest"] == changed.digest
    run = training_history.load_run_history(tmp_path, read_std=False)
    assert [panel["hardware_digest"] for panel in run.robot_health] == [None, original.digest, changed.digest]
    report = training_history.render_html(training_history.summary([run], title="robot", marks=[], smooth=5), [])
    assert original.digest in report and changed.digest in report
    assert report.count("Drive and part margins") == 2


@pytest.mark.parametrize("prior_episode", [False, True])
def test_rejected_hardware_bindings_preserve_raw_loads(tmp_path, monkeypatch, caplog, prior_episode):
    pytest.importorskip("mujoco")
    from environments.shared import robot_hardware
    from environments.shared.species_registry import env_class

    health = RobotEvaluation(TRIKE, "locomote", tmp_path, 2042)

    def reject(*_):
        raise ValueError("stale joint map")

    trace = SimpleNamespace(
        dt=0.02,
        frame_skip=20,
        actuator_force_limits=np.tile([-10.0, 10.0], (12, 1)),
        actuator_force_substep=np.full((1, 20, 12), 2.0),
        actuator_velocity_substep=np.zeros((1, 20, 12)),
    )
    log = SimpleNamespace(record=lambda *_: None)
    digest = health.hardware.digest
    with env_class(TRIKE)() as env:
        env.reset(seed=42)
        if prior_episode:
            health.bind_model(env.model)
            health.capture(trace, env, 0, 0, {}, 0)
            health.publish(5, 1, log)
        monkeypatch.setattr(robot_hardware, "validate_bindings", reject)
        health.bind_model(env.model)
        health.bind_model(env.model)
        health.capture(trace, env, 0, 0, {}, 0)
        health.publish(10, 1, log)
    assert caplog.text.count("stale joint map") == 1
    assert health.latest["hardware_digest"] is None
    assert health.latest["measured"] == 1 and health.latest["peak_rms_nm"] == pytest.approx(2)
    assert health.latest["loads"]["reference_copper_mean_w"] is None
    assert "stale joint map" in health.latest["power"]["reason"]
    assert health.write()
    archive = tmp_path / ROBOT_HARDWARE_FILENAME
    if prior_episode:
        assert digest in json.loads(archive.read_text())["profiles"]
    else:
        assert not archive.exists()
    assert not json.loads((tmp_path / ROBOT_PROFILE_FILENAME).read_text())["drives"]


def test_history_never_merges_profiles_at_the_same_step(tmp_path):
    from environments.shared.reporting import training_history

    # Different ledger flushes can leave an obsolete row next to a replacement.
    (tmp_path / ROBOT_LEDGER_FILENAME).write_text(
        "timesteps,episode,env,actuator,coverage,outcome,hardware_digest\n10,0,0,hip,unavailable,failed,prior\n"
    )
    (tmp_path / ROBOT_JOINT_FILENAME).write_text(
        "timesteps,episode,env,joint,min_travel_deg,hardware_digest\n10,0,0,knee,2,new\n"
    )
    with pytest.raises(ValueError, match="different hardware profiles"):
        summarize_panel([{"hardware_digest": "prior"}], episodes=1, joints=[{"hardware_digest": "new"}])
    run = training_history.load_run_history(tmp_path, read_std=False)
    prior, new = run.robot_health
    assert prior["hardware_digest"] == "prior" and "loads" not in prior
    assert new["hardware_digest"] == "new" and new["loads"]["min_travel_deg"]["value"] == 2
