"""Swimmer traces must be passive, decision-aligned and reproducible without a trained policy."""

import io
import json
import sys
from contextlib import redirect_stdout

import mujoco
import numpy as np
import pytest

from examples.nanaimoteuthis_haggarti.heading_pilot import motion_writer
from examples.nanaimoteuthis_haggarti.motion import MotionTrace, save_trace
from examples.nanaimoteuthis_haggarti.physics import load_swimmer
from examples.nanaimoteuthis_haggarti.replay_heading import replay_heading
from examples.nanaimoteuthis_haggarti.training import FinHeadingEnv

from .swimmer_judge import check_with_judge, short_hold


def test_records_transient_limits_on_both_sides_between_decisions():
    model = load_swimmer()
    data = mujoco.MjData(model)
    trace = MotionTrace(data, "hold", 0.1)
    assert trace.report["joints"] == ["left_flap", "left_pitch", "right_flap", "right_pitch"]
    for step in range(50):
        data.time += model.opt.timestep
        # The flap and pitch servos have different limits, 2040 and 1640 N m.
        data.actuator_force[:] = [2040 if step < 2 else 0, -1640 if step == 1 else 0, 42, -123]
        trace.after_step(data)
    first, second = trace.samples[1:]
    assert first["time_s"] == 0.1
    assert first["saturation_fraction"] == [2 / 25, 1 / 25, 0, 0]
    assert first["any_limit_fraction"] == 2 / 25
    assert first["peak_abs_torque_Nm"] == [2040, 1640, 42, 123]
    assert first["torque_Nm"] == [0, 0, 42, -123]
    assert second["any_limit_fraction"] == 0
    assert second["peak_abs_torque_Nm"] == [0, 0, 42, 123]


@pytest.mark.parametrize(
    ("fault", "reason"),
    [("clock", "physics_time"), ("pose", "nonfinite_state"), ("force", "nonfinite_actuation")],
)
def test_invalid_step_preserves_finite_prefix(tmp_path, fault, reason):
    model = load_swimmer()
    data = mujoco.MjData(model)
    trace = MotionTrace(data, "hold", 0.1)
    data.time = 0.004
    if fault == "clock":
        data.time = 0.0
    elif fault == "pose":
        data.qpos[1] = np.nan
    else:
        data.actuator_force[2] = np.inf
    trace.after_step(data)
    assert trace.failures == [{"time_s": 0.004, "reason": reason}]
    assert len(trace.samples) == 1
    save_trace(trace.report, tmp_path / "fault.json")


def test_pilot_trace_does_not_change_transition_and_names_the_warning(tmp_path):
    recorded = FinHeadingEnv(on_episode=motion_writer(tmp_path, "training", 17))
    plain = FinHeadingEnv()
    for env in (recorded, plain):
        env.reset(seed=17)
    for action in ([0.4], [-0.8]):
        obs, *rest = recorded.step(action)
        baseline, *expected = plain.step(action)
        np.testing.assert_array_equal(obs, baseline)
        assert rest == expected
        np.testing.assert_array_equal(recorded.data.qpos, plain.data.qpos)
        np.testing.assert_array_equal(recorded.data.sensordata, plain.data.sensordata)
    recorded.data.warning.number[0] = 1
    _, _, terminated, _, info = recorded.step([0])
    assert terminated and info["physics_failure"]
    trace = json.loads((tmp_path / "training/0001.json").read_text())
    assert len(trace["samples"]) == 3 and not trace["passed"]
    assert trace["failures"] == [{"time_s": 0.404, "reason": "physics_warning", "warnings": ["mjWARN_INERTIA"]}]
    assert trace["actions"] == [[0.4], [-0.8], [0.0]]
    assert trace["samples"][-1]["forward_m"] == pytest.approx(info["forward_m"])
    assert trace["samples"][-1]["heading_deg"] == pytest.approx(info["heading_deg"])
    recorded.on_episode = None
    recorded.reset(seed=17)
    assert recorded.motion is None


def test_heading_replay_pins_random_disturbance_and_restores_all_samples(tmp_path):
    env = FinHeadingEnv(on_episode=motion_writer(tmp_path, "policy", 8))
    env.reset(seed=8, options={"target_heading_deg": 4, "start_heading_deg": -4})
    for _ in range(env.max_steps):
        env.step([0.0])
    trace = json.loads((tmp_path / "policy/0001.json").read_text())
    assert len(trace["samples"]) == 61
    assert trace["failures"][0] == {"reason": "heading_error", "time_s": 12}
    assert trace["reset_options"]["yaw_torque_N_m"] != 0
    replay = replay_heading(trace, 0.004)
    assert replay["samples"] == trace["samples"] and replay["failures"] == trace["failures"]
    del trace["reset_options"]["torque_onset_s"]
    with pytest.raises(ValueError, match="reset options"):
        replay_heading(trace, 0.004)


def test_writer_separates_failed_training_from_successful_evaluations(tmp_path):
    training = motion_writer(tmp_path, "training", 0)
    training({"passed": True})
    training({"passed": False})
    motion_writer(tmp_path, "scripted", 0)({"passed": True})
    assert not (tmp_path / "training/0001.json").exists()
    assert (tmp_path / "training/0002.json").exists()
    assert (tmp_path / "scripted/0001.json").exists()


def test_controller_adapter_tracks_the_frozen_judge_at_both_timesteps(monkeypatch):
    # A name collision in the parent must neither block the judge nor be overwritten by it.
    monkeypatch.setitem(sys.modules, "harness", None)
    check_with_judge(_check_controller_adapter)
    assert sys.modules["harness"] is None


def _check_controller_adapter(recheck, replay_targets):
    from examples.nanaimoteuthis_haggarti.motion_metrics import summarize_motion

    for dt in recheck.TIMESTEPS:
        swimmer, row = short_hold(recheck, 9004, dt)
        recorded = recheck.diagnose(swimmer.motion, recheck.CONTROLLERS["hold"], row["trace"]["acts"])
        fixed = replay_targets.replay(recorded, dt)
        assert fixed["samples"] == recorded["samples"]
        assert fixed["partial"] and not fixed["passed"] and not fixed["failures"]
        assert fixed["replayed_s"] == pytest.approx(0.3)
        assert summarize_motion(fixed)["horizon_s"] == 120
        assert len(recorded["samples"]) == 4 and len(recorded["actions"]) == 3
        assert recorded["actions"] == row["trace"]["acts"]
        for key_name, metric in [
            ("along", "forward_m"),
            ("tilt", "tilt_deg"),
            ("dz", "vertical_m"),
            ("drift", "drift_m"),
        ]:
            np.testing.assert_allclose([s[metric] for s in recorded["samples"]], row["trace"][key_name], atol=1e-12)
        samples = recorded["samples"][1:]
        assert np.mean([s["any_limit_fraction"] for s in samples]) == pytest.approx(row["limit_share"])
        peak = max(max(s["peak_abs_torque_Nm"]) for s in samples)
        assert peak == pytest.approx(row["fmax_frac"] * recheck.harness.NSAT)


def test_fixed_replay_stops_at_last_completed_interval_before_hold_fault(tmp_path):
    check_with_judge(_check_interrupted_hold, tmp_path)


def _check_interrupted_hold(_recheck, replay_targets, tmp_path):
    from examples.nanaimoteuthis_haggarti.hold import FinHoldEnv

    traces = []
    with FinHoldEnv(on_episode=traces.append) as env:
        env.reset(seed=8006)
        env.step([0.2, 0.3, -0.4, -0.5])
        env.data.warning.number[0] = 1
        env.step([0.1] * 4)
    source = traces[0]
    assert len(source["actions"]) == 2 and source["failures"][0]["reason"] == "physics_warning"
    save_trace(source, tmp_path / "failed.json")
    with pytest.MonkeyPatch.context() as patch, redirect_stdout(io.StringIO()) as output:
        patch.setattr(sys, "argv", ["replay_targets", str(tmp_path / "failed.json"), str(tmp_path)])
        patch.setattr(replay_targets, "plot_motion", lambda traces, path: None)
        replay_targets.main()
    rows = [json.loads(line) for line in output.getvalue().splitlines()]
    assert len(rows) == 2 and all(row["partial"] and not row["passed"] and row["replayed_s"] == 0.01 for row in rows)
    for ms in (2, 1):
        result = json.loads((tmp_path / f"fixed-{ms}ms.json").read_text())
        assert result["actions"] == source["actions"][:1] and len(result["samples"]) == 2
        assert result["failures"] == []
        assert result["target_timing"] == "stroke_phase"
        with FinHoldEnv(timestep_s=ms / 1000, on_episode=traces.append) as env:
            env.reset(seed=source["seed"])
            env.step(source["actions"][0])
            assert result["samples"] == env.motion.samples
        if ms == 2:
            assert result["samples"] == source["samples"]
    with pytest.raises(ValueError, match="disagrees"):
        replay_targets.replay(dict(source, actions=[[0] * 4]), 0.002)
    with pytest.raises(ValueError, match="one action"):
        replay_targets.replay(dict(source, failures=[]), 0.002)
    with pytest.raises(ValueError, match="complete hold intervals"):
        replay_targets.replay(dict(source, samples=source["samples"][:1]), 0.002)


def test_fixed_cruise_replay_never_scores_a_partial_speed_window():
    check_with_judge(_check_partial_cruise)


def _check_partial_cruise(_recheck, replay_targets):
    source = MotionTrace(mujoco.MjData(load_swimmer()), "cruise", 0.1, seed=8005, target_speed_m_s=0.27).report
    source["actions"] = [[0.0] * 4]
    source["samples"].append(dict(source["samples"][0], time_s=0.1))
    result = replay_targets.replay(source, 0.004, record_forces=True)
    assert result["partial"] and not result["passed"] and "speed_10_40_m_s" not in result
    assert "water_vertical_N" in result["samples"][-1]
    assert replay_targets.replay(result, 0.004)["samples"] == result["samples"]
    source["samples"][1]["time_s"] = 0.2
    with pytest.raises(ValueError, match="consecutive"):
        replay_targets.replay(source, 0.004)


def test_first_crossings_and_cruise_window_are_task_specific():
    check_with_judge(_check_crossings)


def _check_crossings(recheck, _replay_targets):
    model = load_swimmer()
    for task in ("hold", "cruise"):
        trace = MotionTrace(mujoco.MjData(model), task, 0.1)
        for t, vertical, tilt, drift in [(1, 0.5, 15, 5), (2, -0.51, 14, 5.1), (3, -0.6, 16, 5.2)]:
            trace.samples.append(dict(time_s=t, vertical_m=vertical, tilt_deg=tilt, drift_m=drift))
        report = recheck.diagnose(trace, "test", [], target_speed=0.27, cruise_mean=0.29)
        failures = [(event["reason"], event["time_s"]) for event in report["failures"]]
        if task == "hold":
            assert failures == [("depth", 2), ("drift", 2), ("tilt", 3)]
        else:
            assert failures == [("depth", 2), ("tilt", 3), ("overspeed", 40)]
            assert report["speed_error_m_s"] == pytest.approx(0.02)


def test_replay_refuses_to_overwrite_an_existing_comparison(tmp_path, monkeypatch, capsys):
    from examples.nanaimoteuthis_haggarti.replay_heading import main

    source = tmp_path / "heading-4ms.json"
    source.write_text("{}")
    monkeypatch.setattr(sys, "argv", ["replay_heading", str(source), "--output", str(tmp_path)])
    with pytest.raises(SystemExit, match="2"):
        main()
    assert "fresh --output" in capsys.readouterr().err
    assert source.read_text() == "{}"
