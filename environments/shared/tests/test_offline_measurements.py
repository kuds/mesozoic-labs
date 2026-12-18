"""Excursion and ablation reports must retain actuator units, sample pairing and observation provenance."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from environments.shared.gait.actuation import JointDrives
from environments.shared.reporting.joint_excursions import joint_excursions
from environments.shared.reporting.observation_ablation import has_observation_mean, rollout
from environments.shared.scripts import joint_excursion_report, observation_ablation_report
from environments.triceratops_horridus.anatomical.env import TriceratopsHorridusAnatomicalEnv


@pytest.fixture
def drives():
    return mujoco.MjModel.from_xml_string(
        """<mujoco><worldbody><body>
          <joint name="hip"/><joint name="knee" axis="0 1 0"/><joint name="slide" type="slide"/>
          <geom type="sphere" size=".02"/>
        </body></worldbody><actuator>
          <position name="servo" joint="hip" kp="10" ctrlrange="-1 1"/>
          <motor name="drive" joint="knee" gear="-42" ctrlrange="-2 2"/>
          <motor name="linear" joint="slide" ctrlrange="-1 1"/>
        </actuator></mujoco>"""
    )


def test_excursions_pool_pairs_excluding_resets_and_keep_units(drives):
    # First episode contains one change, second contains two. The reset from +1 to -1 never counts.
    ctrl = np.array([[0, 1, 0], [1, 1, 0], [-1, -1, 0], [-1, -1, 0], [-1, -1, 0]], dtype=float)
    force = np.broadcast_to([0.2, 0.25, 0.1], ctrl.shape)
    qpos = np.zeros_like(ctrl)
    qpos[-1] = np.pi / 4
    servo, motor, slide = joint_excursions(drives, ctrl, qpos, force, [2, 3])
    assert servo.command_unit == "target deg"
    assert servo.delta_rms == pytest.approx(np.degrees(1 / np.sqrt(3)))
    assert servo.control_span == pytest.approx(np.degrees(2))
    assert motor.command_unit == "motor norm"
    assert motor.delta_rms == 0
    assert motor.command_range == motor.command_p95_p5 == 1
    assert motor.control_span == 2 and motor.fraction_used == 0.5
    assert servo.achieved_deg == motor.achieved_deg == 45
    assert motor.torque_rms_nm == 10.5  # delivered, after the gear and at the observed force
    assert JointDrives.from_model(drives).torque_nm(force)[0, 1] == -10.5
    assert slide.command_unit == "native" and np.isnan(slide.torque_rms_nm) and np.isnan(slide.achieved_deg)
    assert all(np.isnan(row.delta_rms) for row in joint_excursions(drives, ctrl, qpos, force, [1] * 5))
    with pytest.raises(ValueError, match="dimensions"):
        joint_excursions(drives, ctrl, qpos, force, [2, 2])


def test_joint_level_clamp_invalidates_torque_only(drives):
    drives.jnt_actfrclimited[0] = True
    samples = np.ones((2, 3))
    servo, motor, _ = joint_excursions(drives, samples, samples, samples, [2])
    assert np.isnan(servo.torque_rms_nm) and motor.torque_rms_nm == 42
    assert servo.achieved_deg == 0


def test_excursion_cli_anatomical_triceratops(monkeypatch, capsys):
    env = TriceratopsHorridusAnatomicalEnv()
    monkeypatch.setattr(joint_excursion_report, "build_env", lambda *_: env)
    monkeypatch.setattr(joint_excursion_report, "current_plant_identity", lambda *_: None)
    monkeypatch.setattr(env, "reset", lambda seed: (np.full(env.model.nu, 0.5 if seed == 1 else -0.5), {}))
    calls = []

    def step(action):
        calls.append(action)
        env.data.ctrl[:] = action
        mujoco.mj_forward(env.model, env.data)
        return action, 0.0, False, len(calls) % 2 == 0, {}

    monkeypatch.setattr(env, "step", step)
    policy = SimpleNamespace(predict=lambda obs, deterministic: (obs, None))
    monkeypatch.setattr(joint_excursion_report, "load_sb3_checkpoint", lambda *_a, **_k: (policy, None, None))
    joint_excursion_report.main(
        [
            "--species",
            "triceratops_horridus",
            "--embodiment",
            "anatomical",
            "hold",
            "test.zip",
            "--episodes",
            "2",
            "--seed",
            "1",
            "--allow-unnormalized",
        ]
    )
    out = capsys.readouterr().out
    assert "2 within-episode pairs" in out and "RMS N·m" in out and "target deg" not in out
    row = next(line for line in out.splitlines() if "left_fore_shoulder_abduction_torque" in line)
    assert row.split()[1:] == ["motor", "norm", "1", "1", "2", "50.0%", "0", "0", "9000"]


@pytest.mark.parametrize("stats", ["absent", "inactive", "active"])
def test_ablation_cli_raw_and_centered_inputs(monkeypatch, capsys, stats):
    script = observation_ablation_report
    env = TriceratopsHorridusAnatomicalEnv(max_episode_steps=1)
    received = []

    def predict(obs, deterministic):
        received.append(obs.copy())
        return np.zeros(env.model.nu), None

    policy = SimpleNamespace(predict=predict)
    normalizer = None
    if stats != "absent":
        normalizer = SimpleNamespace(
            norm_obs=stats == "active",
            obs_rms=SimpleNamespace(mean=np.full(env.observation_space.shape, 0.25)),
            normalize_obs=lambda x: x - 0.25 if stats == "active" else x,
            close=lambda: None,
        )
    velocity = script.observation_slices(env)["root_linvel"]
    monkeypatch.setattr(script, "load_sb3_checkpoint", lambda *_a, **_k: (policy, normalizer, None))
    monkeypatch.setattr(script, "current_plant_identity", lambda *_: None)
    monkeypatch.setattr(script, "build_env", lambda *_: env)
    script.main(
        [
            "--species",
            "triceratops_horridus",
            "--embodiment",
            "anatomical",
            "1",
            "--model",
            "test.zip",
            "--allow-unnormalized",
            "--episodes",
            "1",
            "--slices",
            "root_linvel",
            "privileged",
        ]
    )
    out = capsys.readouterr().out
    assert "root_linvel -> zero (raw)" in out
    if stats == "active":
        assert len(received) == 3 and "root_linvel -> mean" in out and "running means" in out
        np.testing.assert_array_equal(received[1][velocity], 0.0)
        np.testing.assert_array_equal(received[2][velocity], -0.25)
    else:
        assert len(received) == 2 and "-> mean" not in out and "running means" not in out
        np.testing.assert_array_equal(received[1][velocity], 0.0)
        with pytest.raises(ValueError, match="active VecNormalize"):
            rollout(env, policy, normalizer, ("test", "mean", [velocity]), 1, 42)


@pytest.mark.parametrize("mean", [None, [1.0], [1.0, np.nan]])
def test_incomplete_statistics_do_not_offer_centered_ablation(mean):
    normalizer = SimpleNamespace(norm_obs=True, obs_rms=SimpleNamespace(mean=mean))
    assert not has_observation_mean(normalizer, (2,))
