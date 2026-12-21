"""The Hold pilot uses the study's four commands and judges the whole trajectory."""

from unittest.mock import patch

import gymnasium as gym
import mujoco
import numpy as np
import pytest

from examples.nanaimoteuthis_haggarti.hold import FinHoldEnv, fin_targets
from examples.shared.swimming import FIN, SwimmingEnv

from .swimmer_judge import check_with_judge, short_hold


@pytest.mark.parametrize(("seed", "dt"), [(9004, 0.002), (8006, 0.001)])
def test_short_hold_matches_frozen_judge(seed, dt):
    check_with_judge(_check_short_hold, seed, dt)


def _check_short_hold(recheck, _replay_targets, seed, dt):
    # Replay the original sample-and-hold timing for this historical comparison.
    def sampled(action, step, substeps):
        return np.repeat(fin_targets(action, step // 10 * 10, 1), substeps, axis=0)

    with patch("examples.nanaimoteuthis_haggarti.hold.fin_targets", sampled):
        _compare_frozen(recheck, seed, dt)


def _compare_frozen(recheck, seed, dt):
    swimmer, row = short_hold(recheck, seed, dt)
    env = FinHoldEnv(timestep_s=dt)
    _, info = env.reset(seed=seed)
    assert info["seed"] == seed and env.substeps == round(env.decision_dt / dt)
    initial = mujoco.MjData(env.model)
    recheck.harness.apply_start(env.model, initial, recheck.harness.start_of(seed))
    np.testing.assert_allclose(env.data.qpos, initial.qpos, atol=1e-13)
    np.testing.assert_allclose(env.data.qvel, initial.qvel, atol=1e-13)
    for k, action in enumerate(row["trace"]["acts"], start=1):
        for _ in range(10):  # The frozen judge holds each action for 100 ms.
            obs, reward, terminated, truncated, info = env.step(np.array(action))
            assert not terminated and not truncated and not info["is_success"] and np.isfinite(reward)
            assert env.observation_space.contains(obs)
        assert env.data.time == pytest.approx(0.1 * k)
        np.testing.assert_allclose(env.data.ctrl, swimmer.motion.samples[k]["target_rad"], atol=1e-13)
        for field, metric in [("vertical_m", "dz"), ("drift_m", "drift"), ("tilt_deg", "tilt")]:
            assert info[field] == pytest.approx(row["trace"][metric][k], abs=1e-10)


def test_roundoff_ensemble_scales_only_the_added_inertia_by_a_few_ulps():
    check_with_judge(_check_roundoff_ensemble)


def _check_roundoff_ensemble(recheck, _replay_targets):
    from docs.investigations.swimmer_hydrodynamics_2026_12.roundoff_ensemble import scaled_added_inertia
    from examples.nanaimoteuthis_haggarti.physics import load_swimmer
    from examples.shared.hydrodynamics import AddedMass

    model = load_swimmer()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    data.qvel[:] = 0.1
    mujoco.mj_forward(model, data)
    solver = AddedMass(model)
    original = AddedMass._inertia_and_bias
    added, bias = solver._inertia_and_bias(data)
    with scaled_added_inertia(1e-15):
        scaled, same = solver._inertia_and_bias(data)
    assert AddedMass._inertia_and_bias is original
    np.testing.assert_array_equal(scaled, added * (1 + 1e-15))
    np.testing.assert_array_equal(same, bias)
    assert np.any(scaled != added)
    with scaled_added_inertia(0.0):
        assert AddedMass._inertia_and_bias is original
    with pytest.raises(RuntimeError), scaled_added_inertia(1e-14):
        raise RuntimeError
    assert AddedMass._inertia_and_bias is original
    # Over a few decisions the perturbation stays at roundoff size. Only the closed loop amplifies it.
    _, row = short_hold(recheck, 9004, 0.004)
    with scaled_added_inertia(1e-15):
        _, perturbed = short_hold(recheck, 9004, 0.004)
    for metric in ("dz", "drift", "tilt"):
        np.testing.assert_allclose(perturbed["trace"][metric], row["trace"][metric], rtol=0, atol=1e-12)


def test_automatic_reset_reports_a_replayable_start():
    env = FinHoldEnv()
    env.reset(seed=17)
    observation, info = env.reset()
    assert info["seed"] != 17
    replay, repeated = env.reset(seed=info["seed"])
    np.testing.assert_array_equal(replay, observation)
    assert repeated == info


def test_signed_fin_commands_and_action_validation():
    action = np.array([1, -1, -0.5, 0.25])
    np.testing.assert_allclose(fin_targets(action, 0, 5)[0], [0, 0.8375, 0, -0.209375])
    np.testing.assert_allclose(fin_targets(action, 50, 5)[0], [0.95, 0, -0.475, 0], atol=1e-12)
    env = FinHoldEnv()
    assert env.action_space.shape == (4,)
    env.reset(seed=42)
    for invalid in ([0], [0, 0, 0, np.nan], [0, 1.1, 0, 0], [[0, 0, 0, 0]]):
        with pytest.raises(ValueError):
            env.step(np.array(invalid))
    assert env.steps == env.data.time == 0
    env.step(np.zeros(4))
    np.testing.assert_array_equal(env.data.ctrl, np.zeros(4))


@pytest.mark.parametrize("dt", [0.002, 0.001])
def test_phase_advances_with_physics_in_both_fin_environments(dt):
    action = np.array([0.8, -0.5, 0.4, 0.25])
    with FinHoldEnv(timestep_s=dt) as hold, SwimmingEnv(FIN, "hold", timestep_s=dt) as swim:
        for env in (hold, swim):
            env.reset(seed=9001)
            advance = env.solver.step
            targets = []

            def capture(data):
                targets.append(data.ctrl.copy())
                advance(data)

            with patch.object(env.solver, "step", capture):
                env.step(action)
                env.step(action)
            phase = np.pi * dt * np.arange(round(2 * env.decision_dt / dt))
            flap, pitch = 0.95 * np.sin(phase), -0.8375 * np.cos(phase)
            expected = action * np.column_stack([flap, pitch, flap, pitch])
            np.testing.assert_allclose(targets, expected, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(hold.data.qpos, swim.data.qpos)
        np.testing.assert_array_equal(hold.data.qvel, swim.data.qvel)


def test_observation_uses_current_heading_and_wet_state():
    env = FinHoldEnv()
    start, _ = env.reset(seed=42)
    assert start.shape == (124,) and start.dtype == np.float32
    action = np.array([0.5, -1, -0.5, 0.75])
    obs, reward, *_ = env.step(action)
    data = env.data
    rotation = data.body("mantle").xmat.reshape(3, 3)
    x, y = rotation[:2, 0] / np.linalg.norm(rotation[:2, 0])
    heading = np.array([[x, y, 0], [-y, x, 0], [0, 0, 1]])
    offset = heading @ (data.body("mantle").subtree_com - env.origin)
    expected = np.r_[
        data.qpos[7:],
        data.qvel[6:],
        -rotation[2],
        data.qvel[3:6],
        heading @ data.qvel[:3],
        heading @ data.qacc[:3],
        np.sin(np.pi / 100),
        np.cos(np.pi / 100),
        offset[2],
        offset[:2],
        np.zeros(3),
    ]
    np.testing.assert_allclose(obs, expected, atol=1e-6)

    # Rotate the entire scene by a quarter turn, including the spawn point and world linear velocity.
    np.testing.assert_array_equal(env.reset(seed=42)[0], start)
    yaw = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    data.qpos[:3] = yaw @ data.qpos[:3]
    data.qvel[:3] = yaw @ data.qvel[:3]
    env.origin[:] = yaw @ env.origin
    mujoco.mju_mulQuat(data.qpos[3:7], np.array([1, 0, 0, 1]) / np.sqrt(2), data.qpos[3:7].copy())
    env.solver.forward(data)
    rotated, rotated_reward, *_ = env.step(action)
    np.testing.assert_allclose(rotated, obs, atol=1e-6)
    assert rotated_reward == pytest.approx(reward)


@pytest.mark.parametrize("crossing", [None, "depth", "drift", "tilt"])
def test_only_a_complete_unbroken_hold_succeeds(crossing):
    env = FinHoldEnv()
    env.reset(seed=42)
    assert env.max_steps == 1000 and env.decision_dt == 0.01
    if crossing == "depth":
        env.data.qpos[2] -= 0.6
    elif crossing == "drift":
        env.data.qpos[0] += 5.1
    elif crossing == "tilt":
        half = np.deg2rad(18) / 2
        env.data.qpos[3:7] = [np.cos(half), np.sin(half), 0, 0]
    env.solver.forward(env.data)
    _, _, terminated, truncated, info = env.step(np.zeros(4))
    assert not terminated and not truncated and not info["is_success"]
    assert info["first_failure"] == crossing
    assert info["within_limits"] == (crossing is None)

    # Exercise the horizon decision from a recovered pose without a full 10 s rollout.
    mujoco.mj_resetData(env.model, env.data)
    env.steps = env.max_steps - 1
    env.data.time = env.steps * env.decision_dt
    env.solver.forward(env.data)
    _, _, terminated, truncated, info = env.step(np.zeros(4))
    assert truncated and not terminated and info["is_success"] == (crossing is None)
    assert info["first_failure"] == crossing
    assert info["within_limits"]
    if crossing:
        assert info["first_failure_s"] == pytest.approx(0.01)
        field, limit = {"depth": ("peak_vertical_m", 0.5), "drift": ("peak_drift_m", 5), "tilt": ("peak_tilt_deg", 15)}[
            crossing
        ]
        assert info[field] > limit
    with pytest.raises(gym.error.ResetNeeded):
        env.step(np.zeros(4))


def test_motion_recording_preserves_transitions_and_reports_physics_faults():
    episodes = []
    traced, plain = FinHoldEnv(on_episode=episodes.append), FinHoldEnv()
    for env in (traced, plain):
        env.reset(seed=37)
    action = np.array([0.3, 0.8, -0.7, 0.1])
    obs, *result = traced.step(action)
    baseline, *expected = plain.step(action)
    np.testing.assert_array_equal(obs, baseline)
    assert result == expected and not episodes
    traced.data.warning.number[0] = 1
    last, reward, terminated, truncated, info = traced.step(action)
    assert terminated and not truncated and info["physics_failure"] and np.isfinite(reward)
    np.testing.assert_array_equal(last, obs)
    (trace,) = episodes
    assert trace["task"] == "hold" and trace["seed"] == 37 and not trace["passed"]
    assert trace["failures"][0]["reason"] == "physics_warning"
    assert len(trace["samples"]) == 2 and trace["actions"][0] == action.tolist()


@pytest.mark.parametrize("fall", ["depth", "tilt"])
def test_large_excursion_ends_the_episode_and_reset_clears_the_failure(fall):
    env = FinHoldEnv()
    env.reset(seed=42)
    if fall == "depth":
        env.data.qpos[2] += 2.1
    else:
        half = np.deg2rad(65) / 2
        env.data.qpos[3:7] = [np.cos(half), np.sin(half), 0, 0]
    env.solver.forward(env.data)
    _, _, terminated, truncated, info = env.step(np.zeros(4))
    assert terminated and not truncated and not info["physics_failure"] and not info["is_success"]
    assert info["first_failure"] == fall
    _, reset = env.reset(seed=42)
    assert reset["within_limits"] and reset["first_failure"] is None and reset["first_failure_s"] is None
