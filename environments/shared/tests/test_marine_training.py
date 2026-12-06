"""Exercise the pilot environments through the same API used by on-policy training."""

import gymnasium as gym
import numpy as np
import pytest

from examples.keuppia_levante.training import TendonReachEnv
from examples.nanaimoteuthis_haggarti.training import FinHeadingEnv


@pytest.mark.parametrize("env_type", [TendonReachEnv, FinHeadingEnv])
def test_seeded_reset_restores_full_state_and_rejects_invalid_actions(env_type):
    env = env_type()
    with pytest.raises(gym.error.ResetNeeded):
        env.step(np.zeros(1))
    initial, info = env.reset(seed=7)
    assert env.observation_space.contains(initial)
    for bad in ([np.nan], [], [1.1], [0.0, 0.0]):
        with pytest.raises(ValueError):
            env.step(bad)
    action = np.array([-0.65], dtype=np.float32)
    first = env.step(action)
    env.step(action)
    restarted, new_info = env.reset(seed=7)
    np.testing.assert_array_equal(restarted, initial)
    assert new_info == info
    repeat = env.step(action)
    np.testing.assert_array_equal(repeat[0], first[0])
    assert repeat[1:] == first[1:]


@pytest.mark.parametrize(
    ("env_type", "target", "value"), [(TendonReachEnv, "target_y_m", 0.035), (FinHeadingEnv, "target_heading_deg", 12)]
)
def test_feedback_reaches_signed_targets_and_beats_unguided_command(env_type, target, value):
    env = env_type()
    for goal, feedback in ((value, False), (value, True), (-value, True)):
        env.reset(options={target: goal})
        for i in range(env.max_steps):
            action = env.scripted_action() if feedback else np.zeros(1)
            observation, reward, terminated, truncated, info = env.step(action)
            assert np.isfinite(reward) and env.observation_space.contains(observation)
            assert not terminated and not info["physics_failure"]
            assert truncated == (i == env.max_steps - 1)
            assert info["is_success"] == (feedback and truncated)
        assert np.abs(info["hold_error"]) <= (value if not feedback else value / 3) + 1e-8
        with pytest.raises(gym.error.ResetNeeded):
            env.step(action)


@pytest.mark.parametrize(
    ("env_type", "target", "limit"), [(TendonReachEnv, "target_y_m", 0.04), (FinHeadingEnv, "target_heading_deg", 15)]
)
def test_goal_bounds_and_failure_transition(env_type, target, limit):
    env = env_type()
    for opts in ({target: limit * 2}, {target: np.nan}, {"unrecognized": 0.0}):
        with pytest.raises(ValueError):
            env.reset(options=opts)
    env.reset(options={target: 0.0})
    # Exercise the numerical-warning path without injecting a corrupt MuJoCo state.
    env.data.warning.number[0] = 1
    obs, reward, terminated, truncated, info = env.step(np.zeros(1))
    assert env.observation_space.contains(obs) and np.isfinite(reward)
    assert terminated and not truncated and info["physics_failure"] and not info["is_success"]
