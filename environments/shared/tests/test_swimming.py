"""Open-water behavior, command and measurement contracts, independent of the learner."""

import json

import gymnasium as gym
import mujoco
import numpy as np
import pytest

from examples.nanaimoteuthis_haggarti.hold import FinHoldEnv
from examples.shared.swimming import BEHAVIORS, SPECIES, SwimmingEnv


@pytest.mark.parametrize("species", SPECIES)
@pytest.mark.parametrize("behavior", BEHAVIORS)
def test_free_root_and_reproducible_commands(species, behavior):
    env = SwimmingEnv(species, behavior)
    assert env.model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
    assert env.model.opt.density > 0 and env.model.nbody > 1
    assert env.action_space.shape == (len(env.action_names),) == (4,)
    assert env.observation_space.shape == ((124,) if species == SPECIES[0] else (340,))
    action = np.full(4, 0.2, np.float32)
    with pytest.raises(gym.error.ResetNeeded):
        env.step(action)
    first, start = env.reset(seed=9001)
    for bad in (np.ones(1), np.zeros(5), np.full(4, np.nan), np.full(4, 2)):
        with pytest.raises(ValueError):
            env.step(bad)
    obs, reward, term, trunc, info = env.step(action)
    assert env.observation_space.contains(obs) and np.isfinite(obs).all()
    assert not term and not trunc and not info["physics_failure"]
    assert reward == sum(info["reward_terms"].values())
    assert env.data.time == pytest.approx(0.1)
    assert env.data.ncon == 0
    if behavior in ("hold", "recover"):
        assert not first[-3:].any()
    else:
        assert first[-3] > 0 and first[-1] < 0
    np.testing.assert_array_equal(first, env.reset(seed=9001)[0])
    np.testing.assert_array_equal(obs, env.step(action)[0])
    if behavior == "follow_direction":
        assert start["target_heading_deg"] < 0 < env.reset(seed=8006)[1]["target_heading_deg"]


def test_compatible_inputs_for_fin_hold_and_swimming():
    hold = FinHoldEnv()
    swim = SwimmingEnv(SPECIES[0], "locomote")
    for seed in (9001, None):
        a, start = hold.reset(seed=seed)
        b, other = swim.reset(seed=seed, options={"target_speed_m_s": 0})
        assert start["seed"] == other["seed"]
        np.testing.assert_array_equal(a, b)
        for action in [np.zeros(4), np.full(4, 0.63)]:
            obs, reward, *_ = hold.step(action)
            other_obs, other_reward, *_ = swim.step(action)
            np.testing.assert_array_equal(obs, other_obs)
            assert reward == pytest.approx(other_reward)


@pytest.mark.parametrize("species", SPECIES)
def test_follow_direction_reports_signed_offsets_and_rejects_unreachable_options(species):
    env = SwimmingEnv(species, "follow_direction")
    for options in (
        {"target_heading_deg": 16},
        {"target_heading_deg": np.nan},
        {"target_speed_m_s": -1},
        {"target_speed_m_s": np.inf},
        {"target_speed_m_s": 0},
        {"unrecognized": 1},
    ):
        with pytest.raises(ValueError):
            env.reset(options=options)
    left, info = env.reset(seed=17, options={"target_heading_deg": 5, "target_speed_m_s": env.cruise})
    right, other = env.reset(seed=17, options={"target_heading_deg": -5, "target_speed_m_s": env.cruise})
    assert info["heading_error_deg"] == pytest.approx(5)
    assert other["heading_error_deg"] == pytest.approx(-5)
    np.testing.assert_array_equal(left[:-3], right[:-3])
    assert left[-1] == -right[-1] > 0 and left[-3] == right[-3] > 0
    assert info["first_failure"] is None and not info["scored"]
    # Removing propulsion cannot pass by staying still with good trim.
    env.steps = 99
    env.data.time = 9.9
    *_, info = env.step(np.zeros(4))
    assert info["scored"] and info["first_failure"] == "heading" and info["first_failure_s"] == 10
    assert not info["within_limits"] and not info["is_success"]


@pytest.mark.parametrize("species", SPECIES)
def test_recovery_applies_one_second_of_signed_force_and_checks_return_to_station(species):
    env = SwimmingEnv(species, "recover")
    zero = np.zeros(4)
    with pytest.raises(ValueError):
        env.reset(options={"target_speed_m_s": 0.01})
    env.reset(seed=9001)
    assert env.push < 0
    for _ in range(20):
        *_, info = env.step(zero)
    assert info["scored"]
    before = info["vertical_m"]
    for _ in range(10):
        *_, info = env.step(zero)
        assert not info["scored"]
    assert info["vertical_m"] < before and not env.mantle.xfrc_applied.any()
    # The transient is excluded, then the same depth miss sticks after recovery.
    env.data.qpos[2] = env.origin[2] - 2 * env.depth
    *_, info = env.step(zero)
    assert info["first_failure"] is None and not info["within_limits"]
    env.steps = 99
    env.data.time = 9.9
    *_, info = env.step(zero)
    assert info["first_failure"] == "depth" and info["first_failure_s"] == 10
    env.data.qpos[2] = env.model.qpos0[2]
    *_, info = env.step(zero)
    assert info["first_failure"] == "depth" and not info["is_success"]
    env.reset(seed=8006)
    assert env.push > 0


@pytest.mark.parametrize("species", SPECIES)
@pytest.mark.parametrize("dt", [0.004, 0.001])
def test_forces_are_observational_and_a_failed_interval_stays_out_of_the_trace(species, dt):
    recorded = []
    env = SwimmingEnv(species, "locomote", timestep_s=dt, on_episode=recorded.append, record_forces=True)
    plain = SwimmingEnv(species, "locomote", timestep_s=dt)
    opts = {"target_speed_m_s": 0.75 * env.cruise, "target_heading_deg": 0}
    obs, info = env.reset(seed=4, options=opts)
    np.testing.assert_array_equal(obs, plain.reset(seed=4, options=opts)[0])
    action = np.full(4, 0.1)
    expected = plain.step(action)
    actual = env.step(action)
    np.testing.assert_array_equal(actual[0], expected[0])
    assert actual[1:] == expected[1:]
    env.data.warning.number[0] = 1
    obs, reward, term, trunc, failure = env.step(action)
    assert failure["physics_failure"] and failure["first_failure"] == "physics_warning"
    assert term and not trunc and reward == -10 and actual[-1]["reward_terms"].keys() == failure["reward_terms"].keys()
    np.testing.assert_array_equal(obs, actual[0])
    (trace,) = recorded
    json.dumps(trace, allow_nan=False)
    assert not trace["passed"] and trace["duration_s"] == 0.1
    assert len(trace["actions"]) == len(trace["samples"]) == 2
    assert "water_vertical_N" not in trace["samples"][0]
    sample = trace["samples"][1]
    assert sample["positive_actuator_work_J"] >= 0
    assert np.isfinite([sample["water_vertical_N"], sample["water_forward_N"]]).all()
    with pytest.raises(gym.error.ResetNeeded):
        env.step(action)


def test_swimmer_validation_and_seeded_hover():
    for args in ((SPECIES[0], "unknown"), ("other", "hold")):
        with pytest.raises(ValueError):
            SwimmingEnv(*args)
    with pytest.raises(ValueError):
        SwimmingEnv(SPECIES[0], "hold", timestep_s=0.003)
    with pytest.raises(ValueError):
        SwimmingEnv(SPECIES[0], "hold", record_forces=True)
    env = SwimmingEnv(SPECIES[0], "locomote")
    obs, info = env.reset(seed=4)
    assert info["target_speed_m_s"] == info["target_heading_deg"] == 0 and not obs[-3:].any()


def test_shortened_trial_cannot_pass_during_settling():
    trace = []
    env = SwimmingEnv(SPECIES[0], "follow_direction", on_episode=trace.append)
    env.max_steps = 1
    env.reset(seed=8006)
    *_, terminated, truncated, info = env.step(np.zeros(4))
    assert truncated and not terminated and not info["is_success"]
    assert not trace[0]["passed"] and trace[0]["first_failure"] == "incomplete"
    assert trace[0]["first_failure_s"] == trace[0]["duration_s"] < trace[0]["horizon_s"]
