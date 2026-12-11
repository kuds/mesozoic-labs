"""Quiet stance, motion detection and recovery on the revised fore128 candidate."""

import numpy as np
import pytest

from hardware.triceratops_build.rl.hold import BasicHold, hold_env
from hardware.triceratops_build.validation60.expression import NEUTRAL_DEG
from hardware.triceratops_build.validation60.hold_check import trial


def test_basic_hold_is_powered_and_neutral():
    env = hold_env(seconds=1.0)
    try:
        obs, info = env.reset(seed=600)
        assert obs.shape == (57,) and info["command_speed"] == 0
        hold = BasicHold(env)
        with pytest.raises(RuntimeError, match="enter"):
            hold.step()
        env.set_expression("curious")
        hold.enter()
        for tick in range(50):
            _, _, failed, done, info = hold.step()
            assert not failed and done == (tick == 49)
            assert info["expression"] == "neutral"
            assert info["hold_settled"] == (tick >= 19)
        np.testing.assert_allclose(env.leg_ctrl(), env._ctrl_neutral)
        np.testing.assert_allclose(env.data.ctrl[12:], np.deg2rad(NEUTRAL_DEG))
        assert np.abs(env.data.actuator_force[:12]).max() > 1
        assert not hold.active
        with pytest.raises(RuntimeError, match="enter"):
            hold.step()
        env.reset(seed=600)
        hold.enter()
        assert not hold.settled and not hold.step()[-1]["hold_settled"]
        env.reset(seed=600, options={"command_speed": 0.1})
        with pytest.raises(ValueError, match="stationary"):
            hold.enter()
    finally:
        env.close()


def test_motion_invalidates_the_quiet_window():
    env = hold_env()
    try:
        obs, _ = env.reset(seed=600)
        hold = BasicHold(env)
        hold.enter()
        for _ in range(25):
            obs, *_ = hold.step()
        assert hold.settled
        for name, value in (("gyro", 0.2), ("leg_joint_vel", 0.4), ("gravity_body", np.nan)):
            moving = obs.copy()
            env.obs_slots(moving)[name][0] = value
            assert not hold._quiet(moving)
            assert not any(hold._quiet(obs) for _ in range(19))
            assert hold._quiet(obs)
    finally:
        env.close()


def test_hold_recovers_from_four_disturbances():
    row = trial(seed=603, force=10, seconds=10)
    assert row["passed"], row
    assert row["min_foot_N"] > 15 and row["drift_mm"] < 1
    assert row["recovery_s"] <= 0.5
    assert row["peak_drive_ratio"] < 1
    assert row["startup_peak_foot_N"] > 100


def test_strong_push_does_not_pass_a_supported_hold():
    row = trial(seed=600, force=150, seconds=10)
    assert not row["passed"]
