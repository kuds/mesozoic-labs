"""Opt-in expression controls. No hardware, display or PPO checkpoint required."""

import json
from pathlib import Path

import numpy as np
import pytest
from trike_env import MODELS, TrikeEnv, TrikeEnvConfig, make_env

from hardware.triceratops_build.validation60.behavior import SEQUENCE
from hardware.triceratops_build.validation60.expression import NEUTRAL_DEG

FORE = str(MODELS["trike60_C_closed_capsule_fore128"])
ZERO = np.zeros(12)


def config(**changes):
    return TrikeEnvConfig(model_path=FORE, expression_mode="auto").replace(**changes)


def test_explicit_opt_in_and_record():
    legacy = config(expression_mode="off")
    assert "expression_mode" not in legacy.to_dict()
    e = make_env(legacy.to_dict())
    e.reset(seed=601)
    assert e.model.nu == 16
    assert "expression" not in e.step(ZERO)[-1]
    with pytest.raises(RuntimeError, match="expression_mode"):
        e.set_expression("curious")
    with pytest.raises(ValueError, match="fore128"):
        TrikeEnv(expression_mode="auto")
    with pytest.raises(ValueError, match="expression_mode"):
        TrikeEnv(config(expression_mode="bad"))
    expressive = make_env(config().to_dict())
    assert expressive.cfg.expression_mode == "auto"
    assert expressive.action_space.shape == e.action_space.shape == (12,)
    assert expressive.observation_space == e.observation_space
    assert expressive.nominal_mass == pytest.approx(15.5)
    assert expressive.model.nu == 19
    with pytest.raises(ValueError, match="Unknown gesture"):
        expressive.set_expression("bad")


def test_preset_runs_full_automatic_sequence():
    preset = Path(__file__).resolve().parents[2] / "validation60" / "expressive_hold.json"
    e = make_env(dict(model_path=FORE, **json.loads(preset.read_text())))
    obs, info = e.reset(seed=602)
    assert obs.shape == (57,)
    assert info["command_speed"] == 0
    expected = {round(t / e.dt): cue for t, cue in SEQUENCE}
    poses = []
    for step in range(800):
        obs, _, failed, done, info = e.step(ZERO)
        assert not failed and done == (step == 799)
        assert np.isfinite(obs).all()
        if step in expected:
            assert info["expression"] == expected[step]
        if step >= 25:
            assert info["foot_contacts"].all()
        poses.append(e.data.actuator_length[12:].copy())
    spans = np.rad2deg(np.ptp(poses, axis=0))
    assert (spans > [19, 30, 9, 5, 8, 40, 40]).all()


def test_leg_commands_delay_rng_and_interruptible_cues():
    # Start from identical randomized states. Check the two command paths independently.
    a, b = TrikeEnv(config()), TrikeEnv(config(expression_mode="neutral"))
    opts = {"command_speed": 0.0, "delay_steps": 11}
    start, _ = a.reset(seed=31, options=opts)
    other, _ = b.reset(seed=31, options=opts)
    np.testing.assert_array_equal(start, other)
    a.set_expression("curious")
    history = []
    a.substep_hook = lambda e: history.append(e.data.ctrl.copy())
    action = np.linspace(-0.02, 0.02, 12)
    for i in range(100):
        if i == 52:
            a.set_expression("graze")
        a.step(action)
        b.step(action)
        np.testing.assert_array_equal(a.leg_ctrl(), b.leg_ctrl())
    assert a.np_random.bit_generator.state == b.np_random.bit_generator.state
    trace = np.asarray(history)
    assert np.flatnonzero(trace[:, 0])[0] == 11
    # Trims apply immediately, the first nonzero yaw sample follows the 11 ms delay.
    assert np.flatnonzero(trace[:, 13])[0] == 20 + 11
    assert np.max(abs(np.rad2deg(np.diff(trace[:, 13])))) <= 0.901
    assert np.ptp(trace[:, 13]) > 0.22
    np.testing.assert_allclose(b.data.ctrl[12:], np.deg2rad(NEUTRAL_DEG))
    reset, _ = a.reset(seed=31, options=opts)
    np.testing.assert_array_equal(start, reset)
    assert a.step(ZERO)[-1]["expression"] == "idle"
    np.testing.assert_allclose(a.data.ctrl[12:], np.deg2rad(NEUTRAL_DEG))


@pytest.mark.parametrize("sign", [-1, 1])
def test_turn_steers_gaze_and_suppresses_chewing(sign):
    e = TrikeEnv(config(command_mode="heading", terrain_boxes=3))
    e.reset(seed=10, options={"command_target": (sign * 0.5, 0.12)})
    for _ in range(80):
        _, _, _, _, info = e.step(ZERO)
    assert info["command_yaw_rate"] * sign > 0
    assert e.data.joint("neck_yaw").qpos[0] * sign > 0.22
    assert abs(e.data.joint("jaw").qpos[0]) < 0.01
    assert e.model.nmocap == 3
