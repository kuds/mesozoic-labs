"""Single-request motion diagnostics for the fore128 build."""

import numpy as np
import pytest

from hardware.triceratops_build.validation60.locomote import make_env
from hardware.triceratops_build.validation60.locomote_eval import CASES, _feet, _tracking, trial


def test_fixed_panel_and_tracking_windows():
    assert CASES[0] == (1201, 0.1125, 0.0)
    assert len({seed for seed, _, _ in CASES}) == len(CASES) == 25
    assert sum(speed == 0 for _, speed, _ in CASES) == 5
    times = np.arange(1, 1001) * 0.02
    flags = times >= 3
    straight = _tracking(flags, times, 0.15, 0, 0.3)
    assert straight == dict(tracking_hits=851, tracking_steps=896, tracking_fraction=851 / 896)
    assert _tracking(flags, times, 0.075, -0.26, 0.3)["tracking_steps"] == 852
    assert _tracking(flags, times, 0, 0, 0.3)["tracking_fraction"] == 851 / 950
    assert _tracking([True], [0.02], 0, 0, 0.3)["tracking_fraction"] is None


def test_four_beat_needs_complete_distinct_swings_and_clearance():
    load = np.full((1000, 4), 35.0)
    height = np.zeros_like(load)
    load[:35] = 0  # initial landing
    load[55:64, 1] = 0  # <10 ms rebound
    load[65:80, 3] = 0  # touchdown, not a full swing
    load[-70:, 2] = 0  # no landing
    for i, foot in enumerate([2, 0, 3, 1] * 2):
        start = 100 + 100 * i
        load[start : start + 50, foot] = 0
        height[start : start + 50, foot] = 0.010

    def measure():
        return _feet(load, height, 0, 0.001, 2, 10)

    row = measure()
    assert row["four_beat"] and row["order_fraction"] == 1
    assert row["touchdowns"] == 9 and row["touchdowns_RH"] == 3
    assert row["swings"] == row["clear_swings"] == 8
    height[100:150, 2] = 0.001
    assert not measure()["four_beat"]
    height[100:150, 2] = 0.010
    load[150:250, 2] = 0  # first two beats now land together
    assert not measure()["four_beat"]


def test_zero_action_stand_keeps_one_request_and_tracks():
    env = make_env()
    flags = []

    def observe(env, info):
        assert info["desired_speed"] == 0 and info["delay_steps"] == 10
        flags.append(info["locomote_tracking_ok"])

    try:
        row = trial(env, lambda obs: np.zeros(12), *CASES[-1], on_step=observe)
        assert env.substep_hook is None
        assert row["complete"] and row["seconds"] == 20 and not row["fell"]
        assert row["tracking_fraction"] == sum(flags[50:]) / 950
        assert row["path_m"] >= abs(row["progress_m"])
        assert row["min_foot_N"] > 5 and row["touchdowns"] == 0
        assert not row["four_beat"] and not row["target_clipped"]
        assert row["flight_fraction"] == 0 and row["leg_rms_ratio"] < 1
    finally:
        env.close()


def test_changed_event_rejected_and_hook_restored(monkeypatch):
    env = make_env()
    step = env.step

    def changed(action):
        result = step(action)
        result[-1]["command_event_id"] = env._step_count
        return result

    try:
        monkeypatch.setattr(env, "step", changed)
        with pytest.raises(ValueError, match="fixed request"):
            trial(env, lambda obs: np.zeros(12), *CASES[0])
        assert env.substep_hook is None
    finally:
        env.close()
