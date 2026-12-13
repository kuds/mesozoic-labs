"""Synthetic joint-output bench trials for one powered drive."""

import json

import numpy as np
import pytest

from environments.shared.gait.robot_electrical import fit_drive, predict_drive

LIMITS = {"phase_a": 0.01, "loss_w": 0.01, "bus_a": 0.001}


def _trial(kind, torque, speed, volts):
    t, s, v = (np.asarray(x) for x in (torque, speed, volts))
    p = t * s
    heat = 0.1 + 0.2 * t**2 + 0.01 * s**2 + np.where(p > 0, 0.15 * p, -0.25 * p)
    return {
        "kind": kind,
        "dt_s": 0.001,
        "ambient_c": 27,
        "torque_nm": torque,
        "speed_rad_s": speed,
        "voltage_v": volts,
        "phase_a": (2 * np.abs(t)).tolist(),
        "loss_w": heat.tolist(),
        "bus_a": ((p + heat) / v).tolist(),
    }


def _bench(load):
    return [
        _trial("hold", [0, -load, load], [0, 0, 0], [48, 46, 49]),
        _trial("acceleration", [1, -2, 2], [1, -4, 4], [46, 47, 48]),
        _trial("braking", [-2, 2], [4, -4], [48, 49]),
        _trial("motion", [0, load], [1, 0], [48, 47]),
        {"kind": "cooling", "loss_w": [0]},
    ]


def test_signed_power_and_idle_losses_survive_json_round_trip():
    held_out = _bench(3)
    held_out[2]["bus_a"][0] += 0.0005
    profile = json.loads(json.dumps(fit_drive(_bench(4), held_out, tolerances=LIMITS), allow_nan=False))
    assert profile["fit_samples"] == profile["validation_samples"] == 10
    assert profile["reference_voltage_v"] == 47.5
    assert profile["max_abs_error"]["bus_a"] == pytest.approx(0.0005)
    assert profile["max_abs_error_by_kind"]["braking"]["bus_a"] == pytest.approx(0.0005)
    torque = np.array([0, -3, 2, -2, -0.1])
    speed = np.array([0, 0, 3, 3, 0.1])
    voltage = np.array([47, 48, 49, 46, 47])
    result = predict_drive(profile, torque, speed, voltage)
    np.testing.assert_allclose(result["phase_a"], [0, 6, 4, 4, 0.2])
    np.testing.assert_allclose(result["loss_w"], [0.1, 1.9, 1.89, 2.49, 0.1046])
    np.testing.assert_allclose(voltage * result["bus_a"], torque * speed + result["loss_w"])
    assert result["bus_a"][3] < 0 < result["bus_a"][4]  # Only the stronger braking event returns power.
    np.testing.assert_allclose(predict_drive(profile, torque, speed, 48)["bus_a"] * 48, result["bus_a"] * voltage)


@pytest.mark.parametrize("fit,held_out", [(4, 3), (3, 4)])
def test_rejects_extrapolation_in_either_split(fit, held_out):
    profile = fit_drive(_bench(fit), _bench(held_out), tolerances=LIMITS)
    for t, s, v in [(3.5, 0, 48), (-3.5, 0, 48), (0, -5, 48), (0, 0, 50), (3, 3, 48), (3, -3, 48)]:
        with pytest.raises(ValueError, match="range"):
            predict_drive(profile, np.array([0, t]), np.array([0, s]), v)
    with pytest.raises(ValueError, match="synchronized"):
        predict_drive(profile, np.ones(2), np.ones(1), 48)
    with pytest.raises(ValueError, match="finite"):
        predict_drive(profile, np.ones(2), np.ones(2), np.array([48, np.nan]))


@pytest.mark.parametrize("channel", ["torque_nm", "speed_rad_s", "voltage_v", "phase_a", "loss_w", "bus_a"])
@pytest.mark.parametrize("split", [0, 1])
def test_rejects_one_bad_observation_in_one_trial(channel, split):
    trials = [_bench(4), _bench(3)]
    trials[split][2][channel][1] = np.nan
    with pytest.raises(ValueError, match=channel):
        fit_drive(*trials, tolerances=LIMITS)


@pytest.mark.parametrize("index,key", [(0, "phase_a"), (1, "loss_w"), (2, "bus_a"), (3, "phase_a")])
def test_peak_error_cannot_hide_in_an_average(index, key):
    trials = _bench(3)
    trials[index][key][-1] += 1.1 * LIMITS[key]
    with pytest.raises(ValueError, match=f"Held-out {trials[index]['kind']} {key}"):
        fit_drive(_bench(4), trials, tolerances=LIMITS)


def test_requires_coherent_measurements_and_genuine_validation_cases():
    fit, validation = _bench(4), _bench(3)
    with pytest.raises(ValueError, match="Missing hold"):
        fit_drive(fit, validation[1:], tolerances=LIMITS)
    validation[1]["kind"], validation[2]["kind"] = "braking", "acceleration"
    with pytest.raises(ValueError, match="loaded braking"):
        fit_drive(fit, validation, tolerances=LIMITS)
    fit[2]["bus_a"][0] *= -1
    with pytest.raises(ValueError, match="power balance"):
        fit_drive(fit, _bench(3), tolerances=LIMITS)
    fit[2]["bus_a"].pop()
    with pytest.raises(ValueError, match="Misaligned"):
        fit_drive(fit, _bench(3), tolerances=LIMITS)


def test_requires_independent_observations_and_finite_limits():
    sparse = [_trial(kind, [1, 1], [s, s], [47, 48]) for kind, s in [("hold", 0), ("acceleration", 1), ("braking", -1)]]
    with pytest.raises(ValueError, match="independent"):
        fit_drive(sparse, _bench(3), tolerances=LIMITS)
    with pytest.raises(ValueError, match="finite"):
        fit_drive(_bench(4), _bench(3), tolerances={**LIMITS, "phase_a": np.inf})


def test_rejects_unknown_schema_negative_loss_and_nonfinite_support():
    profile = fit_drive(_bench(4), _bench(3), tolerances=LIMITS)
    inputs = (np.zeros(1), np.zeros(1), 48.0)
    with pytest.raises(ValueError, match="profile"):
        predict_drive({**profile, "schema": "future"}, *inputs)
    profile["ranges"]["voltage_v"][1] = np.nan
    with pytest.raises(ValueError, match="voltage_v"):
        predict_drive(profile, *inputs)
    profile["coefficients"]["idle_w"] = -0.1
    with pytest.raises(ValueError, match="coefficients"):
        predict_drive(profile, *inputs)
