"""Synthetic short-duty battery traces, independent of any real pack or drive."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from environments.shared.gait.robot_battery import fit_battery, predict_bus


def _trace(amps: list[float]) -> dict:
    return {
        "dt_s": 0.5,
        "ambient_c": 20.0,
        "soc": 0.75,
        "bus_a": amps,
        "voltage_v": [40 - 0.1 * a for a in amps],
    }


@pytest.fixture
def profile():
    fit = _trace([0, 12, -6, 5] * 4)
    validation = _trace([0, 10, -8, 1, 9] * 2)
    return fit_battery([fit], [validation], tolerance_v=0.01)


def test_fit_limits_support_to_both_partitions(profile):
    assert profile["bidirectional"] is True
    assert profile["open_circuit_v"] == pytest.approx(40)
    assert profile["resistance_ohm"] == pytest.approx(0.1)
    assert profile["validation_rmse_v"] <= profile["validation_max_error_v"] < 1e-10
    assert profile["support"] == {
        "min_bus_a": -6,
        "max_bus_a": 10,
        "max_steps": 10,
        "dt_s": 0.5,
        "ambient_c": 20.0,
        "soc": 0.75,
    }
    json.dumps(profile, allow_nan=False)


def test_synchronous_net_power_droop_and_energy(profile):
    # Peaks at distinct instants. The third sample has simultaneous motoring and regeneration.
    drives = np.array([[390, 0], [0, 390], [390, -390], [0, -243.6]])
    bus = predict_bus(profile, drives, 0.5, 20, 0.75)
    np.testing.assert_allclose(bus["power_w"], [390, 390, 0, -243.6])
    np.testing.assert_allclose(bus["voltage_v"], [39, 39, 40, 40.6])
    np.testing.assert_allclose(bus["bus_a"], [10, 10, 0, -6])
    s = bus["summary"]
    assert s["peak_bus_a"] == pytest.approx(10)
    assert s["peak_regen_a"] == pytest.approx(6)
    assert s["peak_bus_w"] == 390
    assert s["peak_sag_v"] == pytest.approx(1)
    assert s["discharge_wh"] == pytest.approx(390 / 3600)
    assert s["regen_wh"] == pytest.approx(121.8 / 3600)
    assert s["energy_wh"] == pytest.approx(s["discharge_wh"] - s["regen_wh"])
    assert s["rolling_5s_rms_a"] is None
    json.dumps(s, allow_nan=False)


def test_discharge_only_path_allows_local_energy_exchange_but_rejects_net_reverse_power():
    fit = _trace([0, 10, 0])
    validation = _trace([8, 0, 8])
    pack = fit_battery([fit], [validation], tolerance_v=0.01, bidirectional=False)
    assert pack["bidirectional"] is False
    assert pack["support"]["min_bus_a"] == 0
    drives = np.array([[400, -202.5], [200, -200]])
    bus = predict_bus(pack, drives, 0.5, 20, 0.75)
    np.testing.assert_allclose(bus["bus_a"], [5, 0])
    assert bus["summary"]["regen_wh"] == 0
    # A single reverse step is unsupported even when the whole episode draws net energy.
    drives[1, 1] -= 1
    with pytest.raises(ValueError, match="net reverse power"):
        predict_bus(pack, drives, 0.5, 20, 0.75)


@pytest.mark.parametrize("bad", [[0, 0, 0], [1, 2, 3], [0, 5, -1]])
@pytest.mark.parametrize("split", [0, 1])
def test_discharge_only_requires_idle_and_load_without_regeneration_in_both_splits(bad, split):
    traces = [_trace([0, 10, 0]), _trace([8, 0, 8])]
    traces[split] = _trace(bad)
    with pytest.raises(ValueError, match="idle and discharge"):
        fit_battery([traces[0]], [traces[1]], tolerance_v=0.01, bidirectional=False)


def test_rolling_windows_slide_across_block_boundaries(profile):
    watts = np.array([0, 390, 390, 0, 0, 0, 0, 0, 0, 0])
    s = predict_bus(profile, watts[:, None], 0.5, 20, 0.75)["summary"]
    assert s["rolling_1s_rms_a"] == pytest.approx(10)
    assert s["rolling_5s_rms_a"] == pytest.approx(math.sqrt(20))
    assert s["rms_bus_a"] == pytest.approx(math.sqrt(20))


def test_held_out_error_rejects_bad_regeneration_and_retains_fit():
    fit = _trace([0, 10, -5])
    validation = _trace([0, 8, -3])
    validation["voltage_v"][-1] += 0.5
    with pytest.raises(ValueError, match="held-out voltage error"):
        fit_battery([fit], [validation], tolerance_v=0.1)
    model = fit_battery([fit], [validation], tolerance_v=0.6)
    assert model["resistance_ohm"] == pytest.approx(0.1)
    assert 0.49 < model["validation_max_error_v"] < 0.5


@pytest.mark.parametrize(
    "bad",
    [
        {"bus_a": [0, 1, 2]},
        {"bus_a": [0, 1]},
        {"voltage_v": [40, 40, 40]},
        {"voltage_v": [40, 41, 39]},
        {"voltage_v": [40, 39, np.nan]},
        {"voltage_v": ["40", "39", "40.5"]},
        {"soc": 1.2},
        {"soc": True},
        {"ambient_c": None},
        {"ambient_c": 21.0},
        {"dt_s": 0.1},
    ],
)
def test_reject_invalid_or_unidentifiable_traces(bad):
    with pytest.raises(ValueError):
        fit_battery([_trace([0, 10, -5]) | bad], [_trace([0, 9, -4])], tolerance_v=1)


@pytest.mark.parametrize(
    ("watts", "dt", "ambient", "soc", "reason"),
    [
        ([[400]], 0.5, 20, 0.75, "current"),
        ([[-250]], 0.5, 20, 0.75, "current"),
        ([[5000]], 0.5, 20, 0.75, "stable"),
        ([[0]] * 11, 0.5, 20, 0.75, "duration"),
        ([[0]], 0.5, 20, 0.76, "condition"),
        ([[0]], 0.5, 21, 0.75, "condition"),
        ([[0]], 0.2, 20, 0.75, "condition"),
        ([[np.nan]], 0.5, 20, 0.75, "finite"),
        ([1, 2], 0.5, 20, 0.75, "matrix"),
    ],
)
def test_reject_unsupported_demand(profile, watts, dt, ambient, soc, reason):
    with pytest.raises(ValueError, match=reason):
        predict_bus(profile, np.array(watts), dt, ambient, soc)
