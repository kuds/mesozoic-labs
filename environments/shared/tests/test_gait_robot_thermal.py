"""Synthetic, analytically soluble RC traces, independent of any hardware rating."""

import json
import math

import numpy as np
import pytest

from environments.shared.gait.robot_thermal import fit_thermal, predict_thermal


def _trial(kind, loss, start=0, ambient=20.0):
    # Half the distance to equilibrium every second. Both sensors observe
    # the same time constant and different resistances.
    def measured(resistance):
        rise = [start]
        for watts in loss:
            rise.append((rise[-1] + resistance * watts) / 2)
        return [ambient + x for x in rise]

    return {
        "kind": kind,
        "ambient_c": ambient,
        "dt_s": 1.0,
        "loss_w": loss,
        "case_c": measured(1),
        "winding_c": measured(2),
    }


def _split(peak=8, count=8):
    return [
        _trial("hold", [peak] * count),
        _trial("motion", [1, peak / 2] * (count // 2)),
        _trial("cooling", [0] * count, start=2 * peak),
    ]


def _fit(held=None, channel="case", limit=25):
    return fit_thermal(
        _split(10, 10), _split() if held is None else held, channel=channel, limit_c=limit, tolerance_c=0.1
    )


def test_case_crossings_and_shutdown_are_continuous():
    profile = json.loads(json.dumps(_fit(), allow_nan=False))
    assert profile["resistance_c_per_w"] == pytest.approx(1)
    assert profile["tau_s"] == pytest.approx(1 / math.log(2))
    assert profile["validation_rmse_c"] == pytest.approx(0)
    # Rise goes from 0 to 4, 6, 3, 1.5 C. Hot dwell includes two partial intervals.
    report = predict_thermal(profile, np.array([8, 8, 0, 0]), 1, 20)
    json.dumps(report, allow_nan=False)
    assert report["peak_c"] == pytest.approx(26)
    assert report["headroom_c"] == pytest.approx(-1)
    assert report["end_c"] == pytest.approx(21.5)
    assert report["time_to_limit_s"] == pytest.approx(math.log2(8 / 3))
    assert report["time_above_s"] == pytest.approx(2 + math.log2(6 / 5) - math.log2(8 / 3))
    assert report["mean_loss_w"] == 4
    assert report["constant_loss_time_to_limit_s"] is None
    assert report["cooldown_target_c"] == 21
    assert report["cooldown_s"] == pytest.approx(math.log2(1.5))


def test_independent_sensors_and_forecasts():
    profile = _fit(channel="winding")
    assert profile["resistance_c_per_w"] == pytest.approx(2)
    report = predict_thermal(profile, np.array([4]), 1, 20)
    assert report["time_to_limit_s"] is None
    assert report["constant_loss_time_to_limit_s"] == pytest.approx(math.log2(8 / 3))
    assert report["time_above_s"] == 0
    assert report["headroom_c"] == pytest.approx(1)
    cold = predict_thermal(profile, np.zeros(2), 1, 20)
    assert cold["peak_c"] == cold["initial_c"] == cold["end_c"] == 20
    assert cold["cooldown_s"] == 0
    held = _split()
    del held[0]["winding_c"]
    assert _fit(held)["channel"] == "case"
    with pytest.raises(ValueError):
        _fit(held, channel="winding")


def test_touching_limit_without_exceeding_it():
    report = predict_thermal(_fit(limit=26), np.array([8, 8, 6, 6, 0]), 1, 20)
    assert report["headroom_c"] == 0
    assert report["time_to_limit_s"] == 2
    assert report["time_above_s"] == 0


def test_reject_unsupported_forecasts_even_when_trace_itself_is_supported():
    held = _split()
    held[2] = _trial("cooling", [0, 0], start=16)
    # This constant load would reach the limit beyond the validated horizon.
    report = predict_thermal(_fit(held), np.array([5.001]), 1, 20)
    assert report["end_c"] == pytest.approx(22.5005)
    assert report["constant_loss_time_to_limit_s"] is None
    assert report["cooldown_s"] is None


def test_cooling_requires_matching_ambient_and_zero_losses():
    held = _split()
    held[2] = _trial("cooling", [0] * 8, start=16, ambient=21)
    assert predict_thermal(_fit(held), np.array([6]), 1, 20)["cooldown_s"] is None
    held[2] = _trial("cooling", [0.1] * 8, start=16)
    assert predict_thermal(_fit(held), np.array([6]), 1, 20)["cooldown_s"] is None


def test_refuse_nonphysical_fit():
    train = _split()
    # Alternating above and below ambient cannot be passive RC cooling.
    train[2]["case_c"] = [36, 4] * 4 + [35]
    with pytest.raises(ValueError, match="nonphysical"):
        fit_thermal(train, _split(), channel="case", limit_c=25, tolerance_c=0.1)


def test_validation_uses_whole_trace_without_refitting_or_teacher_forcing():
    held = _split()
    held[1]["case_c"][-2:] = [x + 0.08 for x in held[1]["case_c"][-2:]]
    profile = _fit(held)
    assert profile["resistance_c_per_w"] == pytest.approx(1)
    assert profile["validation_by_kind"]["motion"]["max_error_c"] == pytest.approx(0.08)
    assert profile["validation_rmse_c"] == pytest.approx(math.sqrt(2 * 0.08**2 / 24))
    assert predict_thermal(profile, np.array([1]), 1, 20)["uncertainty_c"] == pytest.approx(0.08)
    # A one-step check from the preceding measurement would miss this drift.
    held[1]["case_c"][-1] += 0.04
    with pytest.raises(ValueError, match="validation error"):
        _fit(held)


@pytest.mark.parametrize(
    "loss,dt,ambient",
    [
        ([], 1, 20),
        ([[1]], 1, 20),
        ([float("nan")], 1, 20),
        ([-1], 1, 20),
        ([8.1], 1, 20),
        ([1] * 9, 1, 20),
        ([1], 0.5, 20),
        ([1], 1, 21),
    ],
)
def test_unsupported_loss_timing_duration_or_ambient(loss, dt, ambient):
    with pytest.raises(ValueError):
        predict_thermal(_fit(), np.array(loss), dt, ambient)


def test_refuse_unseen_temperature_even_within_loss_and_duration_support():
    held = _split()
    held[0] = _trial("hold", [8, 8])
    with pytest.raises(ValueError, match="temperature rise"):
        predict_thermal(_fit(held), np.full(5, 8.0), 1, 20)


@pytest.mark.parametrize("missing", [0, 1, 2])
def test_require_validation_heating_motion_and_cooling(missing):
    held = _split()
    held.pop(missing)
    with pytest.raises(ValueError, match="missing"):
        _fit(held)


@pytest.mark.parametrize(
    "bad", [{"dt_s": 0.5}, {"case_c": [20]}, {"ambient_c": 30}, {"loss_w": [-1] * 8}, {"loss_w": [1] * 8}]
)
def test_refuse_invalid_or_uninformative_motion(bad):
    held = _split()
    held[1].update(bad)
    with pytest.raises(ValueError):
        _fit(held)
