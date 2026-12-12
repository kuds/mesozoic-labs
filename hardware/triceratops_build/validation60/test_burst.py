"""Verify burst timing, measured travel and the return to supported stance."""

import csv
from pathlib import Path

import numpy as np
import pytest

if __package__:
    from .burst import MODELS, RAMP, STRIDES, scenarios
    from .trials import EFF, motors, trial
else:
    from burst import MODELS, RAMP, STRIDES, scenarios
    from trials import EFF, motors, trial


def test_burst_from_standing():
    case = MODELS["design"]
    samples = []

    def record(i, m, d):
        samples.append((d.ctrl[:12].copy(), d.actuator_force[:12].copy(), d.body("chassis").xpos[0]))

    row = trial(case, "run", cycles=STRIDES, burst_ramp=RAMP, capture=record)
    assert row["settled"] and row["flights_20ms"] >= 2 * STRIDES - 1
    assert row["mps"] == pytest.approx(0.49, abs=0.01)
    assert row["full_s"] == 2.24 and row["command_s"] == 4.8
    assert 0 < row["braking_x_m"] < 0.40
    assert samples[-1][-1] - samples[520][-1] == pytest.approx(row["travel_x_m"], abs=1e-6)
    controls = np.array([s[0] for s in samples])
    assert not controls[:521].any() and controls[530].any()
    assert controls[5310].any() and not controls[5320:].any()
    torque = np.array([s[1] for s in samples])[520:] / EFF
    eq = np.sum((torque / np.where(motors(case), 12, 7.5)) ** 2, axis=0) * case.dt
    assert row["equiv_s"] == pytest.approx(max(eq), abs=1e-6)
    assert row["cycle30_fraction"] == pytest.approx(0.753, abs=0.01)
    assert row["cycle30_fraction"] < row["pulse_rms_fraction"] < row["rms_fraction"]
    assert row["gear_fraction"] < 1 and row["peak_load_phase"] == "entry"


def test_invalid_ramp():
    with pytest.raises(ValueError, match="clock"):
        trial(MODELS["design"], "run", cycles=STRIDES, burst_ramp=1.285)


def test_scenarios_match_data():
    with (Path(__file__).parent / "results/bursts.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(list(scenarios()))
    for row, (group, c, cycles, ramp) in zip(rows, scenarios(), strict=True):
        assert (row["group"], row["case"], row["seed"]) == (group, c.name, str(c.seed or ""))
        assert (float(row["ramp_s"]), int(row["cycles"])) == (ramp, cycles)
