"""Short-duty pack estimates at one measured initial charge and ambient temperature.

The static fit includes the resistance between the source and the voltage probe.
Positive current discharges the pack. This model cannot predict changing charge,
long-term recovery or capacity. Only loads supplied in the power matrix count.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

_SCHEMA = "mesozoic.robot-battery/v1"


def _finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _condition(dt: Any, ambient_c: Any, soc: Any) -> dict[str, float]:
    if not all(map(_finite, (dt, ambient_c, soc))) or dt <= 0 or ambient_c <= -273.15 or not 0 <= soc <= 1:
        raise ValueError("invalid battery timestep, ambient or initial state of charge")
    return {"dt_s": float(dt), "ambient_c": float(ambient_c), "soc": float(soc)}


def _trial_condition(trial: dict) -> dict[str, float]:
    return _condition(trial.get("dt_s"), trial.get("ambient_c"), trial.get("soc"))


def _samples(
    trials: list[dict], condition: dict[str, float], bidirectional: bool
) -> tuple[np.ndarray, np.ndarray, int]:
    currents, voltages = [], []
    for trial in trials:
        if _trial_condition(trial) != condition:
            raise ValueError("battery traces must share a timestep, ambient and initial state of charge")
        amps = np.asarray(trial.get("bus_a"))
        volts = np.asarray(trial.get("voltage_v"))
        if amps.ndim != 1 or not amps.size or amps.shape != volts.shape:
            raise ValueError("battery current and voltage must be aligned nonempty vectors")
        if any(x.dtype.kind not in "iuf" or not np.isfinite(x).all() for x in (amps, volts)) or np.any(volts <= 0):
            raise ValueError("battery samples need finite current and positive finite voltage")
        currents.append(amps.astype(float, copy=False))
        voltages.append(volts.astype(float, copy=False))
    current = np.concatenate(currents)
    if current.size < 3:
        raise ValueError("fit and validation each need at least three battery samples")
    if bidirectional and not current.min() < 0 < current.max():
        raise ValueError("fit and validation each need discharge and regeneration pulses")
    if not bidirectional and (current.min() != 0 or current.max() <= 0):
        raise ValueError("discharge-only fit and validation each require idle and discharge with no reverse current")
    return current, np.concatenate(voltages), max(map(len, currents))


def _voltage(open_circuit_v: float, resistance_ohm: float, power_w: np.ndarray) -> np.ndarray:
    # P = V * I, V = Voc - R * I. Only the high-voltage solution tends to Voc at idle.
    discriminant = open_circuit_v**2 - 4 * resistance_ohm * power_w
    if not np.isfinite(discriminant).all() or np.any(discriminant <= 0):
        raise ValueError("battery demand has no stable high-voltage solution")
    voltage: np.ndarray = (open_circuit_v + np.sqrt(discriminant)) / 2
    return voltage


def fit_battery(
    fit: list[dict], validation: list[dict], *, tolerance_v: float, bidirectional: bool = True
) -> dict[str, Any]:
    """Fit voltage droop to signed current. Test the power-to-voltage solve on separate trials."""
    if not fit or not validation or not _finite(tolerance_v) or tolerance_v <= 0:
        raise ValueError("battery requires fit and validation trials and positive voltage tolerance")
    if not isinstance(bidirectional, bool):
        raise ValueError("bidirectional must be a boolean")
    condition = _trial_condition(fit[0])
    current, voltage, fit_steps = _samples(fit, condition, bidirectional)
    held_a, held_v, held_steps = _samples(validation, condition, bidirectional)
    design = np.column_stack((np.ones_like(current), -current))
    coefficients, _, rank, _ = np.linalg.lstsq(design, voltage, rcond=None)
    voc, resistance = map(float, coefficients)
    if rank != 2 or not np.isfinite(coefficients).all() or voc <= 0 or resistance <= 0 or np.ptp(voltage) == 0:
        raise ValueError("battery fit requires positive open-circuit voltage and resistance")
    if 2 * resistance * max(current.max(), held_a.max()) >= voc:
        raise ValueError("battery samples exceed the stable discharge branch")
    residual = _voltage(voc, resistance, held_a * held_v) - held_v
    max_error = float(np.abs(residual).max())
    if max_error > tolerance_v:
        raise ValueError(f"battery held-out voltage error {max_error:g} V exceeds tolerance {tolerance_v:g} V")
    return {
        "schema": _SCHEMA,
        "bidirectional": bidirectional,
        "open_circuit_v": voc,
        "resistance_ohm": resistance,
        "validation_max_error_v": max_error,
        "validation_rmse_v": float(np.sqrt(np.mean(residual**2))),
        "tolerance_v": float(tolerance_v),
        "support": {
            **condition,
            "min_bus_a": float(max(current.min(), held_a.min())),
            "max_bus_a": float(min(current.max(), held_a.max())),
            "max_steps": min(fit_steps, held_steps),
        },
    }


def _rolling_rms(prefix: np.ndarray, dt: float, seconds: int) -> float | None:
    steps = round(seconds / dt)
    if steps < 1 or steps >= len(prefix) or not math.isclose(steps * dt, seconds):
        return None
    return math.sqrt(float((prefix[steps:] - prefix[:-steps]).max()) / steps)


def predict_bus(profile: dict, power_w: np.ndarray, dt: float, ambient_c: float, soc: float) -> dict[str, Any]:
    """Reduce simultaneous signed terminal watts, then solve the shared bus at each step."""
    power = np.asarray(power_w)
    if power.ndim != 2 or not power.size or power.dtype.kind not in "iuf" or not np.isfinite(power).all():
        raise ValueError("battery requires a finite, nonempty time-by-drive power matrix")
    if profile.get("schema") != _SCHEMA or not isinstance(profile.get("bidirectional"), bool):
        raise ValueError("unsupported battery profile")
    support = profile["support"]
    if any(support[key] != value for key, value in _condition(dt, ambient_c, soc).items()):
        raise ValueError("battery operating condition outside calibrated support")
    if len(power) > support["max_steps"]:
        raise ValueError("battery duration outside calibrated support")
    watts = power.sum(axis=1, dtype=float)
    if not profile["bidirectional"] and np.any(watts < 0):
        raise ValueError("discharge-only battery path cannot absorb net reverse power")
    voc = profile["open_circuit_v"]
    volts = _voltage(voc, profile["resistance_ohm"], watts)
    amps = watts / volts
    # Allow roundoff at a measured endpoint after the quadratic solve.
    bounded = np.clip(amps, support["min_bus_a"], support["max_bus_a"])
    if not np.allclose(amps, bounded, atol=0, rtol=1e-12):
        raise ValueError("battery current outside calibrated support")
    prefix = np.r_[0.0, np.cumsum(amps**2)]
    summary = {
        "duration_s": float(len(watts) * dt),
        "peak_bus_a": float(max(0.0, amps.max())),
        "peak_regen_a": float(max(0.0, -amps.min())),
        "peak_bus_w": float(max(0.0, watts.max())),
        "peak_regen_w": float(max(0.0, -watts.min())),
        "rms_bus_a": math.sqrt(float(prefix[-1]) / len(amps)),
        "rolling_1s_rms_a": _rolling_rms(prefix, dt, 1),
        "rolling_5s_rms_a": _rolling_rms(prefix, dt, 5),
        "min_voltage_v": float(volts.min()),
        "max_voltage_v": float(volts.max()),
        "peak_sag_v": float(max(0.0, voc - volts.min())),
        "energy_wh": float(watts.sum() * dt / 3600),
        "discharge_wh": float(np.maximum(0, watts).sum() * dt / 3600),
        "regen_wh": float(np.maximum(0, -watts).sum() * dt / 3600),
        "voltage_uncertainty_v": profile["validation_max_error_v"],
    }
    return {"power_w": watts, "voltage_v": volts, "bus_a": amps, "summary": summary}
