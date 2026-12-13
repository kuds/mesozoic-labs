"""Calibrate one drive at the joint, including its installed transmission.

Positive joint power is motoring. Negative power can recharge the bus only
after accounting for losses. Phase current is an RMS magnitude, while bus
current is signed and positive on discharge. The model assumes a constant
joint torque per phase amp and voltage-independent losses within the bench
range. Bench temperatures, hardware identity and trial separation are checked
by the caller. Cooling trials may be unpowered and are excluded here.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

_SCHEMA = "mesozoic.drive-electrical/v1"
_INPUTS = ("torque_nm", "speed_rad_s", "voltage_v")
_OUTPUTS = ("phase_a", "bus_a", "loss_w")
_LOSSES = ("idle_w", "load_w_per_nm2", "drag_w_per_rad_s2", "motoring_loss_per_w", "braking_loss_per_w")
_REQUIRED = ("hold", "acceleration", "braking")


def _number(x: Any, name: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError(f"Expected finite {name}")
    return float(x)


def _samples(x: Any, name: str) -> np.ndarray:
    values = np.asarray(x)
    if values.ndim != 1 or values.size == 0 or values.dtype.kind not in "fiu" or not np.isfinite(values).all():
        raise ValueError(f"Expected finite, nonempty {name} vector")
    return values.astype(float, copy=False)


def _observations(trials: list[dict[str, Any]], limits: dict[str, float]) -> dict[str, np.ndarray]:
    columns: dict[str, list[np.ndarray]] = {k: [] for k in (*_INPUTS, *_OUTPUTS, "mechanical_w", "kind")}
    for trial in trials:
        kind = trial.get("kind")
        if kind == "cooling":
            continue
        if kind not in (*_REQUIRED, "motion"):
            raise ValueError("Unknown drive trial kind")
        if _number(trial.get("dt_s"), "dt_s") <= 0 or _number(trial.get("ambient_c"), "ambient_c") <= -273.15:
            raise ValueError("Invalid drive trial interval or ambient")
        row = {k: _samples(trial.get(k), k) for k in (*_INPUTS, *_OUTPUTS)}
        torque, speed, voltage = (row[k] for k in _INPUTS)
        if any(v.shape != torque.shape for v in row.values()):
            raise ValueError(f"Misaligned channels in {kind} drive trial")
        if np.any(voltage <= 0) or np.any(row["phase_a"] < 0) or np.any(row["loss_w"] < 0):
            raise ValueError("Expected positive voltage and nonnegative phase current and losses")
        power = torque * speed
        if not np.isfinite(power).all():
            raise ValueError("Nonfinite joint power")
        evidence = {"hold": (speed == 0) & (torque != 0), "acceleration": power > 0, "braking": power < 0}
        if kind in evidence and not np.any(evidence[kind]):
            raise ValueError(f"Missing loaded {kind} samples")
        # Measurements of shaft power, signed bus draw and heat must agree
        # within the combined absolute errors of the two measured outputs.
        imbalance = np.abs(voltage * row["bus_a"] - power - row["loss_w"])
        if not np.isfinite(imbalance).all() or np.any(imbalance > voltage * limits["bus_a"] + limits["loss_w"]):
            raise ValueError(f"Inconsistent power balance in {kind} drive trial")
        row.update(mechanical_w=power, kind=np.full(torque.size, kind))
        for key, values in row.items():
            columns[key].append(values)
    if not columns["kind"]:
        raise ValueError("Missing powered drive trials")
    samples = {key: np.concatenate(values) for key, values in columns.items()}
    for kind in _REQUIRED:
        if not np.any(samples["kind"] == kind):
            raise ValueError(f"Missing {kind} drive trial")
    return samples


def _features(torque: np.ndarray, speed: np.ndarray, power: np.ndarray) -> np.ndarray:
    # Copper loss scales with phase current squared. Viscous drag scales
    # with speed squared. Separate transfer losses capture backdriving.
    return np.column_stack((np.ones_like(torque), torque**2, speed**2, np.maximum(power, 0), np.maximum(-power, 0)))


def _evaluate(
    coefficients: dict[str, float], torque: np.ndarray, speed: np.ndarray, voltage: np.ndarray
) -> dict[str, np.ndarray]:
    power = torque * speed
    loss = _features(torque, speed, power) @ [coefficients[k] for k in _LOSSES]
    outputs = {
        "phase_a": np.abs(torque) * coefficients["phase_a_per_nm"],
        "bus_a": (power + loss) / voltage,
        "loss_w": loss,
    }
    if any(not np.isfinite(values).all() for values in outputs.values()):
        raise ValueError("Nonfinite drive prediction")
    return outputs


def fit_drive(
    fit: list[dict[str, Any]], validation: list[dict[str, Any]], *, tolerances: dict[str, float]
) -> dict[str, Any]:
    """Fit five independent loss terms and validate peak error on all powered trials.

    Each split requires a loaded hold, positive-power acceleration and
    negative-power braking. Fitting needs at least five linearly independent
    observations. Support is the intersection of signed torque, speed, power
    and voltage ranges in the two splits. Only fit observations set coefficients.
    """
    limits = {k: _number(tolerances.get(k), k) for k in _OUTPUTS}
    if min(limits.values()) <= 0:
        raise ValueError("Expected positive drive validation tolerances")
    train = _observations(fit, limits)
    test = _observations(validation, limits)
    torque = train["torque_nm"]
    slope = float(np.abs(torque) @ train["phase_a"] / (torque @ torque))
    matrix = _features(torque, train["speed_rad_s"], train["mechanical_w"])
    if not np.isfinite(matrix).all() or not math.isfinite(slope) or slope <= 0:
        raise ValueError("Invalid fitted drive current or load")
    try:
        loss, _, rank, _ = np.linalg.lstsq(matrix, train["loss_w"], rcond=None)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Drive fit failed") from exc
    if rank != len(_LOSSES):
        raise ValueError("Insufficient independent observations for drive loss fit")
    if not np.isfinite(loss).all() or np.any(loss < -1e-10):
        raise ValueError("Invalid drive loss coefficients")
    coefficients = dict(zip(_LOSSES, np.maximum(loss, 0).tolist()), phase_a_per_nm=slope)
    predicted = _evaluate(coefficients, *(test[k] for k in _INPUTS))
    errors = {k: np.abs(test[k] - predicted[k]) for k in _OUTPUTS}
    by_kind = {}
    for kind in sorted(set(test["kind"].tolist())):
        mask = test["kind"] == kind
        by_kind[kind] = {k: float(values[mask].max()) for k, values in errors.items()}
        for key, error in by_kind[kind].items():
            if error > limits[key]:
                raise ValueError(f"Held-out {kind} {key} error {error:g} exceeds {limits[key]:g}")
    ranges = {}
    for key in (*_INPUTS, "mechanical_w"):
        low = max(float(train[key].min()), float(test[key].min()))
        high = min(float(train[key].max()), float(test[key].max()))
        if low > high:
            raise ValueError(f"No shared {key} range")
        ranges[key] = [low, high]
    return {
        "schema": _SCHEMA,
        "coefficients": coefficients,
        "fit_samples": int(torque.size),
        "validation_samples": int(test["kind"].size),
        "tolerances": limits,
        "max_abs_error": {k: float(values.max()) for k, values in errors.items()},
        "max_abs_error_by_kind": by_kind,
        "ranges": ranges,
        "reference_voltage_v": sum(v / 2 for v in ranges["voltage_v"]),
    }


def predict_drive(
    profile: dict[str, Any], torque_nm: np.ndarray, speed_rad_s: np.ndarray, voltage_v: float | np.ndarray
) -> dict[str, np.ndarray]:
    """Predict one synchronized drive trace, rejecting unsupported samples."""
    ranges, coefficients = profile.get("ranges"), profile.get("coefficients")
    if profile.get("schema") != _SCHEMA or not isinstance(ranges, dict) or not isinstance(coefficients, dict):
        raise ValueError("Unsupported electrical drive profile")
    if _number(coefficients.get("phase_a_per_nm"), "phase_a_per_nm") <= 0 or any(
        _number(coefficients.get(k), k) < 0 for k in _LOSSES
    ):
        raise ValueError("Invalid electrical drive coefficients")
    torque = _samples(torque_nm, "torque_nm")
    speed = _samples(speed_rad_s, "speed_rad_s")
    voltage = (
        np.full_like(torque, _number(voltage_v, "voltage_v"))
        if np.isscalar(voltage_v)
        else _samples(voltage_v, "voltage_v")
    )
    if torque.shape != speed.shape or torque.shape != voltage.shape or np.any(voltage <= 0):
        raise ValueError("Expected synchronized drive inputs with positive voltage")
    for key, values in zip((*_INPUTS, "mechanical_w"), (torque, speed, voltage, torque * speed)):
        low, high = _samples(ranges.get(key), key)
        # Allow only floating point roundoff from the shared-bus voltage solve.
        if low > high or not np.allclose(values, np.clip(values, low, high), atol=0, rtol=1e-12):
            raise ValueError(f"Drive {key} outside validated range")
    return _evaluate(coefficients, torque, speed, voltage)
