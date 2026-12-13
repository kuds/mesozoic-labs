"""Offline, single-node RC models fitted independently to measured sensors.

A power sample is mean dissipated watts over the interval between successive
temperature samples. Run each trial from its own measured initial condition.
A prediction starts cold and carries no state across drives or environments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

_SCHEMA = "mesozoic.robot-thermal/v1"
_COOL_RISE = 1.0  # Degrees C above ambient, assuming shutdown with zero loss.


@dataclass(frozen=True)
class _Trial:
    kind: str
    ambient: float
    loss: np.ndarray
    rise: np.ndarray


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("expected finite thermal measurement")
    return float(value)


def _series(values: object) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or not array.size or array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError("expected nonempty finite thermal series")
    return array.astype(float, copy=False)


def _trials(rows: list[dict], channel: str, dt: float, limit: float, tolerance: float) -> list[_Trial]:
    trials = []
    for row in rows:
        kind = row.get("kind")
        if kind not in ("hold", "motion", "acceleration", "braking", "cooling"):
            raise ValueError("unknown thermal trial kind")
        ambient = _number(row.get("ambient_c"))
        loss = _series(row.get("loss_w"))
        temp = _series(row.get(f"{channel}_c"))
        if _number(row.get("dt_s")) != dt or temp.size != loss.size + 1:
            raise ValueError("thermal trials require a common interval and N + 1 temperatures")
        if not -273.15 < ambient < limit or np.any(temp <= -273.15) or np.any(loss < 0):
            raise ValueError("invalid ambient, temperature or loss")
        trials.append(_Trial(kind, ambient, loss, temp - ambient))

    if not any(
        t.kind == "hold" and t.rise[-1] > t.rise[0] and abs(t.rise[0]) <= tolerance and np.count_nonzero(t.loss) >= 2
        for t in trials
    ):
        raise ValueError("missing heating hold starting at ambient")
    if not any(t.kind == "motion" and np.count_nonzero(np.diff(t.loss)) >= 2 for t in trials):
        raise ValueError("missing repeated motion with varying losses")
    if not any(t.kind == "cooling" and t.rise[0] > t.rise[-1] and t.rise[0] > 0 for t in trials):
        raise ValueError("missing falling cooling trace")
    return trials


def _simulate(initial: float, loss: np.ndarray, resistance: float, gain: float) -> np.ndarray:
    rise = np.empty(len(loss) + 1)
    rise[0] = initial
    for i, target in enumerate(resistance * loss):
        rise[i + 1] = rise[i] + gain * (target - rise[i])
    if not np.all(np.isfinite(rise)):
        raise ValueError("nonfinite thermal response")
    return rise


def _support(train: list[_Trial], held: list[_Trial], dt: float) -> dict:
    # Use the common measured envelope. Shutdown is a separate forecast:
    # cap its starting temperature and duration to a complete zero-loss test.
    splits = (train, held)
    active = [[t for t in split if t.kind != "cooling"] for split in splits]
    cooling = [
        [t for t in split if t.kind == "cooling" and not t.loss.any() and t.rise[-1] <= _COOL_RISE < t.rise[0]]
        for split in splits
    ]
    support: dict = {
        "dt_s": dt,
        "min_ambient_c": max(min(t.ambient for t in split) for split in active),
        "max_ambient_c": min(max(t.ambient for t in split) for split in active),
        "min_loss_w": float(max(min(t.loss.min() for t in split) for split in splits)),
        "max_loss_w": float(min(max(t.loss.max() for t in split) for split in active)),
        "max_rise_c": float(min(max(t.rise.max() for t in split) for split in active)),
        "max_duration_s": dt * min(max(len(t.loss) for t in split) for split in active),
        "cooling": [
            [{"ambient_c": t.ambient, "start_rise_c": float(t.rise[0]), "duration_s": dt * len(t.loss)} for t in split]
            for split in cooling
        ],
    }
    if support["min_ambient_c"] > support["max_ambient_c"] or support["min_loss_w"] > support["max_loss_w"]:
        raise ValueError("no common thermal support")
    return support


def _errors(errors: list[np.ndarray]) -> dict:
    residual = np.concatenate(errors)
    return {
        "samples": len(residual),
        "max_error_c": float(np.max(np.abs(residual))),
        "rmse_c": float(np.sqrt(np.mean(residual**2))),
    }


def fit_thermal(fit: list[dict], validation: list[dict], *, channel: str, limit_c: float, tolerance_c: float) -> dict:
    """Identify a passive RC and check full held-out traces without resetting at measurements."""
    if channel not in ("case", "winding") or not fit or not validation:
        raise ValueError("require sensor channel, fit and validation thermal trials")
    dt = _number(fit[0].get("dt_s"))
    if dt <= 0 or _number(tolerance_c) <= 0:
        raise ValueError("thermal interval and tolerance must be positive")
    limit_c = _number(limit_c)
    train = _trials(fit, channel, dt, limit_c, tolerance_c)
    held = _trials(validation, channel, dt, limit_c, tolerance_c)

    # Exact interval solution with piecewise constant power:
    # Δrise = -gain * rise + gain * R * loss, gain = 1 - exp(-dt/tau).
    design = np.vstack([np.column_stack((-t.rise[:-1], t.loss)) for t in train])
    response = np.concatenate([np.diff(t.rise) for t in train])
    try:
        (gain, slope), _, rank, _ = np.linalg.lstsq(design, response, rcond=None)
    except np.linalg.LinAlgError as exc:
        raise ValueError("thermal fit failed") from exc
    if rank != 2 or not 0 < gain < 1 or not slope > 0:
        raise ValueError("unidentified or nonphysical thermal coefficients")
    resistance = float(slope / gain)
    tau = -dt / math.log1p(-gain)
    if not math.isfinite(resistance) or not math.isfinite(tau) or tau <= 0:
        raise ValueError("nonfinite thermal coefficients")

    by_kind: dict[str, list[np.ndarray]] = {}
    for trial in held:
        predicted = _simulate(trial.rise[0], trial.loss, resistance, gain)
        by_kind.setdefault(trial.kind, []).append(predicted[1:] - trial.rise[1:])
    overall = _errors([error for errors in by_kind.values() for error in errors])
    if overall["max_error_c"] > tolerance_c:
        raise ValueError(f"{channel} validation error {overall['max_error_c']:.6g} C exceeds {tolerance_c} C")
    return {
        "schema": _SCHEMA,
        "channel": channel,
        "limit_c": limit_c,
        "tolerance_c": tolerance_c,
        "resistance_c_per_w": resistance,
        "tau_s": tau,
        "validation_max_error_c": overall["max_error_c"],
        "validation_rmse_c": overall["rmse_c"],
        "validation_by_kind": {kind: _errors(errors) for kind, errors in by_kind.items()},
        "support": _support(train, held, dt),
    }


def _cooldown(end_rise: float, ambient: float, tau: float, support: dict) -> float | None:
    if end_rise <= _COOL_RISE:
        return 0.0
    duration = tau * math.log(end_rise / _COOL_RISE)
    for split in support["cooling"]:
        eligible = [t["ambient_c"] for t in split if end_rise <= t["start_rise_c"] and duration <= t["duration_s"]]
        if not eligible or not min(eligible) <= ambient <= max(eligible):
            return None
    return duration


def predict_thermal(profile: dict, losses_w: np.ndarray, dt: float, ambient_c: float) -> dict:
    """Cold-start forecast. Uncertainty is the worst held-out absolute error, not a confidence bound."""
    if profile.get("schema") != _SCHEMA or profile.get("channel") not in ("case", "winding"):
        raise ValueError("unknown thermal model")
    support = profile["support"]
    loss = _series(losses_w)
    dt = _number(dt)
    ambient_c = _number(ambient_c)
    duration = len(loss) * dt
    if (
        not math.isclose(dt, support["dt_s"], rel_tol=1e-12)
        or not support["min_ambient_c"] <= ambient_c <= support["max_ambient_c"]
        or loss.min() < support["min_loss_w"] - 1e-12
        or loss.max() > support["max_loss_w"] + 1e-12
        or loss.min() < 0
        or duration > support["max_duration_s"] + 1e-12
    ):
        raise ValueError("outside thermal sampling, ambient, loss or duration support")

    resistance = _number(profile["resistance_c_per_w"])
    tau = _number(profile["tau_s"])
    threshold = _number(profile["limit_c"]) - ambient_c
    if min(resistance, tau, threshold) <= 0:
        raise ValueError("invalid thermal model")
    gain = -math.expm1(-dt / tau)
    rise = _simulate(0.0, loss, resistance, gain)
    # Roundoff in the fitted coefficients can turn an exact touch into a
    # missed limit or a whole interval of spurious dwell at equilibrium.
    rise[np.isclose(rise, threshold, rtol=1e-12, atol=0)] = threshold
    peak = float(rise.max())
    if peak > support["max_rise_c"] + 1e-12:
        raise ValueError("outside observed temperature rise support")

    # Within each interval rise is monotone. Integrate only the hot portion
    # of crossing intervals, including those that start or end at the limit.
    hot = rise > threshold
    crossing = hot[:-1] != hot[1:]
    fraction = (threshold - rise[:-1][crossing]) / np.diff(rise)[crossing]
    offsets = np.clip(-tau * np.log1p(-gain * fraction), 0, dt)
    above = dt * np.count_nonzero(hot[:-1] & hot[1:]) + np.sum(np.where(hot[:-1][crossing], offsets, dt - offsets))
    hit = np.flatnonzero(rise >= threshold)
    first = None
    if hit.size:
        k = int(hit[0])
        first = k * dt if rise[k] == threshold else (k - 1) * dt + float(offsets[0])

    mean_loss = float(loss.mean())
    steady = resistance * mean_loss
    constant = None
    if threshold < steady and threshold <= support["max_rise_c"]:
        seconds = -tau * math.log1p(-threshold / steady)
        if seconds <= support["max_duration_s"]:
            constant = seconds
    return {
        "initial_c": ambient_c,
        "duration_s": duration,
        "peak_c": ambient_c + peak,
        "end_c": ambient_c + float(rise[-1]),
        "limit_c": profile["limit_c"],
        "headroom_c": threshold - peak,
        "time_above_s": float(above),
        "time_to_limit_s": first,
        "mean_loss_w": mean_loss,
        "constant_loss_time_to_limit_s": constant,
        "cooldown_target_c": ambient_c + _COOL_RISE,
        "cooldown_s": _cooldown(float(rise[-1]), ambient_c, tau, support),
        "uncertainty_c": profile["validation_max_error_c"],
    }
