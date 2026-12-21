"""Deterministic policy action statistics for training screens and Hold reports."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def rms(values: np.ndarray | Sequence[float]) -> float:
    """Root mean square across measured actuators."""
    return float(np.sqrt(np.mean(np.square(values)))) if len(values) else math.nan


def mean_squared_change(changes: np.ndarray) -> float:
    """Sum squared changes over actuators and average over the available pairs or triples."""
    if not changes.size:
        return math.nan
    samples = changes.shape[0] if changes.ndim > 1 else 1
    return float(np.sum(changes * changes)) / samples


def peak_alternating_rms(actions: np.ndarray, window_steps: int) -> float:
    """Largest coherent two-step command amplitude, RMS across normalized action channels.

    A command x[t] = a + b*t + c*(-1)**t has second difference 4*c*(-1)**t.
    Aligning signs before averaging keeps sustained alternation at half the
    control rate while rejecting a static offset and linear drift.
    """
    x = np.asarray(actions, dtype=np.float64)
    if x.ndim != 2 or not x.size or not 3 <= window_steps <= len(x) or not np.isfinite(x).all():
        return math.nan
    second = np.diff(x, n=2, axis=0)
    second[1::2] *= -1
    # Rolling sums keep long endurance replays linear in the number of decisions.
    sums = np.cumsum(np.pad(second, ((1, 0), (0, 0))), axis=0)
    width = window_steps - 2
    amplitude = (sums[width:] - sums[:-width]) / (4 * width)
    return float(np.sqrt(np.square(amplitude).mean(axis=1).max()))


OSCILLATION_FIELDS = ("action_alternating_rms", "action_25hz_rms")


def action_oscillation(actions: np.ndarray, control_hz: int) -> dict[str, float]:
    """Measure both step alternation and the original 25 Hz oscillation over complete seconds.

    At 100 Hz, a 25 Hz signal alternates on the even and odd samples separately.
    Pair these phases as channels and check both possible window alignments.
    RMS combines their energy without cancelling opposite signs.
    """
    alternating = peak_alternating_rms(actions, control_hz)
    fixed = alternating if control_hz == 50 else math.nan
    if control_hz == 100 and math.isfinite(alternating):
        fixed = max(
            peak_alternating_rms(actions[i : i + 2 * n].reshape(n, -1), 50)
            for i in (0, 1)
            if (n := (len(actions) - i) // 2) >= 50
        )
    return {"action_alternating_rms": alternating, "action_25hz_rms": fixed}


def effective_frequency_hz(delta: float, jerk: float, control_dt: float) -> float:
    """For a narrowband signal, jerk/delta = (2 sin(pi f dt))². A flat signal has no frequency."""
    if not (
        math.isfinite(delta)
        and delta > 0
        and math.isfinite(jerk)
        and jerk >= 0
        and math.isfinite(control_dt)
        and control_dt > 0
    ):
        return math.nan
    return math.asin(min(1.0, math.sqrt(jerk / delta) / 2.0)) / (math.pi * control_dt)


class _Moments:
    def __init__(self) -> None:
        self.total = np.empty(0)
        self.squares = np.empty(0)
        self.count = 0

    def add(self, values: np.ndarray) -> None:
        if not self.count:
            self.total = np.zeros_like(values)
            self.squares = np.zeros_like(values)
        self.total += values
        self.squares += values * values
        self.count += 1

    def dc_ac(self) -> tuple[np.ndarray, np.ndarray]:
        """Per-actuator mean and RMS variation around that mean."""
        if not self.count:
            return self.total, self.squares
        dc = self.total / self.count
        return dc, np.sqrt(np.maximum(self.squares / self.count - dc * dc, 0.0))


class ActionStatistics:
    """Pool post-settle steps, differencing only adjacent samples from the same episode."""

    def __init__(self) -> None:
        self.actions = _Moments()
        # A nonlinear map makes the mean control different from the control of the mean action.
        self.controls = _Moments()
        self._history: dict[int, tuple[np.ndarray, np.ndarray | None]] = {}
        self._delta = self._jerk = 0.0
        self._pairs = self._triples = 0

    def reset_history(self, worker: int = 0) -> None:
        self._history.pop(worker, None)

    def record(self, action: np.ndarray, applied_ctrl: np.ndarray | None = None, *, worker: int = 0) -> None:
        """Record one scored step. Break the sequence on a missing or invalid action."""
        action = np.asarray(action, dtype=np.float64).ravel()
        if (
            not action.size
            or not np.isfinite(action).all()
            or (self.actions.count and action.shape != self.actions.total.shape)
        ):
            self.reset_history(worker)
            return
        self.actions.add(action)
        if applied_ctrl is not None:
            ctrl = np.asarray(applied_ctrl, dtype=np.float64).ravel()
            if ctrl.shape == action.shape and np.isfinite(ctrl).all():
                self.controls.add(ctrl)

        # Sum over actuators, as in the smoothness and jerk reward terms.
        prev, older = self._history.get(worker, (None, None))
        if prev is not None:
            self._delta += mean_squared_change(action - prev)
            self._pairs += 1
            if older is not None:
                self._jerk += mean_squared_change(action - 2.0 * prev + older)
                self._triples += 1
        self._history[worker] = action.copy(), prev

    def differences(self) -> tuple[float, float]:
        """Each squared difference has its own sample count. Missing measurements stay unknown."""
        return (
            self._delta / self._pairs if self._pairs else math.nan,
            self._jerk / self._triples if self._triples else math.nan,
        )
