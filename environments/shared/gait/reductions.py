"""NumPy reductions shared by stance metrics and episode telemetry.

The finite statistics ignore missing and infinite samples. They return
NaN when no measurements remain. Use them only for metrics that allow
partial data, since some gate criteria require every sample.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np

from .constants import SATURATION_ABS

NAN = float("nan")


def check_settle(settle_steps: Any) -> int:
    """Validate and normalize the start of the evaluation window."""
    if isinstance(settle_steps, bool) or int(settle_steps) != settle_steps or settle_steps < 0:
        raise ValueError(f"settle_steps must be a non-negative whole number of steps, got {settle_steps!r}")
    return int(settle_steps)


def finite_values(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    return values[np.isfinite(values)]


def finite_mean(values: np.ndarray) -> float:
    finite = finite_values(values)
    return float(finite.mean()) if finite.size else NAN


def finite_min(values: np.ndarray) -> float:
    finite = finite_values(values)
    return float(finite.min()) if finite.size else NAN


def finite_max(values: np.ndarray) -> float:
    finite = finite_values(values)
    return float(finite.max()) if finite.size else NAN


def finite_rms(values: np.ndarray) -> float:
    finite = finite_values(values)
    return float(np.sqrt(np.mean(finite * finite))) if finite.size else NAN


def finite_column_means(values: np.ndarray) -> np.ndarray:
    """Average each column independently, including when the window has no rows."""
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    count = finite.sum(axis=0)
    total = np.where(finite, values, 0.0).sum(axis=0)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def saturated_steps(actions: Any, threshold: float = SATURATION_ABS) -> np.ndarray | None:
    """(T, nu) ``|action| >= threshold`` per step and actuator; ``None`` (unmeasured): empty, or a sample is not finite.

    The one command-saturation indicator: the gate's
    ``max_actuator_saturation_fraction``, the ledger's saturating actuator and
    its at-rail classes, and the training telemetry's per-actuator shares all
    reduce through it, at :data:`~.constants.SATURATION_ABS` unless a caller
    names another threshold.  The caller picks the window (a post-settle
    slice, a rollout's samples); this function never trims one.
    """
    actions = np.asarray(actions, dtype=np.float64)
    if not actions.size or not np.all(np.isfinite(actions)):
        return None
    saturated: np.ndarray = np.abs(actions) >= threshold
    return saturated


def saturated_shares(actions: Any, threshold: float = SATURATION_ABS) -> np.ndarray | None:
    """(nu,) per actuator, the share of the (T, nu) window's steps at ``|action| >= threshold``; ``None`` unmeasured.

    :func:`saturated_steps` averaged over the steps (axis 0), so a share read
    here and a fraction read from the mask agree bit for bit.
    """
    saturated = saturated_steps(actions, threshold)
    if saturated is None:
        return None
    if saturated.ndim < 2:
        saturated = saturated.reshape(1, -1)
    shares: np.ndarray = saturated.mean(axis=0)
    return shares


def pair_distances(positions: np.ndarray) -> np.ndarray:
    """(..., F, 3) -> (..., P): the horizontal distance of every foot pair (P = 0 with one foot)."""
    pairs = list(combinations(range(positions.shape[-2]), 2))
    if not pairs:
        return np.zeros((*positions.shape[:-2], 0))
    return np.stack([np.linalg.norm(positions[..., i, :2] - positions[..., j, :2], axis=-1) for i, j in pairs], axis=-1)
