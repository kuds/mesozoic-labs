"""NumPy reductions shared by stance metrics and episode telemetry.

The finite statistics ignore missing and infinite samples. They return
NaN when no measurements remain. Use them only for metrics that allow
partial data, since some gate criteria require every sample.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np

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


def pair_distances(positions: np.ndarray) -> np.ndarray:
    """(..., F, 3) -> (..., P): the horizontal distance of every foot pair (P = 0 with one foot)."""
    pairs = list(combinations(range(positions.shape[-2]), 2))
    if not pairs:
        return np.zeros((*positions.shape[:-2], 0))
    return np.stack([np.linalg.norm(positions[..., i, :2] - positions[..., j, :2], axis=-1) for i, j in pairs], axis=-1)
