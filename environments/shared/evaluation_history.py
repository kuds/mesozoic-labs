"""Aligned episode outcomes from the training evaluation archive."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .episode_outcome import evaluation_terminations, survival_mask
from .result_metrics import episode_mean_std


def recorded_mean_std(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One equally weighted mean and population SD per complete evaluation.

    An incomplete row leaves a gap at its own step. It cannot change the
    denominator, reorder the series or count as a peak.
    """
    if samples.ndim != 2 or samples.dtype.kind not in "iuf":
        raise ValueError("expected numeric evaluations by episodes")
    means = np.full(len(samples), np.nan)
    spreads = np.full(len(samples), np.nan)
    for i, row in enumerate(samples):
        if row.size and np.isfinite(row).all():
            means[i], spreads[i] = episode_mean_std(row.tolist())
    return means, spreads


def recorded_causes(evals: Mapping[str, Any]) -> list[list[str]] | None:
    """Read one cause per return. An empty row marks an unmeasured evaluation on resume."""
    try:
        causes = np.asarray(evals.get("termination_causes"))
    except (TypeError, ValueError):
        return None
    if causes.ndim != 2 or causes.dtype.kind != "U" or causes.shape != np.shape(evals["results"]):
        return None
    unknown = {"", "none", "nan", "unknown"}
    return [row if all(cause.strip().lower() not in unknown for cause in row) else [] for row in causes.tolist()]


def _recorded_outcomes(
    evals: Mapping[str, Any], horizon: int | None, *, require_causes: bool
) -> list[list[bool] | None]:
    results = np.asarray(evals["results"])
    lengths = np.asarray(evals.get("ep_lengths"))
    causes = recorded_causes(evals) if require_causes else None
    if (
        horizon is None
        or horizon <= 0
        or lengths.ndim != 2
        or lengths.shape != results.shape
        or lengths.dtype.kind not in "iuf"
        or (require_causes and causes is None)
    ):
        return [None] * len(results)
    masks: list[list[bool] | None] = []
    for index, row in enumerate(lengths):
        terminated = evaluation_terminations(causes[index]) if causes is not None else None
        valid = row.size and np.all((row >= 1) & (row <= horizon) & (row == np.floor(row)))
        if not valid or (require_causes and terminated is None):
            masks.append(None)
            continue
        masks.append(survival_mask(row.tolist(), horizon, terminated=terminated))
    return masks


def recorded_horizon_reached(evals: Mapping[str, Any], horizon: int | None) -> list[list[bool] | None]:
    """Which episodes lasted the scheduled number of steps, including final-step falls?"""
    return _recorded_outcomes(evals, horizon, require_causes=False)


def recorded_survival(evals: Mapping[str, Any], horizon: int | None) -> list[list[bool] | None]:
    """Require a complete panel of end causes as well as lengths for the survival fraction."""
    return _recorded_outcomes(evals, horizon, require_causes=True)
