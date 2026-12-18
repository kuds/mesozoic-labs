"""Aligned episode outcomes from the training evaluation archive."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np

from .episode_outcome import evaluation_terminations, recorded_cause, survival_mask, valid_episode_length
from .result_metrics import episode_mean_std


def valid_screen_step(step: Any) -> bool:
    """Only nonnegative integral counts can identify a checkpoint."""
    if isinstance(step, (int, np.integer)) and not isinstance(step, bool):
        return bool(step >= 0)
    return isinstance(step, (float, np.floating)) and math.isfinite(step) and bool(step >= 0 and step == int(step))


def recorded_screen_rows(evals: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
    """Require an aligned numeric archive. Keep row positions for per-episode command labels."""
    rewards = np.asarray(evals.get("results"))
    steps = np.asarray(evals.get("timesteps"))
    if rewards.ndim != 2 or not rewards.size or rewards.dtype.kind not in "iuf":
        return None
    if steps.shape != (len(rewards),) or steps.dtype.kind not in "iuf":
        return None
    return steps, rewards


def pooled_selection_score(values: np.ndarray, risk_coef: float = 0.0) -> float:
    """Reproduce SB3's NumPy mean or the pooled robust tracker's risk-adjusted score."""
    mean = float(values.mean())
    return mean if not risk_coef else float(mean - risk_coef * values.std())


def scored_evaluations(
    results: Iterable[Any],
    timesteps: Iterable[Any],
    score: Callable[..., float],
    families: Sequence[Any] | None = None,
) -> Iterator[tuple[int, float]]:
    """Yield complete (step, score) pairs in evaluation order so the first tie keeps its checkpoint."""
    for index, (row, step) in enumerate(zip(results, timesteps)):
        if not valid_screen_step(step):
            continue
        values = np.asarray(row, dtype=float)
        if values.ndim != 1 or not values.size or not np.isfinite(values).all():
            continue
        try:
            value = score(values) if families is None else score(values, families[index])
        except (IndexError, KeyError, TypeError, ValueError):
            # Older live panels can lack the command labels needed for a score.
            continue
        if math.isfinite(value):
            yield int(step), value


def recorded_panel_stats(row: np.ndarray) -> tuple[float, float]:
    """A missing episode leaves both moments unavailable for this measurement."""
    if not row.size or not np.isfinite(row).all():
        return math.nan, math.nan
    return episode_mean_std(row.tolist())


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
        means[i], spreads[i] = recorded_panel_stats(row)
    return means, spreads


class TrainingScreen(NamedTuple):
    """One in-training evaluation, with lengths only when aligned to its rewards."""

    mean_reward: float
    std_reward: float
    mean_episode_length: float | None
    std_episode_length: float | None
    timesteps: int
    episodes: int


class TrainingHistory(NamedTuple):
    """The recorded curve and the two screens used in training summaries."""

    timesteps: np.ndarray
    mean_rewards: np.ndarray
    mean_lengths: np.ndarray
    std_rewards: np.ndarray
    std_lengths: np.ndarray
    episodes: int
    peak: TrainingScreen | None
    last: TrainingScreen | None


def recorded_training_screens(evals: Mapping[str, Any], *, horizon: int | None = None) -> TrainingHistory | None:
    """Read the curve, first peak and last scheduled screen from evaluations.npz.

    A partial reward row or an invalid step leaves a gap. It cannot be the
    peak, and an earlier complete row cannot fill a gap at the last step.
    """
    rows = recorded_screen_rows(evals)
    if rows is None:
        return None
    steps, rewards = rows
    means, spreads = recorded_mean_std(rewards)
    valid_steps = np.asarray([valid_screen_step(step) for step in steps], dtype=bool)
    means[~valid_steps] = spreads[~valid_steps] = np.nan
    lengths = np.asarray(evals.get("ep_lengths"))
    if lengths.shape == rewards.shape and lengths.dtype.kind in "iuf":
        length_means, length_stds = recorded_mean_std(lengths)
        for i, row in enumerate(lengths):
            if not valid_steps[i] or not all(valid_episode_length(x, horizon) for x in row):
                length_means[i] = length_stds[i] = np.nan
    else:
        length_means = length_stds = np.full(len(rewards), np.nan)

    def screen(index: int) -> TrainingScreen:
        return TrainingScreen(
            mean_reward=float(means[index]),
            std_reward=float(spreads[index]),
            mean_episode_length=float(length_means[index]) if np.isfinite(length_means[index]) else None,
            std_episode_length=float(length_stds[index]) if np.isfinite(length_stds[index]) else None,
            timesteps=int(steps[index]),
            episodes=rewards.shape[1],
        )

    return TrainingHistory(
        timesteps=np.where(valid_steps, steps, np.nan),
        mean_rewards=means,
        mean_lengths=length_means,
        std_rewards=spreads,
        std_lengths=length_stds,
        episodes=rewards.shape[1],
        peak=screen(int(np.nanargmax(means))) if np.isfinite(means).any() else None,
        last=screen(-1) if np.isfinite(means[-1]) else None,
    )


def recorded_causes(evals: Mapping[str, Any]) -> list[list[str]] | None:
    """Read one cause per return. An empty row marks an unmeasured evaluation on resume."""
    try:
        causes = np.asarray(evals.get("termination_causes"))
    except (TypeError, ValueError):
        return None
    if causes.ndim != 2 or causes.dtype.kind != "U" or causes.shape != np.shape(evals["results"]):
        return None
    normalized = ([recorded_cause(cause) for cause in row] for row in causes.tolist())
    return [row if all(row) else [] for row in normalized]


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
        valid = row.size and all(valid_episode_length(x, horizon) for x in row)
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
