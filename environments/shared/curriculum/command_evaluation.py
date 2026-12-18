"""The in-training evaluation of a live-command stage: one command panel, scored by family (decision D-D62).

A locomote stage's episodes come in two families, fixed at reset by the command
stream: cruise (a forward command) and stand (an exactly zero command, with
probability ``stop_probability``).  A stand episode earns several times a
cruise episode (the stand block pays the hold's reward), so two readings
of the in-training evaluation that are sound on a command-free stage go
wrong on a locomote stage:

* **The composition.**  The evaluation env is seeded once, and an unseeded
  reset advances the command stream, so each evaluation of 30 episodes
  would draw its own number of stand episodes, Binomial(30, 0.15), and SB3's
  ``best_model`` (the highest 30-episode mean) would rank that draw before
  the policy.  :class:`~environments.shared.eval_diagnostics.StageAwareEvalCallback`
  therefore reseeds the evaluation env with :attr:`CommandEvaluationPlan.seed`
  before every evaluation of a live stage: the seeded reset restarts the
  command stream at episode 0, so every evaluation rolls the same commands
  (:attr:`CommandEvaluationPlan.families`) from the same reset draws, and
  the mean of one evaluation is comparable with the next.  The run's stand
  count is then fixed by its evaluation seed, not drawn anew each time.
* **The spread.**  ``robust_best_model`` is scored ``mean - std`` over an
  evaluation's returns, and pooled over both families the family gap reads
  as risk: a checkpoint that stands worse narrows the gap and scores higher.
  On a live stage :class:`~environments.shared.curriculum.checkpoints.RobustBestModelCallback`
  scores each family apart, ``mean - risk_coef * std`` within the family,
  and combines them at the families' probabilities (cruise ``1 - p``, stand
  ``p``), renormalized over the families the evaluation holds
  (:func:`family_robust_score`).

Under command_mode "none" neither applies: the robust score is the pooled
one, exactly as before, and the evaluation env is not reseeded, except on a
floor-truth hold or a frozen-null recover stage, which is reseeded with the same
seed and no families (decision D-D80;
``train_base.in_training_evaluation_seed``).

**The record.**  A live stage keeps each evaluation's families in its
``evaluations.npz``, under :data:`EVALUATION_COMMAND_FAMILIES_KEY`, aligned
with ``results`` (``StageAwareEvalCallback`` adds the key to the file SB3
has just written, before the file is published), so a reader of the record
scores each evaluation as the tracker did without replaying the plan: the
handoff sidecar (``reporting.stage_artifacts._handoff_in_training``),
``progress.json``'s robust best step and a same-stage resume, which seeds
the families with the rest of the history and scores the prior record on
them (:func:`recorded_command_families`).  An extra key of the record, not a
sidecar file: every reader of ``evaluations.npz`` reads its keys by name,
and the families travel wherever the record does (the publish copy, the
resume, the result bundle).  A widened checkpoint carries no record, so
no families either: ``widen_checkpoint`` never writes ``evaluations.npz``,
and the widened node is re-paneled before it certifies.  Under
command_mode "none" the key is never written.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..behavior_evaluation import settling_allowance_s
from ..command_frame import COMMAND_STREAM_DOMAIN
from ..direction_commands import DirectionCommandConfig, DirectionCommandController, wrap_angle
from ..episode_outcome import survived_horizon
from .command_tracking_gate import (
    CRUISE_FAMILY,
    STAND_FAMILY,
    WalkThresholds,
    panel_measurement,
    sample_in_tolerance,
)
from .recovery_gate import binomial_lcb

#: The families an evaluation episode of a live stage is read as, in the order the logs and records list them.
COMMAND_EVALUATION_FAMILIES: tuple[str, ...] = (CRUISE_FAMILY, STAND_FAMILY)
#: The ``evaluations.npz`` key of each evaluation's episode families, aligned with ``results`` (a live stage only).
EVALUATION_COMMAND_FAMILIES_KEY = "command_families"


def family_weights(stop_probability: float) -> dict[str, float]:
    """Each family's weight in the robust score at *stop_probability*: cruise ``1 - p``, stand ``p``."""
    p = float(stop_probability)
    return {CRUISE_FAMILY: 1.0 - p, STAND_FAMILY: p}


def family_selection_rule(stop_probability: float, risk_coef: float = 1.0) -> str:
    """The family-aware robust score's rule as the reports name it, with the stage's family weights."""
    weights = family_weights(stop_probability)
    return (
        f"family-weighted mean - {float(risk_coef):.1f} x std "
        f"({CRUISE_FAMILY} {weights[CRUISE_FAMILY]:g}, {STAND_FAMILY} {weights[STAND_FAMILY]:g})"
    )


def recorded_command_families(record: Any) -> "list[list[str]] | None":
    """Each evaluation's command families an ``evaluations.npz`` record carries; ``None`` when it carries none.

    *record* is an open ``numpy.load`` result or a mapping of its arrays.
    ``None`` for a record without :data:`EVALUATION_COMMAND_FAMILIES_KEY` (a
    command-free stage, or a live stage recorded before the families were
    kept), and for one whose families are not one label of the walk profile's two
    families per return of ``results``: such a key is no record of them.
    """
    names = getattr(record, "files", None)
    names = list(record) if names is None else list(names)
    if EVALUATION_COMMAND_FAMILIES_KEY not in names or "results" not in names:
        return None
    families = np.asarray(record[EVALUATION_COMMAND_FAMILIES_KEY])
    if families.dtype.kind != "U" or families.shape != np.shape(record["results"]) or families.ndim != 2:
        return None
    rows = [[str(label) for label in row] for row in families]
    if any(label not in COMMAND_EVALUATION_FAMILIES for row in rows for label in row):
        return None
    return rows


def episode_command_family(command_config: DirectionCommandConfig, seed: int, episode_index: int) -> str:
    """The walk family of episode *episode_index* after ``reset(seed=seed)``: ``stand`` at a zero requested speed.

    ``BaseDinoEnv`` draws each episode's command from
    ``SeedSequence([seed, episode_index, COMMAND_STREAM_DOMAIN])``: the
    seeded reset is episode 0 and each unseeded reset after it the next.
    The requested speed does not depend on the spawn heading, so the
    heading passed to the controller is immaterial.
    """
    if isinstance(episode_index, bool) or not isinstance(episode_index, int) or episode_index < 0:
        raise ValueError(f"episode_index must be a non-negative integer, not {episode_index!r}")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), episode_index, COMMAND_STREAM_DOMAIN]))
    state = DirectionCommandController(command_config).reset(rng, 0.0)
    return STAND_FAMILY if state.desired_speed == 0.0 else CRUISE_FAMILY


def info_command_family(info: Mapping[str, object]) -> str:
    """The family of the command a live step's ``info`` reports: ``stand`` at an exactly zero ``desired_speed``.

    Read from an episode's first step, it is the family of the reset's
    draw.  Raises ``KeyError`` for an info with no command (a stage under
    command_mode "none").
    """
    speed = float(info["desired_speed"])  # type: ignore[arg-type]
    return STAND_FAMILY if speed == 0.0 else CRUISE_FAMILY


@dataclass(frozen=True)
class CommandEvaluationPlan:
    """The command panel a live stage's in-training evaluation rolls at every evaluation.

    ``seed`` is the evaluation env's seed (``train_base.eval_env_seed``),
    applied before every evaluation; ``families`` is the family of each of
    its episodes in order (:func:`episode_command_family`);
    ``stop_probability`` is the stage's, the stand family's weight in the
    robust score.
    """

    seed: int
    families: tuple[str, ...]
    stop_probability: float

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError(f"seed must be an integer, not {self.seed!r}")
        unknown = sorted(set(self.families) - set(COMMAND_EVALUATION_FAMILIES))
        if unknown:
            raise ValueError(f"unknown command families {unknown}")
        if not self.families:
            raise ValueError("a command evaluation plan needs at least one episode")
        p = float(self.stop_probability)
        if not math.isfinite(p) or not 0.0 <= p < 1.0:
            raise ValueError(f"stop_probability must lie in [0, 1), not {self.stop_probability!r}")

    def family_weights(self) -> dict[str, float]:
        """Each family's weight in the robust score: its probability under the stage's command distribution."""
        return family_weights(self.stop_probability)

    def family_counts(self) -> dict[str, int]:
        return {family: self.families.count(family) for family in COMMAND_EVALUATION_FAMILIES}


def command_evaluation_plan(
    command_config: DirectionCommandConfig, seed: int, n_episodes: int
) -> CommandEvaluationPlan:
    """The plan of an evaluation env reseeded with *seed*: the families of its first *n_episodes* episodes."""
    if isinstance(n_episodes, bool) or not isinstance(n_episodes, int) or n_episodes < 1:
        raise ValueError(f"n_episodes must be a positive integer, not {n_episodes!r}")
    families = tuple(episode_command_family(command_config, seed, index) for index in range(n_episodes))
    return CommandEvaluationPlan(
        seed=int(seed), families=families, stop_probability=float(command_config.stop_probability)
    )


def family_statistics(
    returns: "Sequence[float] | np.ndarray", families: Sequence[str]
) -> dict[str, tuple[int, float, float]]:
    """Each family's ``(episodes, mean, std)`` over the returns it holds, in :data:`COMMAND_EVALUATION_FAMILIES` order.

    ``std`` is the population standard deviation (``numpy.std``), as the
    pooled robust score uses.  A family the evaluation does not hold is
    absent; a family label outside the walk profile's two, or *families* of another
    length than *returns*, is refused.
    """
    values = np.asarray(returns, dtype=float).reshape(-1)
    labels = list(families)
    if len(labels) != values.size:
        raise ValueError(f"{values.size} returns but {len(labels)} command families")
    unknown = sorted(set(labels) - set(COMMAND_EVALUATION_FAMILIES))
    if unknown:
        raise ValueError(f"unknown command families {unknown}")
    out: dict[str, tuple[int, float, float]] = {}
    for family in COMMAND_EVALUATION_FAMILIES:
        part = values[[label == family for label in labels]]
        if part.size:
            out[family] = (int(part.size), float(part.mean()), float(part.std()))
    return out


def family_robust_score(
    returns: "Sequence[float] | np.ndarray",
    families: Sequence[str],
    weights: Mapping[str, float],
    *,
    risk_coef: float = 1.0,
) -> float:
    """The family-aware robust score: each family's ``mean - risk_coef * std``, combined at *weights*.

    The weights are renormalized over the families present, so an
    evaluation that holds one family is scored on it alone; the plan of a
    reseeded evaluation holds the same families at every evaluation, so the
    scores of one run stay comparable.  Refused when the families present
    carry no weight.
    """
    stats = family_statistics(returns, families)
    weight_sum = sum(float(weights[family]) for family in stats)
    if not weight_sum > 0.0:
        raise ValueError(f"the families present ({sorted(stats)}) carry no weight in {dict(weights)}")
    total = sum(float(weights[family]) * (mean - risk_coef * std) for family, (_, mean, std) in stats.items())
    return float(total / weight_sum)


class CruiseScreen:
    """Track deterministic walk evaluations separately from the (usually lucrative) stands.

    Reuse the gate's step test and allowance for one reset command. Meeting
    the tracking fraction is necessary for cruise success, so its LCB is
    an optimistic bound on the full success LCB on these episodes. This
    screen judges neither gait nor acquisition, and makes no gate decision.
    """

    def __init__(self, config: DirectionCommandConfig, thresholds: WalkThresholds, dt: float, horizon: int):
        self.measurement = panel_measurement(config, thresholds)
        self.minimum = thresholds.min_cruise_tracking_fraction
        self.dt = dt
        self.horizon = horizon
        self._episodes: dict[int, tuple[float, int, int]] = {}
        self._fractions: list[float] = []
        self._survivors = 0

    def reset(self) -> None:
        self._episodes.clear()
        self._fractions.clear()
        self._survivors = 0

    def step(self, env_index: int, step: int, info: Mapping[str, Any], done: bool) -> None:
        """Observe one cruise step, numbered from 1. Each worker advances its own episode."""
        if step == 1:
            # actual_* is instantaneous even under windowed tracking. Undo the
            # first measured turn to obtain the heading the reset started at.
            yaw = float(info["actual_yaw_rate"])
            initial = float(info["actual_heading"]) - self.dt * yaw
            offset = abs(wrap_angle(float(info["desired_heading"]) - initial))
            start = settling_allowance_s(offset, self.measurement.yaw_rate_max, self.measurement.tracking_window_s)
            self._episodes[env_index] = (start, 0, 0)
        start, hits, samples = self._episodes[env_index]
        if step * self.dt >= start:
            hits += int(sample_in_tolerance(info, self.measurement))
            samples += 1
        if done:
            del self._episodes[env_index]
            self._fractions.append(hits / samples if samples else math.nan)
            # SB3 sets TimeLimit.truncated only for a time limit without
            # termination. A fall on the last step still fails survival.
            self._survivors += int(survived_horizon(step, self.horizon, terminated=not info.get("TimeLimit.truncated")))
        else:
            self._episodes[env_index] = (start, hits, samples)

    def metrics(self) -> dict[str, float]:
        """Keep early falls in both LCB denominators, out of the mean if no step reached the allowance."""
        measured = [f for f in self._fractions if math.isfinite(f)]
        trials = len(self._fractions)
        tracked = sum(f >= self.minimum for f in measured)
        return {
            "cruise_episodes": trials,
            "cruise_survivors": self._survivors,
            "cruise_survival_lcb": binomial_lcb(self._survivors, trials) if trials else math.nan,
            "cruise_tracking_measured": len(measured),
            "cruise_tracking_fraction_after_settle": math.fsum(measured) / len(measured) if measured else math.nan,
            "cruise_tracking_lcb": binomial_lcb(tracked, trials) if trials else math.nan,
        }


__all__ = [
    "COMMAND_EVALUATION_FAMILIES",
    "EVALUATION_COMMAND_FAMILIES_KEY",
    "CommandEvaluationPlan",
    "CruiseScreen",
    "command_evaluation_plan",
    "episode_command_family",
    "family_robust_score",
    "family_selection_rule",
    "family_statistics",
    "family_weights",
    "info_command_family",
    "recorded_command_families",
]
