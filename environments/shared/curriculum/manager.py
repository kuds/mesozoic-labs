"""Stage thresholds and the backend-independent curriculum manager.

:class:`CurriculumManager` owns the advancement decision and per-stage config
loading; it has no SB3 dependency, so it can be driven from a notebook or any
other loop just as well as from :class:`~.advancement.CurriculumCallback`."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from environments.shared.config import load_all_stages

from ..model_id import ModelId
from .command_tracking_gate import COMMAND_TRACKING_GATE_KIND
from .gate_schema import (
    FLOOR_TRUTH_STANCE_GATE_KINDS,
    positive_gate_count,
    retired_gate_declarations,
    validate_advancement_counts,
    validate_gate_config,
)
from .recovery_gate import RECOVERY_GATE_KIND
from .stance_gate import (
    STANCE_GATE_KIND,
    StanceGateThresholds,
    StancePanel,
    evaluate_stance_gate,
)

logger = logging.getLogger(__name__)

# SB3 uses 10 episodes when the stage omits min_eval_episodes. The standalone
# v1 hold gate defaults to 40, which would change the panels SB3 certifies.
DEFAULT_MIN_EVAL_EPISODES: int = 10


@dataclass
class StageThreshold:
    """Gate identity and thresholds for in-training advancement.

    The manager evaluates only reward and v1 hold panels. Post-training
    gates read their own criteria from the stage config or frozen resolution.
    """

    gate_kind: str = "reward_and_length/v1"

    # reward_and_length/v1
    min_avg_reward: float = -np.inf
    min_avg_episode_length: float = 0.0
    min_avg_forward_vel: float = 0.0

    # hold_quality/v1.  Ceilings default to +inf and the floor to 0.0 so a
    # field the schema failed to populate cannot silently tighten the gate;
    # the schema requires all three of the real ones, so these defaults are
    # only ever seen by a stage using a different kind.
    min_full_horizon_fraction: float = 0.0
    max_unsupported_duty: float = np.inf
    max_unsupported_duty_ucb: float = np.inf
    settle_steps: int = 0

    # Shared
    min_eval_episodes: int = DEFAULT_MIN_EVAL_EPISODES
    required_consecutive: int = 3

    def stance_thresholds(self) -> StanceGateThresholds:
        """Build the v1 hold gate with the manager's panel size and any overrides."""
        return StanceGateThresholds(
            min_full_horizon_fraction=self.min_full_horizon_fraction,
            max_unsupported_duty=self.max_unsupported_duty,
            max_unsupported_duty_ucb=self.max_unsupported_duty_ucb,
            settle_steps=self.settle_steps,
            min_eval_episodes=self.min_eval_episodes,
            min_avg_reward=self.min_avg_reward,
            required_consecutive=self.required_consecutive,
        )


class CurriculumManager:
    """Manages automated progression through curriculum stages.

    Tracks evaluation results and determines when a training stage's
    performance thresholds have been met, signalling that it is time
    to advance to the next stage.

    Args:
        model_id: The model whose TOML stage configs are loaded.
        stage_thresholds: Mapping from stage number to threshold dict.
            Keys in each dict should match ``StageThreshold`` fields.
        start_stage: Initial curriculum stage (default 1).
        total_stages: Total number of stages; default (None) the number of
            the model's advancing (legacy-numbered) stages, two on every
            committed manifest since decision D-D59 removed the hunt (the
            fixed default of 3 counted the hunt's stage).
    """

    def __init__(
        self,
        model_id: ModelId,
        stage_thresholds: dict[int, dict[str, Any]] | None = None,
        start_stage: int = 1,
        total_stages: int | None = None,
    ):
        if total_stages is None:
            from ..stage_manifest import load_stage_manifest

            total_stages = len(load_stage_manifest(model_id).advancing_stages)
        self.model_id = model_id
        self.total_stages = total_stages
        self._current_stage = start_stage
        self._configs = load_all_stages(model_id)

        # Build threshold objects per stage
        self._thresholds: dict[int, StageThreshold] = {}
        for stage in range(1, total_stages + 1):
            if stage_thresholds and stage in stage_thresholds:
                # Programmatic overrides can bypass the stage config loader.
                validate_advancement_counts(stage, stage_thresholds[stage])
                self._thresholds[stage] = StageThreshold(**stage_thresholds[stage])
            else:
                self._thresholds[stage] = StageThreshold()

        # History of evaluation results per stage
        self._eval_history: dict[int, list[dict[str, float]]] = {s: [] for s in range(1, total_stages + 1)}
        self._consecutive_passes: dict[int, int] = {s: 0 for s in range(1, total_stages + 1)}
        # The stages whose command_tracking/v1 refusal has been logged (once per stage, at INFO).
        self._command_tracking_refusal_logged: set[int] = set()

        logger.info(
            "CurriculumManager initialized for %s: stage %d/%d",
            model_id,
            start_stage,
            total_stages,
        )

    @property
    def current_stage(self) -> int:
        """Current curriculum stage number."""
        return self._current_stage

    @property
    def current_threshold(self) -> StageThreshold:
        """Effective threshold for the current stage, including overrides."""

        return self._thresholds[self._current_stage]

    @property
    def is_final_stage(self) -> bool:
        """Whether the manager is on the last stage."""
        return self._current_stage >= self.total_stages

    def current_config(self) -> dict[str, Any]:
        """Return the TOML config dict for the current stage."""
        return self._configs[self._current_stage]

    def record_eval(
        self,
        rewards: list[float],
        episode_lengths: Sequence[float],
        forward_velocities: list[float] | None = None,
        stance_panel: StancePanel | None = None,
    ) -> dict[str, float]:
        """Record one evaluation for the current stage and update its pass streak.

        Args:
            rewards: List of episode total rewards from evaluation.
            episode_lengths: List of episode lengths from evaluation.
            forward_velocities: Optional list of mean forward velocities
                per episode (m/s). Used for locomote stage gating.
            stance_panel: Optional hold summary for ``hold_quality/v1``.
                Build it with
                :func:`~environments.shared.curriculum.stance_gate.stance_panel_from_episode_duties`
                rather than assembling a ``StancePanel`` by hand, so the
                failed-episode rule and the bound cannot drift between
                callers — which is the whole point of the versioned schema.

        Returns:
            Summary dict with mean/std statistics.
        """
        summary = {
            "mean_reward": float(np.mean(rewards)),
            "std_reward": float(np.std(rewards)),
            "mean_length": float(np.mean(episode_lengths)),
            "std_length": float(np.std(episode_lengths)),
            "n_episodes": len(rewards),
        }
        if forward_velocities is not None:
            summary["mean_forward_vel"] = float(np.mean(forward_velocities))
        if stance_panel is not None and not (stance_panel.n_episodes == len(rewards) == len(episode_lengths)):
            logger.warning("Stage %d hold panel and evaluation counts disagree, discarding panel", self._current_stage)
            stance_panel = None
        if stance_panel is not None:
            # The bound is stored as a scalar rather than the raw duties: it is
            # a pure function of them, and the history is serialized into run
            # summaries where per-episode traces would not belong.
            summary["full_horizon_fraction"] = stance_panel.full_horizon_fraction
            summary["mean_unsupported_duty"] = stance_panel.mean_unsupported_duty
            summary["unsupported_duty_ucb"] = stance_panel.unsupported_duty_ucb
            summary["n_duty_episodes"] = stance_panel.n_duty_episodes
        self._eval_history[self._current_stage].append(summary)

        vel_str = ""
        if "mean_forward_vel" in summary:
            vel_str = f", fwd_vel={summary['mean_forward_vel']:.2f} m/s"
        stance_str = ""
        if "full_horizon_fraction" in summary:
            stance_str = (
                f", horizon={summary['full_horizon_fraction']:.1%}"
                f", duty={summary['mean_unsupported_duty']:.4f}"
                f" (ucb {summary['unsupported_duty_ucb']:.4f}, n={summary['n_duty_episodes']:.0f})"
            )
        logger.info(
            "Stage %d eval: reward=%.2f +/- %.2f, length=%.1f +/- %.1f%s%s (%d eps)",
            self._current_stage,
            summary["mean_reward"],
            summary["std_reward"],
            summary["mean_length"],
            summary["std_length"],
            vel_str,
            stance_str,
            summary["n_episodes"],
        )
        self._update_pass_streak(summary)
        return summary

    def should_advance(
        self,
        rewards: list[float] | None = None,
        episode_lengths: Sequence[float] | None = None,
        forward_velocities: list[float] | None = None,
        stance_panel: StancePanel | None = None,
    ) -> bool:
        """Check whether performance thresholds are met for advancement.

        If ``rewards`` and ``episode_lengths`` are provided they are
        recorded first via :meth:`record_eval`. Querying with no new
        evaluation leaves the streak unchanged.

        Args:
            rewards: Per-episode total rewards.
            episode_lengths: Per-episode step counts.
            forward_velocities: Per-episode mean forward velocities (m/s).
            stance_panel: Hold summary, required by ``hold_quality/v1``.
                A stage declaring that kind without one fails closed.

        Returns:
            True after the required number of consecutive passes. Gates
            that require a post-training panel always return False here.
        """
        if rewards is not None and episode_lengths is not None:
            self.record_eval(rewards, episode_lengths, forward_velocities, stance_panel)

        stage = self._current_stage
        return (
            bool(self._eval_history[stage])
            and self._consecutive_passes[stage] >= self.current_threshold.required_consecutive
        )

    def _update_pass_streak(self, latest: dict[str, float]) -> None:
        """Count every recorded panel exactly once, including an intervening failure."""
        threshold = self.current_threshold
        if threshold.gate_kind == STANCE_GATE_KIND:
            passes = self._stance_gate_passes(latest)
        elif threshold.gate_kind == "reward_and_length/v1":
            passes = self._reward_and_length_gate_passes(latest, threshold)
        else:
            # Never let another gate advance on the permissive reward defaults.
            self._log_refusal(threshold.gate_kind)
            passes = False

        if passes:
            self._consecutive_passes[self._current_stage] += 1
        else:
            self._consecutive_passes[self._current_stage] = 0

        if self._consecutive_passes[self._current_stage] >= threshold.required_consecutive:
            logger.info(
                "Stage %d thresholds met (%d consecutive passes). Ready to advance.",
                self._current_stage,
                threshold.required_consecutive,
            )

    def _reward_and_length_gate_passes(self, latest: dict[str, float], threshold: StageThreshold) -> bool:
        """Evaluate ``reward_and_length/v1`` against one evaluation."""
        passes = (
            latest["mean_reward"] >= threshold.min_avg_reward
            and latest["mean_length"] >= threshold.min_avg_episode_length
            and latest["n_episodes"] >= threshold.min_eval_episodes
        )

        # Forward velocity gate (only checked when threshold is > 0)
        if threshold.min_avg_forward_vel > 0.0:
            mean_vel = latest.get("mean_forward_vel", 0.0)
            passes = passes and mean_vel >= threshold.min_avg_forward_vel

        return passes

    def _log_refusal(self, kind: str) -> None:
        """Explain why this gate cannot use an in-training evaluation."""
        stage = self._current_stage
        if kind == "none/v1":
            return  # A deliberately non-advancing pilot.
        if kind == COMMAND_TRACKING_GATE_KIND:
            # Every locomote evaluation takes this path. Announce it once per stage.
            if stage not in self._command_tracking_refusal_logged:
                self._command_tracking_refusal_logged.add(stage)
                logger.info(
                    "Stage %d declares gate_kind %r. The verdict comes after the stage from "
                    "command_tracking_report.json, using the command panel on the selected handoff "
                    "checkpoint. In-training evaluations cannot advance this stage.",
                    stage,
                    kind,
                )
            return

        if kind == RECOVERY_GATE_KIND:
            evidence = (
                "gate_resolution.json, the current task_sha256, and per-seed successes "
                "on seeds 3042-3081 paired with the frozen null manifest"
            )
        elif isinstance(kind, str) and kind in FLOOR_TRUTH_STANCE_GATE_KINDS:
            evidence = "the certification panel (seeds 3042-3081) on the handoff pair with the substep contact recorder"
        elif retired := retired_gate_declarations({"gate_kind": kind}):
            logger.error("Stage %d refuses to advance: %s.", stage, "; ".join(retired))
            return
        else:
            logger.error(
                "Stage %d declares gate_kind %r, which the in-training curriculum cannot evaluate. "
                "Refusing to advance.",
                stage,
                kind,
            )
            return

        logger.error(
            "Stage %d declares gate_kind %r, which the in-training curriculum cannot evaluate. "
            "Refusing to advance. After the stage, reporting.gates.evaluate_stage_gate requires %s.",
            stage,
            kind,
            evidence,
        )

    def _stance_gate_passes(self, latest: dict[str, float]) -> bool:
        """Evaluate ``hold_quality/v1`` against one evaluation.

        Reconstructs a :class:`StancePanel` from the recorded summary so the
        shared criterion logic in
        :func:`~environments.shared.curriculum.stance_gate.evaluate_stance_gate`
        is the single implementation every backend runs.

        A stage declaring this kind whose evaluation carried no hold panel
        fails closed and says so once per evaluation, rather than falling
        through to the reward criteria — advancing on evidence nobody
        collected is the exact failure mode the versioned schema exists to
        prevent.
        """
        threshold = self._thresholds[self._current_stage]

        if "full_horizon_fraction" not in latest:
            logger.warning(
                "Stage %d declares gate_kind %s but the evaluation carried no hold panel; "
                "refusing to advance. The eval path must build one with "
                "stance_gate.stance_panel_from_episode_duties().",
                self._current_stage,
                STANCE_GATE_KIND,
            )
            return False

        n = positive_gate_count(latest.get("n_episodes"))
        measured = positive_gate_count(latest.get("n_duty_episodes"))
        if n is None or measured is None:
            logger.info("Stage %d hold gate requires valid episode and duty counts", self._current_stage)
            return False
        panel = StancePanel(
            n_episodes=n,
            full_horizon_fraction=latest["full_horizon_fraction"],
            mean_reward=latest["mean_reward"],
            n_duty_episodes=measured,
            mean_unsupported_duty=latest["mean_unsupported_duty"],
            unsupported_duty_ucb=latest["unsupported_duty_ucb"],
        )
        passed, failures = evaluate_stance_gate(panel, threshold.stance_thresholds())
        if not passed:
            logger.info("Stage %d hold gate not met: %s", self._current_stage, "; ".join(failures))
        return passed

    def advance(self) -> int:
        """Advance to the next curriculum stage.

        Returns:
            The new stage number.

        Raises:
            RuntimeError: If already on the final stage.
        """
        if self.is_final_stage:
            raise RuntimeError(f"Cannot advance past final stage {self.total_stages}")

        prev = self._current_stage
        self._current_stage += 1

        logger.info(
            "Advanced from stage %d to stage %d (%s -> %s)",
            prev,
            self._current_stage,
            self._configs[prev]["name"],
            self._configs[self._current_stage]["name"],
        )

        return self._current_stage

    def summary(self) -> dict[str, Any]:
        """Return a summary of the curriculum state for logging/serialization."""
        return {
            **self.model_id.record(),
            "current_stage": self._current_stage,
            "total_stages": self.total_stages,
            "eval_history": dict(self._eval_history),
            "consecutive_passes": dict(self._consecutive_passes),
        }


def thresholds_from_configs(
    configs: "dict[int | str, dict[str, Any]]",
    *,
    advancement_enabled: bool = True,
) -> dict[int, dict[str, Any]]:
    """Extract stage thresholds from loaded TOML configs.

    Reads the ``curriculum_kwargs`` section from each stage config and
    returns a dict suitable for passing to ``CurriculumManager``.

    Args:
        configs: Dict mapping stage number to config dict (from ``load_all_stages``).
        advancement_enabled: Whether this run may advance between stages. Passed
            through to :func:`~environments.shared.curriculum.gate_schema.validate_gate_config`,
            which tolerates a missing gate declaration only when it is ``False``.

    Returns:
        Dict mapping stage number to threshold kwargs.

    Raises:
        GateSchemaError: If any stage's gate declaration is missing, unknown,
            or malformed.
    """
    thresholds: dict[int, dict[str, Any]] = {}
    for stage, cfg in configs.items():
        if not isinstance(stage, int):
            continue  # The numeric curriculum skips semantic-only stages such as recovery.
        cur = cfg.get("curriculum_kwargs", {})
        # Validate the entire declaration before projecting it onto the live gate fields.
        gate_kind = validate_gate_config(stage, cur, advancement_enabled=advancement_enabled)
        thresholds[stage] = {field.name: cur[field.name] for field in fields(StageThreshold) if field.name in cur}
        thresholds[stage]["gate_kind"] = gate_kind
    return thresholds
