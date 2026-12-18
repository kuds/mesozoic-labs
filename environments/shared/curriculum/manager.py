"""Stage thresholds and the backend-independent curriculum manager.

:class:`CurriculumManager` owns the advancement decision and per-stage config
loading; it has no SB3 dependency, so it can be driven from a notebook or any
other loop just as well as from :class:`~.advancement.CurriculumCallback`."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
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
from .stance_gate_v2 import STANCE_GATE_V2_KIND, STANCE_V2_REQUIRED_KEYS, StanceV2Thresholds
from .stance_heading_gate import STANCE_HEADING_GATE_KIND

logger = logging.getLogger(__name__)

# Fallback panel size for the SB3 curriculum path (the manager's
# ``StageThreshold``, the recorded-gate evaluator in ``reporting.gates`` and
# the in-training diagnostics callback) when a stage's ``[curriculum]``
# omits ``min_eval_episodes``.  Deliberately distinct from the hold gate's
# own ``DEFAULT_MIN_EVAL_EPISODES_STANCE`` (40): naming the 10 is
# behavior-neutral; unifying the two would change which panels the SB3
# manager certifies (gap review DU4, part 2 — not applied).
DEFAULT_MIN_EVAL_EPISODES: int = 10


@dataclass
class StageThreshold:
    """Performance thresholds that must be met to advance past a stage.

    Carries the union of every gate kind's fields; ``gate_kind`` selects which
    subset :meth:`CurriculumManager.should_advance` actually evaluates. The
    defaults are the permissive ones only for ``reward_and_length/v1``, which
    is why :func:`thresholds_from_configs` runs the fail-closed schema check
    before any of them is populated.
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

    # hold_quality/v2 (decision D-D23).  The bar defaults to +inf so a
    # field the schema failed to populate can never be reached: no binomial
    # bound is >= inf, which is the fail-closed default for a floor.
    # Every per-episode criterion defaults to None, meaning "not declared":
    # the gate module applies only declared criteria and the schema
    # guarantees the required ones are present, so v1's +inf ceilings --
    # which read as "declared, no limit" -- are deliberately not reused.
    # Carried so the threshold states the gate the schema validated; the
    # manager itself refuses the kind (_stance_v2_gate_refuses), and the
    # six-heading certificate (D-D32), which reads the same keys, too.
    min_clean_hold_lcb: float = np.inf
    min_all_feet_support: float | None = None
    max_touchdown_rate: float | None = None
    max_window_displacement_m: float | None = None
    min_foot_load_share: float | None = None
    max_actuator_saturation_fraction: float | None = None
    max_settle_airborne_substeps: float | None = None
    max_settle_peak_floor_force_bw: float | None = None
    min_avg_reward_statue_ratio: float | None = None
    min_foot_load_share_statue_ratio: float | None = None
    min_foot_load_share_windowed: float | None = None
    max_foot_contact_fraction: float | None = None
    max_phantom_support_fraction: float | None = None
    max_nonfoot_load_fraction: float | None = None
    max_settle_stance_width_change_m: float | None = None
    min_support_geom_duty: float | None = None
    min_support_geom_coverage: float | None = None
    max_sole_tilt_deg: float | None = None
    max_sole_tilt_excess_deg: float | None = None
    max_sole_corner_lift_m: float | None = None
    min_sole_contacts: float | None = None
    max_episode_yaw_change_deg: float | None = None
    max_settle_touchdowns: float | None = None
    max_sole_cop_fore_aft: float | None = None
    max_hop_or_fall_episodes: int | None = None
    max_window_airborne_substeps: float | None = None
    max_window_peak_floor_force_bw: float | None = None
    max_foot_cop_fore_aft: float | None = None

    # Shared
    min_eval_episodes: int = DEFAULT_MIN_EVAL_EPISODES
    required_consecutive: int = 3

    def stance_thresholds(self) -> StanceGateThresholds:
        """The ``hold_quality/v1`` fields, as :func:`evaluate_stance_gate` reads them.

        A field copy on purpose, never :meth:`StanceGateThresholds.from_curriculum`:
        this dataclass defaults ``min_eval_episodes`` to 10 where the
        curriculum-dict readers default to 40, so routing the manager through
        the dict reader would change which panels it certifies.
        """
        return StanceGateThresholds(
            min_full_horizon_fraction=self.min_full_horizon_fraction,
            max_unsupported_duty=self.max_unsupported_duty,
            max_unsupported_duty_ucb=self.max_unsupported_duty_ucb,
            settle_steps=self.settle_steps,
            min_eval_episodes=self.min_eval_episodes,
            min_avg_reward=self.min_avg_reward,
            required_consecutive=self.required_consecutive,
        )

    def stance_v2_thresholds(self) -> StanceV2Thresholds:
        """The ``hold_quality/v2`` fields, as :func:`~.stance_gate_v2.evaluate_stance_v2_gate` reads them.

        A field copy, like :meth:`stance_thresholds`, for the in-training
        screen a later tier adds; the shared ``min_full_horizon_fraction`` and
        ``min_avg_reward`` map their "no floor" defaults (0.0 and -inf) to the
        gate module's "not declared".  Raises ``ValueError`` when a required
        criterion was never populated, rather than judging a gate with a
        missing bar.
        """
        values: dict[str, Any] = {name: getattr(self, name) for name in _STANCE_V2_COPIED_KEYS}
        missing = sorted(name for name in STANCE_V2_REQUIRED_KEYS & set(values) if values[name] is None)
        if missing:
            raise ValueError(f"{STANCE_GATE_V2_KIND} threshold(s) {missing} were never populated")
        return StanceV2Thresholds(
            min_eval_episodes=self.min_eval_episodes,
            settle_steps=self.settle_steps,
            min_full_horizon_fraction=self.min_full_horizon_fraction or None,
            min_avg_reward=None if self.min_avg_reward == -np.inf else self.min_avg_reward,
            required_consecutive=self.required_consecutive,
            **values,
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
            True if the current stage thresholds have been met for the
            required number of consecutive evaluations.  Always False for
            ``recover_quality/v1``: that verdict comes only from the frozen
            gate resolution, whose inputs this path structurally cannot
            supply — see :meth:`_recovery_gate_refuses`.  Always False for
            ``hold_quality/v2`` and ``hold_quality_heading/v1`` too:
            their certificate is the post-stage floor-truth panel (the
            heading kind's, six of them) on the handoff pair — see
            :meth:`_stance_v2_gate_refuses`.  And always False for
            ``command_tracking/v1`` (decision D-D61): its certificate is the
            stage's command panel on the handoff chosen by the gated
            statistic, rolled after the stage — see
            :meth:`_command_tracking_gate_refuses`.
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
        if threshold.gate_kind == "none/v1":
            # A declared non-advancing pilot. Previously this stage produced no
            # threshold entry at all and fell through to StageThreshold's
            # permissive defaults, which pass on any evaluation — the schema
            # rejects "none/v1" whenever advancement is enabled, so nothing
            # reached that path, but it was fail-open one config change away.
            passes = False
        elif threshold.gate_kind == STANCE_GATE_KIND:
            passes = self._stance_gate_passes(latest)
        elif threshold.gate_kind == "reward_and_length/v1":
            passes = self._reward_and_length_gate_passes(latest, threshold)
        elif threshold.gate_kind == RECOVERY_GATE_KIND:
            passes = self._recovery_gate_refuses()
        elif threshold.gate_kind == STANCE_GATE_V2_KIND:
            # Never routed into _stance_gate_passes: a v1 touch-duty panel
            # cannot certify a floor-truth gate, and that arm would judge it
            # on v1's +inf defaults.
            passes = self._stance_v2_gate_refuses()
        elif threshold.gate_kind == STANCE_HEADING_GATE_KIND:
            # The six-heading certificate (D-D32) is v2 on a grid of turned
            # spawns: refused here for v2's reason, six times over.
            passes = self._stance_v2_gate_refuses(STANCE_HEADING_GATE_KIND)
        elif threshold.gate_kind == COMMAND_TRACKING_GATE_KIND:
            # Never the reward arm: the command panel is a post-stage
            # certificate (D-D61), on seeds and a checkpoint this path never has.
            passes = self._command_tracking_gate_refuses()
        elif retired := retired_gate_declarations({"gate_kind": threshold.gate_kind}):
            # A retired kind (task_success/v1, decision D-D59) is refused by
            # the schema before a threshold is built; a threshold built by hand
            # still names the decision rather than the generic refusal below.
            logger.error(
                "Stage %d refuses to advance: %s.",
                self._current_stage,
                "; ".join(retired),
            )
            passes = False
        else:
            # A kind with no evaluator here: a future entry added to
            # gate_schema.GATE_KINDS (the schema's documented extension path
            # is to add the entry AND teach every backend to evaluate it)
            # that has not been given a branch above. This used to be the
            # reward_and_length fall-through, so such a stage advanced on
            # return alone under StageThreshold's permissive defaults
            # (min_avg_reward = -inf) — the exact fall-through
            # reporting/gates.py refuses. Fail closed instead.
            logger.error(
                "Stage %d declares gate_kind %r, which the in-training curriculum cannot "
                "evaluate; refusing to advance. Falling through to the reward gate would "
                "advance the stage on evidence nobody checked.",
                self._current_stage,
                threshold.gate_kind,
            )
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

    def _recovery_gate_refuses(self) -> bool:
        """Refuse ``recover_quality/v1`` here, naming what this path lacks.

        P5 wired the frozen resolver
        (:func:`~environments.shared.curriculum.gate_resolver.evaluate_recovery_gate_from_resolution`)
        into the judging paths that can reach its evidence.  The in-training
        curriculum is not one of them, and the reason is structural rather
        than unfinished plumbing — it cannot supply any of the three inputs:

        * **the stage directory**, which holds the frozen
          ``gate_resolution.json``: the manager knows a model and a stage
          number, never where the run is writing;
        * **the current task fingerprint**, which the resolution's staleness
          check compares against: it is written beside the stage config at
          stage start, not carried into the eval loop;
        * **a pairable pushed panel**: the gate's estimand is per-episode
          success on the REGISTERED panel seeds (3042–3081, first-runs record
          §3 and §9), aligned seed-by-seed against the frozen null manifest.
          ``EvalCallback`` rolls its own evaluation seeds, so its episodes
          cannot be paired against those nulls no matter how many there are.

        So the verdict is produced once, after the stage, by
        :func:`~environments.shared.reporting.gates.evaluate_stage_gate` with
        the stage directory and the panel's per-seed successes.  Returning
        ``False`` here is not a partial check: it never counts toward the
        consecutive-pass streak, and it never falls through to the reward
        gate, which ``StageThreshold``'s permissive defaults would pass on
        any evaluation whatsoever.
        """
        logger.error(
            "Stage %d declares gate_kind %r, which the in-training curriculum cannot "
            "evaluate: the frozen verdict needs the stage directory's gate_resolution.json, "
            "the stage's current task_sha256, and per-seed episode successes on the "
            "registered panel seeds (3042-3081) paired against the frozen null manifest — an "
            "in-training evaluation has none of the three, and its own eval seeds cannot be "
            "paired against those nulls. Refusing to advance; the verdict comes after the "
            "stage from reporting.gates.evaluate_stage_gate, through "
            "gate_resolver.evaluate_recovery_gate_from_resolution.",
            self._current_stage,
            RECOVERY_GATE_KIND,
        )
        return False

    def _stance_v2_gate_refuses(self, kind: str = STANCE_GATE_V2_KIND) -> bool:
        """Refuse a floor-truth hold *kind* here, naming where its certificate comes from instead.

        The v2 verdict (decision D-D23) is a per-episode floor-truth
        classification of the 40-episode certification panel -- seeds
        3042-3081, the registered ``certification_panel`` block -- rolled on
        the stage's HANDOFF pair (``select_handoff_checkpoint``) through the
        substep contact recorder, plus a statue panel on the same seeds when
        a statue-relative criterion is declared.  The in-training evaluation
        has none of that: ``EvalCallback`` rolls its own seeds, on whatever
        checkpoint is current, with no recorder attached, so nothing it
        records can be classified against the v2 criteria.

        So the verdict is produced once, after the stage, by
        ``reporting.stance_report.build_stance_gate_report`` judged through
        ``reporting.gates.evaluate_stage_gate`` -- ``generate_stage_artifacts``
        on the notebook path, the post-training judge in
        ``train_base.train_curriculum`` on the CLI path.  Returning ``False``
        never counts toward the consecutive-pass streak and never falls
        through to the reward gate, which ``StageThreshold``'s permissive
        reward defaults would pass on any evaluation.  An in-training SCREEN
        (a recorder on the eval env and the statue-relative criteria
        skipped) is a later tier, not this arm.

        The six-heading certificate (``hold_quality_heading/v1``, D-D32)
        is refused the same way, by name: it is the same classification at
        each of six whole-scene turns of the same seeds, rolled after the
        stage by ``reporting.stance_report.build_stance_heading_report``.
        """
        logger.error(
            "Stage %d declares gate_kind %r, which the in-training curriculum cannot "
            "evaluate: its certificate is the floor-truth classification of the certification "
            "panel (seeds 3042-3081) rolled on the stage's handoff pair through the substep "
            "contact recorder, and an in-training evaluation rolls other seeds on another "
            "checkpoint with no recorder. Refusing to advance; the verdict comes after the "
            "stage from the post-stage hold gate report, through "
            "reporting.gates.evaluate_stage_gate.",
            self._current_stage,
            kind,
        )
        return False

    def _command_tracking_gate_refuses(self) -> bool:
        """Refuse ``command_tracking/v1`` here, naming where its verdict comes from instead (decision D-D61).

        The verdict is a per-episode classification of the stage's own
        command panel -- the reset seeds planned from the certification seed
        3042 so that each walk family holds exactly its minimum, every
        episode's command drawn by the stage's own command stream, its gait
        clause measured on floor truth through the substep contact recorder
        -- rolled deterministically on the handoff pair chosen by the gated
        statistic on a separate selection panel.  The in-training
        evaluation has none of that: ``EvalCallback`` rolls its own seeds on
        whatever checkpoint is current, with no recorder and no family
        construction, so nothing it records can be classified against the
        gate's criteria.

        So the verdict is produced once, after the stage, by
        ``reporting.command_tracking_report.build_command_tracking_report``
        judged through ``reporting.gates.evaluate_stage_gate`` --
        ``generate_stage_artifacts`` on the notebook path, the post-training
        judge in ``train_base.train_curriculum`` on the CLI path.  Returning
        ``False`` never counts toward the consecutive-pass streak and never
        falls through to the reward gate, which ``StageThreshold``'s
        permissive reward defaults would pass on any evaluation.  The kind's
        threshold keys are deliberately not copied onto ``StageThreshold``
        (:func:`thresholds_from_configs`): nothing here reads them.

        Every locomote stage declares the kind, so this is the normal path, run at
        every in-training evaluation: it says so once per stage, at INFO,
        and refuses silently after that.
        """
        if self._current_stage not in self._command_tracking_refusal_logged:
            self._command_tracking_refusal_logged.add(self._current_stage)
            logger.info(
                "Stage %d declares gate_kind %r: the in-training curriculum does not advance it. Its verdict comes "
                "after the stage from the post-stage command_tracking_report.json (the stage's command panel, seeds "
                "planned from 3042, rolled on the handoff chosen by the gated statistic), through "
                "reporting.gates.evaluate_stage_gate; each in-training evaluation refuses to advance without "
                "logging again.",
                self._current_stage,
                COMMAND_TRACKING_GATE_KIND,
            )
        return False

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
    # The numeric curriculum advances through legacy-numbered (integer-keyed)
    # stages only.  Semantic-only stages (recover, which load_all_stages keys
    # by ID) are deliberately excluded: train_curriculum walks the manifest
    # and skips every non-advancing stage with a log line, and the recover
    # stage is judged post-stage by reporting/gates.py::evaluate_stage_gate
    # from its frozen gate_resolution.json — its recover_quality/v1
    # threshold keys are deliberately not carried onto StageThreshold (see
    # the comment on the copy below and _recovery_gate_refuses).
    for stage, cfg in configs.items():
        if not isinstance(stage, int):
            continue
        cur = cfg.get("curriculum_kwargs", {})
        # Fail closed. Silently dropping an unrecognised key here is what let a
        # composite-only gate config produce no thresholds at all, after which
        # StageThreshold's permissive defaults advanced the stage on any
        # evaluation whatsoever. See gate_schema for the full failure mode.
        gate_kind = validate_gate_config(stage, cur, advancement_enabled=advancement_enabled)
        # The kind is carried onto the threshold so ``should_advance`` selects
        # the same criteria the schema validated, rather than inferring the
        # gate from which fields happen to be present — inference is how a
        # dropped field used to become a disabled criterion.
        #
        # The recover_quality/v1 threshold keys (min_recovery_success_lcb,
        # recovery_t_recover_steps, recovery_dwell_steps,
        # min_paired_success_delta_lcb) are deliberately NOT copied below:
        # carrying them onto StageThreshold would imply this manager judges
        # them, and it cannot — those criteria are read from the stage's
        # frozen gate_resolution.json, never from the config, so that a
        # config edited after the freeze cannot change a verdict the frozen
        # record already fixed.  should_advance refuses the kind outright.
        #
        # hold_quality/v2's keys are copied too, unlike the recover gate's: they
        # are read from the config (there is no frozen record to defer to),
        # so the threshold states the gate the schema validated, and the
        # in-training screen a later tier adds reads them from here.  The
        # manager refuses the kind until then (_stance_v2_gate_refuses).
        # The six-heading certificate (D-D32) declares the same keys.
        #
        # command_tracking/v1's keys (D-D61) are NOT copied, like the recover gate's:
        # the manager refuses the kind (_command_tracking_gate_refuses) and its
        # verdict is the post-stage panel's, which reads them from the stage's
        # [curriculum] block through command_tracking_gate.thresholds_from_curriculum.
        threshold_fields: dict[str, Any] = {"gate_kind": gate_kind}
        v2_keys = _STANCE_V2_COPIED_KEYS if gate_kind in FLOOR_TRUTH_STANCE_GATE_KINDS else ()
        for key in (
            "min_avg_reward",
            "min_avg_episode_length",
            "min_avg_forward_vel",
            "min_full_horizon_fraction",
            "max_unsupported_duty",
            "max_unsupported_duty_ucb",
            "settle_steps",
            "min_eval_episodes",
            "required_consecutive",
            *v2_keys,
        ):
            if key in cur:
                threshold_fields[key] = cur[key]
        thresholds[stage] = threshold_fields
    return thresholds


#: The ``hold_quality/v2`` keys :func:`thresholds_from_configs` copies onto
#: a v2 (or six-heading certificate) stage's threshold, beyond the shared ones it copies for every kind
#: (``settle_steps``, ``min_eval_episodes``, ``min_avg_reward``,
#: ``min_full_horizon_fraction``, ``required_consecutive``).
_STANCE_V2_COPIED_KEYS: tuple[str, ...] = (
    "min_clean_hold_lcb",
    "min_all_feet_support",
    "max_touchdown_rate",
    "max_window_displacement_m",
    "min_foot_load_share",
    "max_actuator_saturation_fraction",
    "max_settle_airborne_substeps",
    "max_settle_peak_floor_force_bw",
    "min_avg_reward_statue_ratio",
    "min_foot_load_share_statue_ratio",
    "min_foot_load_share_windowed",
    "max_foot_contact_fraction",
    "max_phantom_support_fraction",
    "max_nonfoot_load_fraction",
    "max_settle_stance_width_change_m",
    "min_support_geom_duty",
    "min_support_geom_coverage",
    "max_sole_tilt_deg",
    "max_sole_tilt_excess_deg",
    "max_sole_corner_lift_m",
    "min_sole_contacts",
    "max_episode_yaw_change_deg",
    "max_settle_touchdowns",
    "max_sole_cop_fore_aft",
    "max_hop_or_fall_episodes",
    "max_window_airborne_substeps",
    "max_window_peak_floor_force_bw",
    "max_foot_cop_fore_aft",
)
