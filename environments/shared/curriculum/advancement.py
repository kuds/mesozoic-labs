"""SB3 callbacks that drive stage entry, shaping, and advancement.

* :class:`CurriculumCallback` evaluates the stage gate and reports readiness
* :class:`StageWarmupCallback` softens the first updates after a stage change
* :class:`RewardRampCallback` ramps stage reward weights in over time"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Callable, Optional, cast

import numpy as np

from environments.shared.episode_outcome import course_summary
from environments.shared.metrics import LocomotionMetrics

from . import sb3_compat
from .manager import CurriculumManager
from .sb3_compat import BaseCallback
from .schedules import ENT_COEF_WARMUP_MARKER, _ConstantSchedule
from .stance_gate import STANCE_GATE_KIND

if TYPE_CHECKING:  # pragma: no cover - typing only; SB3 stays an optional runtime import
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.vec_env import VecEnv

    from ..eval_diagnostics import StageAwareEvalCallback

logger = logging.getLogger(__name__)


class CurriculumCallback(BaseCallback):  # type: ignore[misc]
    """Consume each fresh StageAwareEvalCallback panel once, after the evaluator runs."""

    def __init__(
        self,
        curriculum_manager: CurriculumManager,
        eval_callback: StageAwareEvalCallback,
        *,
        success_keys: Sequence[str] = (),
        verbose: int = 0,
    ):
        sb3_compat.require_sb3("CurriculumCallback")
        super().__init__(verbose)
        # SB3 only appends episode rewards and lengths when logging is enabled.
        if eval_callback.log_path is None:
            raise ValueError("Set log_path on the stage evaluator to record curriculum evaluations.")
        self.curriculum_manager = curriculum_manager
        self.eval_callback = eval_callback
        eval_callback.locomotion_success_keys = tuple(success_keys)
        self.ready_to_advance = False
        # Same-stage resume restores history before this callback is attached.
        self._last_seen_n_evals = len(eval_callback.evaluations_results)

    def _on_step(self) -> bool:
        evaluation = self.eval_callback
        n_evals = len(evaluation.evaluations_results)
        if n_evals <= self._last_seen_n_evals:
            return True
        self._last_seen_n_evals = n_evals
        self._log_locomotion_metrics(evaluation.locomotion_reports)

        kind = self.curriculum_manager.current_threshold.gate_kind
        if kind not in (STANCE_GATE_KIND, "reward_and_length/v1"):
            # Only the independent post-training panel can advance these stages.
            return True

        index = n_evals - 1
        rewards = evaluation.evaluations_results[index]
        lengths = evaluation.evaluations_length[index]
        velocities = evaluation.evaluations_forward_velocities[index]
        panel = None
        if kind == STANCE_GATE_KIND:
            from ..eval_diagnostics import captured_stance_panel

            panel = captured_stance_panel(evaluation, index, evaluation.horizon)
        complete = len(velocities) == len(rewards) and np.isfinite(velocities).all()
        if not self.curriculum_manager.should_advance(rewards, lengths, velocities if complete else None, panel):
            return True
        self.ready_to_advance = True
        logger.info(
            "Stage %d met advancement thresholds at step %d.", self.curriculum_manager.current_stage, self.num_timesteps
        )
        return False

    def _log_locomotion_metrics(self, episode_reports: list[dict[str, Any]]) -> None:
        """Log aggregated locomotion metrics from episode reports."""
        if not episode_reports:
            return

        agg = LocomotionMetrics.aggregate_episodes(episode_reports)
        stage = self.curriculum_manager.current_stage

        labels = {
            "mean_mean_forward_velocity": "forward_velocity_mps",
            "mean_std_forward_velocity": "within_episode_velocity_sd_mps",
            "mean_signed_forward_progress_m": "signed_forward_progress_m",
            "mean_distance_traveled": "xy_path_length_m",
            "mean_xy_displacement_m": "xy_displacement_m",
            "mean_elapsed_s": "elapsed_s",
            "mean_mean_pelvis_height": "root_height_m",
            "mean_mean_tilt_angle": "tilt_rad",
        }
        metric_parts = [f"{label}={agg[k]:.3f}" for k, label in labels.items() if k in agg]
        if "course_eligible_starts" in agg:
            metric_parts.append(course_summary(agg))
        if metric_parts:
            logger.info(
                "Stage %d locomotion: %s",
                stage,
                ", ".join(metric_parts),
            )

        term_counts = agg.get("termination_counts")
        if term_counts:
            n_eps = len(episode_reports)
            parts = [f"{reason}={count}" for reason, count in sorted(term_counts.items())]
            logger.info(
                "Stage %d terminations (%d eps): %s",
                stage,
                n_eps,
                ", ".join(parts),
            )


class StageWarmupCallback(BaseCallback):  # type: ignore[misc]
    """Constrain policy updates during the first N timesteps of a new stage.

    When transitioning between curriculum stages, the value function (critic)
    must adapt to the new reward landscape before the policy (actor) should
    change significantly.  This callback temporarily:

    **PPO mode:**

    * Reduces ``clip_range`` to a small value (default 0.02) so PPO's clipped
      surrogate objective barely moves the policy per update while the critic
      adapts via its own loss.
    * Increases ``ent_coef`` (default 0.02) so the policy maintains
      exploration breadth during the transition instead of committing to
      stale stage-1 action patterns.

    **SAC mode:**

    * Reduces the ``learning_rate`` to ``warmup_lr_scale`` × original
      (default 0.1×).  Note SB3 applies ``lr_schedule`` to **all** SAC
      optimizers (actor, critics, and entropy coefficient alike), so the
      whole agent updates slowly while adapting to the new reward landscape.
    * Re-seeds the auto-tuned entropy coefficient at ``warmup_ent_coef`` by
      writing ``log_ent_coef`` directly (SAC's ``train()`` reads
      ``log_ent_coef``, not the ``ent_coef`` attribute, so setting the
      attribute alone has no effect).  Auto-tuning continues from that
      value — at the reduced warm-up LR — and is NOT rolled back when the
      warm-up ends, so tuning progress made during warm-up is kept.

    After ``warmup_timesteps`` have elapsed the original learning rate
    schedule (and, for PPO, clip range / entropy coefficient) is restored.

    Args:
        warmup_timesteps: Number of timesteps for the warm-up period.
        warmup_clip_range: Clip range during warm-up (PPO only).
        warmup_ent_coef: Entropy coefficient during warm-up (PPO and SAC).
        warmup_lr_scale: Factor to scale actor LR during warm-up (SAC only).
        verbose: Verbosity level.
    """

    def __init__(
        self,
        warmup_timesteps: int = 100_000,
        warmup_clip_range: float = 0.02,
        warmup_ent_coef: float = 0.02,
        warmup_lr_scale: float = 0.1,
        verbose: int = 0,
    ):
        sb3_compat.require_sb3("StageWarmupCallback")
        super().__init__(verbose)
        self.warmup_timesteps = warmup_timesteps
        self.warmup_clip_range = warmup_clip_range
        self.warmup_ent_coef = warmup_ent_coef
        self.warmup_lr_scale = warmup_lr_scale
        self._original_clip_range: float | Callable[[float], float] | None = None
        self._original_ent_coef: float | None = None
        self._original_lr_schedule: Optional[Callable[[float], float]] = None
        self._is_sac = False
        self._warmup_done = False

    def _on_training_start(self) -> None:
        self._is_sac = hasattr(self.model, "log_ent_coef")

        if self._is_sac:
            # SAC warmup: reduce LR and re-seed the entropy coefficient when
            # auto-tuning is active (log_ent_coef is a tensor; it is None under
            # a fixed float ent_coef).
            # Store the original lr_schedule callable (not the raw learning_rate
            # float) so we can restore it exactly after warmup.
            self._original_lr_schedule = self.model.lr_schedule
            original_lr = self._original_lr_schedule(1.0)
            warmup_lr = original_lr * self.warmup_lr_scale
            self.model.lr_schedule = _ConstantSchedule(warmup_lr)
            import math as _math

            log_ent_coef = cast("SAC", self.model).log_ent_coef
            if log_ent_coef is not None:
                if self.warmup_ent_coef <= 0.0 or not _math.isfinite(self.warmup_ent_coef):
                    raise ValueError(
                        f"StageWarmupCallback [SAC] requires positive finite warmup_ent_coef, got {self.warmup_ent_coef!r}"
                    )
                # SAC's train() reads log_ent_coef (auto mode), NOT the ent_coef
                # attribute — write the warm-up value into the learned tensor so
                # it actually takes effect.  Auto-tuning then continues from
                # there (at the reduced warm-up LR) and is deliberately not
                # rolled back at the end of the warm-up: clobbering it would
                # discard the tuning progress made during the warm-up window.
                log_ent_coef.data.fill_(_math.log(self.warmup_ent_coef))
                logger.info(
                    "StageWarmupCallback [SAC]: warm-up active for %d timesteps (lr=%.2e → %.2e, ent_coef seeded at %.3f)",
                    self.warmup_timesteps,
                    original_lr,
                    warmup_lr,
                    self.warmup_ent_coef,
                )
            else:
                logger.info(
                    "StageWarmupCallback [SAC]: warm-up active for %d timesteps (lr=%.2e → %.2e; fixed ent_coef left unchanged)",
                    self.warmup_timesteps,
                    original_lr,
                    warmup_lr,
                )
        elif hasattr(self.model, "clip_range"):
            # PPO warmup: reduce clip_range and set entropy coefficient.
            # The marker tells EntCoefDecayCallback to stand aside while the
            # warm-up owns ent_coef — without it, the decay's per-step
            # assignment overwrote this boost on the very next step and the
            # restore below the same way, so the configured boost never
            # actually reached a gradient update (it is set on the model, not
            # the callback, because the two callbacks are constructed
            # independently in every launch path).
            ppo = cast("PPO", self.model)
            self._original_clip_range = ppo.clip_range
            self._original_ent_coef = ppo.ent_coef
            ppo.clip_range = _ConstantSchedule(self.warmup_clip_range)
            ppo.ent_coef = self.warmup_ent_coef
            setattr(self.model, ENT_COEF_WARMUP_MARKER, True)
            logger.info(
                "StageWarmupCallback [PPO]: warm-up active for %d timesteps (clip_range=%.3f, ent_coef=%.3f)",
                self.warmup_timesteps,
                self.warmup_clip_range,
                self.warmup_ent_coef,
            )
        else:
            self._warmup_done = True

    def _on_step(self) -> bool:
        if self._warmup_done:
            return True
        if self.num_timesteps >= self.warmup_timesteps:
            # _on_training_start stored the originals this restores.
            if self._is_sac:
                self.model.lr_schedule = cast("Callable[[float], float]", self._original_lr_schedule)
                # log_ent_coef is intentionally left at its current
                # (auto-tuned) value — see _on_training_start.
            else:
                ppo = cast("PPO", self.model)
                ppo.clip_range = cast("float | Callable[[float], float]", self._original_clip_range)
                ppo.ent_coef = cast(float, self._original_ent_coef)
                # Release ent_coef back to EntCoefDecayCallback, which
                # captures its base value on the next step and continues the
                # configured schedule from there.
                setattr(self.model, ENT_COEF_WARMUP_MARKER, False)
            self._warmup_done = True
            logger.info(
                "StageWarmupCallback: warm-up complete at step %d. Restored original parameters.",
                self.num_timesteps,
            )
        return True


class RewardRampCallback(BaseCallback):  # type: ignore[misc]
    """Gradually ramp a reward weight from a starting value to the target.

    Instead of abruptly switching ``forward_vel_weight`` from 0.0 to its
    full stage-2 value, this callback linearly increases it over
    ``ramp_timesteps``.  This gives the policy time to adapt to the new
    reward signal without catastrophic gradient updates that overwrite
    previously learned balance behaviours.

    Works with both ``DummyVecEnv`` and ``SubprocVecEnv`` via
    ``env_method`` on the underlying VecEnv.

    Args:
        attr_name: Name of the reward-weight attribute on the environment
            (e.g. ``"forward_vel_weight"``).
        start_value: Initial value at the beginning of training.
        end_value: Target value at the end of the ramp.
        ramp_timesteps: Number of timesteps over which to ramp.
        verbose: Verbosity level.
    """

    def __init__(
        self,
        attr_name: str = "forward_vel_weight",
        start_value: float = 0.1,
        end_value: float = 1.0,
        ramp_timesteps: int = 500_000,
        verbose: int = 0,
    ):
        sb3_compat.require_sb3("RewardRampCallback")
        super().__init__(verbose)
        self.attr_name = attr_name
        self.start_value = start_value
        self.end_value = end_value
        self.ramp_timesteps = ramp_timesteps
        self._last_set_value: float | None = None
        self._last_update_bucket = -1

    def _set_env_attr(self, value: float) -> None:
        """Set the reward weight on all underlying envs."""
        vec_norm = self.model.get_env()
        # Access the inner VecEnv through VecNormalize (a model in training has an env)
        inner_venv = cast("VecEnv", getattr(vec_norm, "venv", vec_norm))
        inner_venv.env_method("set_reward_weight", self.attr_name, value)
        self._last_set_value = value

    def _on_training_start(self) -> None:
        self._set_env_attr(self.start_value)
        logger.info(
            "RewardRampCallback: ramping %s from %.3f to %.3f over %d timesteps",
            self.attr_name,
            self.start_value,
            self.end_value,
            self.ramp_timesteps,
        )

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.ramp_timesteps:
            if self._last_set_value != self.end_value:
                self._set_env_attr(self.end_value)
                logger.info(
                    "RewardRampCallback: ramp complete — %s = %.3f",
                    self.attr_name,
                    self.end_value,
                )
            return True

        # Only update on 10k-step boundaries: each update is an env_method
        # RPC round-trip to every SubprocVecEnv worker, so a value-based
        # check would broadcast every few dozen steps on a long ramp.
        bucket = self.num_timesteps // 10_000
        if bucket == self._last_update_bucket:
            return True
        self._last_update_bucket = bucket

        progress = self.num_timesteps / self.ramp_timesteps
        current = self.start_value + progress * (self.end_value - self.start_value)

        quantised = round(current, 3)
        if quantised != self._last_set_value:
            self._set_env_attr(quantised)

        return True
