"""
Automated curriculum manager for multi-stage training.

Monitors evaluation metrics and automatically advances through curriculum
stages when performance thresholds are met. Supports both PPO and SAC
algorithms with per-stage hyperparameter loading from TOML configs.

Usage with CurriculumManager directly::

    from environments.shared.curriculum import CurriculumManager
    from environments.shared.model_id import ModelId

    manager = CurriculumManager(model_id=ModelId("velociraptor_mongoliensis", "anatomical"))

    if manager.should_advance(eval_rewards, eval_lengths):
        manager.advance()
        new_config = manager.current_config()

Usage with CurriculumCallback (SB3 integration)::

    from environments.shared.curriculum import CurriculumManager, CurriculumCallback
    from environments.shared.model_id import ModelId

    manager = CurriculumManager(model_id=ModelId("velociraptor_mongoliensis", "anatomical"))
    curriculum_cb = CurriculumCallback(manager, eval_env, eval_freq=50000)

    model.learn(total_timesteps=500_000, callback=curriculum_cb)

    if curriculum_cb.ready_to_advance:
        manager.advance()

The manager is separated from the SB3 callbacks so that a notebook or other
non-SB3 training loop can drive the curriculum without importing SB3 at all:

* :mod:`~environments.shared.curriculum.sb3_compat` — the optional-SB3 import
  shim every callback subclasses through, and the single patch point for
  ``_SB3_AVAILABLE``
* :mod:`~environments.shared.curriculum.manager` — ``StageThreshold`` and the
  backend-independent ``CurriculumManager``
* :mod:`~environments.shared.curriculum.schedules` — constant, linear and
  cosine schedules (picklable by reference) and entropy-coefficient decay
* :mod:`~environments.shared.curriculum.advancement` — stage entry, reward
  ramping, and gate evaluation
* :mod:`~environments.shared.curriculum.gate_schema` — the versioned,
  fail-closed declaration every stage config's gate is validated against
* :mod:`~environments.shared.curriculum.early_stopping` — abort a stage whose
  evaluation return has collapsed
* :mod:`~environments.shared.curriculum.checkpoints` — checkpoint selection,
  publication, and VecNormalize statistics
* :mod:`~environments.shared.curriculum.command_identity` — the command
  observation slice held at identity normalization while a stage trains
* :mod:`~environments.shared.curriculum.cruise_ramp` — a live stage's
  commanded speeds ramped in over training, its position kept in every
  checkpoint (decision D-D62)
* :mod:`~environments.shared.curriculum.posture_watch` and
  :mod:`~environments.shared.curriculum.progress_report` — the posture-drift
  advisory and ``progress.json``, report-only
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .gate_schema import (
    DEFAULT_CERTIFICATION_SEEDS,
    FROZEN_NULL_GATE_KINDS,
    GATE_KINDS,
    GATE_SCHEMA_VERSION,
    GateSchemaError,
    declared_certification_seeds,
    gate_config_differences,
    gate_config_sha256,
    gate_config_view,
    validate_gate_config,
    validate_gate_configs,
)
from .manager import CurriculumManager, StageThreshold, thresholds_from_configs

# These modules load the optional training stack. Keep the public names
# visible to type checkers, and resolve them only on first use at runtime.
if TYPE_CHECKING:
    from . import sb3_compat
    from .advancement import CurriculumCallback, RewardRampCallback, StageWarmupCallback
    from .baseline_watch import (
        BaselineProgressCallback,
        build_baseline_progress_callback,
        read_zero_action_baseline,
    )
    from .checkpoints import (
        CHECKPOINT_ARCHIVE_KEY,
        DEFAULT_MAX_CHECKPOINTS,
        CheckpointRetentionCallback,
        PublishCheckpointPairCallback,
        PublishEvalArtifactsCallback,
        RobustBestModelCallback,
        SaveVecNormalizeCallback,
        checkpoint_archive_every,
        checkpoint_pair_problem,
        load_vecnorm_stats,
        newest_intact_periodic_pair,
        prune_periodic_checkpoints,
        publish_staged_pair,
        seed_resume_eval_state,
        select_handoff_checkpoint,
    )
    from .command_identity import CommandIdentityCallback, hold_vec_normalize_command_identity
    from .cruise_ramp import CruiseRampCallback, CruiseRampError
    from .early_stopping import (
        EvalCollapseEarlyStopCallback,
        build_eval_collapse_early_stop_callback,
    )
    from .hop_watch import HopRegimeWatchCallback, build_hop_watch_callback
    from .posture_watch import (
        PostureDriftWatchCallback,
        PostureTrendWatchCallback,
        build_posture_drift_watch_callback,
        build_posture_trend_watch_callback,
    )
    from .progress_report import TrainingProgressCallback, build_training_progress_callback
    from .schedules import (
        CosineSchedule,
        EntCoefDecayCallback,
        LinearSchedule,
        _ConstantSchedule,
        schedule_members_from_hyperparameters,
    )
else:
    from typing import Any

    from .._lazy_exports import resolve_export

    _DEFERRED: dict[str, tuple[str, ...]] = {
        "sb3_compat": (),
        "advancement": ("CurriculumCallback", "RewardRampCallback", "StageWarmupCallback"),
        "baseline_watch": ("BaselineProgressCallback", "build_baseline_progress_callback", "read_zero_action_baseline"),
        "checkpoints": (
            "CHECKPOINT_ARCHIVE_KEY",
            "DEFAULT_MAX_CHECKPOINTS",
            "CheckpointRetentionCallback",
            "PublishCheckpointPairCallback",
            "PublishEvalArtifactsCallback",
            "RobustBestModelCallback",
            "SaveVecNormalizeCallback",
            "checkpoint_archive_every",
            "checkpoint_pair_problem",
            "load_vecnorm_stats",
            "newest_intact_periodic_pair",
            "prune_periodic_checkpoints",
            "publish_staged_pair",
            "seed_resume_eval_state",
            "select_handoff_checkpoint",
        ),
        "command_identity": ("CommandIdentityCallback", "hold_vec_normalize_command_identity"),
        "cruise_ramp": ("CruiseRampCallback", "CruiseRampError"),
        "early_stopping": ("EvalCollapseEarlyStopCallback", "build_eval_collapse_early_stop_callback"),
        "hop_watch": ("HopRegimeWatchCallback", "build_hop_watch_callback"),
        "posture_watch": (
            "PostureDriftWatchCallback",
            "PostureTrendWatchCallback",
            "build_posture_drift_watch_callback",
            "build_posture_trend_watch_callback",
        ),
        "progress_report": ("TrainingProgressCallback", "build_training_progress_callback"),
        "schedules": (
            "CosineSchedule",
            "EntCoefDecayCallback",
            "LinearSchedule",
            "_ConstantSchedule",
            "schedule_members_from_hyperparameters",
        ),
    }

    def __getattr__(name: str) -> Any:
        return resolve_export(globals(), _DEFERRED, name)

    def __dir__() -> list[str]:
        return sorted(set(globals()).union(_DEFERRED, __all__))


__all__ = [
    "DEFAULT_CERTIFICATION_SEEDS",
    "FROZEN_NULL_GATE_KINDS",
    "GATE_KINDS",
    "BaselineProgressCallback",
    "HopRegimeWatchCallback",
    "PostureDriftWatchCallback",
    "PostureTrendWatchCallback",
    "TrainingProgressCallback",
    "GATE_SCHEMA_VERSION",
    "CurriculumCallback",
    "CurriculumManager",
    "CosineSchedule",
    "EntCoefDecayCallback",
    "LinearSchedule",
    "EvalCollapseEarlyStopCallback",
    "GateSchemaError",
    "CheckpointRetentionCallback",
    "CommandIdentityCallback",
    "CruiseRampCallback",
    "CruiseRampError",
    "CHECKPOINT_ARCHIVE_KEY",
    "DEFAULT_MAX_CHECKPOINTS",
    "PublishCheckpointPairCallback",
    "PublishEvalArtifactsCallback",
    "RewardRampCallback",
    "RobustBestModelCallback",
    "SaveVecNormalizeCallback",
    "StageThreshold",
    "StageWarmupCallback",
    "_ConstantSchedule",
    "schedule_members_from_hyperparameters",
    "build_baseline_progress_callback",
    "build_hop_watch_callback",
    "build_posture_drift_watch_callback",
    "build_posture_trend_watch_callback",
    "build_training_progress_callback",
    "build_eval_collapse_early_stop_callback",
    "gate_config_differences",
    "declared_certification_seeds",
    "gate_config_sha256",
    "gate_config_view",
    "load_vecnorm_stats",
    "hold_vec_normalize_command_identity",
    "read_zero_action_baseline",
    "prune_periodic_checkpoints",
    "checkpoint_archive_every",
    "seed_resume_eval_state",
    "checkpoint_pair_problem",
    "newest_intact_periodic_pair",
    "publish_staged_pair",
    "select_handoff_checkpoint",
    "sb3_compat",
    "thresholds_from_configs",
    "validate_gate_config",
    "validate_gate_configs",
]
