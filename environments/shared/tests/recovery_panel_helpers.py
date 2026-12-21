"""Produce paired recovery evidence for gate wiring tests with synthetic safe-state traces."""

from __future__ import annotations

from functools import cache
from typing import Sequence

from environments.shared.config import build_env, load_stage_config
from environments.shared.model_id import ModelId
from environments.shared.recovery_calibration import CAPABILITY_KEYS, RecoveryCalibration
from environments.shared.recovery_evaluation import (
    CALIBRATED_POSTURE_ONLY,
    RecoveryBinding,
    RecoveryPanelEvidence,
    ScheduledPush,
    judge_recovery_episode,
    judgeable_pushes,
)

HORIZON = 1000
MODEL = ModelId("tyrannosaurus_rex", "anatomical")
TASK_SHA256 = "sha256:" + "a1" * 32


def synthetic_judge(task_sha256: str = TASK_SHA256) -> RecoveryCalibration:
    """An isolated wiring fixture with historical measurements. Never registered for a real run."""
    from environments.shared.recovery_evaluation import CALIBRATED_HEIGHT_REFERENCE_M

    config = load_stage_config(MODEL, "recover")["curriculum_kwargs"]
    return RecoveryCalibration(
        {
            **MODEL.record(),
            "calibration_id": "synthetic-wiring-fixture",
            "task_sha256": task_sha256,
            "control_dt_s": 0.01,
            "safe_set": dict(CALIBRATED_POSTURE_ONLY),
            "height_reference_m": CALIBRATED_HEIGHT_REFERENCE_M,
            "required_paired_nulls": ["zero_action", "brace"],
            "capability_spec": {key: config[key] for key in CAPABILITY_KEYS},
        }
    )


@cache
def registered_pushes(
    model: ModelId, dwell_steps: int, episodes: int = 40, *, horizon: int = HORIZON
) -> dict[int, tuple[ScheduledPush, ...]]:
    """Use the real reset schedule even with synthetic outcomes and policy weights."""
    schedules = {}
    with build_env(model, "recover") as env:
        assert env.max_episode_steps == horizon
        for seed in range(3042, 3042 + episodes):
            env.reset(seed=seed)
            schedules[seed] = judgeable_pushes(env, dwell_steps=dwell_steps)
    return schedules


def recovery_panel(
    successes: Sequence[bool], *, controller_id: str = "policy", binding: RecoveryBinding | None = None
) -> RecoveryPanelEvidence:
    episodes = []
    shoves = []
    schedules = {}
    pushes = registered_pushes(MODEL, 50, len(successes))
    for episode, success in enumerate(successes, 1):
        seed = 3042 + episode - 1
        schedule = pushes[seed]
        schedules[seed] = schedule
        # A failing episode falls on its second delivery. The first still counts as recovered.
        record, delivered = judge_recovery_episode(
            controller_id=controller_id,
            episode=episode,
            panel_seed=seed,
            schedule=schedule,
            safe_mask=[True] * (HORIZON if success else schedule[1].end_step),
            reward=2799.0 if success else 975.0,
            terminated=not success,
            truncated=success,
            termination_reason="" if success else "fall",
            horizon=HORIZON,
            t_recover_steps=100,
            dwell_steps=50,
        )
        episodes.append(record)
        shoves.extend(delivered)
    return RecoveryPanelEvidence(
        controller_id, tuple(episodes), tuple(shoves), dict(CALIBRATED_POSTURE_ONLY), schedules, binding
    )
