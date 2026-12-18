"""Produce paired recovery evidence for gate wiring tests with synthetic safe-state traces."""

from __future__ import annotations

from functools import cache
from typing import Sequence

from environments.shared.config import build_env
from environments.shared.model_id import ModelId
from environments.shared.recovery_evaluation import (
    CALIBRATED_POSTURE_ONLY,
    RecoveryBinding,
    RecoveryPanelEvidence,
    ScheduledPush,
    judge_recovery_episode,
    judgeable_pushes,
)

HORIZON = 1000


@cache
def _registered_pushes() -> dict[int, tuple[ScheduledPush, ...]]:
    schedules = {}
    with build_env(ModelId("tyrannosaurus_rex", "anatomical"), "recover") as env:
        assert env.max_episode_steps == HORIZON
        for seed in range(3042, 3082):
            env.reset(seed=seed)
            schedules[seed] = judgeable_pushes(env, dwell_steps=50)
    return schedules


def recovery_panel(
    successes: Sequence[bool], *, controller_id: str = "policy", binding: RecoveryBinding | None = None
) -> RecoveryPanelEvidence:
    episodes = []
    shoves = []
    schedules = {}
    for episode, success in enumerate(successes, 1):
        seed = 3042 + episode - 1
        schedule = _registered_pushes()[seed]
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
