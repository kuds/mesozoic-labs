"""The critic's episode phase: ``[ppo] critic_phase = true`` (off by default; no committed stage config sets it;
the SB3 notebook's ``CRITIC_PHASE`` writes it, on the chain nodes whose env declares a step gate, decision D-D83).

All species and stages default to a stock critic. T. rex Hold uses MST-1 Arm M, whose stance rewards
depend on physical state from the first step. Recover still uses the 140-step settle window. The optional
clock marks that boundary and stays constant during the subsequent pushes.

History. Before Arm M, T. rex Hold paid four terms only after settling, while
``_step_count > stance_width_settle_steps`` (200): ``reward_stance_width`` under
``stance_width_reference = "settled"`` (D-D27, 2026-10-07) and, since the stance-landing decision of 2026-11-06,
``reward_lateral_lean``, ``reward_stance_stagger`` and ``reward_stance_cop_band``; width and lean also need both
feet supported (``foot_terms_min_support_force``).  The never-merged r10 run branch on which this option was
screened paid the same four on that gate.  The observation carries no clock.  The working explanation of the tail
habit on that branch, inferred and not established, is that the critic read a slowly creeping input (the tail_3
pitch angle, observation 6) as one, and that the policy gradient paid the actor for raising the tail.  A CPU screen
of 2026-10-31 gave the critic alone the episode phase and the tail climb stopped in that screen.  A three-seed GPU
round on the run branch's recipe (2026-11-01/02) read "consistent with the phase critic removing the habit, not
confirmatory": its pre-registered test failed for a procedural reason (a phase run's output was read before the
switch-off runs started, against its pinned blinding rule), and the as-if-blind reading was p 1/20.  Without the
phase, the run branch's recipe formed the habit on physics r10 (the round of 2026-10-27/28: seed 42 railed the
tail-tip actuator, seed 60 parked it, seed 80 saturated its neck instead); the stance certified on 2026-11-08
trained with the phase on, and the T. rex's plant has changed since (physics r12 on ``main`` since 2026-11-27).
This module makes the phase a training option: the critic, and only the critic, also reads three features of the
env's own per-episode step counter ``k`` (``BaseDinoEnv._step_count`` when the observation was made):

    ramp      min(k, S) / S
    settled   1 if k >= S else 0
    discount  gamma ** max(0, S - k)

``S`` is the env's ``stance_width_settle_steps`` (read from the env instances, never restated) and ``gamma`` the
stage's PPO discount: the screen's definition (S 200, gamma 0.98 on the hold), the same float arithmetic.  Only the
T. rex and the anatomical Compsognathus envs have a ``stance_width_settle_steps``, the settle step their gates read;
every other model's env has none, and there ``S`` is :data:`DEFAULT_SETTLE_STEPS` (200), so the option trains on
every model (the maintainer's request of 2026-11-28).  There the phase is a plain clock of the episode's first ``S``
steps, and no reward term is gated on step ``S``.  Since decision D-D83 (2026-12-16) each env declares the reward
terms that read the step count (``BaseDinoEnv.reward_step_gates``, :mod:`environments.shared.reward_step_gates`;
``environments/shared/tests/test_reward_step_gates.py`` holds the declarations to the reward), and the notebook's
switch sets the option only on the chain nodes that declare one: a step-free stage keeps a stock critic.  ``S`` is
unchanged by the declarations, and a stage config may still set the option on any stage.  The Velociraptor gates a
reward term on an earlier step (since 2026-12-12): its floor impacts are charged from
``floor_impact_settle_threshold_bw`` (2.0 body weights) rather than ``floor_impact_threshold_bw`` (3.0) on the
rewards that follow ``k`` = 10 to 99 (after the 0.10 s reset grace,
through ``floor_impact_settle_steps``, 100, set to match its ``[curriculum] settle_steps``), on every step of its
hold stage and, in its locomote and follow_direction stages, only on stand steps (an exactly zero live command,
whose ``[commands.stand_weights]`` block is the only place those stages pay ``floor_impact_weight``).  ``settled``
and ``discount`` do not mark that end (``ramp`` is 0.5 at ``k`` = 100).  No off-by-one: ``BaseDinoEnv.step``
increments ``_step_count`` before it builds the observation and the reward, so the observation returned with
``_step_count == k`` is followed by the reward of step ``k + 1``, which the T. rex's and Compsognathus's settle
gates open iff ``k + 1 > S``, i.e. ``k >= S`` -- ``settled``; the first gated reward is ``S - k`` steps after the
next one, so its weight in ``V(o_k)`` is ``gamma ** (S - k)`` -- ``discount``.  A reset observation has ``k = 0``.

How (the SB3 classes are in :mod:`environments.shared.critic_phase_ppo`).  The phase is a side input of the
critic, separate from the actor's observation: the policy interface -- the model's ``observation_space``, the
VecNormalize sidecar, every evaluation, probe, judge and deploy path -- stays the env's observation (59 wide on
the T. rex), and nothing reuses its three trailing command slots (``command_frame.command_slice``: 56-58 there),
which the walking stages need live.  Only the TRAINING ``VecNormalize`` returns ``[normalized observation, phase]``
(62 values on the T. rex) to PPO; PPO's rollout buffer is 3 columns wider; the actor's first layer reads the
observation's columns alone (0-58 there) and the critic's first layer all 62.  The phase
is appended after normalisation and never normalised: it is bounded in [0, 1] by construction, and running
statistics would first see ``settled`` constant 0 (variance ~1e-8 until an episode passes step 200, which would
then normalise to the clip) and would keep moving the critic's input.  The screen froze those slots at mean
0 / variance 1, the same input up to the factor 1 / sqrt(1 + 1e-8).

This module is numpy only (the no-SB3 CI legs import it).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

#: The ``[ppo]`` key (a boolean; absent or false: off).  Popped before the PPO constructor, recorded in
#: ``stage_config.json`` with the rest of the table, so ``hyperparameters_sha256`` covers it.
CRITIC_PHASE_KEY = "critic_phase"
#: The features, in column order after the actor's observation.
PHASE_FEATURES: tuple[str, ...] = ("ramp", "settled", "discount")
PHASE_WIDTH = len(PHASE_FEATURES)
#: The env attribute that holds the reward gates' settle step (``TyrannosaurusRexEnv`` and
#: ``CompsognathusLongipesAnatomicalEnv``; no other model's env has one).
SETTLE_ATTRIBUTE = "stance_width_settle_steps"
#: The settle step of an env without :data:`SETTLE_ATTRIBUTE`: the 200 steps the T. rex's (bar its recover stage's
#: 140) and the Compsognathus's settle gates use, and the ``[curriculum] settle_steps`` of four of the nine hold gates
#: (the Velociraptor's, the Brachiosaurus's and the Dibothrosuchus's are 100, the Triceratops robot's 24 and the adult
#: Triceratops's 75).
DEFAULT_SETTLE_STEPS = 200
#: The SB3 checkpoint attribute (JSON) that records the phase a checkpoint's critic reads.
CHECKPOINT_ATTRIBUTE = "mesozoic_critic_phase"
CHECKPOINT_SCHEMA = "mesozoic.critic-phase/v1"
#: The policy keyword arguments that carry the spec into the checkpoint's ``policy_kwargs``.
POLICY_KWARGS = ("critic_phase_settle_steps", "critic_phase_gamma")


class CriticPhaseError(ValueError):
    """The critic-phase option cannot be applied as asked (fail closed: nothing has trained)."""


def _step_counter(k: Any) -> int:
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or int(k) < 0:
        raise CriticPhaseError(f"the step counter {k!r} is not a non-negative integer")
    return int(k)


def phase_features(k: int, settle_steps: int, gamma: float) -> tuple[float, float, float]:
    """``(ramp, settled, discount)`` at step counter *k*: the screen's definition, the same arithmetic."""
    k = _step_counter(k)
    return (
        min(k, settle_steps) / settle_steps,
        1.0 if k >= settle_steps else 0.0,
        gamma ** max(0, settle_steps - k),
    )


@dataclass(frozen=True)
class CriticPhaseSpec:
    """The phase a critic reads: the env's settle step ``settle_steps`` and the discount ``gamma``."""

    settle_steps: int
    gamma: float

    def __post_init__(self) -> None:
        settle = self.settle_steps
        if isinstance(settle, (bool, np.bool_)) or not isinstance(settle, (int, np.integer)) or int(settle) < 1:
            raise CriticPhaseError(f"the settle step must be a whole number of steps, at least 1, got {settle!r}")
        gamma = self.gamma
        if isinstance(gamma, (bool, np.bool_)) or not isinstance(gamma, (int, float, np.floating)):
            raise CriticPhaseError(f"the phase discount must be a number, got {gamma!r}")
        if not (math.isfinite(float(gamma)) and 0.0 < float(gamma) <= 1.0):
            raise CriticPhaseError(f"the phase discount must lie in (0, 1], got {gamma!r}")
        object.__setattr__(self, "settle_steps", int(settle))
        object.__setattr__(self, "gamma", float(gamma))

    def features(self, k: int) -> tuple[float, float, float]:
        return phase_features(k, self.settle_steps, self.gamma)

    def matrix(self, ks: Any) -> np.ndarray:
        """``(n, 3)`` float64: :meth:`features` of each counter in *ks*."""
        flat = np.asarray(ks).reshape(-1)
        return np.array([self.features(k) for k in flat.tolist()], dtype=np.float64).reshape(len(flat), PHASE_WIDTH)

    def record(self) -> dict[str, Any]:
        """The checkpoint attribute :data:`CHECKPOINT_ATTRIBUTE` (JSON)."""
        return {
            "schema": CHECKPOINT_SCHEMA,
            "features": list(PHASE_FEATURES),
            "settle_steps": self.settle_steps,
            "gamma": self.gamma,
            "width": PHASE_WIDTH,
            "step_counter": "the env's _step_count when the observation was made (0 at reset)",
            "input": "the critic's only: appended after the normalized observation, never normalized",
        }

    def policy_kwargs(self) -> dict[str, Any]:
        return {"critic_phase_settle_steps": self.settle_steps, "critic_phase_gamma": self.gamma}

    @classmethod
    def from_record(cls, record: Any) -> CriticPhaseSpec:
        if not isinstance(record, Mapping) or record.get("schema") != CHECKPOINT_SCHEMA:
            raise CriticPhaseError(f"not a {CHECKPOINT_SCHEMA} record: {record!r}")
        if list(record.get("features", ())) != list(PHASE_FEATURES) or record.get("width") != PHASE_WIDTH:
            raise CriticPhaseError(f"the record's features {record.get('features')!r} are not {PHASE_FEATURES}")
        if "settle_steps" not in record or "gamma" not in record:
            raise CriticPhaseError(f"the record names no settle step or discount: {record!r}")
        return cls(settle_steps=record["settle_steps"], gamma=record["gamma"])


def read_critic_phase(ppo_kwargs: Mapping[str, Any] | None) -> bool:
    """The ``[ppo] critic_phase`` switch of a stage's PPO table (validated; absent: ``False``)."""
    if not ppo_kwargs or CRITIC_PHASE_KEY not in ppo_kwargs:
        return False
    value = ppo_kwargs[CRITIC_PHASE_KEY]
    if not isinstance(value, bool):
        raise CriticPhaseError(f"[ppo] {CRITIC_PHASE_KEY} must be true or false, got {value!r}")
    return value


def pop_critic_phase(ppo_kwargs: dict[str, Any]) -> bool:
    """Remove ``critic_phase`` from *ppo_kwargs* (in place; it is not a PPO constructor argument); the switch."""
    switch = read_critic_phase(ppo_kwargs)
    ppo_kwargs.pop(CRITIC_PHASE_KEY, None)
    return switch
