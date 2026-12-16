"""Reward terms that read the episode step count: what each environment declares, and who reads the declaration.

A reward term that reads ``_step_count`` changes the task's reward with a number the observation does not show. On
the T. rex hold, for example, the settled stance width, the lateral lean bonus, the stagger and the CoP band are paid
only after step 200. Such a term is a *step gate*. It is the one thing the critic's episode phase (``[ppo]
critic_phase``, :mod:`environments.shared.critic_phase`) exists for: with every reward a function of the state, the
action and the next state, nothing is left for a clock to explain.

Each environment declares its step gates with :meth:`~environments.shared.base_env.BaseDinoEnv.reward_step_gates`,
under the configuration it was built with. The declaration is a tuple of :class:`RewardStepGate`, and is empty when no
reward term reads the step count. Three readers use it:

* The SB3 notebook's ``CRITIC_PHASE`` switch (:func:`stage_reward_step_gates`) sets ``[ppo] critic_phase`` only on
  the chain nodes whose environment declares a gate (decision D-D83). Before D-D83 it set it on every node, and on a
  model with no gate the critic read a plain 200-step clock (``critic_phase.DEFAULT_SETTLE_STEPS``).
* ``environments/shared/tests/test_reward_step_gates.py`` re-scores the state the reward finds inside ``step()`` at
  shifted step counts, on every model and stage. At the steps of its grid, it fails if a declared term changes
  after its own last gated step, if any other ``reward_*`` term changes, if the reward less the declared terms
  changes, or if the reward changes after the last declared step. It also pins the declared gates to an allowlist,
  which is expected only to shrink. A new step gate therefore fails CI if it moves the reward at a grid step outside
  the declared windows. A window that falls between the grid's points is not seen, and neither is a new rule inside
  a declared term's own window.
* People: ``last_step`` and ``rule`` say what a run's reward does in its first steps.

What a declaration does not cover is recorded in ``docs/KNOWN_ISSUES.md`` (the step gates and the clocks outside the
reward, 2026-12-16):

* Hidden time-like memory that is not a step count. Examples are the spawn-position drift anchor and a latched
  reference read after its latch step.
* A clock in the action mapping. The Triceratops robot's guide gait advances with ``step * dt``
  (``environments/triceratops_horridus/robot/env.py``) on its locomote and follow_direction stages, and the policy
  does not observe that phase. It moves the dynamics, and it reaches the reward too: ``reward_energy`` and
  ``reward_smoothness`` price the guided, filtered target, so they change with the guide's 55-step period, with no
  last step (about 1e-3 a step). A :class:`RewardStepGate` cannot express a gate with no last step.
* The command-tracking window (D-D64). At a moving command ``reward_tracking`` averages the samples since reset until
  the window fills, ``min(k, N)`` of them (``N`` 55-240 steps by model). D-D65 (3) accepted that window fill.
* Schedules drawn at reset and advanced by ``step()``: push start steps and command switches.
* First-step initialisation. The shared action filter seeds itself from the first action (``_step_count == 0``), so
  on a filtered stage (the T. rex, the Triceratops robot) the first reward prices the unfiltered command; the
  smoothness and jerk terms charge nothing until they hold one and two earlier actions.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any


@dataclass(frozen=True)
class RewardStepGate:
    """One reward term whose rule depends on the episode step count.

    ``term`` is the term's ``reward_*`` info key. ``last_step`` is the last reward step ``k`` (the base env counts
    from 1: the first step's reward reads ``k = 1``) whose rule can differ from the rule of every later step. From
    ``last_step + 1`` on, the term no longer reads the step count. It may still read memory latched at or before
    ``last_step``, such as the settled width target, which the module docstring lists as not covered. ``rule`` says
    in one line what the step changes. ``last_step`` takes any integer type and is stored as an ``int``.
    """

    term: str
    last_step: int
    rule: str

    def __post_init__(self) -> None:
        if not self.term.startswith("reward_"):
            raise ValueError(f"a step gate names its reward_* info key, got {self.term!r}")
        if isinstance(self.last_step, bool) or not isinstance(self.last_step, Integral) or self.last_step < 1:
            raise ValueError(f"a step gate's last_step is a whole step count, at least 1, got {self.last_step!r}")
        object.__setattr__(self, "last_step", int(self.last_step))


def paid_on_stand_steps_only(env: Any, weight: str) -> bool:
    """Whether *env* pays the reward weight *weight* only through its stand block, for a :class:`RewardStepGate` rule.

    On a command stage a weight the constructor leaves at zero and the stand block sets is paid only at an exactly
    zero live command (decision D-D62).
    """
    constructor = float(getattr(env, weight, 0.0) or 0.0)
    stand = float(getattr(env, "_stand_weights", {}).get(weight, 0.0) or 0.0)
    return constructor == 0.0 and stand != 0.0


def last_gated_step(gates: tuple[RewardStepGate, ...]) -> int:
    """The last reward step any of *gates* can change (0 when there is none): every later reward is step-free."""
    return max((gate.last_step for gate in gates), default=0)


def stage_reward_step_gates(env_class: Any, stage_config: dict[str, Any]) -> tuple[RewardStepGate, ...]:
    """The step gates of a stage's environment, built from the stage's own ``env_kwargs`` and closed again.

    The same construction training uses (``env_class(**env_kwargs)``, as in :func:`environments.shared.config
    .build_env`), so the declaration is the one the stage trains under.
    """
    env = env_class(**stage_config.get("env_kwargs", {}))
    try:
        return tuple(env.reward_step_gates())
    finally:
        env.close()
