"""The actor's gain penalty and home pull for PPO: ``[ppo] gain_penalty_coef`` and ``[ppo] home_pull_coef`` (off by
default; the SB3 classes are in :mod:`environments.shared.gain_penalty_ppo`).

Why (sandbox experiments: simulation, exploratory; ``docs/TRICERATOPS_ROBOT_PORT_2026_11.md`` §12).  The Triceratops
robot's stance policies learned to tap their feet, and the deterministic actor's state-to-action gain was seen to grow
over training until the standing equilibrium went unstable; the cause is inferred, not tested.  The option adds two
terms to each PPO minibatch loss, both of the actor's pre-clip mean action ``mu(s)`` on the normalised observations of
the minibatch:

    P      = mean_i |J(s_i)^T w_i|^2,   J = d mu / d s,   w_i ~ N(0, I)   (the gain penalty, Hutchinson's estimate
                                                                           of the mean squared Frobenius norm of J)
    H      = mean over the minibatch and the action dimensions of mu(s)^2  (the home pull: toward the zero command,
                                                                           the home keyframe's)
    loss   = stock PPO loss + gain_penalty_coef * P + home_pull_coef * H

Either key turns the option on, the other defaulting to 0; with both absent the trainer builds stock PPO and never
imports the SB3 module.  The keys are popped from the PPO constructor's arguments, as the symmetry and critic-phase
keys are, so ``stage_config.json`` records them with the rest of the ``[ppo]`` table and the stage's
``hyperparameters_sha256`` covers them.  A trained model records the setting in the checkpoint attribute
:data:`CHECKPOINT_ATTRIBUTE`, and the stage directory holds :data:`SIDECAR_FILENAME`.

This module is the keys, their validation, the setting and its record: it imports neither torch nor
Stable-Baselines3, so the trainer refuses an invalid value before a stage directory exists, at no import cost.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

#: The ``[ppo]`` keys (popped before PPO is built; recorded with the table).
GAIN_PENALTY_KEYS = ("gain_penalty_coef", "home_pull_coef")
#: The SB3 checkpoint attribute (JSON) every save of a gain-penalty run carries.
CHECKPOINT_ATTRIBUTE = "mesozoic_gain_penalty"
CHECKPOINT_SCHEMA = "mesozoic.gain-penalty/v1"
#: Written beside ``stage_config.json`` when the option is enabled.
SIDECAR_FILENAME = "gain_penalty.json"
#: The probe-vector generator's seed is the run seed plus this.
NOISE_SEED_OFFSET = 7_340_033
#: What the record says each term is.
ESTIMATOR = "hutchinson-vjp: P = mean_i |J(s_i)^T w_i|^2, w_i ~ N(0, I) per sample and minibatch"
HOME_PULL = "H = mean over the minibatch and the action dimensions of mu(s)^2, mu the actor's pre-clip mean"


class GainPenaltyError(ValueError):
    """The gain penalty cannot be applied as asked (fail closed: nothing has trained)."""


def _coefficient(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise GainPenaltyError(f"[ppo] {name} must be a finite number >= 0, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class GainPenaltyConfig:
    """The two coefficients: ``coef`` (``[ppo] gain_penalty_coef``) and ``home_coef`` (``[ppo] home_pull_coef``)."""

    coef: float = 0.0
    home_coef: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "coef", _coefficient("gain_penalty_coef", self.coef))
        object.__setattr__(self, "home_coef", _coefficient("home_pull_coef", self.home_coef))

    def record(self, *, noise_seed: int) -> dict[str, Any]:
        """The checkpoint attribute :data:`CHECKPOINT_ATTRIBUTE` (JSON) of a run whose probe vectors use *noise_seed*."""
        return {
            "schema": CHECKPOINT_SCHEMA,
            "coef": self.coef,
            "home_pull_coef": self.home_coef,
            "estimator": ESTIMATOR,
            "home_pull": HOME_PULL,
            "noise_seed": int(noise_seed),
        }


def declared_gain_penalty(ppo_kwargs: Mapping[str, Any] | None) -> GainPenaltyConfig | None:
    """The setting a stage's ``[ppo]`` table declares (validated, nothing removed); ``None`` when it sets no key."""
    if not ppo_kwargs:
        return None
    present = {key: ppo_kwargs[key] for key in GAIN_PENALTY_KEYS if key in ppo_kwargs}
    if not present:
        return None
    return GainPenaltyConfig(
        coef=present.get("gain_penalty_coef", 0.0),
        home_coef=present.get("home_pull_coef", 0.0),
    )


def pop_gain_penalty_config(ppo_kwargs: dict[str, Any]) -> GainPenaltyConfig | None:
    """Remove :data:`GAIN_PENALTY_KEYS` from *ppo_kwargs* (in place): the setting, or ``None`` (stock PPO)."""
    config = declared_gain_penalty(ppo_kwargs)
    for key in GAIN_PENALTY_KEYS:
        ppo_kwargs.pop(key, None)
    return config


def gain_penalty_mismatch(recorded: Any, wanted: GainPenaltyConfig | None) -> str | None:
    """Why a checkpoint's recorded :data:`CHECKPOINT_ATTRIBUTE` and the stage's setting differ (``None``: they agree).

    Compares the two coefficients only: the record's ``noise_seed`` follows the run seed, and its text fields
    describe the estimator.
    """
    if recorded is None and wanted is None:
        return None
    if wanted is None:
        return f"the checkpoint was trained with the gain penalty ({recorded!r}) and the stage declares no {_keys()}"
    if recorded is None:
        return f"the stage declares {_describe(wanted)} and the checkpoint records none ({CHECKPOINT_ATTRIBUTE})"
    if not isinstance(recorded, Mapping):
        return f"the checkpoint's {CHECKPOINT_ATTRIBUTE} is not a record: {recorded!r}"
    pairs = (("coef", wanted.coef), ("home_pull_coef", wanted.home_coef))
    for key, value in pairs:
        stored = recorded.get(key)
        if isinstance(stored, bool) or not isinstance(stored, (int, float)) or float(stored) != value:
            return f"the checkpoint records {_describe_record(recorded)}, the stage declares {_describe(wanted)}"
    return None


def _keys() -> str:
    return " or ".join(f"[ppo] {key}" for key in GAIN_PENALTY_KEYS)


def _describe(config: GainPenaltyConfig) -> str:
    return f"gain_penalty_coef {config.coef!r} and home_pull_coef {config.home_coef!r}"


def _describe_record(record: Mapping[str, Any]) -> str:
    return f"gain_penalty_coef {record.get('coef')!r} and home_pull_coef {record.get('home_pull_coef')!r}"
