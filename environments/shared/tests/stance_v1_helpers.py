"""Historical touch-duty hold configurations for tests of pre-D-D74 runs."""

from __future__ import annotations

from typing import Any

from environments.shared.model_id import ModelId

_MIN_REWARD = {
    ModelId("allosaurus_fragilis", "anatomical"): 1200.0,
    ModelId("compsognathus_longipes", "robot"): 1800.0,
}


def legacy_hold_curriculum(model_id: ModelId) -> dict[str, Any]:
    """Return a fresh copy of the model's last hold_quality/v1 curriculum, frozen at eac6097.

    Its probe key carries the name decision D-D82's third change (R3) gave it, ``hold_probe_spawn_yaw_deg``
    (value unchanged): the curriculum is read by today's code, which refuses the old name.
    """
    return {
        "gate_schema_version": 1,
        "gate_kind": "hold_quality/v1",
        "timesteps": 11_000_000,
        "min_avg_reward": _MIN_REWARD[model_id],
        "min_full_horizon_fraction": 0.95,
        "max_unsupported_duty": 0.02,
        "max_unsupported_duty_ucb": 0.02,
        "settle_steps": 200,
        "min_eval_episodes": 40,
        "required_consecutive": 3,
        "hold_probe_spawn_yaw_deg": [-90.0, -45.0, 45.0, 90.0],
    }
