"""Shared helpers for per-species actuator force-bound tests.

The July 2026 model hardening added ``forcerange`` caps sized against
settling under the XML home-keyframe controls only; under gait-like
excitation the caps clipped a large fraction of leg torque and collapsed velociraptor stage-2 twice
(docs/investigations/STAGE2_RECOMMENDATIONS.md). Gait-critical actuators
now carry 1.5x-kp headroom on every species, and each species pins that
contract with a test built on these helpers:

* scripted gait excitation (alternating legs for bipeds, diagonal-pair
  trot for quadrupeds), and
* per-actuator clip-fraction measurement under home-control and gait regimes.

Run ``environments/shared/scripts/actuator_saturation_report.py`` for the
full per-actuator numbers on any species' current model.
"""

import mujoco
import numpy as np

from environments.shared.actuator_bounds import (
    CLIP_EPS,
    GAIT_AMPLITUDE,
    GAIT_HZ,
    clip_fraction,
    gait_commands,
    measure_clip_fractions,
    position_actuator_ids,
)

__all__ = [
    "CLIP_EPS",
    "GAIT_AMPLITUDE",
    "GAIT_HZ",
    "PositionActuatorConfigurationBase",
    "clip_fraction",
    "gait_commands",
    "measure_clip_fractions",
    "position_actuator_ids",
]


class PositionActuatorConfigurationBase:
    """Shared configuration contract for bounded position servos."""

    def test_position_actuators_have_enabled_force_and_control_limits(self, model):
        ids = position_actuator_ids(model)
        assert ids, "model has no position actuators"
        for actuator_id in ids:
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_id)
            assert model.actuator_forcelimited[actuator_id] == 1, f"{name} does not enforce its forcerange"
            assert model.actuator_ctrllimited[actuator_id] == 1, f"{name} does not enforce its ctrlrange"

    def test_home_keyframe_controls_are_finite_and_in_range(self, model):
        home_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
        assert home_id >= 0, "model has no named home keyframe"
        ids = position_actuator_ids(model)
        controls = model.key_ctrl[home_id, ids]
        ranges = model.actuator_ctrlrange[ids]
        assert np.all(np.isfinite(controls)), "home keyframe contains a non-finite position control"
        assert np.all(controls >= ranges[:, 0]), "home keyframe control falls below an actuator ctrlrange"
        assert np.all(controls <= ranges[:, 1]), "home keyframe control exceeds an actuator ctrlrange"
