"""The 60 cm Triceratops horridus robot (decisions D32, D33, D41).

The build's 128 mm-foreleg model (``assets/triceratops_horridus_robot.xml``, derived by
``../scripts/derive_robot_model.py``; provenance in ``../data/robot_model_provenance.json``) on the species base
:class:`~environments.triceratops_horridus.base_env.TriceratopsHorridusEnv`: 12 position-servo leg drives (kp
150 N m/rad at rest, 285 at full stride) at a 1 ms physics step and 50 Hz control, the head and tail held by springs, four passive spring
ankles and four capsule soles.  ``environments/__init__.py`` registers it with Gymnasium from the species manifest.
"""

from __future__ import annotations

import math

import numpy as np

from environments.shared.model_id import ModelId
from environments.shared.paths import ENVIRONMENTS_ROOT
from environments.triceratops_horridus.base_env import TriceratopsHorridusEnv


class TriceratopsHorridusRobotEnv(TriceratopsHorridusEnv):
    """The 60 cm robot: 12 leg servos, the head and tail held, 1 ms physics, 50 Hz control."""

    embodiment = "robot"
    MODEL_PATH = ModelId("triceratops_horridus", "robot").asset_path(ENVIRONMENTS_ROOT)
    #: The build's 4 Hz first-order filter on the action (``alpha = 1 - exp(-2 pi f dt)``, 0.395077 at 50 Hz),
    #: written as the cutoff that gives the same alpha under the shared discretisation (``action_filter.py``:
    #: ``alpha = x / (1 + x)``, ``x = 2 pi f dt``), 5.19724 Hz.  Part of the plant interface.  The shared filter
    #: seeds from an episode's first action; the build's from 0.
    action_filter_cutoff_hz = (math.exp(2.0 * math.pi * 4.0 * 0.02) - 1.0) / (2.0 * math.pi * 0.02)
    #: The floor-truth foot registry entry (``floor_contact/morphology.py``): each foot stands on its capsule sole
    #: alone, and its load-cell site (the touch sensor's) is its reference point.  No sole frame: a capsule has no
    #: flat pad to be flat on, so the pad-flatness and pad centre-of-pressure measures do not apply.
    FOOT_SUPPORT = {
        "support": ("{s}_sole",),
        "sole": None,
        "foot_site": "{s}_load_cell",
    }
    #: The digest snapshot's reward probe: the roll's action-noise amplitude, and no success-probe effector, as the
    #: species declares no SUCCESS_KEYS (decision D50).
    REWARD_PROBE = (0.2,)

    def _step_body(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Combine the task guide and policy before filtering, delay and reward measurement."""
        if not (self.build_reference or self.reference_drive):
            return super()._step_body(action)
        from .reference import guided_control

        command = self._command_state
        forward, _, yaw = command.physical if command is not None else (0.0, 0.0, 0.0)
        target, stride = guided_control(action, self._step_count * self.dt, forward, yaw, self.reference_drive)
        if not stride:
            return super()._step_body(target)

        # Interpolate to the build's cruise Kp as the policy engages the stride.
        # Scale both sides of the position servo, preserving the episode's gain
        # tolerances, damping and force caps. Restore the exact draws even on error.
        gain = self.model.actuator_gainprm[:, 0]
        bias = self.model.actuator_biasprm[:, 1]
        initial_gain, initial_bias = gain.copy(), bias.copy()
        scale = 1.0 + stride * (285.0 / 150.0 - 1.0)
        try:
            gain *= scale
            bias *= scale
            return super()._step_body(target)
        finally:
            gain[:] = initial_gain
            bias[:] = initial_bias

    @staticmethod
    def initial_action_bias(env_kwargs: dict) -> np.ndarray | None:
        """Initialize a new guided policy at one stride. Reuse the hold network and its differential corrections."""
        if drive := env_kwargs.get("reference_drive"):
            return np.tile([0.0, drive, 0.0], 4)
        return None
