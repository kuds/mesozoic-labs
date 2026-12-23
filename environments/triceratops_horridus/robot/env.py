"""The 60 cm Triceratops horridus robot (decisions D32, D33, D41).

The build's 128 mm-foreleg model (``assets/triceratops_horridus_robot.xml``, derived by
``../scripts/derive_robot_model.py``; provenance in ``../data/robot_model_provenance.json``) on the species base
:class:`~environments.triceratops_horridus.base_env.TriceratopsHorridusEnv`: 12 position-servo leg drives (kp
150 N m/rad at rest, 235 at full stride) at a 1 ms physics step and 50 Hz control, the head and tail held by springs,
four passive spring ankles and four capsule soles.  ``environments/__init__.py`` registers it with Gymnasium from the species manifest.
"""

from __future__ import annotations

import math
from collections import deque
from typing import cast

import numpy as np

from environments.shared.model_id import ModelId
from environments.shared.paths import ENVIRONMENTS_ROOT
from environments.triceratops_horridus.base_env import TriceratopsHorridusEnv
from environments.triceratops_horridus.robot.reference import STAND_KP, WALK_KP, Guide


class _TargetRamp:
    """The actuation delay line, fed a straight ramp from the last 50 Hz target to the new one instead of a jump."""

    def __init__(self, line: deque[np.ndarray], start: np.ndarray | None, steps: int):
        self.line, self.start, self.steps = line, start, steps
        self.target: np.ndarray | None = None
        self._step = 0

    def append(self, target: np.ndarray) -> None:
        self.target = target
        start = target if self.start is None else self.start
        self._step += 1
        self.line.append(start + (target - start) * self._step / self.steps)

    def __getitem__(self, index: int) -> np.ndarray:
        return self.line[index]

    def __len__(self) -> int:
        return len(self.line)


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
    #: Names the scripted walk in the task fingerprint of a guided stage. Bump it when the walk or its ramp changes.
    GUIDE_IMPLEMENTATION = "heavy-four-beat/v4+per-physics-step-target-ramp"
    #: How far above ``reference_drive``, the mean pitch output of a full stride, a new guided policy starts. A larger
    #: output adds nothing, so without this margin training noise can only shorten the stride, and policies learned to.
    #: Two standard deviations of that mean under the recipe's initial noise (``log_std_init = -1.6``, four outputs).
    DRIVE_MARGIN = 0.2
    #: This episode's guide, rebuilt at its first step, and this control step's target ramp, which starts from the
    #: last step's target.
    _guide: Guide
    _target_ramp: _TargetRamp | None = None

    def _step_body(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Combine the task guide and policy before filtering, delay and reward measurement."""
        if not (self.build_reference or self.reference_drive):
            return super()._step_body(action)
        if self._step_count == 0:
            self._guide = Guide(self.reference_drive)
        command = self._command_state
        forward, _, yaw = command.physical if command is not None else (0.0, 0.0, 0.0)
        target, stride = self._guide.step(action, float(forward), float(yaw), self.dt)
        if not stride:
            return super()._step_body(target)

        # Interpolate to the walk's Kp as the policy engages the stride.
        # Scale both sides of the position servo, preserving the episode's gain
        # tolerances, damping and force caps. Restore the exact draws even on error.
        gain = self.model.actuator_gainprm[:, 0]
        bias = self.model.actuator_biasprm[:, 1]
        initial_gain, initial_bias = gain.copy(), bias.copy()
        scale = 1.0 + stride * (WALK_KP / STAND_KP - 1.0)
        try:
            gain *= scale
            bias *= scale
            return super()._step_body(target)
        finally:
            gain[:] = initial_gain
            bias[:] = initial_bias

    def _actuation_delay_fifo_for_step(self) -> deque[np.ndarray]:
        """On the guided stages, spread each new target over its physics steps before the delay line."""
        line = super()._actuation_delay_fifo_for_step()
        if not self.reference_drive:
            return line
        last = self._target_ramp if self._step_count else None
        self._target_ramp = _TargetRamp(line, None if last is None else last.target, self.frame_skip)
        return cast("deque[np.ndarray]", self._target_ramp)

    @staticmethod
    def initial_action_bias(env_kwargs: dict) -> np.ndarray | None:
        """Start a new guided policy just above a full stride. Reuse the hold network and its differential corrections."""
        if drive := env_kwargs.get("reference_drive"):
            return np.tile([0.0, drive + TriceratopsHorridusRobotEnv.DRIVE_MARGIN, 0.0], 4)
        return None
