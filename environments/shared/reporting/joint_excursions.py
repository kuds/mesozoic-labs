"""Per-actuator excursions of a rollout, from control-step samples in episode order."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..gait.actuation import JointDrives, is_angular_position_control


@dataclass(frozen=True)
class JointExcursion:
    """Envelopes pool samples. The RMS command delta pools adjacent pairs within episodes."""

    actuator: str
    command_unit: str
    command_p95_p5: float
    command_range: float
    control_span: float
    fraction_used: float
    delta_rms: float
    achieved_deg: float
    torque_rms_nm: float


def joint_excursions(
    model: Any,
    ctrl: np.ndarray,
    qpos: np.ndarray,
    actuator_force: np.ndarray,
    episode_lengths: Sequence[int],
) -> list[JointExcursion]:
    """Summarize applied controls, achieved angles and last-substep torques, one sample per control step.

    Report direct position targets in degrees and bounded motor drives relative to their control
    midpoint and half-span. Other commands retain MuJoCo's native control units. An unmeasurable
    quantity (including the delta on singleton episodes only) is NaN.
    """
    import mujoco

    steps = sum(episode_lengths)
    if len(episode_lengths) == 0 or min(episode_lengths) <= 0:
        raise ValueError("Expected one or more nonempty episodes")
    if ctrl.shape != (steps, model.nu) or actuator_force.shape != ctrl.shape or qpos.shape != (steps, model.nq):
        raise ValueError("Samples must match the episode lengths and model dimensions")
    drives = JointDrives.from_model(model)
    torque = drives.torque_nm(actuator_force)
    adjacent = np.ones(steps - 1, dtype=bool)
    adjacent[np.cumsum(episode_lengths)[:-1] - 1] = False
    rows = []
    for i, joint in enumerate(drives.joints):
        lo, hi = model.actuator_ctrlrange[i]
        span = hi - lo if model.actuator_ctrllimited[i] and hi > lo else np.nan
        command = ctrl[:, i]
        unit = "native"
        achieved = np.nan
        if joint >= 0 and model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_HINGE:
            achieved = np.degrees(np.ptp(qpos[:, model.jnt_qposadr[joint]]))
            if is_angular_position_control(model, i, joint):
                command, span = np.degrees(command), np.degrees(span)
                unit = "target deg"
            elif (
                np.isfinite(span)
                and model.actuator_gaintype[i] == mujoco.mjtGain.mjGAIN_FIXED
                and model.actuator_biastype[i] == mujoco.mjtBias.mjBIAS_NONE
                and model.actuator_dyntype[i] == mujoco.mjtDyn.mjDYN_NONE
            ):
                command = (command - (hi + lo) / 2) / (span / 2)
                span = 2.0
                unit = "motor norm"
        changes = np.diff(command)[adjacent]
        full = np.ptp(command)
        rows.append(
            JointExcursion(
                actuator=model.actuator(i).name or f"actuator[{i}]",
                command_unit=unit,
                command_p95_p5=float(np.ptp(np.percentile(command, [5, 95]))),
                command_range=float(full),
                control_span=float(span),
                fraction_used=float(full / span),
                delta_rms=float(np.sqrt(np.mean(changes**2))) if changes.size else np.nan,
                achieved_deg=float(achieved),
                torque_rms_nm=float(np.sqrt(np.mean(torque[:, i] ** 2))),
            )
        )
    return rows
