"""Measure a free swimmer in still water without assuming feet, fins, or a gait."""

from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass
class SwimTrace:
    time: np.ndarray
    qpos: np.ndarray
    com: np.ndarray
    forward: np.ndarray
    max_contacts: int

    def metrics(self) -> dict:
        """Displacement of the entire animal, relative to its starting horizontal heading."""
        delta = self.com - self.com[0]
        horizontal = self.forward[0, :2]
        if np.linalg.norm(horizontal) < 1e-8:
            raise ValueError("The swimmer must start with a horizontal heading")
        heading = horizontal / np.linalg.norm(horizontal)
        along = delta[:, :2] @ heading
        across = delta[:, :2] @ np.array([-heading[1], heading[0]])
        yaw = np.unwrap(np.arctan2(self.forward[:, 1], self.forward[:, 0]))
        relative_yaw = np.degrees(yaw - yaw[0])
        mid = np.searchsorted(self.time, self.time[-1] / 2)
        return {
            "forward_m": float(along[-1]),
            "lateral_m": float(across[-1]),
            "vertical_m": float(delta[-1, 2]),
            "max_cross_track_m": float(np.abs(across).max()),
            "max_vertical_excursion_m": float(np.abs(delta[:, 2]).max()),
            "max_com_displacement_m": float(np.linalg.norm(delta, axis=1).max()),
            "yaw_deg": float(relative_yaw[-1]),
            "max_abs_yaw_deg": float(np.abs(relative_yaw).max()),
            "second_half_yaw_deg": float(relative_yaw[-1] - relative_yaw[mid]),
            "second_half_forward_m": float(along[-1] - along[mid]),
            "max_contacts": self.max_contacts,
        }


def sample_swimmer(
    model: mujoco.MjModel,
    root_body: str,
    control: Callable[[mujoco.MjModel, mujoco.MjData], None],
    seconds: float,
    sample_hz: float = 25.0,
    *,
    step: Callable[[mujoco.MjData], None] | None = None,
) -> SwimTrace:
    """Start from qpos0 and zero velocity. Local +X is the swimmer's heading.

    Pass a bound step function for a custom integrator such as the fin swimmer's
    added-mass solve. Controls set actuators before each physics step. The trace includes both endpoints
    and uses post-step kinematics. Check for any contacts at physics frequency.
    """
    dt = model.opt.timestep
    if not np.isfinite([seconds, sample_hz]).all() or seconds < dt or sample_hz <= 0:
        raise ValueError("Duration must cover a timestep and sample rate must be positive")
    steps = round(seconds / dt)
    stride = max(1, round(1 / (dt * sample_hz)))
    body = model.body(root_body).id
    data = mujoco.MjData(model)
    times, poses, centers, headings = [], [], [], []
    max_contacts = 0
    for tick in range(steps + 1):
        if tick % stride == 0 or tick == steps:
            mujoco.mj_forward(model, data)
            times.append(data.time)
            poses.append(data.qpos.copy())
            centers.append(data.subtree_com[body].copy())
            headings.append(data.xmat[body].reshape(3, 3)[:, 0].copy())
        max_contacts = max(max_contacts, data.ncon)
        if tick < steps:
            control(model, data)
            if step is None:
                mujoco.mj_step(model, data)
            else:
                step(data)
    if np.any(data.warning.number) or not np.isclose(data.time, steps * dt) or not np.isfinite(poses).all():
        raise RuntimeError("Invalid or unstable swimmer rollout")
    return SwimTrace(np.array(times), np.array(poses), np.array(centers), np.array(headings), max_contacts)
