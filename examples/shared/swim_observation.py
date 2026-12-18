"""Policy inputs shared by station keeping and commanded swimming."""

from math import cos, pi, sin

import gymnasium as gym
import mujoco
import numpy as np

from environments.shared.heading_observation import projected_gravity, world_to_heading
from examples.nanaimoteuthis_haggarti.strokes import STROKE_PERIOD

from .swim_screen import DECISION_S as DECISION_S


def stroke_phase(step: int) -> float:
    return 2 * pi * (step * DECISION_S) / STROKE_PERIOD


def observation_space(model: mujoco.MjModel) -> gym.spaces.Box:
    # Hinge state, four inertial triples, two phase values, three offsets, three commands.
    size = model.nq - 7 + model.nv - 6 + 20
    return gym.spaces.Box(-np.inf, np.inf, (size,), np.float32)


def swim_observation(
    data: mujoco.MjData,
    origin: np.ndarray,
    step: int,
    *,
    command: np.ndarray | tuple[float, float, float] = (0.0, 0.0, 0.0),
    vertical_error: float | None = None,
) -> np.ndarray:
    """Keep Hold checkpoints compatible with moving tasks, including a changing target height."""
    mantle = data.body("mantle")
    rotation = mantle.xmat.reshape(3, 3)
    heading = world_to_heading(rotation)
    offset = heading @ (mantle.subtree_com - origin)
    if vertical_error is None:
        vertical_error = offset[2]
    # The accelerometer at the mantle origin reports specific force in local axes.
    acceleration = rotation @ data.sensor("mantle_accel").data + data.model.opt.gravity
    phase = stroke_phase(step)
    return np.concatenate(
        (
            data.qpos[7:],
            data.qvel[6:],
            projected_gravity(rotation),
            data.sensor("mantle_gyro").data,
            heading @ data.qvel[:3],
            heading @ acceleration,
            [sin(phase), cos(phase), vertical_error, offset[0], offset[1]],
            command,
        )
    ).astype(np.float32)
