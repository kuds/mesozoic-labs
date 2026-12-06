"""Open-loop paired-fin flapping and feathering, with mirrored steering."""

from math import cos, pi, sin

import mujoco

STROKE_PERIOD = 2.0
# Equal flap on both sides; reduce inner-fin pitch excursion to turn toward it.
_FEATHER_SCALE = {"straight": (1.0, 1.0), "left": (0.25, 1.0), "right": (1.0, 0.25)}


def set_fin_controls(model: mujoco.MjModel, data: mujoco.MjData, mode: str) -> None:
    """Command fin hinges only; both flap axes are oriented dorsal-positive."""
    if mode == "locked":
        data.ctrl[:] = 0
        return
    left, right = _FEATHER_SCALE[mode]
    phase = 2 * pi * data.time / STROKE_PERIOD
    ramp = min(data.time / STROKE_PERIOD, 1.0)
    ramp = ramp * ramp * (3 - 2 * ramp)
    flap = ramp * 0.76 * sin(phase)
    # Feather a quarter-cycle ahead of the flap to generate a net axial impulse.
    pitch = -ramp * 0.67 * cos(phase)
    data.ctrl[:] = flap, left * pitch, flap, right * pitch
