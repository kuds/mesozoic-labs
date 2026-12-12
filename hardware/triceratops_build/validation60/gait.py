"""Clock-driven ankle paths for simulation of the 128 mm foreleg. SI units."""

from dataclasses import dataclass
from math import acos, atan2, cos, hypot, pi, sin, sqrt

import numpy as np

CORNERS = ("left_fore", "right_fore", "left_hind", "right_hind")
LEGS = tuple(f"{c}_{a}" for c in CORNERS for a in ("roll", "pitch", "flexion"))


@dataclass(frozen=True)
class Gait:
    speed: float
    yaw: float
    period: float
    duty: float
    lift: float
    sway: float = 0.0
    width: float = 0.0  # additional abduction per side
    offset: float = 0.0  # shift footprints forward
    drop: float = 0.284
    kp: float = 250.0
    push: float = 0.0
    kd: float = 5.0
    harmonic: bool = False


def ik(fore, x, outward, drop):
    """Ankle in the roll pivot frame -> roll, pitch and flexion. Reject unreachable targets."""
    # Two links in the sagittal plane after undoing abduction and the 64 mm yoke.
    h = sqrt(outward**2 + drop**2 - 0.064**2)
    roll = atan2(outward, drop) - atan2(0.064, h)
    a, b, lateral = (0.0861970511, 0.157802949, -0.0946259392) if fore else (0.14462, 0.13938, 0.120121)
    l1, l2, r = hypot(lateral, a), hypot(lateral, b), hypot(x, h)
    sign = 1 if fore else -1
    alpha = acos((l1 * l1 + r * r - l2 * l2) / (2 * l1 * r))
    bend = acos((r * r - l1 * l1 - l2 * l2) / (2 * l1 * l2))
    pitch = atan2(lateral, a) - atan2(x, h) + sign * alpha
    flex = bend - atan2(abs(lateral), a) - atan2(abs(lateral), b)
    return roll, pitch, flex


def smooth(u):
    u = max(0.0, min(1.0, u))
    return u**3 * (10.0 - 15.0 * u + 6.0 * u * u)


def targets(g, t, blend=1.0):
    """Linear stance in path coordinates, smooth return with matching velocities.

    Rotate each foot about the desired instantaneous centre of rotation.
    The same trajectory supports a pure pivot and a moving arc.
    """
    if g.harmonic:
        # A separate, fixed trajectory for a running trot. Lift here is the
        # amplitude of the fundamental. Contact timing is a simulation output.
        out = []
        for i in range(4):
            fore = i < 2
            p = 2 * pi * t / g.period + (0 if i in (0, 3) else pi) - (0 if fore else 0.024)
            x = -0.0367 * (sin(p) - 0.17 * sin(2 * p)) + (0.001 if fore else -0.001)
            z = (
                g.drop
                + g.lift * (cos(p) - 0.08 * cos(2 * p) + 0.154 * cos(3 * p) + 0.01 * sin(2 * p))
                - (0.04 if fore else 0.0)
            )
            # Apply the same turning geometry as the walking path, linearized
            # for small heading corrections. Left feet travel less on left turns.
            side = 1 if i % 2 == 0 else -1
            angle = x * g.yaw / g.speed
            out.extend(ik(fore, x - 0.14 * side * angle, 0.064 + (0.26 if fore else -0.26) * side * angle, z))
        return np.array(out) * blend

    phase = t / g.period
    # Mid-swings LH, LF, RH, RF for a walk. For a trot use diagonal pairs.
    offsets = (0.25, 0.75, 0.0, 0.5) if g.sway else (0.0, 0.5, 0.5, 0.0)
    shift = g.sway * cos(2 * pi * (phase - 0.125))
    out = []
    for i, mid in enumerate(offsets):
        fore, side = i < 2, 1 if i % 2 == 0 else -1
        u = (phase - mid + (1 - g.duty) / 2) % 1
        swing = min(1.0, u / (1 - g.duty))
        # s is signed time forward of mid-stance.
        s = g.period * (smooth(swing) - g.duty / 2 - u)
        x0 = 0.26 if fore else -0.26
        x, y = x0 + g.offset, side * (0.14 + g.width)
        if g.yaw:
            radius = g.speed / g.yaw
            a = s * g.yaw
            x, y = cos(a) * x - sin(a) * (y - radius), sin(a) * x + cos(a) * (y - radius) + radius
        else:
            x += s * g.speed
        lift = g.lift * sin(pi * swing) ** 2
        if u > 1 - g.duty:
            lift -= g.push * sin(pi * (1 - u) / g.duty) ** 2
        out.extend(ik(fore, x - x0, side * (y + shift) - 0.076, g.drop - (0.04 if fore else 0.0) - lift))
    return np.array(out) * blend
