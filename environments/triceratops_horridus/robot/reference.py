"""Task-level leg guide for the 128 mm foreleg robot. SI units throughout.

The policy supplies a bounded correction. The guide reads only the same
command the policy receives, plus elapsed control time. It never writes
positions, velocities, gains, external forces or contacts to MuJoCo.
"""

from math import acos, atan2, cos, hypot, pi, sin, sqrt

import numpy as np

REACH = np.tile([0.15, 0.40, 0.40], 4)
PERIOD = 1.10
STAND_LIMIT = 0.002
WALK_LIMIT = np.tile([0.008, 0.020, 0.020], 4)


def _smooth(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u**3 * (10.0 - 15.0 * u + 6.0 * u * u)


def _leg(fore: bool, x: float, outward: float, drop: float) -> tuple[float, float, float]:
    """Invert the 64 mm yoke and the two sagittal links of the robot XML."""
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


def walk(t: float, forward: float, yaw_rate: float) -> np.ndarray:
    """Four equally spaced swing midpoints in hind-left, fore-left, hind-right, fore-right order."""
    speed = min(0.15, max(0.0, forward)) + 0.004
    yaw = max(-0.13, min(0.13, yaw_rate))
    phase = t / PERIOD
    duty = 0.79
    sway = 0.034 * cos(2 * pi * (phase - 0.125))
    out: list[float] = []
    for i, mid in enumerate((0.25, 0.75, 0.0, 0.5)):
        fore, side = i < 2, 1 if i % 2 == 0 else -1
        u = (phase - mid + (1 - duty) / 2) % 1
        swing = min(1.0, u / (1 - duty))
        s = PERIOD * (_smooth(swing) - duty / 2 - u)
        x0 = 0.26 if fore else -0.26
        x, y = x0 + 0.003, side * 0.14
        # Follow a small arc about the commanded instantaneous turn centre.
        if abs(yaw) > 1e-6:
            radius, angle = speed / yaw, s * yaw
            x, y = cos(angle) * x - sin(angle) * (y - radius), sin(angle) * x + cos(angle) * (y - radius) + radius
        else:
            x += s * speed
        lift = 0.027 * sin(pi * swing) ** 2
        out.extend(_leg(fore, x - x0, side * (y + sway) - 0.076, (0.240 if fore else 0.280) - lift))
    # The repacked robot counters the extra forefoot lift during hind swing
    # with roll alone. Adding this shift before IK also changes pitch and flexion.
    q = np.asarray(out)
    q[::3] += 0.005 * cos(6 * pi * phase + 0.55) / np.array([0.242, -0.242, 0.282, -0.282])
    return q * _smooth(t)


def guided_control(
    action: np.ndarray, t: float, forward: float, yaw_rate: float, drive: float
) -> tuple[np.ndarray, float]:
    """Return the normalized servo target and the fraction of a full stride."""
    residual = np.clip(action, -1.0, 1.0)
    # The four pitch outputs decompose into one common drive and three
    # independent trims. Zero drive has no gait, even on a cruise request.
    common = 0.0
    if drive:
        common = float(np.mean(residual[1::3]))
        residual[1::3] -= common
        residual = np.clip(residual, -1.0, 1.0)
    if forward <= 0 or not drive:
        return np.asarray(residual * STAND_LIMIT / REACH), 0.0
    stride = min(1.0, max(0.0, common / drive))
    target = (stride * walk(t, forward, yaw_rate) + residual * WALK_LIMIT) / REACH
    return np.asarray(np.clip(target, -1.0, 1.0)), stride


def guided_action(action: np.ndarray, t: float, forward: float, yaw_rate: float, drive: float) -> np.ndarray:
    """Return just the target for callers inspecting the reference trajectory."""
    return guided_control(action, t, forward, yaw_rate, drive)[0]
