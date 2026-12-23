"""Task-level leg guide for the 128 mm foreleg robot. SI units throughout.

The guide is a heavy four-beat walk for up to 0.275 m/s. It sets off from a
standstill with every foot down, and lifts each one only when its own swing
begins. On a stop it brakes, squares its feet under the hips and lets the step
die away in about a second. A foot on the ground stays where it landed while
the walk changes speed or turn, so the feet scrub less. The policy supplies a
bounded correction. The guide reads only the same command the policy receives,
plus its own progress through the stride. It never writes positions,
velocities, gains, external forces or contacts to MuJoCo.
"""

from math import acos, atan2, cos, hypot, inf, pi, sin, sqrt

import numpy as np

REACH = np.tile([0.15, 0.40, 0.40], 4)
STAND_LIMIT = 0.002
WALK_LIMIT = np.tile([0.008, 0.020, 0.020], 4)
#: The build's servo stiffness at rest and this walk's at full stride (N m/rad).
STAND_KP, WALK_KP = 150.0, 235.0

# The stride. Each foot is down for DUTY of a PERIOD. MIDSWING is where in the stride each foot is halfway
# through its swing, in the action's leg order: fore left, fore right, hind left, hind right.
PERIOD, DUTY = 0.90, 0.6214
MIDSWING = (0.3446, 0.8446, 0.0, 0.5)
#: The body speed the feet are driven at, per unit of commanded speed.
SPEED_GAIN = 0.9739
#: The fastest speed and turn the walk was tested at. Larger requests get these.
SPEED_LIMIT, YAW_RATE_LIMIT = 0.275, 0.35

# Foot placement and body motion. Pairs are (fore, hind).
HIP_X = (0.26, -0.26)
SHIFT = (-0.0085, -0.0073)
TRACK = 0.1397
DROP = (0.2460, 0.2822)
LIFT = (0.0399, 0.0418)
LIFT_SKEW = 0.0009
SWAY, SWAY_PHASE = 0.0139, 0.2202
HEAVE, HEAVE_PHASE = 0.0019, 0.4999
SURGE, SURGE_PHASE = 0.0004, 0.0728
#: The square stance a walk starts from and stops in. The feet lift SQUARE_LIFT as high while it holds.
SQUARE_TRACK, SQUARE_DROP, SQUARE_LIFT = 0.14, (0.240, 0.280), 0.65

# Starting and stopping.
#: Where in the stride a walk starts. A left turn starts half a stride later, so the fore foot on the inside of the turn
#: steps first. One hind foot is then due in mid-swing, but it is carrying weight, so it stays down until its next swing.
#: Just past 0.65 a fore foot would have to wait as well, which takes it far past its servo range.
START_PHASE = 0.53
START_TIME = 0.12
ACCELERATION, BRAKING, YAW_ACCELERATION = 0.45, 0.60, 0.40
#: Braking (m/s2) of a stop within about a PERIOD of setting off. The feet are not yet far enough ahead to catch a
#: harder one, so the body would tip on over them.
EARLY_BRAKING = 0.40
#: Seconds to blend from the square stance into the walking one after a start, and back on a stop.
SQUARE_TIME = 0.5 * PERIOD
SETTLE_TIME = 0.30
#: On a stop, planted feet ease back under the hips with this time constant in seconds.
SQUARE_EASE = 0.15

#: Steps of a living animal never repeat exactly. The stride rate wanders by VARIATION (one standard deviation) with
#: this memory in seconds, and by no more than VARIATION_LIMIT.
VARIATION, VARIATION_TIME, VARIATION_LIMIT = 0.04, 1.5, 0.10


def _smooth(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u**3 * (10.0 - 15.0 * u + 6.0 * u * u)


def _toward(value: float, target: float, down: float, up: float) -> float:
    """Move *value* toward *target* by at most *down* or *up*."""
    return value + max(-down, min(up, target - value))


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


def _swing(leg: int, phase: float, start: float = -inf) -> tuple[float, float]:
    """The part of a stride since foot *leg* lifted off, and how far it is through its swing: 1 on the ground.

    A foot stays on the ground through a swing that began before the *start* phase, because a walk starts from a stand.
    """
    u = (phase - MIDSWING[leg] + (1 - DUTY) / 2) % 1
    return u, 1.0 if phase - u < start else min(1.0, u / (1 - DUTY))


def _placement(leg: int, phase: float, speed: float, yaw_rate: float, square: float, start: float = -inf) -> np.ndarray:
    """Where the walk puts foot *leg* (m, forward and left of the body) at a steady *speed* and *yaw_rate*."""
    end, side = leg // 2, 1 if leg % 2 == 0 else -1
    u, swing = _swing(leg, phase, start)
    s = PERIOD * (_smooth(swing) - DUTY / 2 - u)
    x, y = HIP_X[end] + SHIFT[end] * (1 - square), side * (TRACK + (SQUARE_TRACK - TRACK) * square)
    # Follow a small arc about the commanded instantaneous turn centre.
    if abs(yaw_rate) > 1e-6:
        radius, angle = speed / yaw_rate, s * yaw_rate
        x, y = cos(angle) * x - sin(angle) * (y - radius), sin(angle) * x + cos(angle) * (y - radius) + radius
    else:
        x += s * speed
    return np.array([x, y])


def stride(
    phase: float,
    speed: float,
    yaw_rate: float,
    square: float = 0.0,
    offsets: np.ndarray | None = None,
    start: float = -inf,
) -> np.ndarray:
    """Joint targets (rad) at a point in the stride, for a body moving at *speed* and *yaw_rate*.

    *phase* counts strides. *square* blends the walking stance (0) into the square one (1). The feet swing
    hind left, fore left, hind right, fore right. *offsets* moves each foot (m, forward and left).
    *start* is the phase the walk set off at.
    """
    sway = SWAY * cos(2 * pi * (phase - SWAY_PHASE))
    heave = HEAVE * cos(4 * pi * (phase - HEAVE_PHASE))
    surge = SURGE * cos(4 * pi * (phase - SURGE_PHASE))
    out: list[float] = []
    for leg in range(4):
        end, side = leg // 2, 1 if leg % 2 == 0 else -1
        _, swing = _swing(leg, phase, start)
        x, y = _placement(leg, phase, speed, yaw_rate, square, start) + (0.0 if offsets is None else offsets[leg])
        lift = LIFT[end] * (1 - (1 - SQUARE_LIFT) * square) * sin(pi * swing ** (1 - LIFT_SKEW)) ** 2
        drop = DROP[end] + (SQUARE_DROP[end] - DROP[end]) * square
        out.extend(_leg(end == 0, x - HIP_X[end] + surge, side * (y + sway) - 0.076, drop + heave - lift))
    return np.asarray(out)


class Walk:
    """One episode of the scripted walk: follows a speed and yaw rate request from a standstill, and stops again."""

    def __init__(self) -> None:
        self.phase = self._start = START_PHASE
        self.speed = self.yaw_rate = 0.0
        self._stepping = False
        self._square = 1.0
        self._engaged = 0.0
        # Whether the last step was asked to walk. *_early* falls from 1 to 0 over the first PERIOD of a walk and comes
        # back while a stop squares the feet. It sets how hard a stop brakes.
        self._going, self._early, self._braking = False, 1.0, BRAKING
        # The speed, turn and stance the feet were last placed for. The offset from there that keeps each planted
        # foot where it landed, and the one each foot last left the ground with.
        self._placed = (0.0, 0.0, 1.0)
        self._offsets, self._lifted = np.zeros((4, 2)), np.zeros((4, 2))
        # The same variation every episode, so a replay repeats the walk exactly.
        self._rng = np.random.default_rng(0)
        self._drift = 0.0

    def step(self, forward: float, yaw_rate: float, dt: float) -> tuple[np.ndarray, float]:
        """Advance one control step. Return the joint targets (rad) and how far the walk is engaged, 0 to 1."""
        if self._stepping and self._square >= 1.0 and self.speed < 0.01:
            # The last step of a stop is dying away. Let it finish, so the next walk sets off with every foot down.
            forward = 0.0
        go = forward > 0
        if go and not self._stepping:
            self._stepping, self._square = True, 1.0
            self.phase = self._start = START_PHASE + (0.5 if yaw_rate > 0 else 0.0)
            self._placed = (0.0, 0.0, 1.0)
            self._offsets[:] = self._lifted[:] = 0.0
        if self._going and not go:
            self._braking = EARLY_BRAKING if self._early > 0 else BRAKING
        self._going = go
        self._early = max(0.0, self._early - dt / PERIOD) if go else min(1.0, self._early + dt / SQUARE_TIME)
        forward = max(0.0, min(SPEED_LIMIT, forward))
        yaw_rate = max(-YAW_RATE_LIMIT, min(YAW_RATE_LIMIT, yaw_rate))
        self.speed = _toward(self.speed, forward, (BRAKING if go else self._braking) * dt, ACCELERATION * dt)
        self.yaw_rate = _toward(self.yaw_rate, yaw_rate, YAW_ACCELERATION * dt, YAW_ACCELERATION * dt)
        if go:
            self._engaged = min(1.0, self._engaged + dt / START_TIME)
            self._square = max(0.0, self._square - dt / SQUARE_TIME)
        elif self._stepping:
            # Square the feet up while still stepping, then let the step die away.
            self._square = min(1.0, self._square + dt / SQUARE_TIME)
            if self._square >= 1.0 and self.speed < 0.01:
                self._engaged = max(0.0, self._engaged - dt / SETTLE_TIME)
                self._stepping = self._engaged > 0.0
        if not self._stepping:
            return np.zeros(12), 0.0
        engaged = _smooth(self._engaged)
        self._keep_planted((self.speed * SPEED_GAIN, self.yaw_rate, _smooth(self._square)))
        if not go:
            self._offsets *= 1.0 - dt / SQUARE_EASE
        target = engaged * stride(self.phase, *self._placed, self._offsets, self._start)
        kick = VARIATION * sqrt(2 * dt / VARIATION_TIME) * self._rng.normal()
        self._drift += kick - self._drift * dt / VARIATION_TIME
        self.phase += dt / PERIOD * (1 + max(-VARIATION_LIMIT, min(VARIATION_LIMIT, self._drift)))
        return target, engaged

    def _keep_planted(self, request: tuple[float, float, float]) -> None:
        """Place the feet for a new speed, turn and stance without moving the ones on the ground."""
        for leg in range(4):
            _, swing = _swing(leg, self.phase, self._start)
            if swing < 1.0:
                # In the air a foot eases back to the walk's own placement, so a steady walk has no offsets.
                self._offsets[leg] = self._lifted[leg] * (1.0 - _smooth(swing))
            else:
                now = _placement(leg, self.phase, *self._placed, self._start)
                self._offsets[leg] -= _placement(leg, self.phase, *request, self._start) - now
                self._lifted[leg] = self._offsets[leg]
        self._placed = request


class Guide:
    """Combine one episode's walk with the policy's action. A *drive* of 0 gives the hold task's small corrections."""

    def __init__(self, drive: float) -> None:
        self.drive = drive
        self.walk = Walk()
        self._size = 0.0

    def step(self, action: np.ndarray, forward: float, yaw_rate: float, dt: float) -> tuple[np.ndarray, float]:
        """Return the normalized servo target and the fraction of a full stride under way."""
        residual = np.clip(action, -1.0, 1.0)
        if not self.drive:
            return np.asarray(residual * STAND_LIMIT / REACH), 0.0
        # The four pitch outputs decompose into one common drive and three
        # independent trims. Zero drive has no gait, even on a cruise request.
        common = float(np.mean(residual[1::3]))
        residual[1::3] -= common
        residual = np.clip(residual, -1.0, 1.0)
        reference, engaged = self.walk.step(forward, yaw_rate, dt)
        # A stop finishes at the stride the policy last walked with. The common drive
        # has no effect on a stand, so training leaves it free to drop mid-stop.
        if forward > 0:
            self._size = min(1.0, max(0.0, common / self.drive))
        limit = STAND_LIMIT + (WALK_LIMIT - STAND_LIMIT) * (1.0 if forward > 0 else engaged)
        target = (self._size * reference + residual * limit) / REACH
        return np.asarray(np.clip(target, -1.0, 1.0)), self._size * engaged
