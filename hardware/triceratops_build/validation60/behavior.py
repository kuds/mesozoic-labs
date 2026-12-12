"""Stateful, interruptible gestures for the build's simulation-only Gymnasium task."""

from collections import deque
from math import pi, sin

import numpy as np

from .expression import AXES, NEUTRAL_DEG, blink, pulse
from .gait import smooth

# Calm stand, attention, low browsing gesture, head lift, then rest.
SEQUENCE = ((0.0, "idle"), (2.0, "curious"), (6.0, "graze"), (10.0, "alert"), (13.0, "idle"))
PERIOD = 16.0
CUES = frozenset(cue for _, cue in SEQUENCE) | {"neutral", "auto"}


class Behavior:
    """One instance per env. No RNG draws or privileged simulator state."""

    def __init__(self, model, ids, mode):
        if tuple(model.actuator(int(i)).name for i in ids) != AXES:
            raise ValueError("Unexpected expression actuator order")
        self.lo, self.hi = model.actuator_ctrlrange[ids].T
        self.mode = mode
        self.reset(0)

    def reset(self, delay):
        self.tick = 0
        self.cue = "neutral"
        self.target = np.zeros(7)
        self.start = self.target.copy()
        self.changed = 0.0
        self.side = -1
        self.request = self.mode
        self.queue = deque([np.deg2rad(NEUTRAL_DEG)] * delay, maxlen=delay + 1)

    def set_cue(self, name):
        if name not in CUES:
            raise ValueError(f"Unknown gesture {name!r}. Choose from {sorted(CUES)}")
        self.request = name

    def command(self, dt, speed, yaw_rate):
        """Produce accessory targets in radians on the same clock as the leg policy."""
        t = self.tick * dt
        self.tick += 1
        move = smooth(max(abs(speed) / 0.09, abs(yaw_rate) / 0.15))
        cue = self.request
        if cue == "auto":
            # While moving, let the command steer the gaze and suppress chewing.
            cue = "idle" if move > 0.05 else next(name for at, name in reversed(SEQUENCE) if t % PERIOD >= at)
        if cue != self.cue:
            self.start = self.target.copy()
            self.changed, self.cue = t, cue
            if cue == "curious":
                self.side *= -1
        age = t - self.changed
        pitch = 1.3 * sin(2 * pi * t / 4.6)
        yaw = 3.5 * sin(2 * pi * t / 7.8)
        lift, jaw = 1.1 + 0.8 * sin(2 * pi * t / 4.6 - 0.75), 0.0
        if cue == "curious":
            pitch += -6 + 12 * pulse(age, 0.7, 1.9, 2.4, 3.8)
            yaw += self.side * 18
            lift += 3
        elif cue == "graze":
            pitch += 12
            yaw += 3 * self.side
            jaw = (1 - move) * 9 * pulse((age + 0.15) % 1.4, 0.1, 0.53, 0.68, 1.23)
        elif cue == "alert":
            pitch -= 8
            yaw -= 10 * self.side
            lift += 5
        # Follow the requested turn. The tail points aft, so equal yaw signs
        # move the muzzle and tip to opposite sides of the chassis.
        yaw = (1 - move) * yaw + move * np.clip(95 * yaw_rate, -17, 17)
        pitch = (1 - move) * pitch + move * (2 + sin(2 * pi * t / 1.6))
        sway = 0.31 * yaw + (2 + move) * sin(2 * pi * t / 3.7 - 0.7)
        pose = np.array([pitch, yaw, sway, lift, jaw])
        if cue == "neutral":
            pose.fill(0)
        # A new cue begins from the current commanded pose, even mid-gesture.
        blend = smooth(age / 1.05)
        desired = self.start[:5] + blend * (pose - self.start[:5])
        delta = np.array([31.0, 45.0, 23.0, 18.0, 42.0]) * dt
        self.target[:5] += np.clip(desired - self.target[:5], -delta, delta)
        # Blinks use their own clock. Interrupting a gesture never restarts one.
        closing = 0.0 if cue == "neutral" else blink(t % 4.9, 1.36)
        self.target[5:] += np.clip(closing - self.target[5:], -400 * dt, 400 * dt)
        return np.clip(np.deg2rad(NEUTRAL_DEG + self.target), self.lo, self.hi)

    def delayed(self, command):
        """Called once per physics substep, with the episode's leg delay."""
        self.queue.append(command)
        return self.queue[0]
