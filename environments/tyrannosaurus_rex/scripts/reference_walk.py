"""Straight, level-ground anatomical T. rex reference walk.

Construct one ReferenceWalk after each reset. Call env.step(walker.action(env.data, env.dt))
at each control interval. The private inverse-kinematics workspace receives foot targets
and the live animal balances under its normal servos.
"""

import numpy as np

from environments.shared.gait.biped_walk import FOOTFALL_PHASE, BipedReferenceWalk

SIDE = np.array([-1.0, 1.0])  # right, left


def _smooth(x):
    return x * x * (3 - 2 * x)


class ReferenceWalk(BipedReferenceWalk):
    """Plant alternating feet on a straight track and carry the trunk where those footfalls support it.

    The trunk moves as an inverted pendulum over the planned centre of pressure, which
    rolls forward under each planted foot and crosses to the other while both are down.
    Its path, speed and acceleration therefore agree with the foot placement, so the
    weight shift from side to side is no larger than the track requires.
    """

    # Seconds, metres and strides. The speed is the 1.28 m/s that van Bijlert and
    # others (2021) estimate for a life-size adult, times the square root of this
    # model's length scale, 0.21: the same Froude number.
    settle = 0.3
    start = 0.78
    period = 0.82
    stride = 0.4805
    stance_fraction = 0.62
    swing_height = 0.031
    walking_crouch = 0.025
    ramp_cycles = 1.0
    track = 0.165  # sideways distance between the two lines of pads
    narrowing_strides = 3.0
    cop_travel = 0.054  # half the fore-aft travel of the pressure under one foot
    pendulum_height = 0.512
    pad_suffix = "plantar_geom"
    cop_min = (-0.038, -0.034)
    cop_max = (0.060, 0.034)
    rocker_radius = 0.037  # pivot anterior to the plantar pad centre
    toe_off_pitch = 0.43  # radians
    toe_off_lead = 0.18
    # Feedback on the measured trunk.
    position_lead = 0.35
    velocity_lead = 0.21
    orientation_lead = 0.20
    yaw_lead = 0.87
    angular_stiffness = 180.0
    angular_damping = 8.7
    lateral_stiffness = 13.7
    lateral_damping = 3.2
    fore_stiffness = 13.6
    fore_damping = 4.0
    vertical_stiffness = 114.0
    vertical_damping = 12.7

    plan_seconds = 60.0  # at least: a longer episode is planned to its end
    plan_dt = 0.004

    def __init__(self, env):
        super().__init__(env)
        self.brake_from = np.inf
        self.brake_strides = 1.0
        # The animal stands with its centre of mass this far from the root, and ahead of the pads.
        com = self.reference.subtree_com[self.pelvis, :2]
        self.com_offset = com - self.reference.qpos[:2]
        self.com_lead = com[0] - self.home_feet[:, 0].mean()
        self._plan_trunk()

    @property
    def last_step(self):
        """The touchdown that ends a braked walk, in strides after the start."""
        return np.ceil(self.brake_from + self.brake_strides)

    def brake(self, strides, duration=0.85):
        """Slow to a stop from this many strides after the start, and stand with the feet level."""
        self.brake_from, self.brake_strides = strides, duration
        self._plan_trunk()

    def _distance(self, cycles):
        cycles = np.maximum(cycles, 0.0)
        # Integrate a linear slowdown for the footfalls after the brake.
        late = np.clip(cycles - self.brake_from, 0.0, self.brake_strides)
        cycles = np.minimum(cycles, self.brake_from) + late * (1 - 0.5 * late / self.brake_strides)
        return self.stride * (cycles - self.ramp_cycles * (1 - np.exp(-cycles / self.ramp_cycles)))

    def _foot_pitch(self, phase, cycles):
        # Build plantar flexion before liftoff, peaking as the measured
        # trailing foot unloads. Release it smoothly during swing.
        progress = np.clip((phase - self.stance_fraction + self.toe_off_lead) / 0.42, 0.0, 1.0)
        fade = np.clip(cycles, 0.0, 1.0) * np.clip((self.last_step - cycles) / 0.5, 0.0, 1.0)
        return self.toe_off_pitch * np.sin(np.pi * progress) ** 2 * fade

    def _footfalls(self, time):
        """Return pad positions, swing progress and stride phase of each foot, and strides walked."""
        cycles = max(0.0, (time - self.start) / self.period)
        # A stopped walk rests midway through the double support after its last step.
        cycles = min(cycles, self.last_step + 0.5 * (self.stance_fraction - 0.5))
        lap, phase = np.divmod(cycles - FOOTFALL_PHASE, 1.0)
        touchdown = lap + FOOTFALL_PHASE
        swing = np.clip((phase - self.stance_fraction) / (1 - self.stance_fraction), 0, 1)
        blend = swing**3 * (10 - 15 * swing + 6 * swing**2)

        def landing(step):
            x = np.where(step > 0, self._distance(step + self.stance_fraction / 2), 0.0)
            narrowed = np.clip(step / self.narrowing_strides, 0, 1)
            return x, (SIDE * self.track / 2 - self.home_feet[:, 1]) * narrowed

        before, after = np.array(landing(touchdown)), np.array(landing(touchdown + 1))
        feet = self.home_feet.copy()
        feet[:, :2] += (before + (after - before) * blend).T
        return feet, swing, phase, cycles

    def _pressure(self, time):
        """Return the planned centre of pressure on the ground."""
        feet, _, phase, cycles = self._footfalls(time)
        overlap = self.stance_fraction - 0.5
        if cycles < overlap:  # The standing load leaves the left foot first.
            left = 0.5 - 0.5 * _smooth(cycles / overlap)
            share = np.array([1 - left, left])
            progress = np.array([0.5, 0.5]) if cycles == 0 else np.clip(phase / self.stance_fraction, 0, 1)
        else:
            loading = _smooth(np.clip(phase / overlap, 0, 1))
            unloading = _smooth(np.clip((phase - 0.5) / overlap, 0, 1))
            share = loading - unloading
            share /= share.sum()
            progress = np.clip(phase / self.stance_fraction, 0, 1)
        points = feet[:, :2].copy()
        points[:, 0] += self.cop_travel * (2 * progress - 1) * min(cycles, 1.0)
        return share @ points

    def _plan_trunk(self):
        """Solve the pendulum for the only path that stays over the planned pressure."""
        self.rate = np.sqrt(9.81 / self.pendulum_height)
        seconds = max(self.plan_seconds, self.env.max_episode_steps * self.env.dt + 3.0)
        self.plan_time = np.arange(-3.0, seconds, self.plan_dt)
        pressure = np.array([self._pressure(t) for t in self.plan_time])
        pressure[:, 0] += self.com_lead
        # x'' = rate^2 (x - pressure) is bounded only for the mean of a past
        # and a future average of the pressure, each decaying at that rate.
        decay = np.exp(-self.rate * self.plan_dt)
        past, future = pressure.copy(), pressure.copy()
        for i in range(1, len(pressure)):
            past[i] = decay * past[i - 1] + (1 - decay) * pressure[i]
        for i in range(len(pressure) - 2, -1, -1):
            future[i] = decay * future[i + 1] + (1 - decay) * pressure[i]
        path = 0.5 * (past + future)
        self.plan = np.hstack([path, np.gradient(path, self.plan_dt, axis=0), self.rate**2 * (path - pressure)])

    def _targets(self, time):
        feet, swing, phase, cycles = self._footfalls(time)
        self.sole_pitch = self._foot_pitch(phase, cycles)
        # Rotate the pad target about a point anterior to it during toe-off.
        feet[:, 2] += self.rocker_radius * np.sin(self.sole_pitch)
        feet[:, 0] += self.rocker_radius * (1 - np.cos(self.sole_pitch))
        feet[:, 2] += self.swing_height * np.sin(np.pi * swing) ** 2
        now = np.array([np.interp(time, self.plan_time, column) for column in self.plan.T])
        crouch = self.walking_crouch * min(time / self.start, 1.0)
        root = np.r_[now[:2] - self.com_offset, self.key.qpos[2] - crouch]
        active = (phase < self.stance_fraction) | (time < self.start)
        return feet, root, np.r_[now[2:4], 0.0], now[4:6], active

    def _load_shares(self, planned):
        # The passive digits can keep a leg loaded past scheduled liftoff, so
        # follow the measured split once the feet carry appreciable weight.
        loads = np.asarray(self.env._foot_contact_forces())
        if loads.sum() < 0.03 * self.mass * -self.model.opt.gravity[2]:
            return planned
        return loads / loads.sum()
