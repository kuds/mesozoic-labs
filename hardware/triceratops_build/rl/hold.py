"""Powered hold from upright in the 60 cm build simulation. No training or hardware I/O."""

from collections import deque
from math import atan2, ceil, degrees

import numpy as np

from .trike_env import MODELS, TrikeEnv, TrikeEnvConfig


def hold_env(seconds=30.0, *, randomized=False, residuals=False):
    """Use the same mass, stance gains and accessory trim as the optional gesture trials."""
    cfg = TrikeEnvConfig(
        model_path=str(MODELS["trike60_C_closed_capsule_fore128"]),
        expression_mode="neutral",
        command_zero_prob=1.0,
        push_prob=0.0,  # only the evaluator applies external forces
        episode_seconds=seconds,
        obs_ankle_angles=False,
        obs_privileged_lin_vel=False,
        obs_foot_loads=False,
    )
    if residuals:
        cfg = cfg.replace(action_scale_roll=0.03, action_scale_pitch=0.06, action_scale_flexion=0.06)
    if not randomized:
        cfg = cfg.replace(
            domain_randomization=False,
            reset_joint_noise=0.0,
            reset_sole_clearance=0.0,
            delay_steps_fixed=10,
        )
    return TrikeEnv(cfg)


class BasicHold:
    """Keep the joint servos at home and report when the body is quiet.

    Call enter() after resetting an upright, zero-speed episode. The joint
    drives close the feedback loop. Only IMU and encoder observations decide
    settled status. Foot support is checked separately in simulation.
    """

    def __init__(self, env):
        self.env = env
        self._action = np.zeros(env.action_space.shape)
        self._window = deque(maxlen=ceil(0.4 / env.dt))
        self.active = False
        self.settled = False

    def enter(self):
        if self.env.command_speed != 0 or self.env.cfg.command_mode != "none":
            raise ValueError("Hold requires a stationary episode without steering")
        self.env.set_expression("neutral")
        self._window.clear()
        self.active = True
        self.settled = False

    def _quiet(self, obs):
        slots = self.env.obs_slots(obs)
        gravity = slots["gravity_body"]
        if not (
            np.isfinite(obs).all()
            and gravity[2] < -0.99
            and np.linalg.norm(slots["gyro"]) < 0.16
            and np.max(np.abs(slots["leg_joint_vel"])) < 0.35
        ):
            self._window.clear()
            return False
        self._window.append(gravity.copy())
        if len(self._window) < self._window.maxlen:
            return False
        x, y, z = np.mean(self._window, axis=0)
        return degrees(atan2(np.hypot(x, y), -z)) < 2.0

    def step(self, action=None):
        """Advance one 50 Hz control tick with zero residuals unless supplied."""
        if not self.active:
            raise RuntimeError("Start a fresh hold with enter()")
        if self.env.command_speed != 0:
            raise ValueError("Hold requires a stationary episode")
        obs, reward, terminated, truncated, info = self.env.step(self._action if action is None else action)
        self.active = not (terminated or truncated)
        self.settled = not terminated and self._quiet(obs)
        info["hold_settled"] = self.settled
        return obs, reward, terminated, truncated, info
