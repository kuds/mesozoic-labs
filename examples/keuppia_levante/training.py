"""Signed lateral tip positioning with a single differential tendon command."""

import re
from collections import deque

import mujoco
import numpy as np

from examples.shared.marine_task import MarinePilotEnv

from .build import MODEL_PATH

PASSIVE_ARM = re.compile(r"arm[1-7]_")


def task_model() -> mujoco.MjModel:
    """The tabletop reference with Coulomb-like deck friction and the seven passive arms frozen.

    With MuJoCo's default soft friction a loaded contact slides at a speed that rises with its load, so
    the reference arm creeps under any held tension (about 0.3 to 1 mm/s across the task's tensions) and
    never comes to rest. Raising
    impratio to 1000 (default Newton solver, elliptic cones) gives a true stick that agrees with a
    converged no-slip solve to about 0.1 mm. The active arm never touches the other seven within the
    task's tension range, so they keep their molded pose without gravity or contacts. That leaves arm
    0's trajectory unchanged and makes each step 2.2 to 2.7 times faster.
    """
    spec = mujoco.MjSpec.from_file(str(MODEL_PATH))
    spec.option.impratio = 1000
    for body in spec.bodies:
        if PASSIVE_ARM.match(body.name):
            body.gravcomp = 1
    for geom in spec.geoms:
        if PASSIVE_ARM.match(geom.name):
            geom.contype = geom.conaffinity = 0
    return spec.compile()


class TendonReachEnv(MarinePilotEnv):
    """Move the active tip to a signed lateral offset on the tabletop and hold it still there.

    A positive action pulls line A (toward +y); a negative action pulls B and C together (toward -y).
    The deck friction holds the arm wherever it stops, so the tension needed for a position depends on
    the path taken to reach it.
    """

    goal_key = "target_y_m"
    goal_limit = 0.04
    tension_n = 0.22
    # Success: mean |error| and mean |tip speed| over the final second.
    hold_tolerance_m = 0.005
    still_m_s = 0.0005

    def __init__(self):
        super().__init__(task_model(), obs_size=9, decision_dt=0.1, duration=3.0)
        # Every episode starts from the same unloaded, gravity-settled state.
        mujoco.mj_step(self.model, self.data, nstep=round(0.5 / self.model.opt.timestep))
        self._state_type = mujoco.mjtState.mjSTATE_INTEGRATION
        self._settled = np.empty(mujoco.mj_stateSize(self.model, self._state_type))
        mujoco.mj_getState(self.model, self.data, self._settled, self._state_type)
        self._tip = self.data.site("arm0_tip")
        self.recent_speeds: deque[float] = deque(maxlen=self.recent_errors.maxlen)

    def _reset_task(self):
        mujoco.mj_setState(self.model, self.data, self._settled, self._state_type)
        mujoco.mj_forward(self.model, self.data)
        self.origin = self._tip.xpos.copy()
        self.rest_lengths = self.data.ten_length.copy()
        self.last_y_m = 0.0
        self.recent_speeds.clear()

    def _advance(self):
        self.last_y_m = self._tip.xpos[1] - self.origin[1]
        a = self.action
        self.data.ctrl[:] = self.tension_n * np.array([max(0, a), max(0, -a), max(0, -a)])
        mujoco.mj_step(self.model, self.data, nstep=self.substeps)

    def _measure(self):
        dx, dy, _ = self._tip.xpos - self.origin
        error = self.goal - dy
        speed = (dy - self.last_y_m) / self.decision_dt
        if self.steps:
            self.recent_speeds.append(abs(speed))
        obs = np.array(
            [
                error / self.goal_limit,
                self.goal / self.goal_limit,
                dx / 0.1,
                speed / 0.1,
                self.action,
                *(self.data.ten_length - self.rest_lengths) / 0.002,
                self.steps / self.max_steps,
            ],
            dtype=np.float32,
        )
        info = {
            "target_y_m": self.goal,
            "tip_y_m": float(dy),
            "error_m": float(error),
            "hold_speed_m_s": float(np.mean(self.recent_speeds)) if self.recent_speeds else 0.0,
        }
        return obs, info, error

    def _reward(self, info):
        return 1 - abs(info["error_m"]) / self.goal_limit

    def _successful(self, info):
        return info["hold_error"] <= self.hold_tolerance_m and info["hold_speed_m_s"] <= self.still_m_s

    def scripted_action(self):
        # Breakaway feedforward (the tip starts to slide near 0.04 N) plus proportional correction.
        target = self.goal
        feedforward = np.sign(target) * (0.045 + 2.7 * abs(target)) / self.tension_n
        a = feedforward + 12 * self.last_info["error_m"]
        return np.array([np.clip(a, -1, 1)], dtype=np.float32)
