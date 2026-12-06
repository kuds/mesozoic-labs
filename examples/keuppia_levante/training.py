"""Signed lateral tip positioning with a single differential tendon command."""

import mujoco
import numpy as np

from examples.shared.marine_task import MarinePilotEnv

from .build import MODEL_PATH


class TendonReachEnv(MarinePilotEnv):
    """Hold a signed lateral position of the active tip on the simulated tabletop."""

    limit_m = 0.04
    tension_n = 0.22

    def __init__(self):
        super().__init__(MODEL_PATH, obs_size=9, decision_dt=0.1, duration=3.0)
        # Every episode starts from the same unloaded, gravity-settled state.
        mujoco.mj_step(self.model, self.data, nstep=round(0.5 / self.model.opt.timestep))
        self._state_type = mujoco.mjtState.mjSTATE_INTEGRATION
        self._settled = np.empty(mujoco.mj_stateSize(self.model, self._state_type))
        mujoco.mj_getState(self.model, self.data, self._settled, self._state_type)
        self._tip = self.data.site("arm0_tip")

    def _reset_task(self, options):
        self.target_y_m = self.target(options, "target_y_m", self.limit_m)
        mujoco.mj_setState(self.model, self.data, self._settled, self._state_type)
        mujoco.mj_forward(self.model, self.data)
        self.origin = self._tip.xpos.copy()
        self.rest_lengths = self.data.ten_length.copy()
        self.last_y_m = 0.0

    def _advance(self):
        self.last_y_m = self._tip.xpos[1] - self.origin[1]
        a = self.action
        self.data.ctrl[:] = self.tension_n * np.array([max(0, a), max(0, -a), max(0, -a)])
        mujoco.mj_step(self.model, self.data, nstep=self.substeps)

    def _measure(self):
        dx, dy, _ = self._tip.xpos - self.origin
        error = self.target_y_m - dy
        speed = (dy - self.last_y_m) / self.decision_dt
        obs = np.array(
            [
                error / self.limit_m,
                self.target_y_m / self.limit_m,
                dx / 0.1,
                speed / 0.1,
                self.action,
                *(self.data.ten_length - self.rest_lengths) / 0.002,
                self.steps / self.max_steps,
            ],
            dtype=np.float32,
        )
        return obs, {"target_y_m": self.target_y_m, "tip_y_m": float(dy), "error_m": float(error)}, error

    def _reward(self, info):
        return 1 - abs(info["error_m"]) / self.limit_m

    def _successful(self, info):
        return info["hold_error"] <= 0.005

    def scripted_action(self):
        # Static-friction feedforward plus proportional correction around the requested position.
        target = self.target_y_m
        feedforward = np.sign(target) * (0.045 + 2.7 * abs(target)) / self.tension_n
        a = feedforward + 12 * self.last_info["error_m"]
        return np.array([np.clip(a, -1, 1)], dtype=np.float32)
