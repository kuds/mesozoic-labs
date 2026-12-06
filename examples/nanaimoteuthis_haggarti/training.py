"""Heading control through differential feathering of a prescribed fin stroke."""

from math import atan2, cos, degrees, pi, sin

import mujoco
import numpy as np

from examples.shared.marine_task import MarinePilotEnv

from .strokes import STROKE_PERIOD, set_fin_controls
from .validate import MODEL_PATH


class FinHeadingEnv(MarinePilotEnv):
    """Swim forward and acquire a small target bearing in still water."""

    limit_deg = 15.0

    def __init__(self):
        super().__init__(MODEL_PATH, obs_size=9, decision_dt=0.20, duration=12.0)
        self._mantle = self.data.body("mantle")

    def _heading(self):
        forward = self._mantle.xmat.reshape(3, 3)[:, 0]
        return degrees(atan2(forward[1], forward[0]))

    def _reset_task(self, options):
        self.target_heading_deg = self.target(options, "target_heading_deg", self.limit_deg)
        mujoco.mj_forward(self.model, self.data)
        self.origin = self._mantle.subtree_com.copy()
        self.previous_forward = 0.0
        self.previous_heading = self._heading()
        self.peak_vertical = 0.0

    def _advance(self):
        self.previous_forward = self._mantle.subtree_com[0] - self.origin[0]
        self.previous_heading = self._heading()
        # +1 reproduces the published left stroke, -1 its mirror, 0 the straight stroke.
        inner_pitch = 1 if self.action >= 0 else 3
        scale = 1 - 0.75 * abs(self.action)
        for _ in range(self.substeps):
            set_fin_controls(self.model, self.data, "straight")
            self.data.ctrl[inner_pitch] *= scale
            mujoco.mj_step(self.model, self.data)

    def _measure(self):
        forward, lateral, vertical = self._mantle.subtree_com - self.origin
        self.peak_vertical = max(abs(vertical), self.peak_vertical)
        heading = self._heading()
        error = (self.target_heading_deg - heading + 180) % 360 - 180
        turn_rate = ((heading - self.previous_heading + 180) % 360 - 180) / self.decision_dt
        speed = (forward - self.previous_forward) / self.decision_dt
        phase = 2 * pi * self.data.time / STROKE_PERIOD
        obs = np.array(
            [
                error / self.limit_deg,
                turn_rate / 3,
                speed / 0.25,
                vertical / 0.25,
                self.target_heading_deg / self.limit_deg,
                sin(phase),
                cos(phase),
                self.action,
                self.steps / self.max_steps,
            ],
            dtype=np.float32,
        )
        info = {
            "target_heading_deg": self.target_heading_deg,
            "heading_deg": float(heading),
            "error_deg": error,
            "yaw_rate_deg_s": float(turn_rate),
            "forward_m": float(forward),
            "lateral_m": float(lateral),
            "vertical_m": float(vertical),
            "peak_vertical_m": float(self.peak_vertical),
            "forward_speed_m_s": float(speed),
        }
        return obs, info, error

    def _reward(self, info):
        return (
            1
            - abs(info["error_deg"]) / self.limit_deg
            + 0.15 * info["forward_speed_m_s"] / 0.25
            - 0.1 * abs(info["vertical_m"])
        )

    def _successful(self, info):
        return info["hold_error"] <= 4.0 and info["forward_m"] >= 1.0 and self.peak_vertical <= 0.4

    def scripted_action(self):
        a = self.last_info["error_deg"] / 6 - self.last_info["yaw_rate_deg_s"] / 10
        return np.array([np.clip(a, -1, 1)], dtype=np.float32)
