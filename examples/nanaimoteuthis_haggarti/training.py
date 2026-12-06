"""Heading control through differential feathering of a prescribed fin stroke."""

from collections import deque
from math import atan2, cos, degrees, pi, sin

import mujoco
import numpy as np

from examples.shared.marine_task import MarinePilotEnv

from .strokes import STROKE_PERIOD, set_fin_controls
from .validate import MODEL_PATH


class FinHeadingEnv(MarinePilotEnv):
    """Swim forward and acquire a small target bearing in still water.

    The action shrinks the inside fin's pitch command, as the scripted turns do. About a third of that
    yaw authority comes from MuJoCo's velocity-dependent added-mass force on the fins; the engine omits
    the matching acceleration term. Holding a full action for 12 s turns this model about 20 degrees,
    and about 13 degrees once the omitted term is added, so the ±15 degree goals sit near the edge of
    what the stroke can reach.
    """

    goal_key = "target_heading_deg"
    goal_limit = 15.0
    # Success: mean |error| and mean |yaw rate| over the final second, at least 1 m forward and at most
    # 0.4 m of depth change.
    hold_tolerance_deg = 4.0
    still_deg_s = 0.5

    def __init__(self):
        super().__init__(mujoco.MjModel.from_xml_path(str(MODEL_PATH)), obs_size=9, decision_dt=0.20, duration=12.0)
        self._mantle = self.data.body("mantle")
        self.recent_rates: deque[float] = deque(maxlen=self.recent_errors.maxlen)

    def _heading(self):
        forward = self._mantle.xmat.reshape(3, 3)[:, 0]
        return degrees(atan2(forward[1], forward[0]))

    def _reset_task(self):
        mujoco.mj_forward(self.model, self.data)
        self.origin = self._mantle.subtree_com.copy()
        self.previous_forward = 0.0
        self.previous_heading = self._heading()
        self.peak_vertical = 0.0
        self.recent_rates.clear()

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
        error = (self.goal - heading + 180) % 360 - 180
        turn_rate = ((heading - self.previous_heading + 180) % 360 - 180) / self.decision_dt
        speed = (forward - self.previous_forward) / self.decision_dt
        if self.steps:
            self.recent_rates.append(abs(turn_rate))
        phase = 2 * pi * self.data.time / STROKE_PERIOD
        obs = np.array(
            [
                error / self.goal_limit,
                turn_rate / 3,
                speed / 0.25,
                vertical / 0.25,
                self.goal / self.goal_limit,
                sin(phase),
                cos(phase),
                self.action,
                self.steps / self.max_steps,
            ],
            dtype=np.float32,
        )
        info = {
            "target_heading_deg": self.goal,
            "heading_deg": float(heading),
            "error_deg": error,
            "yaw_rate_deg_s": float(turn_rate),
            "hold_yaw_rate_deg_s": float(np.mean(self.recent_rates)) if self.recent_rates else 0.0,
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
            - abs(info["error_deg"]) / self.goal_limit
            + 0.15 * info["forward_speed_m_s"] / 0.25
            - 0.1 * abs(info["vertical_m"])
        )

    def _successful(self, info):
        return (
            info["hold_error"] <= self.hold_tolerance_deg
            and info["hold_yaw_rate_deg_s"] <= self.still_deg_s
            and info["forward_m"] >= 1.0
            and self.peak_vertical <= 0.4
        )

    def scripted_action(self):
        a = self.last_info["error_deg"] / 6 - self.last_info["yaw_rate_deg_s"] / 10
        return np.array([np.clip(a, -1, 1)], dtype=np.float32)
