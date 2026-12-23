"""Heading control through differential feathering of a prescribed fin stroke."""

from collections import deque
from collections.abc import Callable
from math import atan2, cos, degrees, pi, radians, sin

import mujoco
import numpy as np

from examples.shared.hydrodynamics import AddedMass
from examples.shared.marine_task import MarinePilotEnv

from .motion import MotionTrace
from .physics import load_swimmer
from .strokes import STROKE_PERIOD, set_fin_controls


class FinHeadingEnv(MarinePilotEnv):
    """Swim forward from a random bearing and hold a small target bearing in still water against an unseen push.

    Both the start and target headings are drawn within ±4.3 degrees. The policy sees their difference.
    In still water, a fixed sequence of commands makes the same turn from every start. With a tolerance
    of 0.5 degrees such a sequence can cover less than one eighth of the range for a given target and push.

    A hidden yaw couple acts on the mantle for one second, starting between 4 and 8.5 s. Its peak
    magnitude of 250 N m shifts the final-second mean heading of a straight stroke by about 1.3 degrees
    at the latest onset. The evaluator pairs opposite pushes, so a controller must respond after onset
    to succeed on both. The push ends before scoring begins, so this tests a response to a disturbance
    without requiring continuous feedback.

    The action reduces the inside fin's pitch amplitude during a prescribed forward stroke. Zero
    action swims straight. Full steering turns about 11 degrees in 12 s with added mass. The largest
    turn, 8.6 degrees against a push, leaves little time to stop before scoring. Of limits in steps of
    0.1 degree, 4.3 is the largest at which the scripted controller ends every such turn below 0.25 deg/s,
    the margin its test asks for. At 4.4 it still succeeds, but at up to 0.299 of the 0.3 deg/s allowed.
    """

    goal_key = "target_heading_deg"
    goal_limit = 4.3
    start_key = "start_heading_deg"
    start_limit = 4.3
    # Success: mean |error| and mean |yaw rate| over the final second, at least 1.2 m forward along the
    # starting bearing and at most 0.4 m of depth change.
    hold_tolerance_deg = 0.5
    still_deg_s = 0.3
    depth_limit_m = 0.4
    disturbance_options = (("yaw_torque_N_m", -250.0, 250.0), ("torque_onset_s", 4.0, 8.5))
    torque_duration_s = 1.0
    # Both signs of the strongest couple at the latest onset, ending 1.5 s before the scored second.
    evaluation_disturbances = (
        {"yaw_torque_N_m": 250.0, "torque_onset_s": 8.5},
        {"yaw_torque_N_m": -250.0, "torque_onset_s": 8.5},
    )

    def __init__(
        self,
        *,
        on_episode: Callable[[dict], None] | None = None,
        timestep_s: float | None = None,
        record_forces: bool = False,
    ):
        if record_forces and on_episode is None:
            raise ValueError("Force recording requires an episode recorder")
        self.record_forces = record_forces
        model = load_swimmer()
        if timestep_s is not None:
            if timestep_s not in (0.004, 0.001):
                raise ValueError("Use the 4 ms operating timestep or the 1 ms reference")
            model.opt.timestep = timestep_s
        self.on_episode = on_episode
        self.motion: MotionTrace | None = None
        super().__init__(model, obs_size=9, decision_dt=0.20, duration=12.0)
        self._stepper = AddedMass(self.model, record_forces=record_forces)
        self._mantle = self.data.body("mantle")
        self.recent_rates: deque[float] = deque(maxlen=self.recent_errors.maxlen)

    def _forward(self):
        self._stepper.forward(self.data)

    def _heading(self):
        forward = self._mantle.xmat.reshape(3, 3)[:, 0]
        return degrees(atan2(forward[1], forward[0]))

    def _reset_task(self):
        # Still water is the same in every direction, so turning the resting animal about the vertical
        # through its root changes only its bearing.
        bearing = radians(self.start)
        turn = np.array([cos(bearing / 2), 0, 0, sin(bearing / 2)])
        mujoco.mju_mulQuat(self.data.qpos[3:7], turn, self.data.qpos[3:7].copy())
        self._forward()
        self.origin = self._mantle.subtree_com.copy()
        self.start_axes = np.array([[cos(bearing), sin(bearing)], [-sin(bearing), cos(bearing)]])
        self.previous_forward = 0.0
        self.previous_heading = self._heading()
        self.peak_vertical = 0.0
        self.recent_rates.clear()
        self.motion = None
        if self.on_episode is not None:
            self.motion = MotionTrace(
                self.data, "heading", self.decision_dt, target_heading_deg=self.goal, record_forces=self.record_forces
            )
            self.motion.report.update(
                reset_options={self.goal_key: self.goal, self.start_key: self.start, **self.disturbance},
                actions=[],
            )

    def _displacement(self):
        """Forward and lateral along the starting bearing, and vertical, from the start."""
        offset = self._mantle.subtree_com - self.origin
        return (*self.start_axes @ offset[:2], offset[2])

    def _advance(self):
        self.previous_forward = self._displacement()[0]
        self.previous_heading = self._heading()
        # +1 reproduces the published left stroke, -1 its mirror, 0 the straight stroke.
        inner_pitch = 1 if self.action >= 0 else 3
        scale = 1 - 0.75 * abs(self.action)
        torque = self.disturbance["yaw_torque_N_m"]
        # The couple's window in whole physics steps, from the step nearest the onset for exactly one second.
        # Comparing the summed step times with the onset would give an onset that falls on a step 251 steps.
        timestep = self.model.opt.timestep
        first = round(self.disturbance["torque_onset_s"] / timestep)
        last = first + round(self.torque_duration_s / timestep)
        for _ in range(self.substeps):
            set_fin_controls(self.model, self.data, "straight")
            self.data.ctrl[inner_pitch] *= scale
            # The couple acts about the world vertical, on the mantle's centre of mass, only within its window.
            pushing = first <= round(self.data.time / timestep) < last
            self._mantle.xfrc_applied[5] = torque if pushing else 0.0
            self._stepper.step(self.data)
            if self.motion is not None:
                self.motion.after_step(self.data, self._stepper)

    def step(self, action):
        transition = super().step(action)
        if self.motion is not None and self.on_episode is not None:
            motion = self.motion
            motion.report["actions"].append([self.action])
            _, _, terminated, truncated, info = transition
            if terminated and not motion.invalid:
                # A failure detected by the decision-boundary forward pass or observation check.
                warnings = [mujoco.mjtWarning(int(i)).name for i in np.flatnonzero(self.data.warning.number)]
                reason = "physics_warning" if warnings else "nonfinite_observation"
                motion.fail(reason, self.steps * self.decision_dt, warnings=warnings)
            if terminated or truncated:
                if truncated:
                    for reason, passed in self._checks(info).items():
                        if not passed:
                            motion.fail(reason, self.steps * self.decision_dt)
                motion.report["passed"] = info["is_success"] and not motion.failures
                self.on_episode(motion.report)
        return transition

    def _measure(self):
        forward, lateral, vertical = self._displacement()
        self.peak_vertical = max(abs(vertical), self.peak_vertical)
        if self.motion is not None and abs(vertical) > self.depth_limit_m:
            self.motion.fail("depth", self.steps * self.decision_dt, vertical_m=float(vertical))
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
                speed / 0.3,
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
            "start_heading_deg": self.start,
            "heading_deg": float(heading),
            "error_deg": error,
            "yaw_rate_deg_s": float(turn_rate),
            "hold_yaw_rate_deg_s": float(np.mean(self.recent_rates)) if self.recent_rates else 0.0,
            "forward_m": float(forward),
            "lateral_m": float(lateral),
            "vertical_m": float(vertical),
            "peak_vertical_m": float(self.peak_vertical),
            "forward_speed_m_s": float(speed),
            "yaw_torque_N_m": self.disturbance["yaw_torque_N_m"],
            "torque_onset_s": self.disturbance["torque_onset_s"],
        }
        return obs, info, error

    def _reward(self, info):
        return (
            1
            - abs(info["error_deg"]) / self.goal_limit
            + 0.15 * info["forward_speed_m_s"] / 0.3
            - 0.1 * abs(info["vertical_m"])
        )

    def _checks(self, info):
        return {
            "heading_error": info["hold_error"] <= self.hold_tolerance_deg,
            "yaw_rate": info["hold_yaw_rate_deg_s"] <= self.still_deg_s,
            "forward_travel": info["forward_m"] >= 1.2,
            "depth": self.peak_vertical <= self.depth_limit_m,
        }

    def _successful(self, info):
        return all(self._checks(info).values())

    def scripted_action(self):
        # The rate term releases the inside fin before the turn overshoots the target.
        a = 4 * self.last_info["error_deg"] - 0.8 * self.last_info["yaw_rate_deg_s"]
        return np.array([np.clip(a, -1, 1)], dtype=np.float32)
