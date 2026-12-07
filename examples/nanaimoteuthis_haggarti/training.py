"""Heading control through differential feathering of a prescribed fin stroke."""

from collections import deque
from math import atan2, cos, degrees, pi, radians, sin

import mujoco
import numpy as np

from examples.shared.marine_task import MarinePilotEnv

from .strokes import STROKE_PERIOD, set_fin_controls
from .validate import MODEL_PATH


class FinHeadingEnv(MarinePilotEnv):
    """Swim forward from a random bearing and hold a small target bearing in still water against an unseen push.

    Each episode starts at rest on a bearing drawn within ±8 degrees, and the target bearing, also within
    ±8 degrees, is in the same fixed frame, so the turn of up to 16 degrees shows only in the observed
    heading error. Still water has no preferred direction, so commands that ignore that error make the
    same turn from every start; they hold the goal only from starts within the 1 degree tolerance of the
    one they were timed for, at most an eighth of the range.

    Partway through the episode a yaw couple about the vertical acts on the mantle for one second: up to
    450 N m either way, starting between 4 and 8.5 s, both drawn at reset. It stands for an assumed brief
    sideways load, such as an eddy or a bump against the arm crown (about 110-150 N acting 3-4 m behind
    the centre of mass), and is about 1.3 times the fins' full steering moment (a constant couple of about
    350 N m turns the gliding animal as fast as a full action, about 1.8 degrees/s). Uncorrected, it shifts
    the bearing by 5.2-6.6 degrees per 1000 N m s, up to about 3 degrees, after a peak up to about 25% larger.
    The observation does not include it, so commands fixed at reset to reach the goal undisturbed, even
    ones chosen for the first error, miss the 1 degree tolerance whenever the couple shifts the bearing by
    more than that; commands aimed off the goal hold only the couples whose shift brings them back within
    it. When the couple lands during a hold or a small turn, the scripted feedback controller is back within
    0.25 degrees of its undisturbed course within about 2.1-2.4 s of the onset; one that lands during a large
    turn, with the fins already at full action, keeps it off that course for up to about 7 s, and it still
    holds the goal. One
    more reading after the couple is enough, though: a policy that reads the heading and yaw rate once
    more at about 8.6 to 9 s, infers the couple and then plays commands simulated from that estimate held
    nearly every episode tested, so the task needs feedback after the push, not continuous feedback.

    The action shrinks the inside fin's pitch command, as the scripted turns do. About a third of that yaw
    authority comes from MuJoCo's velocity-dependent added-mass force on the fins; the engine omits the
    matching acceleration term. Holding a full action for 12 s turns this model about 20 degrees, and about
    13 degrees once the omitted term is added. The scripted controller can turn about 19 degrees and stop
    within the episode, so the largest turn against the strongest couple, about 19 degrees in all, sits
    near the edge of reach.
    """

    goal_key = "target_heading_deg"
    goal_limit = 8.0
    start_key = "start_heading_deg"
    start_limit = 8.0
    # Success: mean |error| and mean |yaw rate| over the final second, at least 1 m forward along the
    # starting bearing and at most 0.4 m of depth change.
    hold_tolerance_deg = 1.0
    still_deg_s = 0.5
    # The yaw couple's signed size and onset, drawn after the goal and the start. It lasts one second, so the
    # latest ends 1.5 s before the scored final second.
    disturbance_options = (("yaw_torque_N_m", -450.0, 450.0), ("torque_onset_s", 4.0, 8.5))
    torque_duration_s = 1.0
    # The evaluator runs every goal and start under the strongest couple each way, both at the latest onset.
    # Under the same actions the two leave the final-second bearing about 5.5 degrees apart, more than twice
    # the tolerance, and nothing observed before 8.5 s tells them apart, so a policy that reads nothing after
    # 8.5 s (in particular, one that ignores observations after reset) holds at most one of each pair: half
    # the evaluation.
    evaluation_disturbances = (
        {"yaw_torque_N_m": 450.0, "torque_onset_s": 8.5},
        {"yaw_torque_N_m": -450.0, "torque_onset_s": 8.5},
    )

    def __init__(self):
        super().__init__(mujoco.MjModel.from_xml_path(str(MODEL_PATH)), obs_size=9, decision_dt=0.20, duration=12.0)
        self._mantle = self.data.body("mantle")
        self.recent_rates: deque[float] = deque(maxlen=self.recent_errors.maxlen)

    def _heading(self):
        forward = self._mantle.xmat.reshape(3, 3)[:, 0]
        return degrees(atan2(forward[1], forward[0]))

    def _reset_task(self):
        # Still water is the same in every direction, so turning the resting animal about the vertical
        # through its root changes only its bearing.
        bearing = radians(self.start)
        turn = np.array([cos(bearing / 2), 0, 0, sin(bearing / 2)])
        mujoco.mju_mulQuat(self.data.qpos[3:7], turn, self.data.qpos[3:7].copy())
        mujoco.mj_forward(self.model, self.data)
        self.origin = self._mantle.subtree_com.copy()
        self.start_axes = np.array([[cos(bearing), sin(bearing)], [-sin(bearing), cos(bearing)]])
        self.previous_forward = 0.0
        self.previous_heading = self._heading()
        self.peak_vertical = 0.0
        self.recent_rates.clear()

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
            mujoco.mj_step(self.model, self.data)

    def _measure(self):
        forward, lateral, vertical = self._displacement()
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
        # These gains hold the 16 degree turn against the strongest couple, at any onset, within about 0.1
        # degrees and turning under 0.3 deg/s. error / 2 - rate / 4 released the turn about 3 degrees early and
        # closed the rest slowly: it ended that turn still turning 0.5 deg/s, and error / 6 - rate / 10 was
        # 1.4 degrees short of a plain 16 degree turn.
        a = 3 * self.last_info["error_deg"] - 0.75 * self.last_info["yaw_rate_deg_s"]
        return np.array([np.clip(a, -1, 1)], dtype=np.float32)
