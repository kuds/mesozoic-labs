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

    The target is measured in the deck's frame, from where the settled tip rests when the animal sits at
    the frame's origin. Each episode sets the animal down a random distance along y from that origin
    (``start_y_m``), so the settled tip starts that far to the side and the first error shows it. A fixed
    command schedule moves the tip the same way from every start, so without the knock described below it
    would hold a goal only from a band of starts at most twice the 5 mm hold tolerance wide, a fifth of the
    range. A start left only in the arm,
    such as a tip held off-centre by friction after an earlier pull, would not do: a full pull forgets it
    within half a second, so a fixed counter-pull and pull ends within about 2 mm of the same place from
    every such start.

    Partway through each episode, at a random time between 0.8 and 1.3 s (``knock_time_s``), a knock moves
    the animal to a new random place along y within the same ±25 mm (``knock_y_m``), drawn independently of
    the start. ``knock_y_m`` is where the animal ends up, not how far it moves: pin it equal to ``start_y_m``
    for an episode with no knock. The arm moves with the crown at once and keeps its shape, as when the
    animal was set down: an idealization of a knock that slides the whole animal, which would also flex a
    real arm. The knock shows only in the error and speed it causes, and it never asks the arm to reach
    farther than a start could. A fixed command schedule moves the tip the same way relative to the crown
    whatever the knock, so after it the tip ends where the new place puts it: such a schedule holds a goal
    only for knocks to a band of places at most twice the 5 mm hold tolerance wide, a fifth of the range,
    even one chosen from the first error. The knock also overrides the start, so a schedule that ignores
    the error entirely holds a goal from every start or from none. One read of the error after the knock
    is enough, though: doing nothing until 1.4 s, reading the error once and then playing the scripted
    controller's commands simulated from that state holds every knock, so the task needs feedback after
    the knock, not continuous feedback.
    """

    goal_key = "target_y_m"
    goal_limit = 0.03
    start_key = "start_y_m"
    start_limit = 0.025
    tension_n = 0.22
    # Success: mean |error| and mean |tip speed| over the final second.
    hold_tolerance_m = 0.005
    still_m_s = 0.0005
    # The knock, drawn after the goal and the start: where it leaves the animal, and when.
    disturbance_options = (("knock_y_m", -0.025, 0.025), ("knock_time_s", 0.8, 1.3))
    # The evaluator runs every goal and start under each of these knocks, all at the latest knock time, so they
    # land just after the 1.3 s observation. The places lie 15 mm apart, so a policy that reads nothing after
    # 1.3 s holds each goal and start under at most one of them: 30 of the 120 episodes, which doing nothing
    # already reaches. The knock shows in the speed as well as the error, so ignoring only the error is not
    # enough. A single read after the knock can hold all 120.
    evaluation_disturbances = tuple(
        {"knock_y_m": place, "knock_time_s": 1.3} for place in (-0.0225, -0.0075, 0.0075, 0.0225)
    )

    def __init__(self):
        super().__init__(task_model(), obs_size=9, decision_dt=0.1, duration=3.0)
        # Every episode starts from the same unloaded, gravity-settled arm, moved with the animal.
        mujoco.mj_step(self.model, self.data, nstep=round(0.5 / self.model.opt.timestep))
        self._state_type = mujoco.mjtState.mjSTATE_INTEGRATION
        self._settled = np.empty(mujoco.mj_stateSize(self.model, self._state_type))
        mujoco.mj_getState(self.model, self.data, self._settled, self._state_type)
        # mj_step leaves positions at the previous substep; measure the origin at the settled state itself.
        mujoco.mj_forward(self.model, self.data)
        self._tip = self.data.site("arm0_tip")
        self.origin = self._tip.xpos.copy()
        self.rest_lengths = self.data.ten_length.copy()
        self._crown = self.model.body("arm_crown").id
        self._crown_y = float(self.model.body_pos[self._crown, 1])
        self.recent_speeds: deque[float] = deque(maxlen=self.recent_errors.maxlen)

    def _reset_task(self):
        # Moving the crown carries the settled arm with it, and the flat deck holds the arm the same way
        # anywhere, so its motion relative to the crown does not depend on the start.
        self.model.body_pos[self._crown, 1] = self._crown_y + self.start
        mujoco.mj_setState(self.model, self.data, self._settled, self._state_type)
        mujoco.mj_forward(self.model, self.data)
        self.last_y_m = self._tip.xpos[1] - self.origin[1]
        self.recent_speeds.clear()

    def _advance(self):
        self.last_y_m = self._tip.xpos[1] - self.origin[1]
        a = self.action
        self.data.ctrl[:] = self.tension_n * np.array([max(0, a), max(0, -a), max(0, -a)])
        # The knock lands on the physics step nearest its time, counted from the episode's start.
        knock = round(self.disturbance["knock_time_s"] / self.model.opt.timestep) - (self.steps - 1) * self.substeps
        if not 0 <= knock < self.substeps:
            mujoco.mj_step(self.model, self.data, nstep=self.substeps)
            return
        if knock:
            mujoco.mj_step(self.model, self.data, nstep=knock)
        # Moving the crown carries the arm with it unchanged, as at the start.
        self.model.body_pos[self._crown, 1] = self._crown_y + self.disturbance["knock_y_m"]
        mujoco.mj_step(self.model, self.data, nstep=self.substeps - knock)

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
            "start_y_m": self.start,
            "tip_y_m": float(dy),
            "error_m": float(error),
            "hold_speed_m_s": float(np.mean(self.recent_speeds)) if self.recent_speeds else 0.0,
            "knock_y_m": self.disturbance["knock_y_m"],
            "knock_time_s": self.disturbance["knock_time_s"],
        }
        return obs, info, error

    def _reward(self, info):
        return 1 - abs(info["error_m"]) / self.goal_limit

    def _successful(self, info):
        return info["hold_error"] <= self.hold_tolerance_m and info["hold_speed_m_s"] <= self.still_m_s

    def scripted_action(self):
        # The tension that holds the tip at the target against the arm's stiffness (2.7 N/m), plus the breakaway
        # tension (the tip starts to slide near 0.04 N) in the direction the error asks for, faded out within
        # 4 mm of the target, plus proportional correction. The target is taken from the arm's own rest
        # position, which moves with the animal: the tip's offset from it, read from the observed line lengths
        # (within about 1 mm rms), plus the error. A breakaway that follows the error rather than the target
        # lets the controller pull back a tip that a knock has left beyond the target.
        error = self.last_info["error_m"]
        lengths = self.data.ten_length - self.rest_lengths
        target = error - 37 * (lengths[0] - (lengths[1] + lengths[2]) / 2)
        tension = 2.7 * target + 0.045 * np.clip(error / 0.004, -1, 1)
        a = tension / self.tension_n + 40 * error
        return np.array([np.clip(a, -1, 1)], dtype=np.float32)
