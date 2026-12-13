"""Standalone station keeping for the submerged swimmer, following the marine training plan §4.7."""

from collections.abc import Callable
from math import cos, pi, radians, sin

import gymnasium as gym
import mujoco
import numpy as np

from environments.shared.heading_observation import projected_gravity, world_to_heading
from examples.nanaimoteuthis_haggarti.motion import MotionTrace, physics_fault
from examples.nanaimoteuthis_haggarti.physics import AddedMass, load_swimmer
from examples.nanaimoteuthis_haggarti.strokes import STROKE_PERIOD

DECISION_S = 0.1
DEPTH_M = 0.5
TILT_DEG = 15.0
DRIFT_M = 5.0


def _phase(step: int) -> float:
    return 2 * pi * (step * DECISION_S) / STROKE_PERIOD


def fin_targets(action, step: int) -> np.ndarray:
    """Four independent signed amplitudes, held at the current phase for one decision."""
    values = np.asarray(action, dtype=np.float64)
    if values.shape != (4,) or not np.isfinite(values).all() or np.any(np.abs(values) > 1):
        raise ValueError("Expected four finite fin amplitudes within [-1, 1]")
    phase = _phase(step)
    return 1.25 * values * [0.76, -0.67, 0.76, -0.67] * [sin(phase), cos(phase), sin(phase), cos(phase)]


def _start(data: mujoco.MjData, seed: int) -> None:
    """Match the frozen hold study's draw order so its judge can replay these starts."""
    rng = np.random.default_rng(seed)
    hard = 8001 <= seed <= 8999
    angle, hinge, v, w = (6, 0.06, 0.02, 0.01) if hard else (3, 0.04, 0.005, 0.005)
    roll = radians(rng.uniform(-angle, angle)) / 2
    pitch = -radians(rng.uniform(-angle, angle)) / 2
    yaw = radians(rng.uniform(-180, 180)) / 2
    qx = np.array([cos(roll), sin(roll), 0, 0])
    qy = np.array([cos(pitch), 0, sin(pitch), 0])
    qz = np.array([cos(yaw), 0, 0, sin(yaw)])
    temp = np.empty(4)
    mujoco.mju_mulQuat(temp, qz, qy)
    mujoco.mju_mulQuat(data.qpos[3:7], temp, qx)
    data.qpos[7:] += rng.uniform(-hinge, hinge, 52)
    data.qvel[:3] = rng.uniform(-v, v, 3)
    data.qvel[3:6] = rng.uniform(-w, w, 3)


class FinHoldEnv(gym.Env):
    """Hold the spawn position for 120 s. A recovered excursion still fails the episode.

    Only a severe departure or physics fault ends a trial early. The reward continues
    to encourage recovery after a smaller excursion. No heading command is imposed.
    """

    metadata = {"render_modes": []}
    decision_dt = DECISION_S
    max_steps = 1200

    def __init__(
        self,
        *,
        timestep_s: float = 0.004,
        on_episode: Callable[[dict], None] | None = None,
        record_forces: bool = False,
    ):
        if timestep_s not in (0.004, 0.001):
            raise ValueError("Use the 4 ms operating timestep or the 1 ms reference")
        if record_forces and on_episode is None:
            raise ValueError("Force recording requires an episode recorder")
        self.record_forces = record_forces
        self.model = load_swimmer()
        self.model.opt.timestep = timestep_s
        self.solver = AddedMass(self.model, record_forces=record_forces)
        self.substeps = round(DECISION_S / timestep_s)
        self.data = mujoco.MjData(self.model)
        self.mantle = self.data.body("mantle")
        self.action_space = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (124,), np.float32)
        self.on_episode = on_episode
        self.motion: MotionTrace | None = None
        self._active = False

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._active = False
        if options:
            raise ValueError("Choose the hold start with reset(seed=...)")
        # On automatic SB3 resets, draw a replayable start from the seeded Gymnasium stream.
        self.seed_used = int(seed) if seed is not None else int(self.np_random.integers(2**32))
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        _start(self.data, self.seed_used)
        self.solver.forward(self.data)
        self.origin = self.mantle.subtree_com.copy()
        self.steps = 0
        self.motion = None
        if self.on_episode is not None:
            self.motion = MotionTrace(
                self.data,
                "hold",
                DECISION_S,
                seed=self.seed_used,
                target_speed_m_s=0.0,
                record_forces=self.record_forces,
            )
            self.motion.report.update(controller="hold policy", actions=[])
        self.first_failure: str | None = None
        self.first_failure_s: float | None = None
        self.peak_vertical = self.peak_tilt = self.peak_drift = 0.0
        self.last_obs = self._observation()
        self.last_info = self._measure()
        self._active = True
        return self.last_obs.copy(), self.last_info.copy()

    def _observation(self):
        data = self.data
        rotation = self.mantle.xmat.reshape(3, 3)
        heading = world_to_heading(rotation)
        offset = heading @ (self.mantle.subtree_com - self.origin)
        # The accelerometer at the mantle origin reports specific force in local axes.
        acceleration = rotation @ data.sensor("mantle_accel").data + self.model.opt.gravity
        phase = _phase(self.steps)
        return np.concatenate(
            (
                data.qpos[7:],
                data.qvel[6:],
                projected_gravity(rotation),
                data.sensor("mantle_gyro").data,
                heading @ data.qvel[:3],
                heading @ acceleration,
                [sin(phase), cos(phase), offset[2], offset[0], offset[1]],
                np.zeros(3),  # planar command, always zero in Hold
            )
        ).astype(np.float32)

    def _fail(self, reason, time_s, **details):
        if self.first_failure is None:
            self.first_failure, self.first_failure_s = reason, time_s
        if self.motion is not None:
            self.motion.fail(reason, time_s, **details)

    def _measure(self):
        dx, dy, dz = self.mantle.subtree_com - self.origin
        drift = float(np.hypot(dx, dy))
        tilt = float(np.degrees(np.arccos(np.clip(self.mantle.xmat[8], -1, 1))))
        self.peak_vertical = max(self.peak_vertical, abs(float(dz)))
        self.peak_tilt = max(self.peak_tilt, tilt)
        self.peak_drift = max(self.peak_drift, drift)
        t = self.steps * DECISION_S
        if abs(dz) > DEPTH_M:
            self._fail("depth", t, vertical_m=float(dz))
        if tilt > TILT_DEG:
            self._fail("tilt", t, tilt_deg=tilt)
        if drift > DRIFT_M:
            self._fail("drift", t, drift_m=drift)
        return {
            "seed": self.seed_used,
            "vertical_m": float(dz),
            "tilt_deg": tilt,
            "drift_m": drift,
            "peak_vertical_m": self.peak_vertical,
            "peak_tilt_deg": self.peak_tilt,
            "peak_drift_m": self.peak_drift,
            "within_limits": bool(abs(dz) <= DEPTH_M and tilt <= TILT_DEG and drift <= DRIFT_M),
            "first_failure": self.first_failure,
            "first_failure_s": self.first_failure_s,
            "physics_failure": False,
            "is_success": self.steps == self.max_steps and self.first_failure is None,
        }

    def _advance(self):
        dt = self.model.opt.timestep
        for i in range(self.substeps):
            self.solver.step(self.data)
            expected = (self.steps * self.substeps + i + 1) * dt
            if self.motion is not None:
                self.motion.after_step(self.data, self.solver)
                if self.motion.invalid:
                    return self.motion.failures[-1]["reason"], expected
            else:
                fault = physics_fault(self.data, expected)
                if fault:
                    return fault, expected
        self.solver.forward(self.data)
        end = (self.steps + 1) * DECISION_S
        return physics_fault(self.data, end), end

    def step(self, action):
        if not self._active:
            raise gym.error.ResetNeeded("Call reset() before starting a hold episode")
        self.data.ctrl[:] = fin_targets(action, self.steps)
        if self.motion is not None:
            self.motion.report["actions"].append(np.asarray(action, dtype=float).tolist())
        fault, time_s = self._advance()
        self.steps += 1
        if not fault:
            obs = self._observation()
            if not np.isfinite(obs).all():
                fault = "nonfinite_observation"
        if fault:
            self._fail(fault, time_s)
            info = dict(
                self.last_info,
                physics_failure=True,
                within_limits=False,
                is_success=False,
                first_failure=self.first_failure,
                first_failure_s=self.first_failure_s,
            )
            terms = dict(depth=0.0, tilt=0.0, drift=0.0, within_limits=0.0, termination=-10.0)
            terminated = True
        else:
            self.last_obs = obs
            info = self._measure()
            self.last_info = info
            z, tilt, drift = abs(info["vertical_m"]), info["tilt_deg"], info["drift_m"]
            terminated = z > 2 or tilt > 60
            # Each term falls to half its maximum at half of the corresponding hold limit.
            terms = dict(
                depth=0.45 / (1 + (2 * z / DEPTH_M) ** 2),
                tilt=0.30 / (1 + (2 * tilt / TILT_DEG) ** 2),
                drift=0.15 / (1 + (2 * drift / DRIFT_M) ** 2),
                within_limits=0.1 * info["within_limits"],
                termination=-5.0 * terminated,
            )
        # Keep the original order of floating-point additions, including on Python 3.12+.
        reward = terms["depth"] + terms["tilt"] + terms["drift"] + terms["within_limits"] + terms["termination"]
        info["reward_terms"] = terms
        truncated = not terminated and self.steps == self.max_steps
        self._active = not (terminated or truncated)
        if not self._active and self.motion is not None and self.on_episode is not None:
            self.motion.report.update(passed=info["is_success"], terminated=terminated, truncated=truncated)
            self.on_episode(self.motion.report)
        return self.last_obs.copy(), reward, terminated, truncated, info.copy()
