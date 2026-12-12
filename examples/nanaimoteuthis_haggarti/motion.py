"""Opt-in, decision-aligned swimmer measurements. Observe each applied force before any forward refresh."""

import json
from math import atan2, cos, degrees, pi, sin
from pathlib import Path

import mujoco
import numpy as np

from .physics import NET_WEIGHT_FRACTION
from .strokes import STROKE_PERIOD


def save_trace(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, allow_nan=False) + "\n", encoding="utf-8")


def physics_fault(data: mujoco.MjData, expected: float) -> str | None:
    """Use the same physical validity checks with and without a motion recorder."""
    if data.warning.number.any():
        return "physics_warning"
    if not np.isfinite(data.time) or abs(data.time - expected) > 1e-8:
        return "physics_time"
    if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
        return "nonfinite_state"
    if not (np.isfinite(data.actuator_force).all() and np.isfinite(data.ctrl).all()):
        return "nonfinite_actuation"
    return None


class MotionTrace:
    """One episode. Each noninitial row closes an interval and summarizes all its physics steps.

    Kinematics run on a private copy of the integrated pose. The solver's xmat and subtree_com
    still describe the previous step, and refreshing the live data could affect the controller.
    """

    def __init__(
        self,
        data: mujoco.MjData,
        task: str,
        decision_s: float,
        *,
        seed: int | None = None,
        target_speed_m_s: float | None = None,
        target_heading_deg: float | None = None,
    ):
        model = data.model
        self.dt = float(model.opt.timestep)
        self.decision_s = decision_s
        self.nsub = round(decision_s / self.dt)
        if self.nsub < 1 or abs(self.nsub * self.dt - decision_s) > 1e-10:
            raise ValueError("Each decision must span a whole number of physics steps")
        self.pose = mujoco.MjData(model)
        self.mantle = self.pose.body("mantle")
        joints = model.actuator_trnid[:, 0]
        self.indices = model.jnt_qposadr[joints]
        self.forces = np.zeros((self.nsub, model.nu))
        self.steps = 0
        self.invalid = False
        self.samples: list[dict] = []
        self.failures: list[dict] = []
        self.report: dict = {
            "schema": "swimmer-motion/v1",
            "task": task,
            "seed": seed,
            "mujoco_version": mujoco.__version__,
            "net_weight_fraction": NET_WEIGHT_FRACTION,
            "timestep_s": self.dt,
            "decision_s": decision_s,
            "target_speed_m_s": target_speed_m_s,
            "target_heading_deg": target_heading_deg,
            "joints": [model.joint(int(j)).name for j in joints],
            "torque_limits_Nm": model.actuator_forcerange.tolist(),
            "failures": self.failures,
            "samples": self.samples,
        }
        self._sample(data)

    def fail(self, reason: str, time_s: float, **details) -> None:
        """Keep the first occurrence of each failure, including simultaneous crossings."""
        if not any(event["reason"] == reason for event in self.failures):
            self.failures.append({"reason": reason, "time_s": time_s, **details})

    def after_step(self, data: mujoco.MjData) -> None:
        """Call once immediately after each AddedMass.step, never after a forward pass."""
        if self.invalid:
            return
        self.steps += 1
        expected = self.steps * self.dt
        reason = physics_fault(data, expected)
        if reason:
            details = {}
            if reason == "physics_warning":
                details["warnings"] = [mujoco.mjtWarning(int(i)).name for i in np.flatnonzero(data.warning.number)]
            self.fail(reason, expected, **details)
            # Keep the last valid pose even if MuJoCo resets the clock on the next step.
            self.invalid = True
            return
        self.forces[(self.steps - 1) % self.nsub] = data.actuator_force
        if self.steps % self.nsub == 0:
            self._sample(data)

    def _sample(self, data: mujoco.MjData) -> None:
        model = data.model
        self.pose.qpos[:] = data.qpos
        mujoco.mj_kinematics(model, self.pose)
        mujoco.mj_comPos(model, self.pose)
        rotation = self.mantle.xmat.reshape(3, 3)
        yaw = atan2(rotation[1, 0], rotation[0, 0])
        if not self.samples:
            self.origin = self.mantle.subtree_com.copy()
            self.axes = np.array([[cos(yaw), sin(yaw)], [-sin(yaw), cos(yaw)]])
        offset = self.mantle.subtree_com - self.origin
        forward, lateral = self.axes @ offset[:2]
        speed = (forward - self.samples[-1]["forward_m"]) / self.decision_s if self.samples else 0.0
        time_s = len(self.samples) * self.decision_s
        limits = model.actuator_forcerange
        saturated = model.actuator_forcelimited & (
            (self.forces <= limits[:, 0] + 1e-6) | (self.forces >= limits[:, 1] - 1e-6)
        )
        position = data.qpos[self.indices]
        self.samples.append(
            {
                "time_s": time_s,
                "phase_rad": 2 * pi * (time_s % STROKE_PERIOD) / STROKE_PERIOD,
                "forward_m": float(forward),
                "lateral_m": float(lateral),
                "vertical_m": float(offset[2]),
                "drift_m": float(np.hypot(*offset[:2])),
                "forward_speed_m_s": float(speed),
                "heading_deg": degrees(yaw),
                "pitch_deg": float(np.degrees(np.arcsin(np.clip(rotation[2, 0], -1, 1)))),
                "roll_deg": degrees(atan2(rotation[2, 1], rotation[2, 2])),
                "tilt_deg": float(np.degrees(np.arccos(np.clip(rotation[2, 2], -1, 1)))),
                "target_rad": data.ctrl.tolist() if self.steps else [0.0] * model.nu,
                "position_rad": position.tolist(),
                "left_minus_right_rad": (position[:2] - position[2:]).tolist(),
                "torque_Nm": self.forces[-1].tolist(),
                "peak_abs_torque_Nm": np.abs(self.forces).max(axis=0).tolist(),
                "saturation_fraction": saturated.mean(axis=0).tolist(),
                "any_limit_fraction": float(saturated.any(axis=1).mean()),
            }
        )
