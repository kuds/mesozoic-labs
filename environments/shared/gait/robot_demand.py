"""Reconstruct position-servo demand on the evaluation trace's physics clock.

The substep hook sees the applied FIFO output and the live guide gains. In
the supported integrators actuator_length, actuator_velocity and
actuator_force describe the same forward pass. Reading the already
integrated qpos here or looking up the gain after step() would shift the
estimate. No environment state is read during reduction.

Action statistics describe the action *entering* the environment at the
control rate. A value at a bound does not reveal clipping inside a policy.
Target clipping is MuJoCo's ctrlrange clamp after guide, filtering, scaling
and delay. Neither statistic reconstructs clipping internal to a guide.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from .balance_telemetry import actuator_force_fraction, actuator_force_limits
from .robot_health import drive_names


def _foot_context(trace: Any, label: str | None, at: int) -> dict[str, Any]:
    """Simultaneous limb contacts at maximum absolute target error, if measured."""
    labels = getattr(trace, "labels", ())
    if label is None or label not in labels:
        return {}
    foot = labels.index(label)
    values: dict[str, Any] = {"tracking_peak_foot": label}
    for name, key in (("leg_floor_substep", "tracking_peak_load_n"), ("leg_slip_speed", "tracking_peak_slip_mps")):
        readings = getattr(trace, name, None)
        if readings is not None:
            value = float(readings[:, :, foot].flat[at])
            values[key] = value if math.isfinite(value) else None
    return values


class DemandCapture:
    """One episode of direct, unit-gear hinge servo inputs for a SubstepContactRecorder."""

    def __init__(self, env: Any, *, limbs: Mapping[str, str] | None = None):
        import mujoco

        model = env.model
        self._limbs = dict(limbs or {})
        self._names = tuple(model.actuator(i).name for i in range(model.nu))
        self._samples: list[np.ndarray] = []
        self._actions: list[np.ndarray] = []
        self._supported = False
        try:
            drive_names(model)
        except ValueError:
            return
        if (
            model.opt.integrator == mujoco.mjtIntegrator.mjINT_RK4
            or model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_ACTUATION
            or model.opt.disableactuator
            or np.any(model.actuator_dyntype != mujoco.mjtDyn.mjDYN_NONE)
            or np.any(model.actuator_gaintype != mujoco.mjtGain.mjGAIN_FIXED)
            or np.any(model.actuator_biastype != mujoco.mjtBias.mjBIAS_AFFINE)
            or np.any(model.actuator_delay)
            or np.any(model.actuator_plugin >= 0)
        ):
            return
        self._dt = float(model.opt.timestep)
        self._delay = int(env.actuation_delay_steps or 0)
        self._limits = actuator_force_limits(model)
        self._ranges = model.actuator_ctrlrange.copy()
        self._clamp = model.actuator_ctrllimited.copy()
        if model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CLAMPCTRL:
            self._clamp[:] = False
        home = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home"))
        self._preload = None
        if home >= 0:
            address = model.jnt_qposadr[model.actuator_trnid[:, 0]]
            self._preload = model.key_ctrl[home] - model.key_qpos[home, address]
        self._supported = True

    def sample(self, env: Any) -> None:
        """Copy the additional channels only. The recorder already copies force and velocity."""
        if self._supported:
            model, data = env.model, env.data
            self._samples.append(
                np.concatenate(
                    (
                        data.ctrl,
                        data.actuator_length,
                        model.actuator_gainprm[:, 0],
                        model.actuator_biasprm[:, :3].ravel(),
                    )
                )
            )

    def end_step(self, action: Any) -> None:
        """Keep the input before the recorder clips its own action column."""
        if self._supported:
            self._actions.append(
                np.full(len(self._names), np.nan) if action is None else np.array(action, dtype=float).ravel()
            )

    def rows(self, trace: Any) -> list[dict[str, Any]]:
        """One row per actuator. Suppress reconstructed values on any disagreement with MuJoCo."""
        n = len(self._names)
        rows: list[dict[str, Any]] = [
            {
                "actuator": name,
                "demand_coverage": "unavailable" if self._supported else "unsupported",
                "demand_peak_nm": None,
                "demand_peak_fraction": None,
                "simulation_headroom": None,
                "action_clipped_fraction": None,
                "action_bound_fraction": None,
            }
            for name in self._names
        ]
        velocity = getattr(trace, "actuator_velocity_substep", None)
        delivered = getattr(trace, "actuator_force_substep", None)
        count = len(self._samples)
        if (
            not count
            or velocity is None
            or delivered is None
            or velocity.shape != delivered.shape
            or velocity.ndim != 3
            or velocity.shape[2] != n
            or velocity.shape[0] * velocity.shape[1] != count
        ):
            return rows

        actions = np.asarray(self._actions)
        speed = velocity.reshape(count, n)
        force = delivered.reshape(count, n)
        samples = np.asarray(self._samples)
        raw, position, gain = np.split(samples[:, : 3 * n], 3, axis=1)
        offset, length_bias, speed_bias = samples[:, 3 * n :].reshape(count, n, 3).transpose(2, 0, 1)
        low, high = self._ranges.T
        target = np.where(self._clamp, np.clip(raw, low, high), raw)
        error = target - position
        # Match mj_fwdActuation's fixed gain, affine bias and final signed force clamp.
        demand = gain * target + (offset + length_bias * position + speed_bias * speed)
        limits = self._limits
        bounded = np.isfinite(limits).all(axis=1)
        clamped = np.where(bounded, np.clip(demand, limits[:, 0], limits[:, 1]), demand)
        fraction = actuator_force_fraction(demand, limits)
        for i, row in enumerate(rows):
            if actions.shape == (velocity.shape[0], n) and np.isfinite(actions[:, i]).all():
                magnitude = np.abs(actions[:, i])
                row["action_clipped_fraction"] = float(np.mean(magnitude > 1))
                row["action_bound_fraction"] = float(np.mean(magnitude >= 1))
            if not np.isfinite(demand[:, i]).all() or not np.isfinite(force[:, i]).all():
                continue
            if np.any(gain[:, i] <= 0) or np.any(length_bias[:, i] != -gain[:, i]):
                row["demand_coverage"] = "unsupported"
                continue
            row["law_max_error_nm"] = float(np.max(np.abs(force[:, i] - clamped[:, i])))
            if not np.allclose(force[:, i], clamped[:, i], rtol=1e-9, atol=1e-9):
                row["demand_coverage"] = "law_mismatch"
                continue
            peak = int(np.argmax(np.abs(demand[:, i])))
            tracking = int(np.argmax(np.abs(error[:, i])))
            row.update(
                demand_coverage="verified",
                demand_peak_nm=abs(float(demand[peak, i])),
                demand_peak_signed_nm=float(demand[peak, i]),
                demand_peak_time_s=peak * self._dt,
                demand_peak_target_rad=float(target[peak, i]),
                demand_peak_position_rad=float(position[peak, i]),
                demand_peak_velocity_rad_s=float(speed[peak, i]),
                demand_peak_gain_nm_rad=float(gain[peak, i]),
                demand_peak_damping_nms_rad=-float(speed_bias[peak, i]),
                demand_peak_delivered_nm=float(force[peak, i]),
                target_clipped_fraction=float(np.mean(raw[:, i] != target[:, i])),
                target_bound_fraction=(
                    float(np.mean((target[:, i] == low[i]) | (target[:, i] == high[i]))) if self._clamp[i] else None
                ),
                delay_steps=self._delay,
                home_preload_rad=float(self._preload[i]) if self._preload is not None else None,
                tracking_peak_error_rad=abs(float(error[tracking, i])),
                tracking_peak_time_s=tracking * self._dt,
                tracking_rms_error_rad=float(np.sqrt(np.mean(error[:, i] ** 2))),
                **_foot_context(trace, self._limbs.get(self._names[i]), tracking),
            )
            if np.isfinite(fraction[:, i]).all():
                # The largest fraction can occur on the weaker side of an asymmetric drive.
                row["demand_peak_fraction"] = float(np.max(fraction[:, i]))
                row["simulation_headroom"] = 1.0 - row["demand_peak_fraction"]
                row["demand_clipped_ms"] = float(np.count_nonzero(demand[:, i] != clamped[:, i]) * self._dt * 1000)
        return rows
