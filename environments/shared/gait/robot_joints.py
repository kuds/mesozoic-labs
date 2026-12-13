"""Read hinge travel, modeled passive motion and joint-stop reactions at physics frequency.

A capture belongs to one episode. It keeps one control step of samples and
reduces it before collecting another. Only these reductions and the reset's
joint parameters survive an automatic reset. The physical link's deflection
cannot be inferred from a rigid body's spring coordinate.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .body_telemetry import joint_stop_totals

_TRAVEL = ("min_lower_travel_deg", "min_upper_travel_deg", "min_travel_deg")
_SPRING = ("peak_spring_deflection_deg", "peak_spring_nm")
_STOPS = ("peak_stop_nm", "stop_impulse_nms", "stop_dwell_ms", "stop_strikes")


class JointCapture:
    """Sample after mj_step. Finish with rows(settle_steps) at episode end."""

    def __init__(self, env: Any):
        import mujoco

        model = env.model
        # These robots have no tendons whose forces could be mixed into qfrc_spring or qfrc_damper.
        if model.ntendon or model.opt.integrator == mujoco.mjtIntegrator.mjINT_RK4:
            raise ValueError("Hinge telemetry needs single-stage integration and no tendon loads")
        disabled = mujoco.mjtDisableBit
        if model.opt.disableflags & (
            disabled.mjDSBL_SPRING | disabled.mjDSBL_DAMPER | disabled.mjDSBL_LIMIT | disabled.mjDSBL_CONSTRAINT
        ):
            raise ValueError("Hinge telemetry needs active passive forces and joint limits")
        self._limit_type = int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)
        self._dt = float(model.opt.timestep)
        ids = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
        self._names = tuple(model.joint(int(i)).name for i in ids)
        if not all(self._names) or len(set(self._names)) != len(ids):
            raise ValueError("Hinge telemetry needs uniquely named joints")
        n = len(ids)
        self._column = np.full(model.njnt, -1, dtype=int)
        self._column[ids] = np.arange(n)
        self._qpos = model.jnt_qposadr[ids]
        self._dof = model.jnt_dofadr[ids]
        self._limited = model.jnt_limited[ids]
        self._range = model.jnt_range[ids]
        self._middle = self._range.mean(axis=1)
        self._stiffness = model.jnt_stiffness[ids]
        self._rest = model.qpos_spring[self._qpos]
        self._damping = model.dof_damping[self._dof]
        if not all(np.isfinite(x).all() for x in (self._range, self._stiffness, self._rest, self._damping)):
            raise ValueError("Hinge telemetry needs finite joint properties")
        self._samples = np.empty((4, env.frame_skip, n))
        self._previous = np.zeros(n)
        self._used = 0
        self._counts: list[int] = []
        self._steps: list[dict[str, np.ndarray]] = []

    def sample(self, env: Any) -> None:
        """Read only. Do not run another forward pass or change the solver's state."""
        data = env.data
        q, spring, damper, stop = self._samples[:, self._used]
        # MuJoCo's single-stage integrators advance each hinge by dt * v_new.
        # Undo that update to match the force evaluation, including the very first one.
        q[:] = data.qpos[self._qpos] - self._dt * data.qvel[self._dof]
        spring[:] = data.qfrc_spring[self._dof]
        damper[:] = data.qfrc_damper[self._dof]
        stop.fill(0)
        if data.nl:
            # qfrc_constraint also includes floor contacts and friction. Use only
            # joint-limit rows, after equalities and friction in the constraint array.
            first = data.ne + data.nf
            for row in range(first, first + data.nl):
                if data.efc_type[row] == self._limit_type:
                    i = self._column[data.efc_id[row]]
                    if i >= 0:
                        stop[i] = data.efc_force[row] * (1 if q[i] <= self._middle[i] else -1)
        self._used += 1
        if self._used == self._samples.shape[1]:
            self._reduce_step()

    def _reduce_step(self) -> None:
        if not np.isfinite(self._samples[:, : self._used]).all():
            raise ValueError("Nonfinite hinge measurements")
        q, spring, damper, stop = self._samples[:, : self._used]
        low = np.rad2deg(q.min(axis=0) - self._range[:, 0])
        high = np.rad2deg(self._range[:, 1] - q.max(axis=0))
        self._steps.append(
            {
                "min_lower_travel_deg": low,
                "min_upper_travel_deg": high,
                "min_travel_deg": np.minimum(low, high),
                "peak_spring_deflection_deg": np.rad2deg(np.abs(q - self._rest).max(axis=0)),
                "peak_spring_nm": np.abs(spring).max(axis=0),
                "peak_damping_nm": np.abs(damper).max(axis=0),
                **joint_stop_totals(stop, self._previous, self._dt),
            }
        )
        self._previous[:] = stop[-1]
        self._counts.append(self._used)
        self._used = 0

    def rows(self, settle_steps: int) -> list[dict[str, Any]]:
        """One row per hinge. Travel is negative past a stop. All peaks are absolute."""
        if self._used:
            self._reduce_step()
        rows: list[dict[str, Any]] = [
            {
                "joint": name,
                "sample_dt_s": self._dt,
                "limited": bool(self._limited[i]),
                "stiffness_nm_per_rad": float(self._stiffness[i]),
                "damping_nm_s_per_rad": float(self._damping[i]),
                "spring_rest_deg": float(np.rad2deg(self._rest[i])) if self._stiffness[i] else None,
                "link_flex_deg": None,
            }
            for i, name in enumerate(self._names)
        ]
        split = max(0, settle_steps)
        for prefix, window in (("", slice(None)), ("startup_", slice(split)), ("settled_", slice(split, None))):
            steps = self._steps[window]
            samples = sum(self._counts[window])
            for row in rows:
                row[prefix + "duration_s"] = samples * self._dt if samples else None
            for key in (*_TRAVEL, *_SPRING, "peak_damping_nm", *_STOPS):
                if not steps:
                    for row in rows:
                        row[prefix + key] = None
                    continue
                data = np.asarray([step[key] for step in steps])
                if key in _TRAVEL:
                    values = data.min(axis=0)
                elif key.startswith("peak_"):
                    values = data.max(axis=0)
                else:
                    values = data.sum(axis=0)
                for i, row in enumerate(rows):
                    available = (
                        (key not in _TRAVEL + _STOPS or self._limited[i])
                        and (key not in _SPRING or self._stiffness[i])
                        and np.isfinite(values[i])
                    )
                    row[prefix + key] = values[i].item() if available else None
        return rows
