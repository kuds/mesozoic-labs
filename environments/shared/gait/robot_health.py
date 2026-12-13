"""Report delivered joint torque on the robot's physics clock.

The evaluation trace and the bounded rollout buffer use the same reducer.
Times are offsets from episode start (the first physics sample is at zero),
even for the settled window. Each window counts its own runs of samples at
or above the shared fraction of the active, direction-specific force cap.
Empty windows and unavailable measurements read None.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .balance_telemetry import FORCE_LIMIT_FRACTION, actuator_force_fraction, actuator_force_limits


def drive_names(model: Any) -> tuple[str, ...]:
    """Require a direct unit-gear hinge transmission before using N·m and rad/s."""
    import mujoco

    names = []
    for index in range(model.nu):
        joint = int(model.actuator_trnid[index, 0])
        name = model.actuator(index).name
        if (
            model.actuator_trntype[index] != mujoco.mjtTrn.mjTRN_JOINT
            or joint < 0
            or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE
            or model.actuator_gear[index, 0] != 1
            or model.jnt_actfrclimited[joint]
        ):
            raise ValueError(f"Cannot infer delivered joint torque for actuator {name!r}")
        names.append(name)
    if not names or not all(names) or len(set(names)) != len(names):
        raise ValueError("Robot health reporting needs uniquely named drives")
    return tuple(names)


def _finite(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


class _Window:
    """Accumulate complete blocks without splitting near-limit events at block boundaries."""

    def __init__(self, limits: np.ndarray, dt: float, start: int = 0):
        self.limits = limits
        self.dt = dt
        self.start = start
        self.samples = self.union = 0
        n = len(limits)
        self.peak = np.full(n, -1.0)
        self.peak_at = np.zeros(n, dtype=int)
        self.speed = np.full(n, np.nan)
        self.squares = np.zeros(n)
        self.work = np.zeros(n)
        # Consecutive prefix sums, starting just before the first physics step.
        # A worker retains at most five seconds, regardless of episode length.
        self._prefix = np.zeros((1, n))
        self._windows = {
            seconds: round(seconds / dt) for seconds in (1, 5) if math.isclose(round(seconds / dt) * dt, seconds)
        }
        self._max_mean_square = np.full((2, n), np.nan)
        self.fraction = np.zeros(n)
        self.total = np.zeros(n, dtype=int)
        self.first = np.full(n, -1, dtype=int)
        self.events = np.zeros(n, dtype=int)
        self.longest = np.zeros(n, dtype=int)
        self.trailing = np.zeros(n, dtype=int)

    def _exposure(self, force: np.ndarray, velocity: np.ndarray | None) -> None:
        """Integrate torque squared and signed mechanical work on synchronized samples."""
        if velocity is None:
            self.work.fill(np.nan)
        else:
            self.work += np.einsum("ij,ij->j", force, velocity) * self.dt
        running = np.cumsum(np.square(force, dtype=np.float64), axis=0)
        running += self.squares
        self.squares[:] = running[-1]
        sums = np.concatenate((self._prefix, running))
        for i, seconds in enumerate((1, 5)):
            width = self._windows.get(seconds)
            if width is None or len(sums) <= width:
                continue
            # Evaluate windows ending in this block only. Never pad an early fall.
            start = max(width, len(self._prefix))
            energy = sums[start:] - sums[start - width : len(sums) - width]
            self._max_mean_square[i] = np.fmax(self._max_mean_square[i], energy.max(axis=0) / width)
        keep = max(self._windows.values(), default=1)
        self._prefix = sums[-keep:].copy()

    def add(self, force: np.ndarray, velocity: np.ndarray | None) -> None:
        if not len(force):
            return
        offset = self.start + self.samples
        absolute = np.abs(force)
        at = absolute.argmax(axis=0)
        peak = absolute[at, np.arange(len(self.limits))]
        changed = np.flatnonzero(peak > self.peak)
        self.peak[changed] = peak[changed]
        self.peak_at[changed] = offset + at[changed]
        if velocity is not None:
            self.speed[changed] = np.abs(velocity[at[changed], changed])
        self._exposure(force, velocity)
        fraction = actuator_force_fraction(force, self.limits)
        np.maximum(self.fraction, fraction.max(axis=0), out=self.fraction)
        hit = fraction >= FORCE_LIMIT_FRACTION
        self.union += int(hit.any(axis=1).sum())
        self.total += hit.sum(axis=0)
        for i in np.flatnonzero(hit.any(axis=0)):
            changes = np.diff(hit[:, i].astype(np.int8), prepend=0, append=0)
            starts, ends = np.flatnonzero(changes > 0), np.flatnonzero(changes < 0)
            if self.first[i] < 0:
                self.first[i] = offset + starts[0]
            lengths = ends - starts
            self.events[i] += len(starts)
            if starts[0] == 0 and self.trailing[i]:
                lengths[0] += self.trailing[i]
                self.events[i] -= 1
            self.longest[i] = max(self.longest[i], lengths.max())
            self.trailing[i] = lengths[-1]
        self.trailing[~hit[-1]] = 0
        self.samples += len(force)

    def metrics(self, i: int) -> dict[str, Any]:
        measured = self.samples > 0 and math.isfinite(self.squares[i])
        bounded = measured and math.isfinite(self.fraction[i])
        union_available = self.samples > 0 and np.isfinite(self.fraction).any() and np.isfinite(self.squares).all()
        ms = self.dt * 1000.0
        return {
            "duration_s": self.samples * self.dt if measured else None,
            "peak_nm": float(self.peak[i]) if measured else None,
            "peak_time_s": int(self.peak_at[i]) * self.dt if measured else None,
            "speed_at_peak_rad_s": _finite(self.speed[i]) if measured else None,
            "rms_nm": math.sqrt(self.squares[i] / self.samples) if measured else None,
            "torque_squared_n2m2s": float(self.squares[i]) * self.dt if measured else None,
            "work_j": _finite(self.work[i]) if measured else None,
            "rolling_1s_rms_nm": _finite(math.sqrt(self._max_mean_square[0, i])) if measured else None,
            "rolling_5s_rms_nm": _finite(math.sqrt(self._max_mean_square[1, i])) if measured else None,
            "peak_fraction": float(self.fraction[i]) if bounded else None,
            "near_limit_ms": int(self.total[i]) * ms if bounded else None,
            "longest_near_limit_ms": int(self.longest[i]) * ms if bounded else None,
            "first_near_limit_s": int(self.first[i]) * self.dt if bounded and self.first[i] >= 0 else None,
            "near_limit_events": int(self.events[i]) if bounded else None,
            "any_near_limit_ms": self.union * ms if union_available else None,
        }

    def rows(self, names: tuple[str, ...]) -> list[dict[str, Any]]:
        return [
            {
                "actuator": name,
                "effective_lower_nm": _finite(self.limits[i, 0]),
                "effective_upper_nm": _finite(self.limits[i, 1]),
                **self.metrics(i),
            }
            for i, name in enumerate(names)
        ]


def evaluation_rows(trace: Any, names: tuple[str, ...], *, settle_steps: int) -> list[dict[str, Any]]:
    """Per-drive episode, startup and settled measurements, using only the recorded episode's limits."""
    limits = getattr(trace, "actuator_force_limits", None)
    if limits is None:
        limits = np.full((len(names), 2), np.nan)
    dt = float(trace.dt) / trace.frame_skip
    split = max(0, settle_steps) * trace.frame_skip
    episode, startup, settled = _Window(limits, dt), _Window(limits, dt), _Window(limits, dt, split)
    force = getattr(trace, "actuator_force_substep", None)
    velocity = getattr(trace, "actuator_velocity_substep", None)
    if force is not None:
        if force.shape[1:] != (trace.frame_skip, len(names)) or limits.shape != (len(names), 2):
            raise ValueError("Trace samples do not match the recorded drives")
        if velocity is not None and velocity.shape != force.shape:
            raise ValueError("Trace velocity and force must have identical shapes")
        force = force.reshape(-1, len(names))
        velocity = None if velocity is None else velocity.reshape(force.shape)
        episode.add(force, velocity)
        if split == 0:
            settled = episode
        elif split >= len(force):
            startup = episode
        else:
            startup.add(force[:split], None if velocity is None else velocity[:split])
            settled.add(force[split:], None if velocity is None else velocity[split:])
    rows = episode.rows(names)
    for i, row in enumerate(rows):
        for prefix, window in (("startup_", startup), ("settled_", settled)):
            row.update({prefix + key: value for key, value in window.metrics(i).items()})
    return rows


class StreamingLoads:
    """One episode per instance, constructed after reset, sampled at every physics step.

    Only copy into a fixed-size block in the hot loop. Reductions on the full
    block and the final partial block share event, peak and rolling RMS state.
    """

    _BLOCK = 512

    def __init__(self, model: Any):
        self._names = drive_names(model)
        self._window = _Window(actuator_force_limits(model), float(model.opt.timestep))
        self._force = np.empty((self._BLOCK, model.nu))
        self._velocity = np.empty_like(self._force)
        self._used = 0

    def sample(self, data: Any) -> None:
        self._force[self._used] = data.actuator_force
        self._velocity[self._used] = data.actuator_velocity
        self._used += 1
        if self._used == self._BLOCK:
            self._flush()

    def _flush(self) -> None:
        self._window.add(self._force[: self._used], self._velocity[: self._used])
        self._used = 0

    def rows(self) -> list[dict[str, Any]]:
        """Include all samples seen through this step, including a terminal one."""
        self._flush()
        return self._window.rows(self._names)
