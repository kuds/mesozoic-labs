"""Robot-only training telemetry, sampled in each worker before vectorized auto-reset.

The underlying environment and its reset and step info are left alone. Only the
wrapper's terminal info has an extra entry, one summary per actuator. Neither
the worker nor the callback retains an episode trace. A failed diagnostic
leaves the episode unmeasured and never suppresses an existing substep probe.
"""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import gymnasium as gym

from .curriculum import sb3_compat
from .curriculum.sb3_compat import BaseCallback
from .gait.robot_health import StreamingLoads

logger = logging.getLogger(__name__)

ROBOT_INFO_KEY = "robot_health"
_REPEAT_STEPS = 10_000
_WARNING_HISTORY = 8
_SUSTAINED = ("rolling_1s_rms_nm", "rolling_5s_rms_nm", "torque_squared_n2m2s")


def monitor_rollouts() -> bool:
    """The optional per-worker physics probe. Scheduled evaluations always run independently."""
    return os.environ.get("MESOZOIC_ROBOT_ROLLOUTS") != "0"


class RobotRolloutMonitor(gym.Wrapper):
    """Sample the live worker at physics frequency, including the last substep of a fall."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self._loads: StreamingLoads | None = None
        self._warned = False
        self._active = True

    def _unavailable(self) -> None:
        self._loads = None
        if not self._warned:
            logger.warning("Robot drive measurements unavailable for this episode.", exc_info=True)
            self._warned = True

    def reset(self, **kwargs: Any) -> tuple[Any, dict]:
        result = self.env.reset(**kwargs)
        # Reset can replace the model (terrain) or change its limits in place.
        base: Any = self.unwrapped
        # Behavior training and evaluation share this env. Keep its evaluation probe on.
        self._active = not getattr(base, "training_rollouts", False) or monitor_rollouts()
        if not self._active:
            self._loads = None
            return result
        try:
            self._loads = StreamingLoads(base.model)
        except Exception:  # noqa: BLE001 - retry on the next reset
            self._unavailable()
        return result

    def step(self, action: Any) -> tuple:
        if not self._active:
            return self.env.step(action)
        base: Any = self.unwrapped
        had_probe = "_substep_probe_hook" in vars(base)
        previous = getattr(base, "_substep_probe_hook", None)

        def sample() -> None:
            if previous is not None:
                previous()  # terrain contacts, etc. Exceptions here belong to the environment.
            if self._loads is not None:
                try:
                    self._loads.sample(base.data)
                except Exception:  # noqa: BLE001 - no partial episode presented as complete
                    self._unavailable()

        # Scope the hook to step() so reset, exceptions and close all see the prior probe.
        base._substep_probe_hook = sample
        try:
            obs, reward, terminated, truncated, info = self.env.step(action)
        finally:
            if had_probe:
                base._substep_probe_hook = previous
            else:
                del base._substep_probe_hook
        if terminated or truncated:
            rows = []
            if self._loads is not None:
                try:
                    rows = self._loads.rows()
                except Exception:  # noqa: BLE001 - preserve the terminal transition
                    self._unavailable()
            info = {**info, ROBOT_INFO_KEY: rows}
        return obs, reward, terminated, truncated, info


@dataclass
class _Counts:
    episodes: int = 0
    measured_episodes: int = 0
    partial_episodes: int = 0
    affected_episodes: int = 0

    def add(self, measured: bool, partial: bool, affected: bool) -> None:
        self.episodes += 1
        self.measured_episodes += measured
        self.partial_episodes += partial
        self.affected_episodes += affected

    def summary(self) -> dict[str, Any]:
        return {
            "episodes": self.episodes,
            "measured_episodes": self.measured_episodes,
            "partial_episodes": self.partial_episodes,
            "affected_episodes": self.affected_episodes if self.measured_episodes else None,
            "coverage": (self.measured_episodes - self.partial_episodes) / self.episodes if self.episodes else None,
        }


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, (float, int)) and math.isfinite(value) else None


def _measured(row: Any) -> bool:
    return (
        isinstance(row, Mapping)
        and isinstance(row.get("actuator"), str)
        and all(
            _number(row.get(key)) is not None for key in ("peak_fraction", "near_limit_ms", "longest_near_limit_ms")
        )
    )


def _severity(row: Mapping[str, Any]) -> tuple[float, float, float]:
    return row["longest_near_limit_ms"], row["near_limit_ms"], row["peak_fraction"]


class RolloutSummary:
    """Reduce a rollout or an evaluation panel without retaining individual episodes.

    Each worker's coverage is cumulative for this session. Only fully measured
    episodes count toward coverage, but known exposure in a partially measured
    episode still counts toward affected episodes.
    """

    def __init__(self, workers: int = 1):
        self._workers = [_Counts() for _ in range(workers)]
        self.clear()

    def clear(self) -> None:
        """Begin another rollout while keeping the session's per-worker counts."""
        self._timesteps = 0
        self._counts = _Counts()
        self._full = _Counts()
        self._failed = _Counts()
        self._worst: dict[str, Any] | None = None
        self._loads: dict[str, dict[str, Any]] = {}

    def add(self, rows: Any, *, worker: int = 0, timesteps: int, full_horizon: bool) -> None:
        """Count a terminal episode even if no drives could be measured."""
        self._timesteps = int(timesteps)
        rows = rows if isinstance(rows, list) else []
        measured = [row for row in rows if _measured(row)]
        # Peak rolling RMS need not belong to the drive with the longest clipping event.
        for row in measured:
            for key in _SUSTAINED:
                value = _number(row.get(key))
                if value is not None and (key not in self._loads or value > self._loads[key]["value"]):
                    self._loads[key] = {
                        "actuator": row["actuator"],
                        "worker": worker,
                        "timesteps": self._timesteps,
                        "full_horizon": full_horizon,
                        "value": value,
                    }
        worst = max(measured, key=_severity, default=None)
        affected = worst is not None and worst["near_limit_ms"] > 0
        for counts in (self._counts, self._full if full_horizon else self._failed, self._workers[worker]):
            counts.add(bool(measured), 0 < len(measured) < len(rows), affected)
        if worst is not None and (self._worst is None or _severity(worst) > _severity(self._worst)):
            self._worst = {
                "worker": worker,
                "timesteps": self._timesteps,
                "full_horizon": full_horizon,
                "actuator": worst["actuator"],
                **{
                    key: _number(worst.get(key))
                    for key in (
                        "peak_fraction",
                        "peak_nm",
                        "rms_nm",
                        "near_limit_ms",
                        "longest_near_limit_ms",
                        "first_near_limit_s",
                        "any_near_limit_ms",
                    )
                },
            }

    def summary(self) -> dict[str, Any]:
        """The current rollout. Null means unavailable."""
        if not self._counts.episodes:
            return {}
        return {
            "timesteps": self._timesteps,
            **self._counts.summary(),
            "full_horizon_episodes": self._full.summary(),
            "failed_episodes": self._failed.summary(),
            "worst": self._worst,
            "loads": {key: self._loads.get(key) for key in _SUSTAINED},
            "workers": [worker.summary() for worker in self._workers],
        }


class RobotRolloutCallback(BaseCallback):
    """Read terminal info from either vectorizer. Memory scales with workers, never with steps.

    A rollout with no endings (common on SAC) leaves the last report intact.
    Each worker's coverage is cumulative for this session. Only fully measured
    episodes count toward coverage, but a known overload in a partial episode
    still raises an advisory.
    """

    def __init__(self, verbose: int = 0):
        if not sb3_compat._SB3_AVAILABLE:
            raise ImportError("stable-baselines3 is required for RobotRolloutCallback.")
        super().__init__(verbose)
        self._rollout = RolloutSummary()
        self._last: dict[str, Any] = {}
        self._last_warning: dict[str, int] = {}
        self.progress_warnings: list[dict[str, Any]] = []

    def _on_training_start(self) -> None:
        self._rollout = RolloutSummary(self.training_env.num_envs)

    def _on_step(self) -> bool:
        infos = self.locals.get("infos") or ()
        for worker, done in enumerate(self.locals.get("dones", ())):
            if not done:
                continue
            info = infos[worker] if worker < len(infos) and isinstance(infos[worker], Mapping) else {}
            rows = info.get(ROBOT_INFO_KEY)
            self._rollout.add(
                rows,
                worker=worker,
                timesteps=int(self.num_timesteps),
                full_horizon=bool(info.get("TimeLimit.truncated")),
            )
        return True

    def summary(self) -> dict[str, Any]:
        """Current rollout if an episode has ended, else the last nonempty rollout."""
        return self._rollout.summary() or self._last

    def _warn(self, kind: str, message: str) -> None:
        step = int(self.num_timesteps)
        if step - self._last_warning.get(kind, -_REPEAT_STEPS) < _REPEAT_STEPS:
            return
        self._last_warning[kind] = step
        logger.warning("%s", message)
        self.progress_warnings.append({"timesteps": step, "source": "robot_rollout", "message": message})
        del self.progress_warnings[:-_WARNING_HISTORY]

    def _on_rollout_end(self) -> None:
        current = self._rollout.summary()
        if not current:
            return
        self._last = current
        self._rollout.clear()
        stats = {
            key: current[key]
            for key in ("episodes", "measured_episodes", "partial_episodes", "affected_episodes", "coverage")
        }
        stats.update({key: peak["value"] for key, peak in current["loads"].items() if peak is not None})
        if stats["coverage"] < 1:
            self._warn(
                "coverage",
                f"Robot rollout at step {self.num_timesteps} has {stats['coverage']:.1%} complete drive coverage.",
            )
        if worst := current["worst"]:
            stats["peak_fraction"] = worst["peak_fraction"]
            stats["longest_near_limit_ms"] = worst["longest_near_limit_ms"]
            if stats["affected_episodes"]:
                self._warn(
                    "near_limit",
                    f"Robot rollout at step {self.num_timesteps} reached 99% of a simulated drive limit in "
                    f"{stats['affected_episodes']}/{stats['measured_episodes']} measured episodes. "
                    f"Worker {worst['worker']} {worst['actuator']} stayed near the limit for "
                    f"{worst['longest_near_limit_ms']:.3g} ms continuously ({worst['near_limit_ms']:.3g} ms total).",
                )
        try:
            for key, value in stats.items():
                if value is not None:
                    self.logger.record(f"robot_rollout/{key}", value, exclude=("stdout", "log"))
        except Exception:  # noqa: BLE001 - never let a failed writer change training
            self._warn("writer", "Could not record robot rollout metrics to TensorBoard.")

    def _on_training_end(self) -> None:
        self._on_rollout_end()  # a stop callback may have interrupted a partial rollout
