"""
Locomotion evaluation metrics for dinosaur environments.

Provides standardized metrics beyond average reward:
  - Forward velocity consistency
  - Episode success, for a model that declares success keys

Usage:
    from environments.shared.metrics import LocomotionMetrics

    metrics = LocomotionMetrics()
    for step_info in episode_infos:
        metrics.record_step(step_info)
    report = metrics.compute()
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from environments.shared.diagnostics import with_stance_diagnostics, with_terminal_reward
from environments.shared.episode_outcome import TaskOutcome, course_panel, termination_cause
from environments.shared.result_metrics import episode_mean_std
from environments.shared.stance_diagnostics import STANCE_DEFINITION_KEYS, STANCE_INFO_KEYS


def env_dt(env: Any, default: float = 0.01) -> float:
    """Best-effort extraction of the control timestep from an env.

    Works with a raw ``BaseDinoEnv`` (``env.dt``) and with vectorized /
    ``VecNormalize``-wrapped envs (``env.get_attr("dt")``).  Falls back to
    *default* when the attribute cannot be resolved.
    """
    try:
        dt = getattr(env, "dt", None)
        if dt is None and hasattr(env, "get_attr"):
            dt = env.get_attr("dt")[0]
        if dt is not None:
            return float(dt)
    except Exception:  # noqa: BLE001 - any failure means "unknown", use default
        pass
    return default


def mean_forward_velocity(samples: Sequence[float], steps: int) -> float:
    """Episode mean of signed projected velocity (m/s), unavailable for incomplete episodes."""
    if len(samples) != steps or not steps or not np.isfinite(samples).all():
        return float("nan")
    return float(np.mean(samples))


@dataclass
class LocomotionMetrics:
    """Collects per-step data and computes locomotion quality metrics.

    Designed to work with the info dicts returned by BaseDinoEnv.step().
    Call :meth:`record_step` each timestep, then :meth:`compute` at
    episode end.

    *success_keys* are the info keys of the model's success event (its
    species' ``SUCCESS_KEYS``, ``SpeciesConfig.success_keys``): with any, every
    step records whether one of them is set and :meth:`compute` reports the
    episode's ``success_rate``; with none (the default, and every model
    without a success event) it reports no success at all, never a zero.
    """

    # Accumulated per-step data
    _forward_velocities: list[float] = field(default_factory=list)
    _pelvis_heights: list[float] = field(default_factory=list)
    _tilt_angles: list[float] = field(default_factory=list)
    _rewards: list[float] = field(default_factory=list)
    _heading_alignments: list[float] = field(default_factory=list)
    _outcome: TaskOutcome = field(default_factory=TaskOutcome)
    _pelvis_angular_velocities: list[float] = field(default_factory=list)
    _pelvis_yaw_velocities: list[float] = field(default_factory=list)
    _distance_traveled: float | None = None
    _xy_displacement_m: float | None = None
    _reward_components: dict[str, list[float]] = field(default_factory=dict)
    _stance_metrics: dict[str, list[float]] = field(default_factory=dict)
    # Control timestep in seconds (model timestep x frame_skip). Pass the env's actual ``dt`` (see
    # :func:`env_dt`) so distance stays correct if a model changes its
    # timestep or frame_skip.
    dt: float = 0.01
    # The info keys of the model's success event: the species'
    # ``SpeciesConfig.success_keys``; empty (the default) for a model without one.
    success_keys: Sequence[str] = ()
    _termination_reason: str | None = None

    def reset(self):
        """Clear all accumulated data."""
        self._forward_velocities.clear()
        self._pelvis_heights.clear()
        self._tilt_angles.clear()
        self._rewards.clear()
        self._heading_alignments.clear()
        self._outcome = TaskOutcome()
        self._pelvis_angular_velocities.clear()
        self._pelvis_yaw_velocities.clear()
        self._distance_traveled = self._xy_displacement_m = None
        self._reward_components.clear()
        self._stance_metrics.clear()
        self._termination_reason = None

    def record_step(self, info: dict[str, Any], reward: float = 0.0):
        """Record a single environment step.

        Args:
            info: The info dict from env.step(). Expected keys:
                - ``forward_vel``: scalar forward velocity
                - ``pelvis_height``: root height above the ground under it
                  (world z on the plane)
                - ``r_foot_contact`` / ``l_foot_contact``: foot contact
                  signals the stance metrics read (optional)
                - ``heading_alignment``: cos θ alignment to the forward
                  reference (optional)
                - the :attr:`success_keys`: the success event, set on the
                  step it happens (read only when the model declares any)
                - ``alternation_ratio``: touchdown alternation
            reward: Total reward for this step.
        """
        if "forward_vel" in info:
            self._forward_velocities.append(float(info["forward_vel"]))
        if "pelvis_height" in info:
            self._pelvis_heights.append(float(info["pelvis_height"]))
        self._rewards.append(reward)

        if "tilt_angle" in info:
            self._tilt_angles.append(info["tilt_angle"])

        if "heading_alignment" in info:
            self._heading_alignments.append(float(info["heading_alignment"]))

        if self.success_keys:
            self._outcome.record(info, self.success_keys)

        if "pelvis_angular_vel" in info:
            self._pelvis_angular_velocities.append(float(info["pelvis_angular_vel"]))

        if "pelvis_yaw_vel" in info:
            self._pelvis_yaw_velocities.append(float(info["pelvis_yaw_vel"]))

        # These are cumulative snapshots. Only the endpoint describes a whole episode.
        self._distance_traveled = info.get("distance_traveled")
        self._xy_displacement_m = info.get("xy_displacement_m")

        # Include live tracking and any optional species terms, even if
        # they have no dedicated rollout chart.
        for key, value in with_terminal_reward(info).items():
            if key.startswith("reward_"):
                self._reward_components.setdefault(key, []).append(float(value))

        stance_info = with_stance_diagnostics(info)
        for key in STANCE_INFO_KEYS:
            if key in stance_info:
                self._stance_metrics.setdefault(key, []).append(float(stance_info[key]))

        # Capture termination reason from the final step
        self._termination_reason = (
            termination_cause(info) if "TimeLimit.truncated" in info else info.get("termination_reason")
        )

    def compute(self) -> dict[str, float]:
        """Compute all locomotion metrics from accumulated data.

        Returns:
            Dictionary of metric name to value.
        """
        n = len(self._rewards)
        if n == 0:
            return {
                "mean_forward_velocity": float("nan"),
                "std_forward_velocity": float("nan"),
                "max_forward_velocity": float("nan"),
                "velocity_consistency": float("nan"),
                "total_distance": float("nan"),
                "total_reward": float("nan"),
                "mean_step_reward": float("nan"),
                "episode_length": 0,
            }

        result: dict[str, Any] = {"elapsed_s": n * self.dt}
        mean_velocity = mean_forward_velocity(self._forward_velocities, n)
        if np.isfinite(mean_velocity):
            fwd = np.asarray(self._forward_velocities)
            result["mean_forward_velocity"] = mean_velocity
            result["std_forward_velocity"] = float(np.std(fwd))
            result["max_forward_velocity"] = float(np.max(fwd))
            # A mean below 1 cm/s or smaller than the SD is a poor denominator.
            speed = abs(mean_velocity)
            if speed >= max(0.01, result["std_forward_velocity"]):
                result["velocity_consistency"] = 1.0 - result["std_forward_velocity"] / speed

            # The active reference can turn. Neither XY path nor displacement is signed.
            result["signed_forward_progress_m"] = float(np.sum(fwd * self.dt))
            result["total_distance"] = result["signed_forward_progress_m"]  # compatibility alias

        if len(self._pelvis_heights) == n:
            heights = np.array(self._pelvis_heights)
            result["mean_pelvis_height"] = float(np.mean(heights))
            result["pelvis_height_variance"] = float(np.var(heights))

        # --- Tilt angle statistics ---
        if len(self._tilt_angles) == n:
            tilts = np.array(self._tilt_angles)
            result["mean_tilt_angle"] = float(np.mean(tilts))
            result["max_tilt_angle"] = float(np.max(tilts))
            result["std_tilt_angle"] = float(np.std(tilts))

        # --- Reward statistics ---
        rewards = np.array(self._rewards)
        result["total_reward"] = float(np.sum(rewards))
        result["mean_step_reward"] = float(np.mean(rewards))
        result["episode_length"] = n

        # --- Heading alignment ---
        if self._heading_alignments:
            result["mean_heading_alignment"] = float(np.mean(self._heading_alignments))
            result["std_heading_alignment"] = float(np.std(self._heading_alignments))

        # --- Success (the model's success keys; none without them) ---
        if self._outcome.course_eligible is not None:
            result["course_eligible"] = self._outcome.course_eligible
        if self.success_keys and (success := self._outcome.success()) is not None:
            result["success_rate"] = success
            result["total_successes"] = float(self._outcome.events)

        # --- Pelvis angular velocity (spinning detection) ---
        if self._pelvis_angular_velocities:
            angvel = np.array(self._pelvis_angular_velocities)
            result["mean_pelvis_angular_velocity"] = float(np.mean(angvel))
            result["max_pelvis_angular_velocity"] = float(np.max(angvel))
            result["std_pelvis_angular_velocity"] = float(np.std(angvel))

        if self._pelvis_yaw_velocities:
            yaw = np.array(self._pelvis_yaw_velocities)
            result["mean_pelvis_yaw_velocity"] = float(np.mean(np.abs(yaw)))
            result["max_pelvis_yaw_velocity"] = float(np.max(np.abs(yaw)))

        # --- Distance traveled (cumulative XY path length) ---
        if self._distance_traveled is not None:
            result["distance_traveled"] = float(self._distance_traveled)
        if self._xy_displacement_m is not None:
            result["xy_displacement_m"] = float(self._xy_displacement_m)

        # --- Reward component breakdown ---
        for key, values in self._reward_components.items():
            if values:
                # Strip "reward_" prefix for cleaner metric names
                component = key.replace("reward_", "")
                result[f"reward_component_{component}"] = float(np.sum(values))

        # --- Reporting-only stance quality ---
        for key, values in self._stance_metrics.items():
            if key in STANCE_DEFINITION_KEYS:
                if len(values) == n and len(set(values)) == 1:
                    result[key] = values[0]
                continue
            if values:
                result[f"mean_{key}"] = float(np.mean(values))
                result[f"std_{key}"] = float(np.std(values))
                if key in ("root_abs_gyro_z_rad_s", "root_gyro_norm_rad_s"):
                    result[f"max_{key}"] = float(np.max(values))

        # --- Termination reason ---
        if self._termination_reason is not None:
            result["termination_reason"] = self._termination_reason

        return result

    @staticmethod
    def aggregate_episodes(
        episode_reports: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Aggregate metrics across multiple episodes.

        Args:
            episode_reports: List of dicts from :meth:`compute`.

        Returns:
            Aggregated dict with mean/std for each numeric metric and
            termination reason counts.
        """
        if not episode_reports:
            return {}

        # Separate numeric keys from non-numeric (like termination_reason)
        non_numeric_keys = {"termination_reason", "error"}
        keys = list(dict.fromkeys(k for r in episode_reports for k in r if k not in non_numeric_keys))
        result: dict[str, Any] = {}

        for key in keys:
            values = [
                r[key]
                for r in episode_reports
                if key in r and r[key] is not None and not isinstance(r[key], str) and np.isfinite(r[key])
            ]
            if key in STANCE_DEFINITION_KEYS:
                if len(values) == len(episode_reports) and len(set(values)) == 1:
                    result[key] = values[0]
                continue
            if key.startswith("reward_component_") and key != "reward_component_total":
                # A switched-off term contributes zero for that episode.
                values.extend(0.0 for r in episode_reports if key not in r and "reward_component_total" in r)
            if values:
                result[f"mean_{key}"], result[f"std_{key}"] = episode_mean_std(values)
                if key.startswith("max_"):
                    result[key] = float(max(values))

        result["n_episodes"] = float(len(episode_reports))
        if any("course_eligible" in r for r in episode_reports):
            result.update(course_panel([r.get("success_rate") for r in episode_reports]))

        # Aggregate termination reasons
        if any(report.get("termination_reason") for report in episode_reports):
            reasons = (report.get("termination_reason") or "unknown" for report in episode_reports)
            result["termination_counts"] = dict(Counter(reasons))

        return result
