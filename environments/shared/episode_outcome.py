"""Episode outcomes shared by rollouts, certification and reporting."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass
class TaskOutcome:
    """One episode's event count and outcome, independent of its curriculum gate."""

    events: int = 0
    course_eligible: bool | None = None
    terminal_success: bool | None = None

    def record(self, info: Mapping[str, object], keys: Sequence[str]) -> None:
        if "course_complete" in keys and "course_eligible" in info:
            self.course_eligible = bool(info["course_eligible"])
        if any(info.get(key) for key in keys):
            self.events += 1
        if "is_success" in info:
            self.terminal_success = bool(info["is_success"])

    def success(self) -> float | None:
        """A later fall vetoes a live crossing. Ineligible starts have no outcome.

        Older events without an eligibility flag retain their original scoring.
        """
        if self.course_eligible is False:
            return None
        return float(self.events > 0 and self.terminal_success is not False)


def course_panel(outcomes: Sequence[float | None]) -> dict[str, int | float]:
    """Pool eligible starts only, omitting the fraction when none were eligible."""
    starts = sum(value is not None for value in outcomes)
    completions = sum(value == 1 for value in outcomes)
    result: dict[str, int | float] = {"course_eligible_starts": starts, "course_completions": completions}
    if starts:
        result["mean_success_rate"] = completions / starts
    return result


def course_summary(panel: Mapping[str, int | float], prefix: str = "") -> str:
    """Display the same named event and denominator on CLI and saved summaries."""
    starts = int(panel[f"{prefix}course_eligible_starts"])
    completions = int(panel[f"{prefix}course_completions"])
    if starts == 0:
        return "Course completion unavailable (0 eligible starts)"
    return f"Course completion {completions}/{starts} eligible starts ({completions / starts:.1%})"


def survived_horizon(length: float, horizon: int, *, terminated: bool) -> bool:
    """Return whether an episode reached its time limit without terminating.

    Gymnasium can report both termination and time-limit truncation on
    the final step. A terminal event takes precedence in survival metrics.
    """
    return bool(horizon > 0 and length == horizon and not terminated)


def survival_mask(lengths: Sequence[float], horizon: int, *, terminated: Sequence[bool] | None) -> list[bool]:
    """Apply the same survival rule to positionally aligned episode data.

    Some historical panels only recorded lengths. Never silently drop a
    partial set of termination flags or pair it with unrelated episodes.
    """
    if terminated is None:
        terminated = [False] * len(lengths)
    if len(lengths) != len(terminated):
        raise ValueError("episode lengths and termination flags must be positionally aligned")
    return [survived_horizon(length, horizon, terminated=terminal) for length, terminal in zip(lengths, terminated)]


def valid_episode_length(length: float, horizon: int | None) -> bool:
    """An observed episode contains a whole number of steps within its schedule."""
    return math.isfinite(length) and length >= 1 and length == int(length) and (horizon is None or length <= horizon)


def recorded_cause(value: str | None) -> str:
    """Normalize end causes from CSV and NumPy archives, leaving placeholders unmeasured."""
    cause = (value or "").strip()
    return "" if cause.lower() in {"none", "nan", "unknown"} else cause


def evaluation_terminations(causes: Sequence[str] | None) -> list[bool] | None:
    """Decode the per-episode causes recorded by StageAwareEvalCallback.

    SB3 records a time-limit truncation only if the episode didn't also
    terminate. Empty histories have no captured terminal information.
    """
    if causes is None or len(causes) == 0:
        return None
    return [cause != "truncated" for cause in causes]


def termination_cause(info: Mapping[str, object]) -> str:
    """Decode a completed SB3 VecEnv episode, preserving the reason when supplied."""
    if info.get("TimeLimit.truncated"):
        return "truncated"
    return str(info.get("termination_reason") or "terminated")


def is_fall_cause(cause: str | None) -> bool:
    """Exclude time limits, goal completions and terrain exits from fall counts."""
    return bool(cause) and cause not in ("truncated", "course_complete", "terrain_boundary")
