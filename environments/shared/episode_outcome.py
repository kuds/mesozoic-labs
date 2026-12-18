"""Episode outcomes shared by rollouts, certification and reporting."""

from collections.abc import Mapping, Sequence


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
