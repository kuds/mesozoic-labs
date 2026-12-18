"""Numeric stage metrics shared by result exports and the Drive summary.

The in-training peak, final model and selected handoff are distinct panels.
Each row names a value in memory, in summary.json and in collected_results.csv.
A missing summary name marks a CSV-only statistic. Raw episode verification
is deliberately independent of these display names and rounding rules.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple


class Metric(NamedTuple):
    source: str
    summary: str | None
    column: str
    unit: str
    aggregate: str | None = None

    @property
    def digits(self) -> int | None:
        return DECIMAL_PLACES[self.unit]


DECIMAL_PLACES = {"reward": 2, "steps": 1, "timestep": None, "s": 1, "m/s": 3, "m": 3, "fraction": 4, "count": None}

COURSE_COUNTS = ("course_eligible_starts", "course_completions")

TRAINING_METRICS = (
    Metric("best_eval_reward", "best_eval_reward", "best_mean_reward", "reward"),
    Metric("best_eval_std", "best_eval_std", "best_mean_reward_std", "reward"),
    Metric("best_eval_timestep", "best_eval_step", "best_eval_step", "timestep"),
    Metric("best_eval_length", None, "best_mean_episode_length", "steps"),
    Metric("duration_seconds", "training_time_seconds", "training_duration_seconds", "s"),
)

FINAL_METRICS = (
    Metric("mean_reward", "final_eval_reward", "last_mean_reward", "reward", "reward"),
    Metric("std_reward", "final_eval_std", "last_mean_reward_std", "reward", "reward_std"),
    Metric("mean_episode_length", "avg_episode_length", "last_mean_episode_length", "steps", "episode_length"),
    Metric(
        "std_episode_length", "avg_episode_length_std", "last_mean_episode_length_std", "steps", "episode_length_std"
    ),
    Metric("mean_forward_vel", "avg_forward_vel", "mean_forward_vel", "m/s", "forward_vel"),
    Metric("std_forward_vel", "avg_forward_vel_std", "std_forward_vel", "m/s", "forward_vel_std"),
    Metric("mean_distance_traveled", "mean_distance_traveled", "mean_distance_traveled", "m", "distance"),
    Metric("mean_success_rate", "mean_success_rate", "mean_success_rate", "fraction", "success_rate"),
    *(Metric(key, key, key, "count", key) for key in COURSE_COUNTS),
)

SELECTED_METRICS = (
    Metric("best_model_reward", "selected_model_reward", "selected_model_mean_reward", "reward", "reward"),
    Metric("best_model_std_reward", "selected_model_reward_std", "selected_model_reward_std", "reward", "reward_std"),
    Metric(
        "best_model_length",
        "selected_model_episode_length",
        "selected_model_mean_episode_length",
        "steps",
        "episode_length",
    ),
    Metric(
        "best_model_std_length",
        "selected_model_episode_length_std",
        "selected_model_episode_length_std",
        "steps",
        "episode_length_std",
    ),
    Metric("best_model_fwd_vel", "selected_model_forward_vel", "selected_model_mean_forward_vel", "m/s", "forward_vel"),
    Metric(
        "best_model_std_fwd_vel",
        "selected_model_forward_vel_std",
        "selected_model_mean_forward_vel_std",
        "m/s",
        "forward_vel_std",
    ),
    Metric("best_model_distance", "selected_model_distance", "selected_model_mean_distance", "m", "distance"),
    Metric(
        "best_model_success_rate",
        "selected_model_success_rate",
        "selected_model_success_rate",
        "fraction",
        "success_rate",
    ),
    *(
        Metric(f"best_model_{key}", f"selected_model_{key}", f"selected_model_{key}", "count", key)
        for key in COURSE_COUNTS
    ),
)

SUMMARY_TO_CSV = {
    metric.summary: metric.column
    for metric in (*TRAINING_METRICS, *FINAL_METRICS, *SELECTED_METRICS)
    if metric.summary is not None
}


def summary_metric_columns(stage_summary: Mapping[str, Any]) -> dict[str, Any]:
    """Project published values into analysis columns without rounding them again."""
    return {
        column: stage_summary.get(key)
        for key, column in SUMMARY_TO_CSV.items()
        if key in stage_summary or not key.endswith(COURSE_COUNTS)
    }
