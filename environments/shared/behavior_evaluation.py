"""Diagnostic evaluation for opt-in direction/terrain behavior policies.

This module does not issue an acceptance or certification verdict.  Command
events share an episode and are reported descriptively, without pretending
that their observations are independent binomial trials.  Radial course
progress is kept separate from command tracking and survival.
"""

from __future__ import annotations

import copy
import csv
import json
import logging
import math
import sys
from collections import Counter
from collections.abc import Iterable
from contextlib import ExitStack
from numbers import Integral
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from environments.shared.direction_commands import HEADING_MEASUREMENT, wrap_angle
from environments.shared.episode_outcome import is_fall_cause, survived_horizon
from environments.shared.file_io import atomic_write_json

SETTLE_BASE_S = 1.0
DWELL_S = 1.0
TURN_HEADING_CHANGE_RAD = 0.05


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _true(value: Any) -> bool:
    if isinstance(value, str):
        return value.lower() in ("true", "1")
    return isinstance(value, (bool, np.bool_, int, np.integer, float)) and value == 1


def _mean(values: Sequence[float | None]) -> float | None:
    finite = [value for value in values if value is not None and math.isfinite(value)]
    return float(np.mean(finite)) if finite else None


def _fraction(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _heading_error(row: Mapping[str, Any]) -> float | None:
    desired, actual = _number(row.get("desired_heading")), _number(row.get("actual_heading"))
    if desired is not None and actual is not None:
        return abs(wrap_angle(desired - actual))
    error = _number(row.get("tracking_error_heading", row.get("heading_error_rad")))
    return abs(error) if error is not None else None


def _active(row: Mapping[str, Any]) -> bool:
    speed = _number(row.get("desired_speed"))
    return speed is not None and speed > 0.0


def _event_heading_error(row: Mapping[str, Any], preceding_heading: float | None) -> float | None:
    """Signed error when the request takes effect. Stops have no heading target."""
    if not _active(row):
        return 0.0
    desired = _number(row.get("desired_heading"))
    if desired is not None and preceding_heading is not None:
        return wrap_angle(desired - preceding_heading)
    return _number(row.get("event_initial_heading_error_rad"))


def _tracking_ok(row: Mapping[str, Any]) -> bool:
    required = ("actual_speed", "actual_yaw_rate", "tracking_error_v", "tracking_error_yaw")
    return (
        _true(row.get("tracking_in_tolerance", False))
        and all(_number(row.get(key)) is not None for key in required)
        and (not _active(row) or _heading_error(row) is not None)
    )


def settling_allowance_s(
    initial_error_rad: float,
    yaw_rate_max: float,
    window_fill_s: float,
    *,
    start_s: float = 0.0,
    base_s: float = SETTLE_BASE_S,
) -> float:
    """Seconds for a moving request to settle. The tracking window fills from reset."""
    return base_s + abs(initial_error_rad) / yaw_rate_max + max(0.0, window_fill_s - start_s)


def stop_hold_sample(row: Mapping[str, Any], settling_base_s: float = SETTLE_BASE_S) -> bool:
    """Count only executed stop steps ending strictly after that stop's initial allowance."""
    start = _number(row.get("command_event_start_s"))
    end = _number(row.get("time_s"))
    return (
        _number(row.get("desired_speed")) == 0.0
        and start is not None
        and end is not None
        and end > start + settling_base_s + 1e-9
    )


def command_event_counts(events: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Eligible and settled events, stops and turns for both command judges.

    A turn compares consecutive requests, including the heading retained
    during a stop. The first request is never a turn. An eligible event
    after an early termination stays in the denominator.
    """
    eligible = [event for event in events if event.get("eligible") is True]
    stops = [event for event in eligible if event.get("heading_active") is False]
    turns = []
    previous = None
    for event in events:
        heading = event.get("desired_heading")
        if isinstance(heading, bool) or not isinstance(heading, (int, float)) or not math.isfinite(heading):
            raise ValueError("Command heading evidence is missing")
        if (
            previous is not None
            and event.get("eligible") is True
            and event.get("heading_active") is True
            and abs(wrap_angle(heading - previous)) > TURN_HEADING_CHANGE_RAD
        ):
            turns.append(event)
        previous = heading
    counts = {}
    for kind, group in (("event", eligible), ("stop_event", stops), ("turn_event", turns)):
        counts[f"eligible_{kind}_count"] = len(group)
        counts[f"settled_{kind}_count"] = sum(event.get("settled") is True for event in group)
    return counts


def first_tracking_dwell(
    samples: Iterable[tuple[float, bool]], dt: float, *, start_s: float = 0.0, dwell_s: float = DWELL_S
) -> tuple[int, float, float] | None:
    """First continuous dwell, including late runs, as (first index, start, completion).

    Each sample is a step-end timestamp and an in-tolerance flag. A gap
    interrupts a run. Count only the part of the first step in this event.
    """
    previous = None
    continuous = 0.0
    begin = 0
    run_start = start_s
    for index, (time_s, tracked) in enumerate(samples):
        if not tracked or (previous is not None and time_s - previous > dt + 1e-9):
            continuous = 0.0
        if tracked:
            if continuous == 0.0:
                begin = index
                run_start = max(start_s, time_s - dt)
            continuous += min(dt, max(0.0, time_s - start_s))
            if continuous + 1e-9 >= dwell_s:
                return begin, run_start, time_s
        previous = time_s
    return None


def summarize_episode(
    infos: Sequence[Mapping[str, Any]],
    dt: float,
    *,
    planned_events: Sequence[Mapping[str, Any]] | None = None,
    horizon_steps: int | None = None,
    initial_heading: float | None = None,
    yaw_rate_max: float = 0.3,
    settling_base_s: float = SETTLE_BASE_S,
    dwell_s: float = DWELL_S,
    window_fill_s: float = 0.0,
) -> dict[str, Any]:
    """Summarize post-step samples and independently planned command events.

    Each row's ``time_s`` is the *end* of its control step; when absent,
    rows are assumed consecutive at ``(index + 1) * dt``.  An event needs a
    planned window of at least ``1 + abs(initial heading error)/yaw_rate_max
    + dwell_s`` seconds.  The first continuous in-tolerance run must begin
    within that settling allowance and continue for ``dwell_s`` seconds.

    *window_fill_s* is the tracking window the rows' flags were judged on
    (decision D-D64; 0, the default, for per-step flags, which the behavior
    certificate passes).  A moving event's allowance adds the part of the
    window still unfilled when it starts, ``max(0, window_fill_s - start)``:
    the window fills from reset, so only an event starting within
    *window_fill_s* of reset waits on it.  A stop's allowance is unchanged,
    since a zero command is judged per step.

    Stop tracking uses all steps executing a stop. Stand hold excludes
    the first settling_base_s of each stop, even in a multi-event episode.
    Both use observed steps, including partial events. Event settlement
    independently requires a long enough planned window and continuous dwell.

    An unfinished short final event cannot pass just because its few samples
    look good.  Planned events after a fall remain present and unsettled.
    Their eligibility uses the nominal requested-heading change because an
    actual future heading does not exist; that distinction is recorded.
    Unknown full-horizon status is ``None`` when no horizon was supplied.
    """
    for name, value in (("dt", dt), ("yaw_rate_max", yaw_rate_max), ("dwell_s", dwell_s)):
        if _number(value) is None or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    if _number(settling_base_s) is None or settling_base_s < 0.0:
        raise ValueError("settling_base_s must be finite and nonnegative")
    if _number(window_fill_s) is None or window_fill_s < 0.0:
        raise ValueError("window_fill_s must be finite and nonnegative")
    if horizon_steps is not None and (
        not isinstance(horizon_steps, Integral) or isinstance(horizon_steps, bool) or horizon_steps <= 0
    ):
        raise ValueError("horizon_steps must be a positive integer")
    rows: list[dict[str, Any]] = []
    for index, info in enumerate(infos):
        row = dict(info)
        time_s = _number(row.get("time_s", (index + 1) * dt))
        if time_s is None or time_s <= 0 or (rows and time_s <= rows[-1]["time_s"]):
            raise ValueError("step end times must be finite, positive and strictly increasing")
        row["time_s"] = time_s
        row["_tracking_ok"] = _tracking_ok(row)
        rows.append(row)
    duration = rows[-1]["time_s"] if rows else 0.0
    horizon = float(horizon_steps * dt) if horizon_steps is not None else duration
    if duration > horizon + 1e-9:
        raise ValueError("samples extend beyond the declared episode horizon")
    grouped: dict[int, list[dict[str, Any]]] = {}
    observed_events: dict[int, dict[str, Any]] = {}
    preceding_heading = _number(initial_heading)
    for row in rows:
        event_id = int(row["command_event_id"])
        if event_id not in observed_events:
            measured_error = _event_heading_error(row, preceding_heading)
            desired = _number(row.get("desired_heading"))
            if measured_error is None:
                measured_error = _heading_error(row)
            observed_events[event_id] = {
                "event_id": event_id,
                "start_time_s": float(row["command_event_start_s"]),
                "desired_heading": desired,
                "desired_speed": float(row["desired_speed"]),
                "initial_heading_error_rad": abs(measured_error) if measured_error is not None else 0.0,
            }
        grouped.setdefault(event_id, []).append(row)
        preceding_heading = _number(row.get("actual_heading"))

    events = {int(event["event_id"]): dict(event) for event in (planned_events or [])}
    for event_id, observed in observed_events.items():
        events.setdefault(event_id, dict(observed))
    ordered = sorted(events.values(), key=lambda event: (float(event["start_time_s"]), int(event["event_id"])))
    ordered = [event for event in ordered if float(event["start_time_s"]) < horizon - 1e-9]
    results: list[dict[str, Any]] = []
    previous_desired = _number(initial_heading)
    for index, event in enumerate(ordered):
        event_id = int(event["event_id"])
        start = float(event["start_time_s"])
        end = float(ordered[index + 1]["start_time_s"]) if index + 1 < len(ordered) else horizon
        samples = grouped.get(event_id, [])
        desired_speed = float(event["desired_speed"])
        desired_heading = float(event["desired_heading"])
        if event_id in observed_events:
            initial_error = observed_events[event_id]["initial_heading_error_rad"]
            eligibility_basis = "observed_initial_heading"
        else:
            initial_error = abs(wrap_angle(desired_heading - previous_desired)) if previous_desired is not None else 0.0
            eligibility_basis = "nominal_request_change_for_unobserved_event"
        if desired_speed == 0.0:
            initial_error = 0.0
        allowance = settling_base_s
        if desired_speed > 0.0:
            allowance = settling_allowance_s(
                initial_error, yaw_rate_max, window_fill_s, start_s=start, base_s=settling_base_s
            )
        eligible = bool(end - start + 1e-9 >= allowance + dwell_s)
        acquisition = None
        dwell_complete = None
        dwell = first_tracking_dwell(
            ((sample["time_s"], sample["_tracking_ok"]) for sample in samples), dt, start_s=start, dwell_s=dwell_s
        )
        if dwell is not None and dwell[1] <= start + allowance + 1e-9:
            acquisition = dwell[1] - start
            dwell_complete = dwell[2] - start
        settled = eligible and dwell_complete is not None
        observed_end = float(samples[-1]["time_s"]) if samples else start
        if not eligible:
            status = "window_too_short"
        elif not samples:
            status = "not_observed"
        elif settled:
            status = "settled"
        elif observed_end + 1e-9 < start + allowance + dwell_s:
            status = "observation_incomplete"
        else:
            status = "not_settled"
        tracking_steps = sum(sample["_tracking_ok"] for sample in samples)
        hold = [sample for sample in samples if stop_hold_sample(sample, settling_base_s)]
        held_steps = sum(sample["_tracking_ok"] for sample in hold)
        results.append(
            {
                "event_id": event_id,
                "start_time_s": start,
                "end_time_s": end,
                "desired_heading": desired_heading,
                "desired_speed": desired_speed,
                "heading_active": desired_speed > 0.0,
                "initial_heading_error_rad": initial_error,
                "settling_allowance_s": allowance,
                "required_window_s": allowance + dwell_s,
                "window_s": end - start,
                "eligibility_basis": eligibility_basis,
                "eligible": eligible,
                "observed_steps": len(samples),
                "in_tolerance_steps": tracking_steps,
                "tracking_fraction": _fraction(tracking_steps, len(samples)),
                "stand_hold_steps": len(hold),
                "stand_held_steps": held_steps,
                "stand_hold_fraction": _fraction(held_steps, len(hold)),
                "observed_window_complete": observed_end + 1e-9 >= end,
                "settled": settled,
                "status": status,
                "acquisition_time_s": acquisition if settled else None,
                "dwell_complete_time_s": dwell_complete if settled else None,
                "mean_actual_speed": _mean([_number(sample.get("actual_speed")) for sample in samples]),
                "mean_abs_yaw_rate": _mean(
                    [
                        abs(event_yaw_value)
                        if (event_yaw_value := _number(sample.get("actual_yaw_rate"))) is not None
                        else None
                        for sample in samples
                    ]
                ),
            }
        )
        previous_desired = desired_heading

    event_results = {event["event_id"]: event for event in results}
    after_first = [row for row in rows if row["time_s"] > 1.0 + 1e-9]
    heading_after_first = [_heading_error(row) for row in after_first if _active(row)]
    after_settle = [
        row
        for row in rows
        if (row_event := event_results.get(int(row["command_event_id"])))
        and row["time_s"] >= row_event["start_time_s"] + row_event["settling_allowance_s"]
    ]
    heading_after_settle = [_heading_error(row) for row in after_settle if _active(row) and row["time_s"] > 1.0 + 1e-9]
    stop_rows = [row for row in rows if _number(row.get("desired_speed")) == 0.0]
    counts = command_event_counts(results)
    stops = [event for event in results if not event["heading_active"]]
    hold_steps = sum(event["stand_hold_steps"] for event in stops)
    held_steps = sum(event["stand_held_steps"] for event in stops)
    last = rows[-1] if rows else {}
    terminated = _true(last.get("terminated", False))
    truncated = _true(last.get("truncated", last.get("TimeLimit.truncated", False)))
    reason = last.get("termination_reason") or None
    full_horizon = (
        survived_horizon(len(rows), horizon_steps, terminated=terminated) if horizon_steps is not None else None
    )
    heading_mean = _mean(heading_after_first)
    settled_heading_mean = _mean(heading_after_settle)
    return {
        "steps": len(rows),
        "duration_s": duration,
        "horizon_steps": horizon_steps,
        "horizon_s": horizon if horizon_steps is not None else None,
        "full_horizon": full_horizon,
        "terminated": terminated,
        "truncated": truncated,
        "early_termination": bool(terminated and duration < horizon - 1e-9),
        "fall": bool(terminated and is_fall_cause(reason)),
        "termination_reason": reason,
        "reward": sum(_number(row.get("reward")) or 0.0 for row in rows),
        "mean_actual_speed": _mean([_number(row.get("actual_speed")) for row in rows]),
        "mean_actual_speed_after_1s": _mean([_number(row.get("actual_speed")) for row in after_first]),
        "active_heading_mae_deg_after_1s": math.degrees(heading_mean) if heading_mean is not None else None,
        "active_heading_samples_after_1s": len([value for value in heading_after_first if value is not None]),
        "active_heading_mae_deg_after_settle": math.degrees(settled_heading_mean)
        if settled_heading_mean is not None
        else None,
        "active_heading_samples_after_settle": len([value for value in heading_after_settle if value is not None]),
        "tracking_fraction": _fraction(sum(row["_tracking_ok"] for row in rows), len(rows)),
        "tracking_steps_after_settle": len(after_settle),
        "tracking_fraction_after_settle": _fraction(
            sum(row["_tracking_ok"] for row in after_settle), len(after_settle)
        ),
        "event_count": len(results),
        **counts,
        "eligible_event_settle_fraction": _fraction(counts["settled_event_count"], counts["eligible_event_count"]),
        "unobserved_event_count": sum(event["observed_steps"] == 0 for event in results),
        "short_window_event_count": sum(not event["eligible"] for event in results),
        "stop_event_count": len(stops),
        "stop_mean_speed": _mean([_number(row.get("actual_speed")) for row in stop_rows]),
        "stop_mean_abs_yaw_rate": _mean(
            [
                abs(stop_yaw_value) if (stop_yaw_value := _number(row.get("actual_yaw_rate"))) is not None else None
                for row in stop_rows
            ]
        ),
        "stop_steps": len(stop_rows),
        "stop_tracking_fraction": _fraction(sum(row["_tracking_ok"] for row in stop_rows), len(stop_rows)),
        "stand_hold_steps": hold_steps,
        "stand_held_steps": held_steps,
        "stand_hold_fraction": _fraction(held_steps, hold_steps),
        "course_reached_radial_diagnostic": any(_true(row.get("course_reached", False)) for row in rows),
        "max_course_progress_m": max((_number(row.get("course_progress_m")) or 0.0 for row in rows), default=0.0),
        "events": results,
    }


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_json_value(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(_json_value(value), indent=2, allow_nan=False) + "\n")


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _json_value(value) for key, value in row.items()})


def _reset_info(vec_env: Any) -> dict[str, Any]:
    # VecNormalize's own reset_infos can be stale; the innermost VecEnv owns
    # the reset information produced by the concrete Gymnasium environment.
    current = vec_env
    while hasattr(current, "venv"):
        current = current.venv
    values = getattr(current, "reset_infos", None)
    return copy.deepcopy(values[0]) if values else {}


def terrain_family_from_reset(reset_info: Mapping[str, Any]) -> str:
    """Name the scored surface from its reset evidence, before automatic reset.

    A flat heightfield contact diagnostic stays separate from a physical flat
    plane. Sampler labels must agree with the selected surface's own recipe.
    """
    terrain = reset_info.get("terrain", {"family": "flat_plane"})
    config = terrain.get("config", {})
    if config:
        family = "terrain_contact" if config.get("mode") == "flat" else config.get("template", "sloped")
    else:
        family = terrain.get("family", "unknown")
        if family == "flat_plane":
            family = "flat"
    selected = reset_info.get("terrain_sampling", {}).get("family")
    if selected is not None and selected != family:
        raise ValueError(f"Terrain sampling family {selected!r} disagrees with the reset surface {family!r}")
    return str(family)


def _aggregate_episodes(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Use the same diagnostic metrics for the entire run and each terrain."""
    count = len(episodes)
    eligible_count = sum(episode["eligible_event_count"] for episode in episodes)
    settled_count = sum(episode["settled_event_count"] for episode in episodes)
    full_horizon_count = sum(episode["full_horizon"] for episode in episodes)
    fall_count = sum(episode["fall"] for episode in episodes)
    return {
        "episode_count": count,
        "full_horizon_count": full_horizon_count,
        "full_horizon_fraction": _fraction(full_horizon_count, count),
        "fall_count": fall_count,
        "fall_fraction": _fraction(fall_count, count),
        "early_termination_count": sum(episode["early_termination"] for episode in episodes),
        "termination_reasons": dict(
            Counter(episode["termination_reason"] for episode in episodes if episode["terminated"])
        ),
        "mean_actual_speed": _mean([episode["mean_actual_speed"] for episode in episodes]),
        "mean_actual_speed_after_1s": _mean([episode["mean_actual_speed_after_1s"] for episode in episodes]),
        "active_heading_mae_deg_after_1s": _mean([episode["active_heading_mae_deg_after_1s"] for episode in episodes]),
        "active_heading_mae_deg_after_settle": _mean(
            [episode["active_heading_mae_deg_after_settle"] for episode in episodes]
        ),
        "tracking_fraction": _mean([episode["tracking_fraction"] for episode in episodes]),
        "eligible_event_count": eligible_count,
        "settled_event_count": settled_count,
        "eligible_event_settle_fraction": _fraction(settled_count, eligible_count),
        "unobserved_event_count": sum(episode["unobserved_event_count"] for episode in episodes),
        "short_window_event_count": sum(episode["short_window_event_count"] for episode in episodes),
        "stop_event_count": sum(episode["stop_event_count"] for episode in episodes),
        "eligible_stop_event_count": sum(episode["eligible_stop_event_count"] for episode in episodes),
        "settled_stop_event_count": sum(episode["settled_stop_event_count"] for episode in episodes),
        "eligible_turn_event_count": sum(episode["eligible_turn_event_count"] for episode in episodes),
        "settled_turn_event_count": sum(episode["settled_turn_event_count"] for episode in episodes),
        "stop_mean_speed": _mean([episode["stop_mean_speed"] for episode in episodes]),
        "stop_mean_abs_yaw_rate": _mean([episode["stop_mean_abs_yaw_rate"] for episode in episodes]),
        "stop_tracking_fraction": _mean([episode["stop_tracking_fraction"] for episode in episodes]),
        "stand_hold_episodes": sum(episode["stand_hold_steps"] > 0 for episode in episodes),
        "stand_hold_fraction": _mean([episode["stand_hold_fraction"] for episode in episodes]),
        "course_reached_fraction_radial_diagnostic": _fraction(
            sum(episode["course_reached_radial_diagnostic"] for episode in episodes), count
        ),
        "mean_max_course_progress_m": _mean([episode["max_course_progress_m"] for episode in episodes]),
    }


def write_robot_health(path: Path, measurements: Mapping[str, Any]) -> None:
    """Publish diagnostics separately so an unavailable report never changes the behavior bundle."""
    try:
        payload = {"schema": "mesozoic.behavior-robot-health/v1", **measurements}
        atomic_write_json(path, _json_value(payload), allow_nan=False)
    except (OSError, ValueError, TypeError):
        logging.getLogger(__name__).warning("Could not write robot diagnostics to %s", path, exc_info=True)


def _drive_context(rows: Sequence[Mapping[str, Any]], time_s: Any, dt: float) -> dict[str, Any] | None:
    """Command and touch loads of the control step containing this physics interval.

    The two robots report each foot's minimum sensor force during that step.
    These are contact context, not simultaneous loads at the torque peak.
    """
    start = _number(time_s)
    if start is None or start < 0:
        return None
    index = math.floor(start / dt + 1e-9)
    if index >= len(rows):
        return None
    row = rows[index]
    return {
        "step": index + 1,
        "command_event_id": row["command_event_id"],
        "desired_speed": row["desired_speed"],
        "desired_heading": row["desired_heading"],
        "foot_min_n": {key: value for key, value in row.items() if key.endswith("_foot_contact")},
    }


def plan_command_episode(raw_env: Any, horizon_s: float) -> tuple[float, list[dict[str, Any]]]:
    """Capture the reset yaw and plan all requests without advancing the live controller.

    The first target can include a sampled offset. Its error starts at the
    measured reset pose, before any action or vectorized automatic reset.
    """
    initial_heading = float(raw_env._heading())
    planner = copy.deepcopy(raw_env.direction_controller)
    planner.update(horizon_s, initial_heading)
    return initial_heading, [event for event in planner.events if event["start_time_s"] < horizon_s - 1e-9]


def evaluate_behavior(
    model: Any,
    vec_env: Any,
    *,
    episode_seeds: list[int],
    output_dir: Path,
    robot_health: bool = False,
    record_video: bool = False,
    video_fps: float = 25.0,
    replay_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a bound single-environment VecNormalize with frozen statistics.

    Seeds explicitly reset every episode.  The caller remains responsible
    for checkpoint/normalization selection and their hashes.  Normalization
    flags are restored even when inference fails.  This function deliberately
    does not save a gate verdict or overwrite a canonical result bundle.
    ``record_video`` adds a matched video, full/local terrain maps, raw height
    samples and path for each scored episode, before vectorized auto-reset.
    A terrain sampler is evaluated round-robin across its enabled families,
    independent of its training proportions. Every requested episode retains
    its own seed; short panels explicitly report untested terrain families.
    When scoring a RobotRolloutMonitor, robot_health writes its drive
    measurements separately. Only the CLI opts in to this diagnostic.
    """
    if getattr(vec_env, "num_envs", None) != 1:
        raise ValueError("behavior evaluation requires exactly one vectorized environment")
    if not episode_seeds or any(
        not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0 for seed in episode_seeds
    ):
        raise ValueError("episode_seeds must contain nonnegative integers")
    if len(set(episode_seeds)) != len(episode_seeds):
        raise ValueError("episode_seeds must be distinct")
    if not hasattr(vec_env, "training") or not hasattr(vec_env, "norm_reward"):
        raise ValueError("vec_env must be a ready VecNormalize with training and norm_reward flags")
    output_dir = Path(output_dir)
    reserved_artifacts: tuple[str, ...] = (
        "episodes",
        "replays",
        "evaluation_summary.json",
        "episodes.csv",
        "command_events.csv",
    )
    health_path = output_dir / "behavior_eval_robot_health.json"
    if robot_health:
        from environments.shared.robot_rollout import ROBOT_INFO_KEY, RolloutSummary

        panel = RolloutSummary()
        panel_steps = 0
        reserved_artifacts += (health_path.name,)
    conflicts = [name for name in reserved_artifacts if (output_dir / name).exists()]
    if conflicts:
        raise FileExistsError(
            f"Refusing to overwrite existing evaluation artifacts in {output_dir}: {', '.join(conflicts)}; "
            "select a fresh evaluation destination"
        )
    episodes_dir = output_dir / "episodes"
    raw_env = vec_env.get_attr("unwrapped", indices=0)[0]
    terrain_families = tuple(getattr(raw_env, "terrain_families", ()))
    dt = float(raw_env.dt)
    horizon_steps = int(raw_env.max_episode_steps)
    if not math.isfinite(dt) or dt <= 0 or horizon_steps <= 0:
        raise ValueError("environment control timestep and episode horizon must be positive")
    episodes_dir.mkdir(parents=True)
    original_training, original_norm_reward = vec_env.training, vec_env.norm_reward
    episode_summaries: list[dict[str, Any]] = []
    health_episodes: list[dict[str, Any]] = []
    all_events: list[dict[str, Any]] = []
    replay_stack = ExitStack()
    recorder = None
    vec_env.training = False
    vec_env.norm_reward = False
    try:
        if record_video:
            from environments.shared.behavior_replay import record_evaluation_replays

            recorder = replay_stack.enter_context(
                record_evaluation_replays(
                    vec_env,
                    output_dir / "replays",
                    fps=video_fps,
                    context={
                        "evaluation": "same deterministic scored trajectory",
                        "normalization_statistics_frozen": True,
                        **dict(replay_context or {}),
                    },
                )
            )
        for episode_index, seed in enumerate(episode_seeds):
            if recorder is not None:
                recorder.arm_episode(episode_index, int(seed))
            requested_family = terrain_families[episode_index % len(terrain_families)] if terrain_families else None
            if requested_family is not None:
                vec_env.set_options({"terrain_family": requested_family})
            vec_env.seed(int(seed))
            observation = vec_env.reset()
            reset_info = _reset_info(vec_env)
            terrain_family = terrain_family_from_reset(reset_info)
            if requested_family is not None and requested_family != terrain_family:
                raise ValueError(
                    f"Evaluation requested terrain {requested_family!r} but reset selected {terrain_family!r}"
                )
            controller = raw_env.direction_controller
            yaw_rate_max = controller.config.yaw_rate_max
            initial_heading, planned = plan_command_episode(raw_env, horizon_steps * dt)
            reset_record = {
                "episode": episode_index,
                "episode_seed": int(seed),
                "terrain_family": terrain_family,
                "reset_info": reset_info,
                "terrain": copy.deepcopy(reset_info.get("terrain", {"family": "flat_plane"})),
                "command_manifest": controller.manifest(),
                "command_schedule_seed": controller.schedule_seed,
                "initial_heading": initial_heading,
                "dt": dt,
                "horizon_steps": horizon_steps,
                "planned_events": planned,
            }
            stem = f"episode_{episode_index:03d}_seed_{int(seed)}"
            _write_json(episodes_dir / f"{stem}_reset.json", reset_record)
            rows = []
            observed_ids = set()
            previous_heading = initial_heading
            for step in range(horizon_steps):
                action, _ = model.predict(observation, deterministic=True)
                observation, rewards, dones, batch_infos = vec_env.step(action)
                info = batch_infos[0]
                # Save scalars only; terminal_observation belongs to the
                # vectorization protocol, not to the behavior metric table.
                row = {
                    key: _json_value(value)
                    for key, value in info.items()
                    if value is None or isinstance(value, (str, bool, int, float, np.generic))
                }
                row.update(
                    episode=episode_index,
                    episode_seed=int(seed),
                    terrain_family=terrain_family,
                    step=step + 1,
                    time_s=(step + 1) * dt,
                    reward=float(rewards[0]),
                    terminated=bool(dones[0] and not _true(info.get("TimeLimit.truncated", False))),
                    truncated=bool(dones[0] and _true(info.get("TimeLimit.truncated", False))),
                )
                event_id = int(row["command_event_id"])
                if event_id not in observed_ids:
                    row["event_initial_heading_error_rad"] = _event_heading_error(row, previous_heading)
                    observed_ids.add(event_id)
                rows.append(row)
                previous_heading = float(row["actual_heading"])
                if dones[0]:
                    break
            if recorder is not None:
                recorder.finish(
                    terminated=bool(rows[-1]["terminated"]),
                    truncated=bool(rows[-1]["truncated"]),
                    terminal_info=rows[-1],
                )
            summary = summarize_episode(
                rows,
                dt,
                planned_events=planned,
                horizon_steps=horizon_steps,
                initial_heading=initial_heading,
                yaw_rate_max=yaw_rate_max,
            )
            summary.update(episode=episode_index, episode_seed=int(seed), terrain_family=terrain_family)
            if robot_health:
                # Terminal info belongs to this episode. The live env may already have
                # swapped the terrain model and command schedule during automatic reset.
                drives = info.get(ROBOT_INFO_KEY, [])
                panel_steps += len(rows)
                panel.add(drives, timesteps=panel_steps, full_horizon=summary["full_horizon"])
                health_episodes.append(
                    {
                        "episode": episode_index,
                        "episode_seed": int(seed),
                        "terrain_family": terrain_family,
                        "panel_end_step": panel_steps,
                        "observed_commands": len(observed_ids),
                        "full_horizon": summary["full_horizon"],
                        "termination_reason": summary["termination_reason"],
                        "drives": [
                            {
                                **drive,
                                "first_near_limit_context": _drive_context(rows, drive.get("first_near_limit_s"), dt),
                                "peak_context": _drive_context(rows, drive.get("peak_time_s"), dt),
                            }
                            for drive in drives
                        ],
                    }
                )
            if recorder is not None:
                summary["replay"] = copy.deepcopy(recorder.completed[-1])
            _write_csv(episodes_dir / f"{stem}_steps.csv", rows)
            _write_json(episodes_dir / f"{stem}_events.json", summary["events"])
            _write_json(episodes_dir / f"{stem}_summary.json", summary)
            episode_summaries.append(summary)
            all_events.extend(
                {"episode": episode_index, "episode_seed": int(seed), "terrain_family": terrain_family, **event}
                for event in summary["events"]
            )
    finally:
        try:
            replay_stack.__exit__(*sys.exc_info())
        finally:
            vec_env.training = original_training
            vec_env.norm_reward = original_norm_reward

    observed_families = list(dict.fromkeys(episode["terrain_family"] for episode in episode_summaries))
    enabled_families = list(terrain_families) if terrain_families else observed_families
    missing_families = [family for family in enabled_families if family not in observed_families]
    report = {
        "schema": "mesozoic.behavior-evaluation-diagnostics/v2",
        "purpose": "diagnostic evaluation; no acceptance or certification verdict",
        "protocol": {
            "episode_seeds": [int(seed) for seed in episode_seeds],
            "deterministic_actions": True,
            "normalization_statistics_frozen": True,
            "reward_normalization": False,
            "dt": dt,
            "horizon_steps": horizon_steps,
            "settling_base_s": SETTLE_BASE_S,
            "settling_yaw_rate_rad_s": yaw_rate_max,
            "heading_measurement": HEADING_MEASUREMENT,
            "dwell_s": DWELL_S,
            "stop_tracking_fraction": "all observed stop steps, per-step speed and absolute yaw rate",
            "stand_hold_fraction": "observed stop steps ending after each stop's settling allowance",
            "heading_summary_initial_exclusion_s": 1.0,
            "event_statistics": "descriptive; events within an episode are correlated",
            "mean_metric_weighting": "equal weight per observed episode",
            "terrain_selection": "balanced_round_robin" if terrain_families else "seeded_recipe",
            "terrain_family_order": enabled_families,
            "terrain_evaluation_weights": "equal coverage of enabled families, independent of training proportions"
            if terrain_families
            else "recipe selection for each seeded episode",
            "course_reached": "radial displacement diagnostic, separate from tracking and survival",
        },
        **_aggregate_episodes(episode_summaries),
        "terrain_coverage": {
            "enabled_families": enabled_families,
            "evaluated_families": observed_families,
            "missing_families": missing_families,
            "complete": not missing_families,
        },
        "by_terrain_family": {
            family: _aggregate_episodes(
                [episode for episode in episode_summaries if episode["terrain_family"] == family]
            )
            for family in enabled_families
        },
        "episodes": episode_summaries,
        "outputs": {
            "summary": str(output_dir / "evaluation_summary.json"),
            "episodes": str(output_dir / "episodes.csv"),
            "command_events": str(output_dir / "command_events.csv"),
            "episode_details": str(episodes_dir),
        },
    }
    _write_csv(
        output_dir / "episodes.csv",
        [
            {key: value for key, value in episode.items() if key not in ("events", "replay")}
            for episode in episode_summaries
        ],
    )
    if recorder is not None:
        report["outputs"]["replay_index"] = str(output_dir / "replays" / "index.json")
        report["outputs"]["replays"] = str(output_dir / "replays")
        _write_json(
            output_dir / "replays" / "index.json",
            {"schema": "mesozoic.behavior-replay-index/v1", "episodes": recorder.completed},
        )
    _write_csv(output_dir / "command_events.csv", all_events)
    _write_json(output_dir / "evaluation_summary.json", report)
    if robot_health:
        counts = panel.summary()
        if counts["affected_episodes"] or counts["coverage"] < 1:
            logging.getLogger(__name__).warning(
                "Robot behavior evaluation measured %d episodes (%.0f%% complete coverage). "
                "Episodes reaching 99%% of a simulated drive limit: %s. See %s.",
                counts["measured_episodes"],
                counts["coverage"] * 100,
                counts["affected_episodes"] if counts["measured_episodes"] else "unknown",
                health_path,
            )
        write_robot_health(
            health_path,
            {
                **raw_env.model_id.record(),
                "run_seed": raw_env.run_seed,
                "evaluation": counts,
                "episodes": health_episodes,
            },
        )
    return report
