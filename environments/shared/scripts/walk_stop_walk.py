"""Continuous walk, brake and restart probe shared by the anatomical biped diagnostics."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Iterable
from contextlib import ExitStack
from typing import Any

import mujoco
import numpy as np

from environments.shared.behavior_evaluation import DWELL_S, SETTLE_BASE_S, first_tracking_dwell, summarize_episode
from environments.shared.config import build_env, load_stage_config
from environments.shared.gait import events
from environments.shared.gait.constants import DEBOUNCE_S
from environments.shared.gait.morphology import Morphology
from environments.shared.gait.recorder import EpisodeTrace, SubstepContactRecorder
from environments.shared.model_id import ModelId
from environments.shared.plant_contract import current_plant_identity

Predict = Callable[[np.ndarray], np.ndarray]
PHASE_NAMES = ("walk", "stop", "restart")


def phase_schedule(stop_s: float, restart_s: float) -> tuple[tuple[str, float], ...]:
    """Use the report's phase names for the requests at each species' transition times."""
    return tuple(zip(PHASE_NAMES, (0.0, stop_s, restart_s), strict=True))


def first_dwell_step(flags: Iterable[bool], dt: float) -> int | None:
    """First step of a full uninterrupted dwell in one event, including late acquisitions.

    Count elapsed time as in summarize_episode. A partial dwell rounded to the
    nearest step must not count. Each report timestamps the step at its start or end.
    """
    dwell = first_tracking_dwell(((index * dt, flag) for index, flag in enumerate(flags, 1)), dt)
    return dwell[0] if dwell is not None else None


def _segments(trace: EpisodeTrace, rows: list[dict], summary: dict, bars: dict) -> list[dict]:
    """Count landings on the continuous trace. Measure steady motion after 1 s per request."""
    dt = trace.dt
    down = events.down_mask(trace.leg_down_frac)
    debounce = events.steps_for(DEBOUNCE_S, dt)
    landings = [events.rising_edges(events.debounce(foot, debounce)) for foot in down.T]
    positions = np.vstack([trace.spawn_root_pos[:2], trace.root_pos[:, :2]])
    segments = []
    for name, event in zip(PHASE_NAMES, summary["events"], strict=True):
        begin = round(event["start_time_s"] / dt)
        start = begin + round(SETTLE_BASE_S / dt)
        end = begin + event["observed_steps"]
        target = event["desired_speed"]
        first = first_dwell_step((row["tracking_in_tolerance"] for row in rows[begin:end]), dt)
        segment = dict(
            phase=name,
            start_s=event["start_time_s"],
            target_mps=target,
            observed_s=event["observed_steps"] * dt,
            complete=event["observed_window_complete"],
            pelvis_tracking_status=event["status"],
            pelvis_tracking_acquired_s=event["acquisition_time_s"],
            allowance_s=event["settling_allowance_s"],
            first_dwell_start_s=first * dt if first is not None else None,
            response_observed=False,
        )
        segments.append(segment)
        if begin < end:
            segment["displacement_m"] = float(np.linalg.norm(positions[end] - positions[begin]))
        if end <= start:
            continue
        duration = (end - start) * dt
        delta = positions[end] - positions[start]
        heading = event["desired_heading"]
        forward = float(delta @ [math.cos(heading), math.sin(heading)]) / duration
        fraction = (
            float(np.mean([r["tracking_in_tolerance"] for r in rows[start:end]]))
            if target
            else event["stand_hold_fraction"]
        )
        support = float(np.all(down[start:end], axis=1).mean())
        counts = [int(np.sum((foot >= start) & (foot < end))) for foot in landings]
        rate = sum(counts) / (len(counts) * duration)
        drift = float(np.linalg.norm(delta))
        segment["after_settle"] = dict(
            duration_s=duration,
            displacement_m=drift,
            max_displacement_m=float(np.linalg.norm(positions[start : end + 1] - positions[start], axis=1).max()),
            forward_mps=forward,
            tracking_fraction=fraction,
            all_limb_support_fraction=support,
            touchdowns=dict(zip(trace.labels, counts, strict=True)),
            touchdown_rate_per_limb_hz=rate,
        )
        if target:
            # Slow commands can put a stationary pelvis inside the tracking tolerance.
            responsive = (
                fraction >= bars["min_cruise_tracking_fraction"]
                and forward >= bars["min_cruise_speed_ratio"] * target
                and min(counts) > 0
            )
        else:
            responsive = (
                fraction >= bars["min_stand_hold_fraction"]
                and drift <= bars["max_stand_displacement_m"]
                and support >= bars["min_stand_all_limb_support_fraction"]
                and rate <= bars["max_stand_touchdown_rate"]
            )
        segment["response_observed"] = event["observed_window_complete"] and event["settled"] and responsive
    return segments


def run(
    env: Any,
    seed: int,
    speed: float,
    mode: str,
    predict: Predict | None,
    *,
    model: ModelId,
    phases: tuple[tuple[str, float], ...],
    controller: Callable[[Any, bool], Callable[[], np.ndarray]],
) -> dict:
    """Issue external requests only at phase boundaries, including before the first action."""
    if mode not in ("switch", "nonstop", "zero", "checkpoint") or (mode == "checkpoint") != (predict is not None):
        raise ValueError("supply a predictor only for checkpoint mode")
    if not 0 < speed <= env.command_config.speed_scale:
        raise ValueError(f"speed must be positive and at most {env.command_config.speed_scale} m/s")
    env.reset(seed=seed)
    heading = env._heading()
    first_id = len(env.direction_controller.events)
    # Plan all requests up front so even a fall before the first stop leaves the missing phases visible.
    plan = [
        dict(
            event_id=first_id + i,
            start_time_s=t,
            desired_heading=heading,
            desired_speed=0.0 if name == "stop" else speed,
        )
        for i, (name, t) in enumerate(phases)
    ]
    switches = {round(e["start_time_s"] / env.dt): e["desired_speed"] for e in plan}
    zero = np.zeros(env.action_space.shape, dtype=np.float32)
    act = controller(env, True) if mode == "nonstop" else None
    rows = []
    with SubstepContactRecorder(env, Morphology.from_env(env, model)) as recorder:
        for step in range(env.max_episode_steps):
            if step in switches:
                obs = env.set_direction(heading, switches[step])
                if mode == "switch":
                    act = controller(env, bool(switches[step]))
            if predict is not None:
                action = predict(obs)
            else:
                action = zero if act is None else act()
            obs, reward, terminated, truncated, info = env.step(action)
            recorder.end_step(action, float(reward))
            rows.append(dict(info, terminated=terminated, truncated=truncated))
            if terminated or truncated:
                break
        trace = recorder.end_episode(terminated=terminated, truncated=truncated)
    summary = summarize_episode(
        rows,
        env.dt,
        planned_events=plan,
        horizon_steps=env.max_episode_steps,
        initial_heading=heading,
        yaw_rate_max=env.command_config.yaw_rate_max,
        settling_base_s=SETTLE_BASE_S,
        dwell_s=DWELL_S,
        window_fill_s=env.command_config.tracking_window_s,
    )
    bars = load_stage_config(model, "locomote")["curriculum_kwargs"]
    segments = _segments(trace, rows, summary, bars)
    return dict(
        seed=seed,
        elapsed_s=summary["duration_s"],
        full_horizon=summary["full_horizon"],
        termination_reason=summary["termination_reason"],
        fell=bool(terminated),
        sequence_observed=summary["full_horizon"] and all(s["response_observed"] for s in segments),
        segments=segments,
    )


def main(
    argv: list[str] | None,
    *,
    model_id: ModelId,
    description: str | None,
    default_speed: float,
    default_seed: int,
    probe: Callable[..., dict],
    load_sb3_checkpoint: Callable,
) -> None:
    parser = argparse.ArgumentParser(description=description)
    control = parser.add_mutually_exclusive_group()
    control.add_argument("--mode", choices=("zero", "switch", "nonstop"), default="switch")
    control.add_argument("--checkpoint", help="Trusted SB3 model .zip with matching VecNormalize sidecar")
    parser.add_argument("--seeds", nargs="+", type=int, default=[default_seed])
    parser.add_argument(
        "--speed", type=float, default=default_speed, help="Requested speed for both moving phases in m/s"
    )
    args = parser.parse_args(argv)
    mode = "checkpoint" if args.checkpoint else args.mode
    with ExitStack() as stack:
        env = build_env(model_id, "locomote")
        stack.callback(env.close)
        report = dict(
            diagnostic="walk_stop_walk",
            mujoco=mujoco.__version__,
            mode=mode,
            checkpoint=args.checkpoint,
            settle_s=SETTLE_BASE_S,
            dwell_s=DWELL_S,
        )
        predict = None
        if args.checkpoint:
            model, stats, path = load_sb3_checkpoint(
                args.checkpoint,
                None,
                lambda: build_env(model_id, "locomote"),
                plant_identity=current_plant_identity(model_id),
            )
            stack.callback(stats.close)
            report["vecnormalize"] = path

            def predict(obs: np.ndarray) -> np.ndarray:
                return np.asarray(model.predict(stats.normalize_obs(obs), deterministic=True)[0])

        report["runs"] = [probe(env, seed, args.speed, mode, predict) for seed in args.seeds]
    print(json.dumps(report, indent=2, allow_nan=False))
