"""Reproduce the standing, randomized reset, speed and turning trials on level ground.

The stock walk is a fixed-speed, straight-ahead actuator controller. The
cadence trial also asks whether changing only its stride period can reach the
command. All controllers call env.step, and all measurements use live state.
"""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np

from environments.dibothrosuchus_elaphros.scripts.reference_walk import MODEL, ReferenceWalk
from environments.shared.config import build_env
from environments.shared.gait.locomotion_metrics import episode_locomotion_metrics
from environments.shared.gait.morphology import Morphology
from environments.shared.gait.recorder import SubstepContactRecorder
from environments.shared.gait.stance_track import yaw_pitch_roll
from environments.shared.paths import REPOSITORY_ROOT
from environments.shared.train_behaviors import create_behavior_env, read_recipe


def stand(env, seed):
    env.reset(seed=seed)
    recorder = SubstepContactRecorder(env, Morphology.from_env(env, MODEL))
    action = np.zeros(env.model.nu, np.float32)
    with recorder:
        while True:
            _, reward, terminated, truncated, info = env.step(action)
            recorder.end_step(action, reward)
            if terminated or truncated:
                break
        trace = recorder.end_episode(
            terminated=terminated, truncated=truncated, termination_reason=info.get("termination_reason", "")
        )
    # Recovery requires all four feet to remain loaded while the torso stays
    # quieter than 1 cm/s. Measure the last violation, including the reset.
    xyz = np.vstack((trace.spawn_root_pos, trace.root_pos))
    speed = np.linalg.norm(np.diff(xyz, axis=0), axis=1) / env.dt
    loaded = trace.leg_floor_mean > 0.01 * trace.body_weight_n
    unstable = np.flatnonzero((speed >= 0.01) | ~loaded.all(axis=1))
    settled = (int(unstable[-1]) + 1) * env.dt if unstable.size else 0.0
    duration = trace.length * trace.dt
    return {
        "seed": seed,
        "duration_s": duration,
        "reset_noise_scale": env.reset_noise_scale,
        "held_last_second": bool(not terminated and settled <= duration - 1 and trace.nonleg_floor_max.max() == 0),
        "settled_from_s": settled if settled < duration else None,
        "max_planar_drift_m": float(np.linalg.norm(xyz[:, :2] - xyz[0, :2], axis=1).max()),
        "final_torso_height_m": float(xyz[-1, 2]),
        "final_tail_tip_height_m": float(env.data.site_xpos[env.tail_tip_site_id, 2]),
        "final_snout_tip_height_m": float(env.data.site_xpos[env.snout_tip_site_id, 2]),
        "max_abs_pitch_roll_deg": np.rad2deg(np.abs(yaw_pitch_roll(trace.root_quat)[:, 1:]).max(axis=0)).tolist(),
        "nonleg_peak_load_n": float(trace.nonleg_floor_max.max()),
        "final_foot_forces_n": dict(zip(trace.labels, trace.leg_floor_mean[-1], strict=True)),
    }


def command_trial(env, speed=None, *, turn=0.0, cadence=False, seed=3042):
    """Use the external world target API. A fixed turn starts after three seconds."""
    env.reset(seed=seed)
    if speed is not None:
        env.set_direction(heading=0.0, speed=speed)
    walk = ReferenceWalk(env)
    if cadence:
        walk.cycle = replace(walk.cycle, period=walk.cycle.stride / speed)
    velocities, heading_errors, tracking, yaw_requests = [], [], [], []
    initial_xy = env.data.qpos[:2].copy()
    events = []
    zero = np.zeros(env.model.nu, np.float32)
    recorder = SubstepContactRecorder(env, Morphology.from_env(env, MODEL)).record_slip()
    with recorder:
        for step in range(env.max_episode_steps):
            if turn and step == round(3 / env.dt):
                env.set_direction(heading=turn, speed=speed)
            action = walk.action(env.data, env.dt) if np.any(env._command) else zero
            _, reward, terminated, truncated, info = env.step(action)
            recorder.end_step(action, reward)
            if not events or events[-1]["event"] != info["command_event_id"]:
                events.append(
                    {
                        "event": info["command_event_id"],
                        "at_s": round(step * env.dt, 3),
                        "requested_mps": info["desired_speed"],
                        "heading_deg": float(np.rad2deg(info["desired_heading"])),
                    }
                )
            events[-1]["final_actual_heading_deg"] = float(np.rad2deg(info["actual_heading"]))
            if step >= round((3 if turn else 0) / env.dt):
                velocities.append(info["actual_v_x"])
                heading_errors.append(info["tracking_error_heading"])
                yaw_requests.append(abs(info["command_yaw_rate"]))
                tracking.append(info["tracking_in_tolerance"])
            if terminated or truncated:
                break
        trace = recorder.end_episode(
            terminated=terminated, truncated=truncated, termination_reason=info.get("termination_reason", "")
        )
    gait = episode_locomotion_metrics(trace)
    loaded = trace.leg_floor_mean > 0.01 * trace.body_weight_n
    slip = np.where(loaded[:, None, :], trace.leg_slip_speed, np.nan)
    controller = "cadence-scaled reference" if cadence else "fixed reference"
    if all(event["requested_mps"] == 0 for event in events):
        controller = "zero residual home servos"
    return {
        "controller": controller,
        "seed": seed,
        "requested_speed_mps": speed,
        "command_events": events,
        "turn_deg": float(np.rad2deg(turn)),
        "duration_s": round((step + 1) * env.dt, 6),
        "full_horizon": truncated and not terminated,
        "termination": info.get("termination_reason", ""),
        "episode_nonleg_peak_load_n": float(trace.nonleg_floor_max.max()),
        "episode_slip_p95_mps": float(np.nanpercentile(slip, 95)),
        "minimum_limb_duty_after_1s": gait.min_limb_duty,
        "flight_fraction_after_1s": gait.flight_fraction,
        "net_x_m": float(env.data.qpos[0] - initial_xy[0]),
        "net_y_m": float(env.data.qpos[1] - initial_xy[1]),
        "mean_forward_mps": float(np.mean(velocities)) if velocities else None,
        "max_requested_yaw_rate_rad_s": max(yaw_requests, default=None),
        "final_heading_deg": float(np.rad2deg(info["actual_heading"])),
        "final_heading_error_deg": float(np.rad2deg(heading_errors[-1])) if heading_errors else None,
        "fraction_tracking": float(np.mean(tracking)) if tracking else None,
    }


def review():
    with build_env(MODEL, "stance", reset_noise_scale=0.0, max_episode_steps=3000) as env:
        neutral = stand(env, seed=0)
    with build_env(MODEL, "stance") as env:
        random = [stand(env, seed) for seed in range(12)]
    with build_env(MODEL, "locomotion") as env:
        locomotion_schedule = [command_trial(env, seed=seed) for seed in (3042, 3052)]
        offset = env.command_config.initial_heading_offset_max
        cruise_heading = [command_trial(env, env.command_config.speed_range[0], turn=sign * offset) for sign in (-1, 1)]
        speed_trials = [
            command_trial(env, speed, cadence=cadence)
            for speed in env.command_config.speed_range
            for cadence in (False, True)
        ]
    path = MODEL.path(REPOSITORY_ROOT / "configs") / "behaviors/follow_direction.toml"
    _, commands, terrain, kwargs = read_recipe(path, MODEL)
    with create_behavior_env(MODEL, commands=commands, terrain=terrain, run_seed=42, **kwargs) as env:
        # The recipe's cruise and maximum left/right turn; the schedule is overridden
        # only to compare equal and opposite commands at a reproducible step.
        steering_schedule = command_trial(env)
        turns = [command_trial(env, commands.cruise_speed, turn=sign * commands.turn_increment_max) for sign in (-1, 1)]
    return {
        "stand": neutral,
        "randomized_stands": random,
        "scheduled_locomotion": locomotion_schedule,
        "speed": speed_trials,
        "locomotion_heading_offsets": cruise_heading,
        "scheduled_follow_direction": steering_schedule,
        "steering": turns,
    }


if __name__ == "__main__":
    print(json.dumps(review(), indent=2, allow_nan=False))
