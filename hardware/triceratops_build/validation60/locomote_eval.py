"""Single fixed requests on the flat 60 cm build. Simulation diagnostics only.

Path, signed progress, heading and drive peaks cover the full episode.
Measured gait and projected cruise speed exclude the first two seconds.
Standing support and tracking exclude the first second. Cruise tracking
uses the walk panel's heading allowance and 1.10 s window fill.
"""

import math
from itertools import product

import numpy as np

from environments.shared.curriculum.command_tracking_gate import SETTLE_BASE_S, SPEED_SETTLE_S, STAND_SETTLE_S

from .locomote import COMMANDS

SECONDS = 20
CASES = tuple(
    (seed, speed, offset)
    for seed, (speed, offset) in enumerate(
        product((0.1125, 0.075, 0.15, 0.1125), (0.0, 0.13, -0.13, 0.26, -0.26)), 1201
    )
) + tuple((seed, 0.0, 0.0) for seed in range(1221, 1226))


def _swings(down, debounce):
    """Complete unloaded intervals only. Ignore initial drops and unfinished swings."""
    edges = np.diff(down.astype(np.int8))
    off = np.flatnonzero(edges == -1) + 1
    on = np.flatnonzero(edges == 1) + 1
    if len(down) and not down[0]:
        on = on[1:]
    return [(a, b) for a, b in zip(off, on) if b - a >= debounce]


def _feet(loads, height, start, dt, threshold, debounce):
    # Count the Gym's 2 N, 10 ms touchdowns separately from the longer swings
    # in expression.measure. Only count repeat landings after the warm-up.
    events, counts = [], {}
    for i, foot in enumerate(("LF", "RF", "LH", "RH")):
        contacts = _swings(loads[:, i] > threshold, debounce)
        counts["touchdowns_" + foot] = sum(int(b >= start) for _, b in contacts)
        for a, b in _swings(loads[:, i] > 5, round(0.030 / dt)):
            if b >= start:
                events.append((b, foot, height[a:b, i].max()))
    events.sort()
    # Require two full cycles, distinct beats and real sole lift. A tiny
    # unloading or near-synchronous diagonal landing cannot establish a walk.
    successor = {"LH": "LF", "LF": "RH", "RH": "RF", "RF": "LH"}
    valid = sum(int(successor[a[1]] == b[1] and (b[0] - a[0]) * dt >= 0.030) for a, b in zip(events, events[1:]))
    peaks = np.array([z for _, _, z in events])
    clear = int(np.count_nonzero(peaks >= 0.002))
    return dict(
        **counts,
        touchdowns=sum(counts.values()),
        swings=len(events),
        clear_swings=clear,
        min_clearance_mm=1000 * peaks.min() if peaks.size else None,
        median_clearance_mm=1000 * np.median(peaks) if peaks.size else None,
        order_fraction=valid / (len(events) - 1) if len(events) > 1 else None,
        four_beat=clear == len(events) >= 8 and valid == len(events) - 1,
    )


def _tracking(flags, times, speed, offset, yaw_rate_max):
    if speed:
        allowance = SETTLE_BASE_S + abs(offset) / yaw_rate_max + COMMANDS.tracking_window_s
        selected = np.asarray(times) >= allowance
    else:
        selected = np.asarray(times) > STAND_SETTLE_S + 1e-9
    hits = int(np.count_nonzero(np.asarray(flags)[selected]))
    n = int(selected.sum())
    return dict(tracking_hits=hits, tracking_steps=n, tracking_fraction=hits / n if n else None)


def trial(env, policy, seed, speed, offset, on_step=None):
    """Evaluate one fixed heading offset (rad) and speed (m/s). The caller owns env."""
    obs, _ = env.reset(seed=seed, options={"command_target": (offset, speed), "delay_steps": 10})
    m, d, dt = env.model, env.data, env.physics_dt
    heading = env._heading + offset
    forward = np.array([math.cos(heading), math.sin(heading)])
    origin = d.xpos[env._chassis, :2].copy()
    legs, soles = env._leg_act, env._soles
    radius, half_length = m.geom_size[soles, :2].T
    n = round(SECONDS / dt)
    path, loads, height = np.empty((n + 1, 2)), np.empty((n, 4)), np.empty((n, 4))
    torque, velocity, air = np.empty((n, 12)), np.empty((n, 12)), np.empty(n, bool)
    path[0] = origin
    i = 0
    previous = env.substep_hook

    def capture(e):
        nonlocal i
        if previous is not None:
            previous(e)
        path[i + 1] = d.xpos[e._chassis, :2]
        loads[i] = d.sensordata[e._touch_adr]
        # The lowest point of each capsule, including tilt of its long axis.
        height[i] = d.geom_xpos[soles, 2] - radius - half_length * abs(d.geom_xmat[soles, 8])
        air[i] = e._floor not in d.contact.geom
        torque[i] = d.actuator_force[legs]
        velocity[i] = d.actuator_velocity[legs]
        i += 1

    flags, times, clipped = [], [], []
    env.substep_hook = capture
    try:
        for tick in range(round(SECONDS / env.dt)):
            action = np.asarray(policy(obs), dtype=float)
            if action.shape != (12,) or not np.isfinite(action).all():
                raise ValueError("Expected 12 finite leg actions")
            obs, _, terminated, truncated, info = env.step(action)
            if tick == 0:
                event_id = info["command_event_id"]
            if info["command_event_id"] != event_id:
                raise ValueError("The fixed request changed during evaluation")
            flags.append(info["locomote_tracking_ok"])
            times.append(info["time_s"])
            clipped.append(info["target_clipped"])
            if on_step is not None:
                on_step(env, info)
            if terminated or truncated:
                break
    finally:
        env.substep_hook = previous

    start = round((SPEED_SETTLE_S if speed else STAND_SETTLE_S) / dt)
    travel = path[i] - origin
    progress = travel @ forward
    error = info["actual_heading"] - heading
    ratio = abs(torque[:i]) / m.actuator_forcerange[legs, 1]
    rpm = abs(velocity[:i]).max(axis=0) * 30 / np.pi
    # DRIVES.md: only the two front flexion drives are X6s.
    x6 = np.array(["fore_flexion" in m.actuator(int(a)).name for a in legs])
    rms = np.sqrt(np.mean(torque[:i] ** 2, axis=0))
    complete = not terminated and i == n
    row = dict(
        seed=seed,
        speed=speed,
        offset=offset,
        seconds=times[-1],
        complete=complete,
        fell=bool(terminated),
        termination=info["termination"] or ("complete" if complete else "short"),
        event_id=event_id,
        target_clipped=any(clipped),
        target_clip_fraction=np.mean(clipped),
        path_m=np.linalg.norm(np.diff(path[: i + 1], axis=0), axis=1).sum(),
        progress_m=progress,
        avg_mps=progress / times[-1],
        cruise_mps=(path[i] - path[start]) @ forward / ((i - start) * dt) if speed and i > start else None,
        lateral_m=abs(travel @ [-forward[1], forward[0]]),
        heading_error_deg=abs(math.degrees(math.remainder(error, 2 * math.pi))),
        min_foot_N=loads[start:i].min() if i > start else None,
        flight_fraction=air[start:i].mean() if i > start else None,
        leg_rms_ratio=(rms / env.continuous_torque).max(),
        peak_drive_ratio=ratio.max(),
        saturation_fraction=(ratio >= env.cfg.saturation_frac).mean(),
        x4_rpm=rpm[~x6].max(),
        x6_rpm=rpm[x6].max(),
        speed_ratio=(rpm / np.where(x6, 107.8, 83)).max(),
    )
    row.update(_tracking(flags, times, speed, offset, env.cfg.cmd_yaw_rate_max))
    row.update(_feet(loads[:i], height[:i], start, dt, env.cfg.contact_threshold_n, env._debounce_steps))
    return {k: float(v) if isinstance(v, np.floating) else v for k, v in row.items()}
