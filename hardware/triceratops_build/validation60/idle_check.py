"""Paired idle-gesture checks. Run python -m hardware.triceratops_build.validation60.idle_check.

Angles are measured from 0.5 s, loads on the servos over the entire hold, at 1 kHz.
A foot must carry more than 5 N. These are simulation screens, not measured ratings.
"""

import csv
from pathlib import Path

import numpy as np

from hardware.triceratops_build.rl.trike_env import MODELS, TrikeEnv, TrikeEnvConfig

from .behavior import PERIOD, SEQUENCE
from .expression import AXES, RPM, STALL

DURATION = int(PERIOD)
CUES = dict(SEQUENCE)


def make_env(mode="auto", seed=600):
    """Seed 600 selects the nominal plant. Other seeds use the build's randomization."""
    config = TrikeEnvConfig(model_path=str(MODELS["trike60_C_closed_capsule_fore128"]), expression_mode=mode)
    if seed == 600:
        config = config.replace(
            domain_randomization=False,
            observation_noise=False,
            heading_drift_rw=0,
            reset_joint_noise=0,
            reset_sole_clearance=0,
            delay_steps_fixed=10,
        )
    env = TrikeEnv(config)
    env.reset(seed=seed, options={"command_speed": 0})
    return env


def hold(env, on_step=None):
    action = np.zeros(env.action_space.shape)
    cues = {round(t / env.dt): cue for t, cue in CUES.items()} if env.cfg.expression_mode == "auto" else {}
    for step in range(round(DURATION / env.dt)):
        if step in cues:
            env.set_expression(cues[step])
        _, _, terminated, truncated, info = env.step(action)
        if on_step is not None:
            on_step(env, info)
        if terminated or truncated:
            break
    return info


def sample(e):
    d = e.data
    return np.concatenate(
        (d.xpos[e._chassis, :2], d.xmat[e._chassis, 8:9], d.sensordata[e._touch_adr], d.actuator_force[e._leg_act])
    )


def stability(env, states):
    """Measure the hold after the first 0.5 seconds of settling."""
    window = np.asarray(states)[round(0.5 / env.physics_dt) :]
    if not len(window):
        return {}
    return dict(
        min_feet=(window[:, 3:7] > 5).sum(axis=1).min(),
        min_foot_N=window[:, 3:7].min(),
        tilt_deg=np.rad2deg(np.arccos(np.clip(window[:, 2], -1, 1))).max(),
        drift_mm=1000 * np.linalg.norm(window[:, :2] - window[0, :2], axis=1).max(),
        leg_rms_ratio=(np.sqrt(np.mean(window[:, -12:] ** 2, axis=0)) / env.continuous_torque).max(),
    )


def check(mode, seed):
    env = make_env(mode, seed)
    states, servos = [], []

    def capture(e):
        d, ids = e.data, e._other_act
        states.append(sample(e))
        servos.append((d.ctrl[ids], d.actuator_length[ids], d.actuator_force[ids], d.actuator_velocity[ids]))

    env.substep_hook = capture
    try:
        info = hold(env)
    finally:
        env.close()

    start = round(0.5 / env.physics_dt)
    row = dict(
        mode=mode,
        seed=seed,
        mass_kg=env.model.body_mass.sum(),
        delay_ms=1000 * env.delay_steps * env.physics_dt,
        seconds=info["time_s"],
        termination=info["termination"] or ("complete" if info["time_s"] >= DURATION else "truncated"),
    )
    row.update(stability(env, states))

    command, angle, force, velocity = np.asarray(servos).transpose(1, 0, 2)
    # First-order DC speed/torque limit in motoring, separate limits under braking.
    rpm = np.abs(velocity) * 30 / np.pi
    speed, load = rpm / RPM, np.abs(force) / STALL
    dc = np.where(force * velocity > 0, load + speed, np.maximum(load, speed)).max(axis=0)
    rms = np.sqrt(np.mean(force**2, axis=0))
    for j, axis in enumerate(AXES):
        item = dict(
            row,
            axis=axis,
            rms_Nm=rms[j],
            rms_ratio=rms[j] / (0.2 * STALL[j]),
            peak_Nm=np.abs(force[:, j]).max(),
            peak_rpm=rpm[:, j].max(),
            dc_ratio=dc[j],
        )
        for label, values in (("target", command), ("actual", angle)):
            deg = np.rad2deg(values[start:, j])
            item[label + "_min_deg"] = deg.min() if deg.size else None
            item[label + "_max_deg"] = deg.max() if deg.size else None
            item[label + "_span_deg"] = np.ptp(deg) if deg.size else None
        yield {k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v for k, v in item.items()}


if __name__ == "__main__":
    rows = [row for seed in range(600, 605) for mode in ("neutral", "auto") for row in check(mode, seed)]
    path = Path(__file__).parent / "results" / "idle_check.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} servo records to {path}")
