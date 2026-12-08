"""Validator-style trial loop (mirrors examples/shared/open_water.sample_swimmer) on a rc.Plant; dry-CoM metrics."""

import time

import mujoco
import numpy as np
import rc

from examples.nanaimoteuthis_haggarti.strokes import set_fin_controls
from examples.shared.open_water import SwimTrace


def run_trial(p, control, seconds, sample_hz=25.0, record=None):
    m = p.m
    dt = m.opt.timestep
    steps = round(seconds / dt)
    stride = max(1, round(1 / (dt * sample_hz)))
    d = mujoco.MjData(m)
    times, poses, centers, headings = [], [], [], []
    P = np.zeros(steps)
    flap_peak = pitch_peak = 0.0
    qv_peak = 0.0
    maxc = 0
    t0 = time.time()
    for s in range(steps + 1):
        if s % stride == 0 or s == steps:
            mujoco.mj_forward(m, d)
            times.append(d.time)
            poses.append(d.qpos.copy())
            centers.append(p.com(d))
            headings.append(d.xmat[p.root].reshape(3, 3)[:, 0].copy())
        maxc = max(maxc, d.ncon)
        if s < steps:
            control(m, d)
            p.step(d)
            P[s] = float(np.dot(d.actuator_force, d.actuator_velocity))
            f = np.abs(d.actuator_force)
            flap_peak = max(flap_peak, float(f[rc.FLAP_ACT].max()))
            pitch_peak = max(pitch_peak, float(f[rc.PITCH_ACT].max()))
            qv_peak = max(qv_peak, float(np.abs(d.qvel).max()))
    wall = time.time() - t0
    ok = (not np.any(d.warning.number)) and np.isfinite(poses).all()
    tr = SwimTrace(np.array(times), np.array(poses), np.array(centers), np.array(headings), maxc)
    met = tr.metrics()
    last = slice(steps - round(4.0 / dt), steps)
    met.update(
        power_W=float(P.mean()),
        power_last4_W=float(P[last].mean()),
        flap_peak_Nm=flap_peak,
        pitch_peak_Nm=pitch_peak,
        qvel_peak=qv_peak,
        ok=bool(ok),
        warnings=int(d.warning.number.sum()),
        wall_s=wall,
        us_per_step=wall / steps * 1e6,
    )
    return met, tr


def stroke(mode):
    return lambda m, d: set_fin_controls(m, d, mode)
