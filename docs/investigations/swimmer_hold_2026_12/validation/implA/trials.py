"""Validator-equivalent trials with a pluggable stepper (mirrors examples/shared/open_water.sample_swimmer:
25 Hz samples after mj_forward, control before every step), plus power, servo peaks and tracking."""

import sys
from functools import partial
from math import cos, pi, sin
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import added_mass_lagged as amA  # noqa: E402

from examples.nanaimoteuthis_haggarti.strokes import STROKE_PERIOD, set_fin_controls  # noqa: E402
from examples.shared.open_water import SwimTrace  # noqa: E402


def run(m, ctx, control, seconds=12.0, com="dry", keep=False):
    dt = m.opt.timestep
    steps = round(seconds / dt)
    stride = max(1, round(1 / (dt * 25.0)))
    body = m.body("mantle").id
    d = mujoco.MjData(m)
    amA.reset(ctx)
    times, poses, centers, heads = [], [], [], []
    P, F = np.zeros(steps), np.zeros((steps, m.nu))
    peak_qvel = 0.0
    max_con = 0
    for k in range(steps + 1):
        if k % stride == 0 or k == steps:
            mujoco.mj_forward(m, d)
            times.append(d.time)
            poses.append(d.qpos.copy())
            centers.append(amA.dry_com(d, ctx) if com == "dry" else d.subtree_com[body].copy())
            heads.append(d.xmat[body].reshape(3, 3)[:, 0].copy())
        max_con = max(max_con, d.ncon)
        if k < steps:
            control(m, d)
            amA.step(m, d, ctx)
            P[k] = d.actuator_force @ d.actuator_velocity
            F[k] = d.actuator_force
            peak_qvel = max(peak_qvel, float(np.abs(d.qvel).max()))
    ok = not (np.any(d.warning.number) or not np.isfinite(poses).all())
    tr = SwimTrace(np.array(times), np.array(poses), np.array(centers), np.array(heads), max_con)
    met = tr.metrics()
    tt = (np.arange(steps) + 1) * dt
    last = tt > seconds - 2 * STROKE_PERIOD - 1e-9
    flap = [a for a in range(m.nu) if m.joint(m.actuator_trnid[a, 0]).name.endswith("_flap")]
    pitch = [a for a in range(m.nu) if a not in flap]
    met.update(
        power_mean_W=float(P.mean()),
        power_last4s_W=float(P[last].mean()),
        flap_peak_Nm=float(np.abs(F[:, flap]).max()),
        pitch_peak_Nm=float(np.abs(F[:, pitch]).max()),
        flap_sat_frac=float((np.abs(F[:, flap]) >= 1800 * (1 - 1e-9)).mean()),
        peak_qvel=peak_qvel,
        stable=ok,
    )
    if keep:
        met["_trace"] = tr
    return met


def stroke(mode):
    return partial(set_fin_controls, mode=mode)


FLAP, FEATHER = 0.76, -0.67


def a4_control(schedule, design="A4", ramp=True):
    """schedule(k) -> action for decision k (0.1 s decisions); A4: ctrl = 1.25*a*published term (+0.3*b for A8)."""

    def ctl(m, d):
        k = int(d.time / 0.1 + 1e-9)
        a = schedule(k)
        ph = 2 * pi * d.time / STROKE_PERIOD
        S, C = sin(ph), cos(ph)
        c = np.array(
            [1.25 * a[0] * FLAP * S, 1.25 * a[1] * FEATHER * C, 1.25 * a[2] * FLAP * S, 1.25 * a[3] * FEATHER * C]
        )
        if design == "A8":
            c[0] += 0.3 * a[4]
            c[2] += 0.3 * a[5]
            c[1] += 0.3 * a[6]
            c[3] += 0.3 * a[7]
        d.ctrl[:] = np.clip(c, -1, 1)

    return ctl
