"""Measurement core for the hold study under the complete added-mass model (m2).

Plant: full_am.make(delta, fins, gains, added_mass) (implementation B, frozen); every physics step is
full_am.step instead of mujoco.mj_step.  Decisions every 0.1 s, ctrl written once per decision and held for
0.1 s / timestep physics steps (25 x 4 ms by default), as jh.py (zoh) and hold_core.episode do.
Controllers: study B's phase-scheduled linear state feedback (hold_core.Policy, copied unchanged in prior/), which
reads the full simulator state (CoM depth error and vertical velocity, pitch, pitch rate, roll, roll rate, forward
position and velocity from spawn).
Designs: "A8"  = A4 amplitudes (1.25 a x published stroke term) + flap and feather biases (0.3 b), all every 0.1 s.
         "A8L" = A8 with the four amplitudes latched at stroke boundaries (t = 0, 2, 4 ... s, phase 0) and held for
                 the whole 2 s stroke; the four biases still update every 0.1 s.
         "A4", "A4L" likewise without biases.
Start conditions and metrics: as jh.py (fresh_start / apply_start copied verbatim below).
"""

import json
import os
import sys
from math import cos, pi, radians, sin
from pathlib import Path

import mujoco
import numpy as np

HF = str(Path(__file__).resolve().parents[1])
M2 = os.environ["SWIMMER_HOLD_OUT"]  # output folder; needs ctl/, logs/ and raw/ inside
sys.path.insert(0, HF)
import full_am  # noqa: E402
import hold_core as hb  # noqa: E402  (copy of study B's hold_core.py, unchanged)

NSAT = 1800.0
_M = {}


def get_model(delta, fins="S7", gains="scaled", added_mass=True, timestep=None):
    key = (round(delta, 8), fins, gains, bool(added_mass), timestep)
    if key not in _M:
        if timestep is None:
            _M[key] = full_am.make(delta, fins=fins, gains=gains, added_mass=added_mass)
        else:  # same frozen implementation, only opt.timestep changed
            _M[key] = full_am._impl.make(delta=delta, fins=fins, gains=gains, added_mass=added_mass, timestep=timestep)
    return _M[key]


# ---------------------------------------------------------------- jh.py start conditions (verbatim copy)
def fresh_start(seed, hard=False):
    rng = np.random.default_rng(seed)
    s = 6.0 if hard else 3.0
    return dict(
        roll=rng.uniform(-s, s),
        pitch=rng.uniform(-s, s),
        yaw=rng.uniform(-180, 180),
        hinge=rng.uniform(-(0.06 if hard else 0.04), (0.06 if hard else 0.04), 52),
        v=rng.uniform(-(0.02 if hard else 0.005), (0.02 if hard else 0.005), 3),
        w=rng.uniform(-(0.01 if hard else 0.005), (0.01 if hard else 0.005), 3),
    )


def apply_start(m, d, sc):
    if sc is not None:
        q = np.zeros(4)
        qz = np.array([cos(radians(sc["yaw"]) / 2), 0, 0, sin(radians(sc["yaw"]) / 2)])
        qy = np.array([cos(-radians(sc["pitch"]) / 2), 0, sin(-radians(sc["pitch"]) / 2), 0])
        qx = np.array([cos(radians(sc["roll"]) / 2), sin(radians(sc["roll"]) / 2), 0, 0])
        t = np.zeros(4)
        mujoco.mju_mulQuat(t, qz, qy)
        mujoco.mju_mulQuat(q, t, qx)
        d.qpos[3:7] = q
        d.qpos[7:] += sc["hinge"][: m.nq - 7]
        d.qvel[0:3] = sc["v"]
        d.qvel[3:6] = sc["w"]
    mujoco.mj_forward(m, d)


def start_of(seed):
    """seed 7001.. fresh; 8001.. hard (jh convention); other seeds fresh-distributed (search starts)."""
    if seed is None or seed == 0:
        return None
    return fresh_start(seed, hard=(8001 <= seed <= 8999))


# ---------------------------------------------------------------- policies
BASE = {"A8": "A8", "A8L": "A8", "A4": "A4", "A4L": "A4"}


def latched(design):
    return design.endswith("L")


def make_policy(design, theta, cruise=False):
    return hb.Policy(BASE[design], np.asarray(theta, float), cruise=cruise)


def n_params(design, cruise=False):
    return hb.n_params(BASE[design], cruise)


def embed_any(theta, design_from, design_to, cruise=False):
    return hb.embed(np.asarray(theta, float), BASE[design_from], BASE[design_to], cruise)


def tilt_deg(R):
    return float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))


# ---------------------------------------------------------------- episode
def episode(
    m, ctx, design, theta, seed, T=40.0, cruise_speed=0.0, stop_ez=None, stop_tilt=None, record=False, policy=None
):
    """Returns dict with per-decision arrays (k = 0..n, sampled after mj_forward at every decision boundary)
    and summary stats.  policy: optional callable(feat, phase, k, d) -> action (overrides theta)."""
    d = mujoco.MjData(m)
    apply_start(m, d, start_of(seed))
    root = m.body("mantle").id
    com0 = d.subtree_com[root].copy()
    R0 = d.xmat[root].reshape(3, 3)
    yaw0 = float(np.degrees(np.arctan2(R0[1, 0], R0[0, 0])))
    hd = np.array([cos(radians(yaw0)), sin(radians(yaw0))])
    pol = None if policy is not None else make_policy(design, theta, cruise=cruise_speed > 0)
    base = BASE[design] if design in BASE else design
    lat = latched(design)
    nsub = int(round(0.1 / m.opt.timestep))
    n = int(round(T / 0.1))
    dz = np.full(n + 1, np.nan)
    tilt = np.full(n + 1, np.nan)
    drift = np.full(n + 1, np.nan)
    along = np.full(n + 1, np.nan)
    yawerr = np.full(n + 1, np.nan)
    yawc = np.full(n + 1, np.nan)
    amag = []
    acts = []
    ctrls = []
    fmax = 0.0
    nsat = 0
    nsteps = 0
    ok = True
    t_end = n
    a_lat = None
    yprev = yaw0
    ycum = 0.0
    for k in range(n + 1):
        com = d.subtree_com[root]
        R = d.xmat[root].reshape(3, 3)
        dz[k] = com[2] - com0[2]
        tilt[k] = tilt_deg(R)
        drift[k] = float(np.hypot(*(com[:2] - com0[:2])))
        along[k] = float(np.dot(com[:2] - com0[:2], hd))
        yw = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
        yawerr[k] = (yw - yaw0 + 180) % 360 - 180
        ycum += (yw - yprev + 180) % 360 - 180
        yprev = yw
        yawc[k] = ycum
        if k == n:
            break
        if (stop_ez is not None and abs(dz[k]) > stop_ez) or (stop_tilt is not None and tilt[k] > stop_tilt):
            t_end = k
            break
        phase = 2 * pi * (k * 0.1) / hb.STROKE_PERIOD
        feat = hb.features(m, d, root, float(com0[2]), com0[:2].copy(), cruise_speed, k * 0.1, yaw0)[0]
        if policy is not None:
            a = np.asarray(policy(feat, phase, k, d), float)
        else:
            a = pol.act(feat, phase)
        if lat:
            if k % 20 == 0:
                a_lat = a[:4].copy()
            a = a.copy()
            a[:4] = a_lat
        amag.append(float(np.mean(np.abs(a))))
        ctrl = hb.actions_to_ctrl(base, a, phase)
        if record:
            acts.append(np.asarray(a, float).copy())
            ctrls.append(ctrl.copy())
        d.ctrl[:] = ctrl
        for _ in range(nsub):
            full_am.step(m, d, ctx)
            f = np.abs(d.actuator_force)
            fm = float(f.max())
            if fm > fmax:
                fmax = fm
            nsat += int(fm >= NSAT - 1e-6)
            nsteps += 1
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            ok = False
            t_end = k + 1
            break
        mujoco.mj_forward(m, d)
    res = dict(
        dz=dz,
        tilt=tilt,
        drift=drift,
        along=along,
        yawerr=yawerr,
        yawcum=yawc,
        n=n,
        t_end=t_end,
        ok=ok,
        amag=np.array(amag),
        fmax_frac=fmax / NSAT,
        sat_share=nsat / max(nsteps, 1),
        warn=int(d.warning.number.sum()),
        T=T,
        cruise_speed=cruise_speed,
    )
    if record:
        res["acts"] = np.array(acts)
        res["ctrls"] = np.array(ctrls)
    return res


def summarize(ep):
    """jh.py metrics on the recorded arrays (first t_end+1 samples are valid)."""
    n, te = ep["n"], ep["t_end"]
    full = ep["ok"] and te == n
    v = slice(0, te + 1) if ep["ok"] else slice(0, te)
    dz, tilt, drift = ep["dz"][v], ep["tilt"][v], ep["drift"][v]
    out = dict(
        full=bool(full),
        t_end=te * 0.1,
        worst_dz=float(np.nanmax(np.abs(dz))) if full else float("inf"),
        worst_tilt=float(np.nanmax(tilt)) if full else 180.0,
        drift_end=float(drift[-1]),
        drift_max=float(np.nanmax(drift)),
        mean_abs_a=float(np.mean(ep["amag"])) if len(ep["amag"]) else 0.0,
        fmax_frac=ep["fmax_frac"],
        sat_share=ep["sat_share"],
        warn=ep["warn"],
        ok=ep["ok"],
        dz_end=float(dz[-1]),
        yaw_turned_deg=float(ep["yawcum"][v][-1]),
    )
    if not full:  # keep the observed worst values for the record
        out["worst_dz_seen"] = float(np.nanmax(np.abs(dz)))
        out["worst_tilt_seen"] = float(np.nanmax(tilt))
    for b in (0.25, 0.5, 1.0):
        out[f"held_{b}"] = bool(full and out["worst_dz"] <= b and out["worst_tilt"] <= 15.0)
        bad = (np.abs(dz) > b) | (tilt > 15.0)
        out[f"exit_{b}"] = float(np.argmax(bad)) * 0.1 if bad.any() else (te * 0.1 if full else te * 0.1)
    out["inplace"] = bool(out["held_0.5"] and out["drift_max"] <= 2.0)
    out["loiter"] = bool(out["held_0.5"] and out["drift_max"] <= 5.0)
    if ep["cruise_speed"] > 0 and full:
        a = ep["along"]
        i10 = 100
        out["speed_ratio_10_T"] = float((a[-1] - a[i10]) / ((n - i10) * 0.1) / ep["cruise_speed"])
        out["worst_yaw_err"] = float(np.nanmax(np.abs(ep["yawerr"])))
        out["distance"] = float(a[-1])
    return out


def hold_time(ep, band):
    te = ep["t_end"]
    dz = ep["dz"][: te + 1]
    tl = ep["tilt"][: te + 1]
    bad = (np.abs(dz) > band) | (tl > 15.0)
    if bad.any():
        return float(np.argmax(bad)) * 0.1
    return te * 0.1


def score(ep, drift_w=10.0, drift_free=2.0):
    """Study B's hold_core.score on these arrays: hold time in the 1.0/0.5/0.25 m bands (tilt <= 15 deg) dominates
    (max 100); shaping on mean |dz| and tilt with a terminated episode keeping its worst error for the rest;
    drift_w points per metre of max drift beyond drift_free; 2 x mean |action|."""
    T = ep["n"] * 0.1
    s = 30 * hold_time(ep, 1.0) / T + 40 * hold_time(ep, 0.5) / T + 30 * hold_time(ep, 0.25) / T
    te = ep["t_end"]
    n_miss = ep["n"] - te
    ez = np.concatenate([np.minimum(np.abs(ep["dz"][1 : te + 1]), 1.5), np.full(n_miss, 1.5)])
    tl = np.concatenate([np.minimum(ep["tilt"][1 : te + 1], 45.0), np.full(n_miss, 45.0)])
    s -= 10 * float(np.mean(ez)) / 0.5 + 5 * float(np.mean(tl)) / 15.0
    s -= drift_w * max(float(np.nanmax(ep["drift"][: te + 1])) - drift_free, 0.0)
    s -= 2 * float(np.mean(ep["amag"])) if len(ep["amag"]) else 0.0
    return float(s)


def cruise_score(ep):
    """Study B's cruise.cruise_score on these arrays (speed ratio from 10 s)."""
    T = ep["n"] * 0.1
    s = 50 * hold_time(ep, 0.5) / T + 30 * hold_time(ep, 1.0) / T
    te = ep["t_end"]
    n_miss = ep["n"] - te
    ez = np.concatenate([np.minimum(np.abs(ep["dz"][1 : te + 1]), 1.5), np.full(n_miss, 1.5)])
    tl = np.concatenate([np.minimum(ep["tilt"][1 : te + 1], 45.0), np.full(n_miss, 45.0)])
    s -= 10 * float(np.mean(ez)) / 0.5 + 5 * float(np.mean(tl)) / 15.0
    s -= 2 * float(np.mean(np.minimum(np.abs(ep["yawerr"][1 : te + 1]), 30))) / 5.0
    if ep["ok"] and te == ep["n"]:
        a = ep["along"]
        i10 = 100
        r = (a[-1] - a[i10]) / ((ep["n"] - i10) * 0.1) / ep["cruise_speed"]
    else:
        r = 0.0
    s -= 100 * abs(r - 1.0)
    return float(s)


def aggregate(rows):
    agg = dict(n=len(rows))
    for b in (0.25, 0.5, 1.0):
        agg[f"held_{b}"] = sum(r[f"held_{b}"] for r in rows)
    agg["inplace"] = sum(r["inplace"] for r in rows)
    agg["loiter"] = sum(r["loiter"] for r in rows)
    for k in ("worst_dz", "worst_tilt", "drift_end", "drift_max", "fmax_frac", "sat_share"):
        agg[k] = max(r[k] for r in rows)
    agg["warn"] = sum(r["warn"] for r in rows)
    agg["mean_abs_a"] = float(np.mean([r["mean_abs_a"] for r in rows]))
    agg["min_exit_0.5"] = min(r["exit_0.5"] for r in rows)
    agg["all_full"] = all(r["full"] for r in rows)
    if any("worst_dz_seen" in r for r in rows):
        agg["worst_dz_seen"] = max(r.get("worst_dz_seen", r["worst_dz"]) for r in rows)
        agg["worst_tilt_seen"] = max(r.get("worst_tilt_seen", r["worst_tilt"]) for r in rows)
    if all("speed_ratio_10_T" in r for r in rows):
        agg["speed_ratio_min"] = min(r["speed_ratio_10_T"] for r in rows)
        agg["speed_ratio_max"] = max(r["speed_ratio_10_T"] for r in rows)
        agg["worst_yaw_err"] = max(r["worst_yaw_err"] for r in rows)
    return agg


def jdump(x):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    return json.dumps(x, default=conv)
