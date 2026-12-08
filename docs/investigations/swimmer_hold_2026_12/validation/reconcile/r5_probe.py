"""am_probe.py under the complete model.  Mantle welded to the world (solref 0.002), S7 fins, delta 0, 4 ms;
ctrl per 0.1 s decision held for 25 steps; force on the welded mantle = -qfrc_constraint of the free joint,
averaged over 4-10 s; My about the dry CoM at t=0 (positive = nose-down), as am_probe.py.  Free body at delta 0:
dry-CoM rise and pitch after 10 s.  Plants: today's model, the proxy (fins' geom_fluid[6:12] = 0), impl A, impl B;
shipped gains (as am_probe) and scaled gains."""

import json
import sys
from math import cos, pi, sin
from pathlib import Path

import mujoco
import numpy as np
import rc

OUT_DIR = Path(__file__).resolve().parent / "out"

PATS = {
    "stroke a=.8 (thrust)": lambda S, C: (0.8, 0.8, 0, 0),
    "A4 flap a=+S (lift)": lambda S, C: (S, 0, 0, 0),
    "A4 flap a=+S, feather a=+S": lambda S, C: (S, S, 0, 0),
    "A4 flap .8, feather a=S (double-freq feather couple)": lambda S, C: (0.8, S, 0, 0),
    "flap .8 + flap bias +1 (A6f/A8 lift)": lambda S, C: (0.8, 0, 1, 0),
    "flap 1 + flap bias +1": lambda S, C: (1.0, 0, 1, 0),
    "flap .8 + feather bias -1 (A6p couple)": lambda S, C: (0.8, 0, 0, -1),
    "flap 1 + flap bias +1 + feather bias -1": lambda S, C: (1.0, 0, 1, -1),
}


def ctrl(p, t):
    ph = 2 * pi * t / 2.0
    S, C = sin(ph), cos(ph)
    fA, pA, fB, pB = p(S, C)
    return np.clip(
        [1.25 * np.clip(fA, -1, 1) * 0.76 * S + 0.3 * fB, 1.25 * np.clip(pA, -1, 1) * -0.67 * C + 0.3 * pB] * 2, -1, 1
    )


def welded(impl, gains, pat):
    P = rc.Plant(impl, 0.0, "S7", gains, edit=rc.weld_mantle)
    m = P.m
    d = P.data()
    com = P.com(d).copy()
    F = []
    M = []
    fl = []
    ja = m.joint("left_flap").qposadr[0]
    jp = m.joint("left_pitch").qposadr[0]
    for k in range(100):
        d.ctrl[:] = ctrl(pat, d.time)
        for _ in range(25):
            P.step(d)
            if d.time > 4.0:
                f = -d.qfrc_constraint[0:3]
                tq = -d.qfrc_constraint[3:6]
                F.append(f.copy())
                M.append(tq - np.cross(com, f))
                fl.append((d.qpos[ja], d.qpos[jp]))
    F = np.mean(F, 0)
    M = np.mean(M, 0)
    fl = np.array(fl)
    return dict(
        Fx=float(F[0]),
        Fy=float(F[1]),
        Fz=float(F[2]),
        My=float(M[1]),
        Mx=float(M[0]),
        Mz=float(M[2]),
        flap_range=[float(fl[:, 0].min()), float(fl[:, 0].max())],
        pitch_range=[float(fl[:, 1].min()), float(fl[:, 1].max())],
        finite=bool(np.isfinite(d.qpos).all()),
        warn=int(d.warning.number.sum()),
    )


def free(impl, gains, pat):
    P = rc.Plant(impl, 0.0, "S7", gains)
    m = P.m
    d = P.data()
    z0 = P.com(d)[2]
    x0 = P.com(d)[0]
    for k in range(100):
        d.ctrl[:] = ctrl(pat, d.time)
        for _ in range(25):
            P.step(d)
    mujoco.mj_forward(m, d)
    R = d.xmat[P.root].reshape(3, 3)
    return dict(
        rise=float(P.com(d)[2] - z0),
        dx=float(P.com(d)[0] - x0),
        pitch=float(np.degrees(np.arcsin(R[2, 0]))),
        finite=bool(np.isfinite(d.qpos).all()),
    )


impls = sys.argv[1].split(",")
gains_list = sys.argv[2].split(",")
tag = sys.argv[3]
res = {}
for gains in gains_list:
    for impl in impls:
        for lab, pat in PATS.items():
            w = welded(impl, gains, pat)
            fr = free(impl, gains, pat)
            res[f"{impl}|{gains}|{lab}"] = dict(welded=w, free=fr)
            print(
                f"{impl:5s} {gains:7s} {lab:52s} Fx {w['Fx']:+7.1f} Fz {w['Fz']:+7.1f} My {w['My']:+7.1f} | flap [{w['flap_range'][0]:+.2f},{w['flap_range'][1]:+.2f}]"
                f" | free rise {fr['rise']:+.3f} m dx {fr['dx']:+.3f} pitch {fr['pitch']:+.1f}",
                flush=True,
            )
            json.dump(res, open(f"{OUT_DIR}/r5_probe_{tag}.json", "w"), indent=1)
