"""Latched A4 (amplitudes random +-1, changed only at stroke boundaries every 2 s; ctrl recomputed every 4 ms step
from the latched amplitudes and the phase), 40 s, S7, scaled, delta 0.5%: |CoM(4 ms) - CoM(1 ms)|, seeds 1-3.
argv[1]: base or B."""

import json
import sys
from math import pi
from pathlib import Path

import mujoco  # noqa: F401
import numpy as np
import rc
from r4_compare import rotdiff

OUT_DIR = Path(__file__).resolve().parent / "out"


def run(p, seed, T=40.0):
    m = p.m
    d = p.data()
    rng = np.random.default_rng(seed)
    dt = m.opt.timestep
    COM = [p.com(d)]
    ROT = [d.xmat[p.root].copy()]
    a = rng.choice([-1.0, 1.0], 4)
    n = int(round(T / dt))
    per = int(round(0.1 / dt))
    latch = int(round(2.0 / dt))
    for s in range(n):
        if s % latch == 0:
            a = rng.choice([-1.0, 1.0], 4)
        d.ctrl[:] = rc.actions_to_ctrl("A4", a, 2 * pi * d.time / 2.0)
        p.step(d)
        if (s + 1) % per == 0:
            COM.append(p.com(d))
            ROT.append(d.xmat[p.root].copy())
    return np.array(COM), np.array(ROT), bool(np.isfinite(d.qpos).all()), int(d.warning.number.sum())


impl = sys.argv[1]
res = {}
for seed in (1, 2, 3):
    E = {dt: run(rc.Plant(impl, 0.005, "S7", "scaled", timestep=dt), seed) for dt in (0.004, 0.001)}
    dc = np.linalg.norm(E[0.004][0] - E[0.001][0], axis=1)
    disp = np.linalg.norm(E[0.001][0] - E[0.001][0][0], axis=1)
    res[seed] = dict(
        dcom_at_10_20_30_40=[float(dc[i]) for i in (100, 200, 300, 400)],
        max_dcom=float(dc.max()),
        max_drot=float(rotdiff(E[0.004][1], E[0.001][1]).max()),
        disp_end=float(disp[-1]),
        finite=E[0.004][2],
        warn=E[0.004][3],
    )
    print(
        impl,
        seed,
        {k: (np.round(v, 3).tolist() if not isinstance(v, bool) else v) for k, v in res[seed].items()},
        flush=True,
    )
json.dump(res, open(f"{OUT_DIR}/r8_latched_dt_{impl}.json", "w"), indent=1)
