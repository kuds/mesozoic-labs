"""Diagnostic for the 4 ms error on seed-3 A8 chatter (impl B): remove joint limits and/or actuator force limits
and compare 4 ms against 1 ms again.  argv[1] in {nolim, noforce, both, none}."""

import json
import sys
from pathlib import Path

import numpy as np
import rc
from r4_compare import episode, rotdiff

OUT_DIR = Path(__file__).resolve().parent / "out"
mode = sys.argv[1]
E = {}
for dt in (0.004, 0.001):
    p = rc.Plant("B", 0.005, "S7", "scaled", timestep=dt)
    m = p.m
    if mode in ("nolim", "both"):
        m.jnt_limited[1:] = 0
    if mode in ("noforce", "both"):
        m.actuator_forcelimited[:] = 0
    if dt == 0.001:
        s0 = p._step
        p._step = lambda d, s=s0: [s(d) for _ in range(4)]
    E[dt] = episode(p, "chatter", 40.0, seed=3)
dc = np.linalg.norm(E[0.004]["com"] - E[0.001]["com"], axis=1)
r = dict(
    dcom_at_10_20_30_40=[float(dc[i]) for i in (100, 200, 300, 400)],
    max_dcom=float(dc.max()),
    max_drot=float(rotdiff(E[0.004]["rot"], E[0.001]["rot"]).max()),
    fmax=E[0.004]["fmax"],
    lim_share=E[0.004]["lim_share"],
    qvel_peak=E[0.004]["qvel_peak"],
)
print(mode, {k: np.round(v, 3).tolist() for k, v in r.items()}, flush=True)
json.dump(r, open(f"{OUT_DIR}/r7e_diag_{mode}.json", "w"), indent=1)
