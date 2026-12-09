"""Timestep error on 40 s A8 chatter (S7, scaled, delta 0.5%), seeds 1-3: |CoM(4 ms) - CoM(1 ms)| at 10/20/30/40 s
and the largest over the run, for one plant (argv[1]: base or B)."""

import json
import sys
from pathlib import Path

import numpy as np
import rc
from r4_compare import episode, rotdiff

OUT_DIR = Path(__file__).resolve().parent / "out"
impl = sys.argv[1]
res = {}
for seed in (1, 2, 3):
    E = {}
    for dt in (0.004, 0.001):
        p = rc.Plant(impl, 0.005, "S7", "scaled", timestep=dt)
        if dt == 0.001:
            s0 = p._step
            p._step = lambda d, s=s0: [s(d) for _ in range(4)]
        E[dt] = episode(p, "chatter", 40.0, seed=seed)
    dc = np.linalg.norm(E[0.004]["com"] - E[0.001]["com"], axis=1)
    dr = rotdiff(E[0.004]["rot"], E[0.001]["rot"])
    disp = np.linalg.norm(E[0.001]["com"] - E[0.001]["com"][0], axis=1)
    res[seed] = dict(
        dcom_at_10_20_30_40=[float(dc[i]) for i in (100, 200, 300, 400)],
        max_dcom=float(dc.max()),
        max_drot_deg=float(dr.max()),
        disp_1ms_end=float(disp[-1]),
        dz_4ms=float(E[0.004]["com"][-1, 2] - E[0.004]["com"][0, 2]),
        dz_1ms=float(E[0.001]["com"][-1, 2] - E[0.001]["com"][0, 2]),
    )
    print(
        impl,
        seed,
        {k: (np.round(v, 3).tolist() if isinstance(v, list) else round(v, 3)) for k, v in res[seed].items()},
        flush=True,
    )
json.dump(res, open(f"{OUT_DIR}/r7c_dt_{impl}.json", "w"), indent=1)
