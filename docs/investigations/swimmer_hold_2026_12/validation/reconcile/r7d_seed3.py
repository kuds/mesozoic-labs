"""Seed-3 A8 chatter (40 s, S7, scaled, delta 0.5%): convergence in dt for impl B (4, 2, 1, 0.5 ms) and impl A at
4 ms and 1 ms.  Is the 4 ms vs 1 ms gap a first-order timestep error or trajectory divergence?"""

import json
from pathlib import Path

import numpy as np
import rc
from r4_compare import episode, rotdiff

OUT_DIR = Path(__file__).resolve().parent / "out"
E = {}
for impl, dt in (("B", 0.004), ("B", 0.002), ("B", 0.001), ("B", 0.0005), ("A", 0.004), ("A", 0.001)):
    p = rc.Plant(impl, 0.005, "S7", "scaled", timestep=dt)
    k = int(round(0.004 / dt))
    if k > 1:
        s0 = p._step
        p._step = lambda d, s=s0, k=k: [s(d) for _ in range(k)]
    E[(impl, dt)] = episode(p, "chatter", 40.0, seed=3)
    print(impl, dt, "end com", np.round(E[(impl, dt)]["com"][-1] - E[(impl, dt)]["com"][0], 3), flush=True)
ref = E[("B", 0.0005)]
res = {}
for key, e in E.items():
    dc = np.linalg.norm(e["com"] - ref["com"], axis=1)
    dr = rotdiff(e["rot"], ref["rot"])
    res[f"{key[0]}_{key[1]}"] = dict(
        dcom_at_10_20_30_40=[float(dc[i]) for i in (100, 200, 300, 400)],
        max_dcom=float(dc.max()),
        max_drot=float(dr.max()),
    )
    print(key, "vs B 0.5 ms:", {kk: np.round(v, 3).tolist() for kk, v in res[f"{key[0]}_{key[1]}"].items()}, flush=True)
json.dump(res, open(f"{OUT_DIR}/r7d_seed3.json", "w"), indent=1)
