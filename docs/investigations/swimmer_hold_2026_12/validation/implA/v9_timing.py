"""Per-step cost at 4 ms (S7 fins, scaled gains, published stroke): today's model with mujoco.mj_step vs the
complete model with amA.step, delta 0 and 0.5%.  Interleaved, 3 repeats of 5000 steps, median reported."""

import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import added_mass_lagged as amA

from examples.nanaimoteuthis_haggarti.strokes import set_fin_controls

OUT_DIR = Path(__file__).resolve().parent / "out"
cfg = {"today_mj_step": (0.0, False), "complete_delta0": (0.0, True), "complete_delta0.005": (0.005, True)}
res = {k: [] for k in cfg}
for rep in range(3):
    for k, (dl, am) in cfg.items():
        m, ctx = amA.make(dl, fins="S7", gains="scaled", added_mass=am)
        d = mujoco.MjData(m)
        n = 5000
        t0 = time.perf_counter()
        for i in range(n):
            set_fin_controls(m, d, "straight")
            if am:
                amA.step(m, d, ctx)
            else:
                mujoco.mj_step(m, d)
        res[k].append((time.perf_counter() - t0) / n * 1e6)
out = {k: float(np.median(v)) for k, v in res.items()}
for k, v in out.items():
    print(f"{k:22s} {v:6.1f} us/step  (120 s episode = 30000 steps: {v * 30000 / 1e6:.1f} s)")
json.dump(out, open(f"{OUT_DIR}/v9_timing.json", "w"), indent=1)
