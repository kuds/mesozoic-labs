"""Wall time of one 120 s episode (published stroke as A4 a=0.8, 0.1 s decisions, ctrl held 25 x 4 ms,
mj_forward at every decision as jh.py does), S7 fins, scaled gains, delta 0.5%: full_am (impl B),
today's model (added_mass=False), and impl A for reference.  3 repeats each, interleaved."""

import hashlib
import json
import sys
import time
from math import pi
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import full_am
import rc

OUT_DIR = Path(__file__).resolve().parent / "out"


def ep(m, d, stepper, T=120.0):
    root = m.body("mantle").id
    z0 = d.subtree_com[root][2]
    t0 = time.perf_counter()
    for k in range(int(round(T / 0.1))):
        d.ctrl[:] = rc.actions_to_ctrl("A4", np.full(4, 0.8), 2 * pi * d.time / 2.0)
        for _ in range(25):
            stepper(d)
        mujoco.mj_forward(m, d)
    return time.perf_counter() - t0, float(d.subtree_com[root][2] - z0), bool(np.isfinite(d.qpos).all())


res = {"full_am": [], "today": [], "implA": []}
for rep in range(3):
    m, ctx = full_am.make(0.005, "S7", "scaled", True)
    d = full_am.new_data(m)
    res["full_am"].append(ep(m, d, lambda d_: full_am.step(m, d_, ctx)))
    m0, c0 = full_am.make(0.005, "S7", "scaled", False)
    d0 = full_am.new_data(m0)
    res["today"].append(ep(m0, d0, lambda d_: full_am.step(m0, d_, c0)))
    pA = rc.Plant("A", 0.005, "S7", "scaled")
    dA = pA.data()
    res["implA"].append(ep(pA.m, dA, pA.step))
    print(rep, {k: v[-1] for k, v in res.items()}, flush=True)
summ = {
    k: dict(best_s=min(x[0] for x in v), median_s=float(np.median([x[0] for x in v])), dz_m=v[0][1], finite=v[0][2])
    for k, v in res.items()
}
# today's model reproduced by full_am(added_mass=False)?  12 s straight, shipped fins/gains, 4 ms
from examples.nanaimoteuthis_haggarti.strokes import set_fin_controls  # noqa: E402
from examples.shared.open_water import sample_swimmer  # noqa: E402

m1, c1 = full_am.make(0.0, "shipped", "shipped", False)
tr = sample_swimmer(m1, "mantle", lambda mm, dd: set_fin_controls(mm, dd, "straight"), 12.0)
summ["added_mass_False_straight_fwd_m"] = tr.metrics()["forward_m"]
summ["sha256_frozen"] = hashlib.sha256(
    open(Path(__file__).resolve().parents[2] / "added_mass_exact.py", "rb").read()
).hexdigest()
print(json.dumps(summ, indent=1))
json.dump(dict(raw=res, summary=summ), open(f"{OUT_DIR}/r6_timing.json", "w"), indent=1)
