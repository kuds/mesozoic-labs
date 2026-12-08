"""Per-step cost at 4 ms (straight stroke, S7 fins, scaled gains), best of 3 repeats of 3000 steps."""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import added_mass_exact as amB
import lib
import mujoco
import numpy as np  # noqa: F401

OUT_DIR = Path(__file__).resolve().parent / "out"


def timeit(raw=False, n=3000, **kw):
    m, ctx = amB.make(**kw)
    d = mujoco.MjData(m)
    ctl = lib.stroke("straight")
    for _ in range(300):
        ctl(m, d)
        (mujoco.mj_step(m, d) if raw else amB.step(m, d, ctx))
    t0 = time.perf_counter()
    for _ in range(n):
        ctl(m, d)
        (mujoco.mj_step(m, d) if raw else amB.step(m, d, ctx))
    t1 = time.perf_counter()
    for _ in range(n):
        ctl(m, d)
    t2 = time.perf_counter()
    return ((t1 - t0) - (t2 - t1)) / n * 1e6


tm = {}
for rep in range(3):
    for key, kw in (
        ("mj_step (today's model)", dict(raw=True, added_mass=False)),
        ("step, added_mass=False", dict(added_mass=False)),
        ("step, complete, refresh every step", dict(added_mass=True)),
        ("step, complete, refresh every 25 steps (0.1 s)", dict(added_mass=True, refresh_every=25)),
        ("step, aonly (no bias term)", dict(added_mass=True, variant="aonly")),
    ):
        tm.setdefault(key, []).append(timeit(**kw))
m, ctx = amB.make()
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
parts = {}
t0 = time.perf_counter()
for _ in range(3000):
    Xw, Jw = amB._geom_maps(m, d, ctx)
parts["dense geom maps (X, J), validation only"] = (time.perf_counter() - t0) / 3000 * 1e6
t0 = time.perf_counter()
for _ in range(3000):
    Xc, Jc = amB._compact_maps(m, d, ctx)
parts["compact maps (X, J on ancestor dofs)"] = (time.perf_counter() - t0) / 3000 * 1e6
t0 = time.perf_counter()
for _ in range(3000):
    dM, dqM = amB._compact_A(ctx, Jc)
parts["compact A increments (bincount)"] = (time.perf_counter() - t0) / 3000 * 1e6
t0 = time.perf_counter()
for _ in range(3000):
    amB._compact_bias(m, d, ctx, Xc, Jc)
parts["compact c_A"] = (time.perf_counter() - t0) / 3000 * 1e6
t0 = time.perf_counter()
for _ in range(3000):
    Xw, Jw = amB._geom_maps(m, d, ctx)
parts["geom maps (X, J)"] = (time.perf_counter() - t0) / 3000 * 1e6
Jf = Jw.reshape(-1, m.nv)
t0 = time.perf_counter()
for _ in range(3000):
    A = Jf.T @ Jf
parts["A = J^T J"] = (time.perf_counter() - t0) / 3000 * 1e6
t0 = time.perf_counter()
for _ in range(3000):
    amB.bias_force(m, d, ctx, Xw, Jw)
parts["bias c_A"] = (time.perf_counter() - t0) / 3000 * 1e6
t0 = time.perf_counter()
for _ in range(3000):
    amB._inject(m, d, ctx, A)
parts["inject into M + mj_factorM"] = (time.perf_counter() - t0) / 3000 * 1e6
out = {"us_per_step_best_of_3": {k: min(v) for k, v in tm.items()}, "all_repeats": tm, "parts_us": parts}
print(json.dumps(out, indent=1))
json.dump(out, open(f"{OUT_DIR}/t7_timing.json", "w"), indent=1)
