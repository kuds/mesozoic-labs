"""Check 1 (added_mass=False is today's model bit for bit) and per-step timing."""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import added_mass_exact as amB
import lib
import mujoco
import numpy as np

from examples.nanaimoteuthis_haggarti import validate
from examples.shared.open_water import sample_swimmer

OUT_DIR = Path(__file__).resolve().parent / "out"

out = {}
# (a) model arrays identical
m0 = mujoco.MjModel.from_xml_path(str(amB.MODEL_PATH))
m1, ctx1 = amB.make(delta=0.0, fins="shipped", gains="shipped", added_mass=False)
same = all(
    np.array_equal(getattr(m0, f), getattr(m1, f))
    for f in (
        "body_gravcomp",
        "geom_fluid",
        "actuator_gainprm",
        "actuator_biasprm",
        "dof_armature",
        "body_mass",
        "opt.timestep" if False else "body_inertia",
    )
)
out["model_arrays_identical"] = bool(
    same and m0.opt.timestep == m1.opt.timestep and m0.opt.integrator == m1.opt.integrator
)
# (b) validator trials: run_validation vs my loop with amB.step
for tf in (1.0, 0.125):
    ref = validate.run_validation(timestep_factor=tf)
    m1, ctx1 = amB.make(delta=0.0, fins="shipped", gains="shipped", added_mass=False)
    m1.opt.timestep *= tf
    res = {}
    allsame = True
    for mode in ("locked", "straight", "left", "right"):
        met, tr, _ = lib.run_trial(m1, ctx1, lib.stroke(mode), 12.0)
        trref = sample_swimmer(m0 if tf == 1.0 else m1, "mantle", lib.stroke(mode), 12.0)
        bit = bool(np.array_equal(tr.qpos, trref.qpos) and np.array_equal(tr.com, trref.com))
        mref = ref["metrics"][mode]
        metsame = all(met[k] == mref[k] for k in mref)
        res[mode] = dict(
            qpos_trace_bitwise_equal=bit,
            metrics_equal_to_run_validation=metsame,
            forward_m=met["forward_m"],
            yaw_deg=met["yaw_deg"],
        )
        allsame &= bit and metsame
    out[f"timestep_factor_{tf}"] = dict(
        all_bitwise=allsame, trials=res, validator_passed=ref["passed"], validator_checks=ref["checks"]
    )
    print(tf, json.dumps(out[f"timestep_factor_{tf}"], indent=1))


# (c) timing at 4 ms, straight stroke, 2000 steps after 500 warm-up
def timeit(make_kwargs, n=3000, raw=False):
    m, ctx = amB.make(**make_kwargs)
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
    t2 = time.perf_counter()
    for _ in range(n):
        ctl(m, d)
    t3 = time.perf_counter()
    return ((t1 - t0) - (t3 - t2)) / n * 1e6


tm = {}
for rep in range(2):
    tm.setdefault("mj_step", []).append(timeit(dict(added_mass=False), raw=True))
    tm.setdefault("amB.step added_mass=False", []).append(timeit(dict(added_mass=False)))
    tm.setdefault("amB.step refresh every step", []).append(timeit(dict(added_mass=True)))
    tm.setdefault("amB.step refresh every 25 steps", []).append(timeit(dict(added_mass=True, refresh_every=25)))
m, ctx = amB.make()
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
t0 = time.perf_counter()
for _ in range(3000):
    amB.joint_added_mass(m, d, ctx)
tm["joint_added_mass alone"] = [(time.perf_counter() - t0) / 3000 * 1e6]
out["timing_us_per_step"] = {k: min(v) for k, v in tm.items()}
print(json.dumps(out["timing_us_per_step"], indent=1))
json.dump(out, open(f"{OUT_DIR}/t1_bitexact_timing.json", "w"), indent=1)
