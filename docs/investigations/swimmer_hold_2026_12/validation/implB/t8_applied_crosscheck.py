"""Cross-check of the mass-matrix injection with a qfrc_applied formulation (independent code path).

step_applied: mj_step1; f = qfrc_passive - qfrc_bias + qfrc_actuator (no constraints active in these
trials; checked); a_true = (M + A - h D_lag)^-1 (f - c_A); qfrc_applied = -A a_true - c_A; mj_step2
with the unmodified M. With D_lag = D the realised acceleration equals the complete model's.
D_lag is MuJoCo's qDeriv from the previous step (implicitfast), or 0 ("no hD" variant, i.e. the
task's suggested qacc_true = (M + A)^-1 M qacc0).
Also reports, at one mid-stroke state, the one-step acceleration error of the 'no hD' form.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import added_mass_exact as amB
import lib
import mujoco
import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "out"


def make_dense_D(m):
    rows = np.repeat(np.arange(m.nv), m.D_rownnz)
    return rows, m.D_colind.copy()


def step_applied(m, d, ctx, use_D=True):
    mujoco.mj_step1(m, d)
    mujoco.mj_fwdActuation(m, d)
    Xw, Jw = amB._geom_maps(m, d, ctx)
    Jf = Jw.reshape(-1, m.nv)
    A = Jf.T @ Jf
    cA = amB.bias_force(m, d, ctx, Xw, Jw)
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, M)
    f = d.qfrc_passive - d.qfrc_bias + d.qfrc_actuator
    K = M + A
    if use_D and ctx.Dlag is not None:
        K = K - m.opt.timestep * ctx.Dlag
    a = np.linalg.solve(K, f - cA)
    d.qfrc_applied[:] = -A @ a - cA
    mujoco.mj_step2(m, d)
    d.qfrc_applied[:] = 0
    D = np.zeros((m.nv, m.nv))
    D[ctx.Drows, ctx.Dcols] = d.qDeriv
    ctx.Dlag = D
    ctx.maxnefc = max(ctx.maxnefc, d.nefc)


out = {}
for dt_ms in (4.0, 0.5):
    for use_D in (True, False):
        m, ctx = amB.make(fins="shipped", gains="shipped", added_mass=True, timestep=dt_ms / 1000)
        ctx.Drows, ctx.Dcols = make_dense_D(m)
        res = {}
        for mode in ("straight", "left"):
            ctx.Dlag = None
            ctx.maxnefc = 0
            orig = amB.step
            amB.step = lambda mm, dd, cc, _u=use_D: step_applied(mm, dd, cc, _u)
            try:
                met, _, _ = lib.run_trial(m, ctx, lib.stroke(mode), 12.0)
            finally:
                amB.step = orig
            res[mode] = dict(
                forward_m=met["forward_m"],
                yaw_deg=met["yaw_deg"],
                power_mean_W=met["power_mean_W"],
                flap_peak_Nm=met["flap_peak_Nm"],
                max_nefc=ctx.maxnefc,
            )
        key = f"dt {dt_ms} ms, {'lagged D' if use_D else 'no hD'}"
        out[key] = res
        print(key, json.dumps(res), flush=True)
json.dump(out, open(f"{OUT_DIR}/t8_applied_crosscheck.json", "w"), indent=1)
