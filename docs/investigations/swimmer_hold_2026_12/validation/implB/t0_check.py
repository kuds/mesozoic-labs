"""Unit checks: A vs mj_jacGeom reference, qM/M injection, realised acceleration vs dense solve."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import added_mass_exact as amB
import mujoco
import numpy as np

from examples.nanaimoteuthis_haggarti.strokes import set_fin_controls

m, ctx = amB.make(fins="shipped", gains="shipped")
d = mujoco.MjData(m)
# get to a generic moving state with the stock simulator
for i in range(1500):
    set_fin_controls(m, d, "left")
    mujoco.mj_step(m, d)
mujoco.mj_forward(m, d)
A = amB.joint_added_mass(m, d, ctx)
# reference with mj_jacGeom
Aref = np.zeros((m.nv, m.nv))
jp = np.zeros((3, m.nv))
jr = np.zeros((3, m.nv))
for k, g in enumerate(ctx.geoms):
    mujoco.mj_jacGeom(m, d, jp, jr, g)
    R = d.geom_xmat[g].reshape(3, 3)
    J = np.vstack([R.T @ jr, R.T @ jp])
    Aref += J.T @ np.diag(ctx.lam[k]) @ J
print("A vs mj_jacGeom ref: max abs diff", np.abs(A - Aref).max(), "max |A|", np.abs(A).max())
# sparsity check: A zero outside M pattern
M = np.zeros((m.nv, m.nv))
mujoco.mj_fullM(m, d, M)
pat = np.zeros((m.nv, m.nv), bool)
pat[ctx.qM_rows, ctx.qM_cols] = True
pat |= pat.T
print("A outside M pattern:", np.abs(A[~pat]).max())
# velocity-term consistency: MuJoCo's added-mass velocity force on one geom equals -(d/dt of momentum) terms; check lam vs geom_fluid
print("fin lam (kg, kg m2):", ctx.lam[list(ctx.geoms).index(m.geom("left_blade").id)].round(3))

# which array do mj_fullM / mj_factorM read?
for which in ("qM", "M"):
    dt_ = mujoco.MjData(m)
    dt_.qpos[:] = d.qpos
    mujoco.mj_step1(m, dt_)
    Mb = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, dt_, Mb)
    if which == "qM":
        dt_.qM[:] += A[ctx.qM_rows, ctx.qM_cols]
    else:
        dt_.M[:] += A[ctx.M_rows, ctx.M_cols]
    Ma = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, dt_, Ma)
    mujoco.mj_factorM(m, dt_)
    x = np.ones(m.nv)
    y = np.zeros(m.nv)
    mujoco.mj_solveM(m, dt_, y.reshape(1, -1), x.reshape(1, -1))
    print(
        f"inject into {which} only: fullM changed by {np.abs(Ma - Mb).max():.3g}; solveM matches M+A: {np.abs(y - np.linalg.solve(Mb + A, x)).max():.3g}, matches M: {np.abs(y - np.linalg.solve(Mb, x)).max():.3g}"
    )
# injection: does mj_factorM read qM or M?
d2 = mujoco.MjData(m)
d2.qpos[:] = d.qpos
d2.qvel[:] = d.qvel
d2.ctrl[:] = d.ctrl
d2.time = d.time
mujoco.mj_step1(m, d2)
M0 = np.zeros((m.nv, m.nv))
mujoco.mj_fullM(m, d2, M0)
amB._inject(m, d2, ctx, A)
M1 = np.zeros((m.nv, m.nv))
mujoco.mj_fullM(m, d2, M1)
print("qM after inject - (M0+A):", np.abs(M1 - (M0 + A)).max())
x = np.random.default_rng(0).standard_normal(m.nv)
y = np.zeros(m.nv)
mujoco.mj_solveM(m, d2, y.reshape(1, -1), x.reshape(1, -1))
print(
    "solveM uses M+A:",
    np.abs(y - np.linalg.solve(M0 + A, x)).max(),
    " vs M0:",
    np.abs(y - np.linalg.solve(M0, x)).max(),
)

# realised acceleration of one full step vs dense prediction
for integ in ("implicitfast", "euler"):
    m.opt.integrator = (
        mujoco.mjtIntegrator.mjINT_IMPLICITFAST if integ == "implicitfast" else mujoco.mjtIntegrator.mjINT_EULER
    )
    d3 = mujoco.MjData(m)
    d3.qpos[:] = d.qpos
    d3.qvel[:] = d.qvel
    d3.ctrl[:] = d.ctrl
    d3.time = d.time
    v0 = d3.qvel.copy()
    amB.step(m, d3, ctx)
    h = m.opt.timestep
    a_real = (d3.qvel - v0) / h
    f = d3.qfrc_smooth + d3.qfrc_constraint
    Mfull = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d3, Mfull)  # qM still holds M+A
    if integ == "implicitfast":
        D = np.zeros((m.nv, m.nv))
        for i in range(m.nv):
            for k in range(m.D_rowadr[i], m.D_rowadr[i] + m.D_rownnz[i]):
                D[i, m.D_colind[k]] = d3.qDeriv[k]
        print("  qDeriv asymmetry:", np.abs(D - D.T).max(), "max|D|", np.abs(D).max())
        pred = np.linalg.solve(Mfull - h * D, f)
        pred_sym = np.linalg.solve(Mfull - h * 0.5 * (D + D.T), f)
        # restricted to M sparsity
        Dm = np.where(pat, D, 0.0)
        pred_msp = np.linalg.solve(Mfull - h * 0.5 * (Dm + Dm.T), f)
        for nm, p in (("full D", pred), ("sym D", pred_sym), ("sym D on M pattern", pred_msp)):
            print(
                f"  {integ}: |a_real - (M+A-hD)^-1 f| [{nm}] = {np.abs(a_real - p).max():.3e}  (|a|max {np.abs(a_real).max():.3e})"
            )
        print("  explicit (M+A)^-1 f vs realised:", np.abs(a_real - np.linalg.solve(Mfull, f)).max())
        print(
            "  M0 check (Mfull - A == mujoco M):",
            np.abs(Mfull - A - M0).max() if np.allclose(d3.qpos, d.qpos) else "n/a",
        )
    else:
        damp = np.diag(m.dof_damping)
        pred = np.linalg.solve(Mfull + h * damp, f - 0)  # Euler: implicit joint damping only
        # mujoco Euler: qacc = (M + h B)^-1 (M qacc) where qacc from f includes -B v already
        print(
            f"  {integ}: |a_real - (M+A+hB)^-1 f| = {np.abs(a_real - pred).max():.3e}; explicit |a_real-(M+A)^-1 f| = {np.abs(a_real - np.linalg.solve(Mfull, f)).max():.3e}"
        )
