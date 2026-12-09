"""Checks of the complete model's ingredients.
(1) d/dt of geom-frame velocity components = J qacc + X (cdof_dot qvel)   (central differences)
(2) realised step acceleration = (M + A - h D)^-1 (f - c_A) for implicitfast, (M+A+hB)^-1 (f - c_A) for Euler
(3) ideal flow (drag, lift, viscosity off; no actuators, joint damping/stiffness, limits): energy
    1/2 qvel^T (M + A) qvel is conserved by the complete model, not by 'aonly' nor by stock MuJoCo.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import added_mass_exact as amB
import mujoco
import numpy as np

from examples.nanaimoteuthis_haggarti.strokes import set_fin_controls

OUT_DIR = Path(__file__).resolve().parent / "out"

out = {}
m, ctx = amB.make(fins="shipped", gains="shipped")
d = mujoco.MjData(m)
for i in range(1500):
    set_fin_controls(m, d, "left")
    mujoco.mj_step(m, d)
d.qvel[:] += np.random.default_rng(1).standard_normal(m.nv) * 0.3  # make all dofs move
mujoco.mj_forward(m, d)


def nu_all(m, dd):
    Xw, Jw = amB._geom_maps(m, dd, ctx)
    return np.einsum("gij,j->gi", Jw, dd.qvel)  # sqrt(Lambda)-weighted geom-frame velocity (some Lambda entries are 0)


def kin(dd):
    mujoco.mj_kinematics(m, dd)
    mujoco.mj_comPos(m, dd)
    mujoco.mj_comVel(m, dd)


# (1) central difference with a prescribed qacc
qacc = np.random.default_rng(2).standard_normal(m.nv)
h = 1e-6
nus = []
for sgn in (-1, 1):
    dd = mujoco.MjData(m)
    dd.qpos[:] = d.qpos
    dd.qvel[:] = d.qvel
    # second-order position update: q(t+-h) = q + v(+-h) + 0.5 a h^2  (via integratePos with averaged velocity)
    vavg = d.qvel + 0.5 * sgn * h * qacc
    mujoco.mj_integratePos(m, dd.qpos, vavg, sgn * h)
    dd.qvel[:] = d.qvel + sgn * h * qacc
    kin(dd)
    nus.append(nu_all(m, dd))
fd = (nus[1] - nus[0]) / (2 * h)
d0 = mujoco.MjData(m)
d0.qpos[:] = d.qpos
d0.qvel[:] = d.qvel
kin(d0)
Xw, Jw = amB._geom_maps(m, d0, ctx)
s = (ctx.mask * d0.qvel[None, :]) @ d0.cdof_dot
pred = np.einsum("gij,j->gi", Jw, qacc) + np.einsum("gij,gj->gi", Xw, s)
pred_aonly = np.einsum("gij,j->gi", Jw, qacc)
e1 = float(np.abs(fd - pred).max())
e2 = float(np.abs(fd - pred_aonly).max())
out["dnu_dt_fd_vs_Jqacc_plus_bias_maxabs"] = e1
out["dnu_dt_fd_vs_Jqacc_only_maxabs"] = e2
out["dnu_dt_scale"] = float(np.abs(fd).max())
print(
    f"(1) d/dt nu_g: |fd - (J qacc + X cdof_dot qvel)| = {e1:.2e};  |fd - J qacc| = {e2:.2e};  scale {np.abs(fd).max():.2e}"
)

# (2) realised step acceleration
for integ in ("implicitfast", "euler"):
    m.opt.integrator = (
        mujoco.mjtIntegrator.mjINT_IMPLICITFAST if integ == "implicitfast" else mujoco.mjtIntegrator.mjINT_EULER
    )
    d3 = mujoco.MjData(m)
    d3.qpos[:] = d.qpos
    d3.qvel[:] = d.qvel
    d3.ctrl[:] = d.ctrl
    d3.time = d.time
    d3.qfrc_applied[:] = 0.0
    v0 = d3.qvel.copy()
    # c_A at the pre-step state
    dpre = mujoco.MjData(m)
    dpre.qpos[:] = d.qpos
    dpre.qvel[:] = d.qvel
    kin(dpre)
    cA = amB.bias_force(m, dpre, ctx)
    amB.step(m, d3, ctx)
    hh = m.opt.timestep
    a_real = (d3.qvel - v0) / hh
    f = d3.qfrc_smooth + d3.qfrc_constraint  # qfrc_smooth includes the -c_A put in qfrc_applied
    Mf = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d3, Mf)  # M + A (still injected)
    if integ == "implicitfast":
        D = np.zeros((m.nv, m.nv))
        for i in range(m.nv):
            for k in range(m.D_rowadr[i], m.D_rowadr[i] + m.D_rownnz[i]):
                D[i, m.D_colind[k]] = d3.qDeriv[k]
        p = np.linalg.solve(Mf - hh * D, f)
    else:
        p = np.linalg.solve(Mf + hh * np.diag(m.dof_damping), f)
    out[f"realised_vs_dense_{integ}"] = float(np.abs(a_real - p).max())
    out[f"applied_restored_{integ}"] = bool(np.all(d3.qfrc_applied == 0))
    out[f"cA_in_force_{integ}"] = float(
        np.abs((d3.qfrc_smooth - (d3.qfrc_passive - d3.qfrc_bias + d3.qfrc_actuator)) + cA).max()
    )
    print(
        f"(2) {integ}: |a_realised - dense complete solve| = {out[f'realised_vs_dense_{integ}']:.2e} (|a| {np.abs(a_real).max():.2e}); "
        f"qfrc_applied restored {out[f'applied_restored_{integ}']}; c_A entered force: resid {out[f'cA_in_force_{integ}']:.1e}, |c_A| {np.abs(cA).max():.1f}"
    )
m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST


# (3) ideal-flow energy
def ideal(variant, am, dt=1e-4, T=2.0):
    mm, cc = amB.make(fins="shipped", gains="shipped", added_mass=am, timestep=dt, variant=variant)
    mm.geom_fluid[:, 1:6] = 0.0
    mm.opt.viscosity = 0.0
    mm.dof_damping[:] = 0.0
    mm.jnt_stiffness[:] = 0.0
    mm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION | mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
    mm.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    dd = mujoco.MjData(mm)
    dd.qvel[:] = np.random.default_rng(5).standard_normal(mm.nv) * 0.3
    dd.qvel[0:3] = [0.4, 0.1, -0.1]
    dd.qvel[3:6] = [0.2, -0.1, 0.15]
    cref = amB.Ctx(mm, True)

    def energy():
        mujoco.mj_forward(mm, dd)
        Mx = np.zeros((mm.nv, mm.nv))
        mujoco.mj_fullM(mm, dd, Mx)
        A = amB.joint_added_mass(mm, dd, cref)
        return 0.5 * dd.qvel @ (Mx + A) @ dd.qvel, 0.5 * dd.qvel @ Mx @ dd.qvel

    E0, K0 = energy()
    Es = []
    for k in range(int(round(T / dt))):
        amB.step(mm, dd, cc)
        if (k + 1) % int(round(0.5 / dt)) == 0:
            Es.append(energy())
    return E0, K0, Es


for label, variant, am in (
    ("stock MuJoCo", "full", False),
    ("aonly (M+A) qacc = f", "aonly", True),
    ("complete (full)", "full", True),
):
    E0, K0, Es = ideal(variant, am)
    rel = [float(e[0] / E0 - 1) for e in Es]
    relK = [float(e[1] / K0 - 1) for e in Es]
    out[f"ideal_energy_{label}"] = dict(E0_J=float(E0), rel_change_total_at_0p5s=rel, rel_change_dry_kinetic=relK)
    print(
        f"(3) {label:22s}: (1/2)v'(M+A)v changes by {', '.join(f'{x:+.2e}' for x in rel)} at 0.5,1,1.5,2 s; dry KE by {', '.join(f'{x:+.2e}' for x in relK)}"
    )
json.dump(out, open(f"{OUT_DIR}/t0b_bias_energy.json", "w"), indent=1)
