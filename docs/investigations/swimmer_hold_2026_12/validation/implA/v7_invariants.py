"""Extra check: in an ideal fluid with no gravity, damping or servos, the exact Kirchhoff multibody system
conserves E = KE_dry + sum_g 1/2 xi_g . diag(I_A, m_A) . xi_g + spring PE and the world impulse
P = M_dry v_com + sum_g R_g (m_A o v_g).  Random small initial velocity, 10 s."""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import added_mass_lagged as amA

OUT_DIR = Path(__file__).resolve().parent / "out"


def prep(am, dt):
    m, ctx = amA.make(0.0, fins="shipped", gains="shipped", added_mass=am, timestep=dt)
    for mm in (m,):
        mm.geom_fluid[:, 1:6] = 0
        mm.opt.viscosity = 0
        mm.opt.gravity[:] = 0
        mm.dof_damping[:] = 0
        mm.actuator_gainprm[:, 0] = 0
        mm.actuator_biasprm[:, :3] = 0
        mm.jnt_limited[:] = 0
    return m, ctx


def invariants(m0, ctx0, qpos, qvel):
    d = mujoco.MjData(m0)
    d.qpos[:] = qpos
    d.qvel[:] = qvel
    mujoco.mj_forward(m0, d)
    mujoco.mj_energyPos(m0, d)
    mujoco.mj_energyVel(m0, d)
    g = ctx0.g
    w = d.cvel[ctx0.gbody, :3]
    v = d.cvel[ctx0.gbody, 3:] + np.cross(w, d.geom_xpos[g] - d.subtree_com[ctx0.groot])
    R = d.geom_xmat[g].reshape(-1, 3, 3)
    wl = np.einsum("nji,nj->ni", R, w)
    vl = np.einsum("nji,nj->ni", R, v)
    ke_f = 0.5 * np.sum(ctx0.IA * wl * wl) + 0.5 * np.sum(ctx0.mA * vl * vl)
    mujoco.mj_subtreeVel(m0, d)
    P = ctx0.dry_total * d.subtree_linvel[1] + np.einsum("nij,nj->i", R, ctx0.mA * vl)
    return d.energy[1] + d.energy[0], ke_f, P


out = {}
for am in (False, True):
    for dt in (0.004, 0.002, 0.0005):
        m, ctx = prep(am, dt)
        m0, ctx0 = prep(False, dt)
        d = mujoco.MjData(m)
        amA.reset(ctx)
        rng = np.random.default_rng(3)
        d.qvel[:] = rng.normal(0, 0.15, m.nv)
        d.qvel[:3] = [0.4, 0.2, -0.1]
        n = round(10.0 / dt)
        every = round(0.25 / dt)
        rec = []
        for k in range(n + 1):
            if k % every == 0:
                rec.append(invariants(m0, ctx0, d.qpos, d.qvel))
            if k < n:
                amA.step(m, d, ctx)
        E = np.array([r[0] + r[1] for r in rec])
        Ed = np.array([r[0] for r in rec])
        P = np.array([r[2] for r in rec])
        row = dict(
            max_rel_E_total=float(np.abs(E / E[0] - 1).max()),
            max_rel_E_dry=float(np.abs(Ed / Ed[0] - 1).max()),
            max_rel_P=float(np.linalg.norm(P - P[0], axis=1).max() / np.linalg.norm(P[0])),
        )
        out[f"am{am}_dt{dt}"] = row
        print(
            f"added_mass={am!s:5s} dt={dt * 1e3:.1f} ms: max|E_total/E0-1| {row['max_rel_E_total']:.2e}  "
            f"max|E_dry/E0-1| {row['max_rel_E_dry']:.2e}  max|P-P0|/|P0| {row['max_rel_P']:.2e}",
            flush=True,
        )
json.dump(out, open(f"{OUT_DIR}/v7_invariants.json", "w"), indent=1)
