"""Check 2 (S2): effective whole-animal mass and inertia when pushed from rest.

Analytic: the 6x6 Lamb added inertia about the dry COM, mantle axes, summed over independent ellipsoids via the
geom-local Jacobians (the review's definition).  Dynamic: the animal at qpos0 (internal joints locked by a
large implicit damping, 1e7) is pushed from rest by each of six small wrenches about the dry COM (100 N or
100 N m, 0.2 s); the 6x6 mobility B = dxi / (impulse) gives M_eff = B^-1, compared with dry + Lamb.
Also: the same pushes with the joints free (diagonal impulse/dxi only), for information.
"""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import added_mass_lagged as amA

OUT_DIR = Path(__file__).resolve().parent / "out"

NAMES = ("roll", "pitch", "yaw", "surge", "sway", "heave")


def lamb_6x6(m):
    """(dry 6x6, added 6x6) about the dry COM, order (w, v_com), mantle axes == world at qpos0."""
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    hyd = [g for g in range(m.ngeom) if m.geom_fluid[g, 0] > 0 and m.geom_bodyid[g] > 0]
    MA = np.zeros((m.nv, m.nv))
    jp = np.zeros((3, m.nv))
    jr = np.zeros((3, m.nv))
    for g in hyd:
        mujoco.mj_jacGeom(m, d, jp, jr, g)
        R = d.geom_xmat[g].reshape(3, 3)
        J = np.vstack([R.T @ jr, R.T @ jp])
        W = m.opt.density * m.geom_fluid[g, 0] * np.r_[m.geom_fluid[g, 9:12], m.geom_fluid[g, 6:9]]
        MA += J.T @ (W[:, None] * J)
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, M)
    r = d.subtree_com[1] - d.xpos[1]
    S = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
    T = np.zeros((6, 6))
    T[:3, 3:] = np.eye(3)
    T[:3, :3] = S
    T[3:, :3] = np.eye(3)
    return T.T @ M[:6, :6] @ T, T.T @ MA[:6, :6] @ T


def push(added_mass, dt, lock=True, mag=100.0, dur=0.2):
    m, ctx = amA.make(0.0, fins="shipped", gains="shipped", added_mass=added_mass, timestep=dt)
    if lock:
        m.dof_damping[6:] = 1e7
    B = np.zeros((6, 6))
    B2 = np.zeros((6, 6))
    for j in range(6):
        d = mujoco.MjData(m)
        amA.reset(ctx)
        mujoco.mj_forward(m, d)
        n = round(dur / dt)
        for k in range(n):
            if k == n // 2:
                mujoco.mj_forward(m, d)
                c = amA.dry_com(d, ctx)
                om = d.cvel[1, :3].copy()
                xi_mid = np.r_[om, d.cvel[1, 3:] + np.cross(om, c - d.subtree_com[1])]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            c = amA.dry_com(d, ctx)
            w = np.zeros(6)
            w[j] = mag
            F, tau = w[3:], w[:3]
            d.xfrc_applied[:] = 0
            d.xfrc_applied[1, :3] = F
            d.xfrc_applied[1, 3:] = tau + np.cross(c - d.xipos[1], F)
            amA.step(m, d, ctx)
        mujoco.mj_forward(m, d)
        c = amA.dry_com(d, ctx)
        om = d.cvel[1, :3].copy()
        v = d.cvel[1, 3:] + np.cross(om, c - d.subtree_com[1])
        B[:, j] = np.r_[om, v] / (mag * dur)
        B2[:, j] = (np.r_[om, v] - xi_mid) / (mag * (dur - (n // 2) * dt))
    return B, np.linalg.inv(B), np.linalg.inv(B2)


out = {}
m, _ = amA.make(0.0, fins="shipped", gains="shipped", added_mass=False)
Mdry, MA = lamb_6x6(m)
out["analytic_dry_diag"] = np.diag(Mdry).tolist()
out["analytic_added_diag"] = np.diag(MA).tolist()
out["analytic_added_6x6"] = MA.tolist()
print("analytic (sum of independent ellipsoids, about dry COM, mantle axes)")
for i, nme in enumerate(NAMES):
    print(f"  {nme:6s} dry {Mdry[i, i]:8.1f}  added {MA[i, i]:8.1f}  added/dry {MA[i, i] / Mdry[i, i]:.3f}")
for am in (False, True):
    for dt in (0.004, 0.0005):
        B, Meff, Meff2 = push(am, dt)
        key = f"locked_am{am}_dt{dt}"
        added = Meff - Mdry
        added2 = Meff2 - Mdry
        print(f"{key}: second-half (0.1-0.2 s, lag settled) added diag", np.round(np.diag(added2), 1))
        out[key] = dict(
            Meff=Meff.tolist(),
            added_diag=np.diag(added).tolist(),
            added_diag_second_half=np.diag(added2).tolist(),
            rel_err_second_half_vs_lamb=(np.diag(added2) / np.diag(MA) - 1).tolist() if am else None,
            rel_err_vs_lamb_diag=(np.diag(added) / np.diag(MA) - 1).tolist() if am else None,
            max_offdiag_err=float(
                np.abs((added - (MA if am else 0)) - np.diag(np.diag(added - (MA if am else 0)))).max()
            ),
        )
        print(f"{key}: effective diag", np.round(np.diag(Meff), 1))
        print("   minus dry diag:", np.round(np.diag(added), 1), "  vs Lamb:", np.round(np.diag(MA), 1))
        print("   largest off-diagonal mismatch vs dry+Lamb:", round(out[key]["max_offdiag_err"], 2))
# free joints, diagonal only (information)
for am in (False, True):
    B, Meff, _ = push(am, 0.004, lock=False)
    out[f"free_am{am}"] = dict(diag_impulse_over_dxi=(1 / np.diag(B)).tolist())
    print(f"free joints am={am}: impulse/dxi diag", np.round(1 / np.diag(B), 1))
json.dump(out, open(f"{OUT_DIR}/v2_push.json", "w"), indent=1)
