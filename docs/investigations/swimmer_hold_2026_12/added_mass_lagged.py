"""Complete added-mass model for the Nanaimoteuthis swimmer, implementation A.

"Real water mass plus a lagged anisotropic correction" (review S4's first implementation, and the fix
described in docs/KNOWN_ISSUES.md).  Nothing in the repository is edited; the model is changed after loading.

Physics (per hydro geom g, geom frame, MuJoCo's convention from engine_passive.c):
  MuJoCo 3.10 applies, at the geom centre, in the geom frame, with m_A = coef*rho*geom_fluid[6:9] and
  I_A = coef*rho*geom_fluid[9:12] (coef = geom_fluid[0]) and the local twist (w, v) from
  mj_objectVelocity(..., mjOBJ_GEOM, flg_local=1):
      force  = (m_A o v) x w
      torque = (m_A o v) x v + (I_A o w) x w
  and passes local_accels = NULL, so the acceleration reaction  -m_A o dv/dt,  -I_A o dw/dt  is missing
  (dv/dt, dw/dt are derivatives of the geom-frame components, as in Kirchhoff's equations).

  This module adds, per hydro geom, a real point mass m_iso = max(m_A) at the geom centre and the geom-aligned
  rotational inertia I_A about the geom centre (both enter MuJoCo's mass matrix, so they are integrated
  implicitly).  That real piece produces the inertial reaction
      -m_iso (dv/dt + w x v)          (force)       -(I_A o dw/dt + w x (I_A o w))   (torque)
  The explicit correction applied each step (xfrc_applied, at the geom centre) is
      force  = (m_iso - m_A) o a_lag + m_iso (w x v)
      torque = w x (I_A o w)
  where a_lag is the backward difference of the geom-frame linear velocity over the previous step.  The sum is
  MuJoCo's velocity terms (unchanged) + the Kirchhoff acceleration term, with only (m_iso - m_A) o dv/dt lagged
  by one step.  m_iso - m_A is positive semi-definite and smaller than the implicit m_iso, so the lagged
  recursion contracts.  The rotational part is exact (no lag).

  Weight: each gravity-compensated body b keeps a net weight of delta * M_dry_b * g:
      gravcomp_b = 1 - delta * M_dry_b / M_b      (M_b = dry + added water mass)
  MuJoCo applies weight and gravcomp at the (new) body COM.  Adding water at the geom centres moves the COM of
  the mantle (two hydro geoms of different shape); for every body whose COM moved, step() adds the couple that
  moves the net weight back to the dry COM (zero when delta = 0).  Single-geom bodies do not move.

  The velocity terms come from geom_fluid and the geom kinematics only, so adding real mass leaves them
  unchanged (checked in v0_checks.py: qfrc_fluid agrees to round-off at random states).
"""

from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[3]
MODEL_PATH = REPO / "examples/nanaimoteuthis_haggarti/model.xml"
S7_COEFS = (0.5, 0.25, 0.5, 1.0, 0.0)
FIN_GEOMS = ("left_blade", "right_blade")
SCALED_GAINS = {"flap": (26800.0, 1133.0), "pitch": (5560.0, 262.0)}
DRY_TOTAL = 2842.0  # nominal; make() uses the compiled dry total


class Ctx:
    pass


def _mat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def _set_gains(m, which):
    for a in range(m.nu):
        jname = m.joint(m.actuator_trnid[a, 0]).name
        kind = "flap" if jname.endswith("_flap") else "pitch"
        kp, kv = SCALED_GAINS[kind]
        m.actuator_gainprm[a, 0] = kp
        m.actuator_biasprm[a, 1] = -kp
        m.actuator_biasprm[a, 2] = -kv


def make(delta=0.0, fins="S7", gains="scaled", added_mass=True, timestep=None, model_path=MODEL_PATH):
    """Return (m, ctx).  added_mass=False, delta=0, fins='shipped', gains='shipped' is today's model exactly.

    timestep: optional override of m.opt.timestep (the lag uses m.opt.timestep at each step, so it may also be
    changed on the returned model before stepping).
    """
    if fins not in ("S7", "shipped") or gains not in ("scaled", "shipped"):
        raise ValueError("fins must be 'S7' or 'shipped'; gains 'scaled' or 'shipped'")
    m = mujoco.MjModel.from_xml_path(str(model_path))
    if timestep is not None:
        m.opt.timestep = timestep
    if fins == "S7":
        for name in FIN_GEOMS:
            m.geom_fluid[m.geom(name).id, 1:6] = S7_COEFS
    if gains == "scaled":
        _set_gains(m, gains)

    ctx = Ctx()
    ctx.delta = float(delta)
    ctx.active = bool(added_mass)
    ctx.dry_mass = m.body_mass.copy()
    ctx.dry_ipos = m.body_ipos.copy()
    ctx.dry_total = float(m.body_mass.sum())
    ctx.gc_bodies = np.flatnonzero(m.body_gravcomp > 0)
    hydro = np.array([g for g in range(m.ngeom) if m.geom_fluid[g, 0] > 0 and m.geom_bodyid[g] > 0])
    rho = m.opt.density
    coef = m.geom_fluid[hydro, 0][:, None]
    ctx.g = hydro
    ctx.gbody = m.geom_bodyid[hydro].copy()
    ctx.groot = m.body_rootid[ctx.gbody].copy()
    ctx.mA = coef * rho * m.geom_fluid[hydro, 6:9]
    ctx.IA = coef * rho * m.geom_fluid[hydro, 9:12]
    ctx.miso = ctx.mA.max(axis=1)
    ctx.resid = ctx.miso[:, None] - ctx.mA  # >= 0
    ctx.prev_vl = None
    ctx.t_next = None
    ctx.added = {}

    if added_mass:
        for b in sorted(set(ctx.gbody.tolist())):
            Rb = _mat(m.body_iquat[b])
            parts = [(m.body_mass[b], m.body_ipos[b].copy(), Rb @ np.diag(m.body_inertia[b]) @ Rb.T)]
            for k in np.flatnonzero(ctx.gbody == b):
                gid = hydro[k]
                Rg = _mat(m.geom_quat[gid])
                parts.append((ctx.miso[k], m.geom_pos[gid].copy(), Rg @ np.diag(ctx.IA[k]) @ Rg.T))
            Mt = sum(p[0] for p in parts)
            ct = sum(p[0] * p[1] for p in parts) / Mt
            It = np.zeros((3, 3))
            for mm, c, I in parts:  # noqa: E741
                r = c - ct
                It += I + mm * (r @ r * np.eye(3) - np.outer(r, r))
            w, V = np.linalg.eigh(It)
            if np.linalg.det(V) < 0:
                V[:, 0] *= -1
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, V.reshape(-1))
            m.body_mass[b], m.body_ipos[b], m.body_inertia[b], m.body_iquat[b] = Mt, ct, w, q
            m.body_sameframe[b] = 0  # compile-time shortcut, not refreshed by mj_setConst
            ctx.added[m.body(b).name] = dict(
                water_kg=float(Mt - ctx.dry_mass[b]),
                com_shift_m=(ct - ctx.dry_ipos[b]).tolist(),
                triangle_ok=bool(w[0] + w[1] >= w[2] - 1e-9),
            )
        mujoco.mj_setConst(m, mujoco.MjData(m))

    # net weight in water = delta * dry weight, body by body
    for b in ctx.gc_bodies:
        m.body_gravcomp[b] = 1.0 - ctx.delta * ctx.dry_mass[b] / m.body_mass[b]
    # couple that moves each body's net weight back to its dry COM (only bodies whose COM moved)
    shift = ctx.dry_ipos - m.body_ipos
    ctx.cpl_bodies = np.array([b for b in ctx.gc_bodies if np.linalg.norm(shift[b]) > 1e-12], int)
    ctx.cpl_r = shift[ctx.cpl_bodies]  # body frame
    ctx.cpl_F = ctx.delta * ctx.dry_mass[ctx.cpl_bodies, None] * m.opt.gravity[None, :]  # world net weight
    ctx.need_cpl = ctx.delta != 0 and len(ctx.cpl_bodies) > 0
    # geom -> body accumulation matrix
    ctx.ubody = np.array(sorted(set(ctx.gbody.tolist())), int)
    ctx.S = (ctx.gbody[None, :] == ctx.ubody[:, None]).astype(float)
    ctx.last_xfrc = np.zeros((m.nbody, 6))
    ctx.buf = np.zeros((m.nbody, 6))  # reused every step (ctx.last_xfrc aliases it)
    ctx.user = np.zeros((m.nbody, 6))
    ctx.geom_names = [m.geom(int(gid)).name for gid in hydro]
    return m, ctx


def reset(ctx):
    """Forget the lag state (call after mj_resetData or any manual change of qvel)."""
    ctx.prev_vl = None
    ctx.t_next = None


def static_xfrc(m, d, ctx, out=None):
    """The weight-relocation couple (world torques on ctx.cpl_bodies); needs current xmat."""
    out = np.zeros((m.nbody, 6)) if out is None else out
    if ctx.need_cpl:
        R = d.xmat[ctx.cpl_bodies].reshape(-1, 3, 3)
        r = np.matmul(R, ctx.cpl_r[:, :, None])[:, :, 0]
        out[ctx.cpl_bodies, 3:] += _xp(r, ctx.cpl_F)
    return out


_P1, _P2 = [1, 2, 0], [2, 0, 1]


def _xp(a, b):
    """Row-wise cross product (n,3) x (n,3)."""
    return a[:, _P1] * b[:, _P2] - a[:, _P2] * b[:, _P1]


def correction(m, d, ctx):
    """Explicit wrench (nbody x 6, world, at body COM) for the current step; updates the lag state.
    Needs positions and velocities of the current step (after mj_step1)."""
    g = ctx.g
    cv = d.cvel[ctx.gbody]
    w = cv[:, :3]
    gx = d.geom_xpos[g]
    v = cv[:, 3:] + _xp(w, gx - d.subtree_com[ctx.groot])
    R = d.geom_xmat[g].reshape(-1, 3, 3)
    wl = np.matmul(w[:, None, :], R)[:, 0, :]  # R^T w
    vl = np.matmul(v[:, None, :], R)[:, 0, :]  # R^T v
    dt = m.opt.timestep
    lagged = ctx.prev_vl is not None and ctx.t_next is not None and abs(d.time - ctx.t_next) <= 1e-9 * max(1.0, d.time)
    tl = _xp(wl, ctx.IA * wl)
    if lagged:
        fl = ctx.resid * ((vl - ctx.prev_vl) / dt)
        F = np.matmul(R, (fl + 0.0)[:, :, None])[:, :, 0] + ctx.miso[:, None] * _xp(w, v)
    else:
        F = ctx.miso[:, None] * _xp(w, v)  # R (wl x vl) = w x v
    ctx.prev_vl = vl
    ctx.t_next = d.time + dt
    T = np.matmul(R, tl[:, :, None])[:, :, 0] + _xp(gx - d.xipos[ctx.gbody], F)
    out = ctx.buf
    out[ctx.ubody, :3] = ctx.S @ F
    out[ctx.ubody, 3:] = ctx.S @ T
    return out


def step(m, d, ctx):
    """One physics step; use in place of mujoco.mj_step.  User xfrc_applied is preserved (restored after)."""
    if not ctx.active and not ctx.need_cpl:
        mujoco.mj_step(m, d)
        return
    mujoco.mj_step1(m, d)
    if ctx.active:
        extra = correction(m, d, ctx)
    else:
        extra = ctx.buf
        extra[:] = 0
    static_xfrc(m, d, ctx, extra)
    np.copyto(ctx.user, d.xfrc_applied)
    d.xfrc_applied += extra
    ctx.last_xfrc = extra
    mujoco.mj_step2(m, d)
    np.copyto(d.xfrc_applied, ctx.user)


def dry_com(d, ctx):
    pos = d.xpos + np.einsum("nij,nj->ni", d.xmat.reshape(-1, 3, 3), ctx.dry_ipos)
    return (ctx.dry_mass[:, None] * pos).sum(0) / ctx.dry_total


def describe(ctx):
    """Per-geom Lamb coefficients (m_A kg, I_A kg m^2, geom axes), real water mass m_iso per geom, per-body additions."""
    return dict(
        per_geom_added_mass_kg={
            ctx.geom_names[k]: dict(m_A=ctx.mA[k].tolist(), I_A=ctx.IA[k].tolist(), m_iso=float(ctx.miso[k]))
            for k in range(len(ctx.g))
        },
        per_body=ctx.added,
        total_water_kg=float(sum(v["water_kg"] for v in ctx.added.values())),
        dry_total_kg=ctx.dry_total,
        delta=ctx.delta,
        active=ctx.active,
    )
