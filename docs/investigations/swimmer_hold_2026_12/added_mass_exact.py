"""Complete added mass for the Nanaimoteuthis swimmer: an exact, stateless projected solve.

MuJoCo 3.10's ellipsoid fluid model (engine_passive.c, mj_ellipsoidFluidModel) applies only the
velocity-dependent half of each geom's added mass: it calls mj_addedMassForces(lvel, NULL, ...),
so the acceleration term  -rho * diag(virtual_inertia, virtual_mass) * local_accels  is never
applied. This module adds that missing term exactly.

Per geom g that takes part (body mass > 0, body uses the ellipsoid model, geom_fluid[g,0] != 0),
in the geom frame (origin geom_xpos, axes geom_xmat), with 6-vectors ordered [rot; lin] as in
mj_addedMassForces:
    Lambda_g = geom_fluid[g,0] * rho * diag(vi0, vi1, vi2, vm0, vm1, vm2),
    vm = geom_fluid[g,6:9], vi = geom_fluid[g,9:12]
(geom_fluid[g,0] is the interaction coefficient that scales every fluid force of the geom).
The geom-frame velocity is nu_g = J_g qvel with J_g = [R_g^T Jrot_g; R_g^T Jpos_g] at the geom
centre (what mj_objectVelocity(..., flg_local=1) returns). Lamb's acceleration term (MuJoCo's
fluid documentation, Lamb 1932 ch. 6) is  -Lambda_g * d/dt(nu_g),  the time derivative of the
geom-frame COMPONENTS of the velocity, so
    d/dt nu_g = J_g qacc + X_g * sum_{j in ancestors} cdof_dot_j qvel_j
where X_g maps MuJoCo's com-based spatial vectors to the geom frame. The second part is the
geom-frame spatial bias acceleration (it is what makes the isotropic part reduce to -m a_world
and what makes ideal-flow motion conserve energy). The complete equation of motion is therefore
    (M + A) qacc = f_mujoco - c_A,
    A(q)  = sum_g J_g^T Lambda_g J_g,
    c_A   = sum_g J_g^T Lambda_g X_g (cdof_dot qvel)_g,
where f_mujoco is MuJoCo's own total force (velocity-only added-mass terms, drag, lift, servos,
springs, gravity compensation, constraints) left as it is.

Implementation. A has exactly the branch sparsity of MuJoCo's mass matrix (J_g is non-zero only on
the ancestor dofs of the geom's body), so after the position/velocity stages (mj_step1) A is added
to d.M (CSR, the array mj_factorM, mj_fullM and the integrators read in 3.10) and to d.qM (legacy
copy), the factor is recomputed, and -c_A is added to qfrc_applied for the rest of the step (the
caller's qfrc_applied is restored afterwards). mj_step2 then uses M + A everywhere:
    explicit acceleration      (M + A) qacc = qfrc_smooth + qfrc_constraint
    implicitfast integration   (M + A - h D) dv/h = same force       (D = MuJoCo's own qDeriv)
    Euler with joint damping   (M + A + h diag(damping)) dv/h = same force
    constraint solver (Newton) with M + A.
The per-step path (_compact_maps/_compact_A/_compact_bias) works on each geom's ancestor dofs only
and scatters straight into the sparse M arrays; the dense functions (joint_added_mass, bias_force)
are kept for validation and agree with it to 3e-12 on entries up to 6.6e3.
No joint armature is used, no state is carried between steps (A and c_A are rebuilt from the
current q, qvel every step unless refresh_every > 1), and no real mass is added, so gravity,
gravity compensation and the net weight in water are unchanged.

variant="full" (default) is the complete model above; variant="aonly" drops c_A, i.e. it solves
(M + A) qacc = f_mujoco literally (kept only to document why that is not the complete model).

API
    make(delta=0.0, fins="S7"|"shipped", gains="scaled"|"shipped", added_mass=True, **opts) -> (m, ctx)
    step(m, d, ctx)          one physics step, in place of mujoco.mj_step
    describe(ctx, m) -> dict per-geom and whole-animal added mass/inertia
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

MODEL_PATH = Path(__file__).resolve().parents[3] / "examples" / "nanaimoteuthis_haggarti" / "model.xml"
S7_FIN_COEFS = (0.5, 0.25, 0.5, 1.0, 0.0)  # blunt, slender, angular drag, Kutta lift, Magnus lift
FIN_GEOMS = ("left_blade", "right_blade")
# Review S4: servo gains scaled by the hinge-inertia ratio.
SCALED_GAINS = {"flap": (26800.0, 1133.0), "pitch": (5560.0, 262.0)}


class Ctx:
    """Precomputed data for the added-mass solve."""

    def __init__(self, m: mujoco.MjModel, added_mass: bool, refresh_every: int = 1, variant: str = "full"):
        if variant not in ("full", "aonly"):
            raise ValueError("variant must be 'full' or 'aonly'")
        self.added_mass = bool(added_mass)
        self.refresh_every = int(refresh_every)
        self.variant = variant
        self.fresh_bias = False
        self.counter = 0
        self.A = None
        self.Jw = None
        self.Xw = None
        self.nv = m.nv
        if not self.added_mass:
            return
        rho = float(m.opt.density)
        geoms = []
        for b in range(m.nbody):
            if m.body_mass[b] < mujoco.mjMINVAL:
                continue
            ids = range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b])
            if not any(m.geom_fluid[g, 0] > 0 for g in ids):
                continue  # this body uses the inertia-box model, which has no added mass
            for g in ids:
                if m.geom_fluid[g, 0] != 0.0:
                    geoms.append(g)
        self.geoms = np.array(geoms, dtype=int)
        G = len(geoms)
        coef = m.geom_fluid[self.geoms, 0]
        vm = m.geom_fluid[self.geoms, 6:9]
        vi = m.geom_fluid[self.geoms, 9:12]
        self.lam = rho * coef[:, None] * np.hstack([vi, vm])  # (G, 6): [rot; lin] in the geom frame
        self.sqrt_lam = np.sqrt(self.lam)
        self._X = np.zeros((G, 6, 6))
        self.geom_body = m.geom_bodyid[self.geoms]
        # ancestor-dof mask per geom: dof j moves body b iff j is on b's chain to the root
        mask = np.zeros((G, m.nv))
        for k, b in enumerate(self.geom_body):
            bb = b
            while bb > 0 and m.body_dofnum[bb] == 0:  # welded body: nearest ancestor with dofs
                bb = m.body_parentid[bb]
            j = m.body_dofadr[bb] + m.body_dofnum[bb] - 1 if bb > 0 else -1
            while j >= 0:
                mask[k, j] = 1.0
                j = m.dof_parentid[j]
        self.mask = mask
        self.rootid = m.body_rootid[self.geom_body]
        # scatter maps: legacy qM (row i: (i,i), (i,parent), ...) and CSR d.M (ascending columns)
        rows, cols = [], []
        for i in range(m.nv):
            assert m.dof_Madr[i] == len(rows)
            j = i
            while j >= 0:
                rows.append(i)
                cols.append(j)
                j = m.dof_parentid[j]
        assert len(rows) == m.nM
        self.qM_rows = np.array(rows)
        self.qM_cols = np.array(cols)
        self.M_rows = np.repeat(np.arange(m.nv), m.M_rownnz)
        self.M_cols = m.M_colind.copy()
        assert len(self.M_rows) == m.nC
        # compact per-geom dof lists (ancestor dofs only, padded) and pair -> sparse-slot maps
        K = int(mask.sum(1).max())
        self.cols = np.zeros((G, K), dtype=int)
        self.colmask = np.zeros((G, K))
        for k in range(G):
            idx = np.nonzero(mask[k])[0]
            self.cols[k, : len(idx)] = idx
            self.colmask[k, : len(idx)] = 1.0
        csr = {(int(i), int(j)): k for k, (i, j) in enumerate(zip(self.M_rows, self.M_cols))}
        leg = {(int(i), int(j)): k for k, (i, j) in enumerate(zip(self.qM_rows, self.qM_cols))}
        pM = np.full((G, K, K), m.nC, dtype=int)
        pq = np.full((G, K, K), m.nM, dtype=int)
        for k in range(G):
            for a in range(K):
                for b in range(K):
                    if self.colmask[k, a] and self.colmask[k, b]:
                        i, j = int(self.cols[k, a]), int(self.cols[k, b])
                        if i >= j:  # lower triangle; (i, j) is always inside M's sparsity
                            pM[k, a, b] = csr[(i, j)]
                            pq[k, a, b] = leg[(i, j)]
        self.pair_M = pM.ravel()
        self.pair_qM = pq.ravel()
        # one sparse scatter matrix: rows 0..nC-1 -> d.M slots, nC..nC+nM-1 -> d.qM slots
        import scipy.sparse as sp

        pM_, pq_ = self.pair_M, self.pair_qM
        okM = np.nonzero(pM_ < m.nC)[0]
        okq = np.nonzero(pq_ < m.nM)[0]
        rows_ = np.concatenate([pM_[okM], m.nC + pq_[okq]])
        cols_ = np.concatenate([okM, okq])
        self.scatter = sp.csr_matrix((np.ones(len(rows_)), (rows_, cols_)), shape=(m.nC + m.nM, G * K * K))
        self.nC, self.nM = m.nC, m.nM
        self.cols_flat = self.cols.ravel()
        self.dM = self.dqM = None


def _geom_maps(m, d, ctx):
    """sqrt(Lambda_g) X_g (G,6,6) and the weighted Jacobians sqrt(Lambda_g) J_g (G,6,nv).

    d.cdof holds each dof's motion axis as [rot; lin] about subtree_com of its tree root, in world
    axes (mj_jac uses the same convention). For geom g with rotation R (geom_xmat) and offset
    r = geom_xpos - subtree_com[root], the geom-frame twist of a com-based spatial vector s is
        X_g s,  X_g = [[R^T, 0], [-R^T [r]x, R^T]].
    """
    G = len(ctx.geoms)
    R = d.geom_xmat[ctx.geoms].reshape(G, 3, 3)
    Rt = R.transpose(0, 2, 1)
    r = d.geom_xpos[ctx.geoms] - d.subtree_com[ctx.rootid]
    rx = np.zeros((G, 3, 3))
    rx[:, 0, 1] = -r[:, 2]
    rx[:, 0, 2] = r[:, 1]
    rx[:, 1, 0] = r[:, 2]
    rx[:, 1, 2] = -r[:, 0]
    rx[:, 2, 0] = -r[:, 1]
    rx[:, 2, 1] = r[:, 0]
    X = ctx._X
    X[:, :3, :3] = Rt
    X[:, 3:, 3:] = Rt
    X[:, 3:, :3] = -(Rt @ rx)
    X *= ctx.sqrt_lam[:, :, None]
    Jw = (X @ d.cdof.T) * ctx.mask[:, None, :]  # (G, 6, nv)
    return X.copy(), Jw


def joint_added_mass(m: mujoco.MjModel, d: mujoco.MjData, ctx: Ctx) -> np.ndarray:
    """A(q) (nv x nv) from the current kinematics (needs geom_xpos/xmat, cdof, subtree_com)."""
    _, Jw = _geom_maps(m, d, ctx)
    Jf = Jw.reshape(-1, m.nv)
    return Jf.T @ Jf


def bias_force(m, d, ctx, Xw=None, Jw=None) -> np.ndarray:
    """c_A = sum_g J_g^T Lambda_g X_g (sum_{j in anc} cdof_dot_j qvel_j)  (needs cdof_dot, i.e. mj_fwdVelocity)."""
    if Xw is None:
        Xw, Jw = _geom_maps(m, d, ctx)
    s = (ctx.mask * d.qvel[None, :]) @ d.cdof_dot  # (G, 6) com-based spatial bias acceleration
    b = np.einsum("gij,gj->gi", Xw, s)  # sqrt(Lambda) * geom-frame bias acceleration
    return Jw.reshape(-1, m.nv).T @ b.reshape(-1)


def _compact_maps(m, d, ctx):
    """sqrt(Lambda) X_g (G,6,6) and sqrt(Lambda) J_g restricted to each geom's ancestor dofs (G,6,K)."""
    G = len(ctx.geoms)
    R = d.geom_xmat[ctx.geoms].reshape(G, 3, 3)
    Rt = R.transpose(0, 2, 1)
    r = d.geom_xpos[ctx.geoms] - d.subtree_com[ctx.rootid]
    rx = np.zeros((G, 3, 3))
    rx[:, 0, 1] = -r[:, 2]
    rx[:, 0, 2] = r[:, 1]
    rx[:, 1, 0] = r[:, 2]
    rx[:, 1, 2] = -r[:, 0]
    rx[:, 2, 0] = -r[:, 1]
    rx[:, 2, 1] = r[:, 0]
    X = np.empty((G, 6, 6))
    X[:, :3, :3] = Rt
    X[:, :3, 3:] = 0.0
    X[:, 3:, 3:] = Rt
    X[:, 3:, :3] = -(Rt @ rx)
    X *= ctx.sqrt_lam[:, :, None]
    Jw = (X @ d.cdof[ctx.cols].transpose(0, 2, 1)) * ctx.colmask[:, None, :]
    return X, Jw


def _compact_A(ctx, Jw):
    """Increments of d.M (CSR) and d.qM (legacy) from A = sum_g Jw_g^T Jw_g, without forming A."""
    w = (Jw.transpose(0, 2, 1) @ Jw).ravel()
    inc = ctx.scatter @ w
    return inc[: ctx.nC], inc[ctx.nC :]


def _compact_bias(m, d, ctx, X, Jw):
    """c_A in nv from compact maps."""
    s = (ctx.colmask * d.qvel[ctx.cols])[:, None, :] @ d.cdof_dot[ctx.cols]  # (G, 1, 6)
    b = X @ s.transpose(0, 2, 1)  # (G, 6, 1)
    cg = Jw.transpose(0, 2, 1) @ b  # (G, K, 1)
    return np.bincount(ctx.cols_flat, weights=cg.ravel(), minlength=m.nv)


def _inject(m, d, ctx, A):
    d.qM[:] += A[ctx.qM_rows, ctx.qM_cols]
    d.M[:] += A[ctx.M_rows, ctx.M_cols]
    mujoco.mj_factorM(m, d)


def step(m: mujoco.MjModel, d: mujoco.MjData, ctx: Ctx) -> None:
    """One physics step of the complete model (identical to mj_step when added_mass=False)."""
    if not ctx.added_mass:
        mujoco.mj_step(m, d)
        return
    mujoco.mj_step1(m, d)  # position + velocity stages: M, its factor, cdof_dot, fluid velocity terms
    if ctx.dM is None or ctx.counter % ctx.refresh_every == 0:
        ctx.Xc, ctx.Jc = _compact_maps(m, d, ctx)
        ctx.dM, ctx.dqM = _compact_A(ctx, ctx.Jc)
    ctx.counter += 1
    d.M[:] += ctx.dM
    d.qM[:] += ctx.dqM
    mujoco.mj_factorM(m, d)
    if ctx.variant == "full":
        saved = d.qfrc_applied.copy()
        if ctx.fresh_bias and ctx.refresh_every > 1:  # diagnostic: stale A, exact c_A
            X, Jw = _compact_maps(m, d, ctx)
            d.qfrc_applied -= _compact_bias(m, d, ctx, X, Jw)
        else:
            d.qfrc_applied -= _compact_bias(m, d, ctx, ctx.Xc, ctx.Jc)
        mujoco.mj_step2(m, d)  # actuation, acceleration, constraints, integrator, all with M + A
        d.qfrc_applied[:] = saved
    else:
        mujoco.mj_step2(m, d)


def make(
    delta: float = 0.0,
    fins: str = "S7",
    gains: str = "scaled",
    added_mass: bool = True,
    timestep: float | None = None,
    refresh_every: int = 1,
    variant: str = "full",
    spec_edit=None,
):
    """Build the swimmer and the step context.

    delta: net weight in water / weight in air; every gravity-compensated body gets
           gravcomp = 1 - delta (no real mass is added, so delta=0 stays exactly weightless).
    fins:  "S7" sets both blades' fluid coefficients to S7_FIN_COEFS; "shipped" keeps model.xml.
    gains: "scaled" uses review S4's flap kp/kv 26800/1133 and pitch 5560/262; "shipped" keeps them.
    added_mass: add the missing acceleration term (False reproduces today's model exactly).
    refresh_every: rebuild A (and the maps used by c_A) every N physics steps (1 = exact).
    variant: "full" (complete model) or "aonly" (drops the bias term c_A; not the complete model).
    spec_edit: optional callable(spec) applied before compiling (used for validation probes only).
    """
    if fins not in ("S7", "shipped") or gains not in ("scaled", "shipped"):
        raise ValueError("fins must be 'S7'|'shipped', gains 'scaled'|'shipped'")
    if spec_edit is None:
        m = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    else:
        spec = mujoco.MjSpec.from_file(str(MODEL_PATH))
        spec_edit(spec)
        m = spec.compile()
    if delta:
        gc = m.body_gravcomp > 0
        m.body_gravcomp[gc] = 1.0 - delta
    if fins == "S7":
        for name in FIN_GEOMS:
            m.geom_fluid[m.geom(name).id, 1:6] = S7_FIN_COEFS
    if gains == "scaled":
        for i in range(m.nu):
            jname = m.joint(m.actuator_trnid[i, 0]).name
            kind = "flap" if jname.endswith("_flap") else "pitch" if jname.endswith("_pitch") else None
            if kind is None:
                continue
            kp, kv = SCALED_GAINS[kind]
            m.actuator_gainprm[i, 0] = kp
            m.actuator_biasprm[i, 1] = -kp
            m.actuator_biasprm[i, 2] = -kv
    if timestep is not None:
        m.opt.timestep = timestep
    ctx = Ctx(m, added_mass, refresh_every, variant)
    return m, ctx


def describe(ctx: Ctx, m: mujoco.MjModel | None = None) -> dict:
    """Per-geom added masses (kg, kg m^2 in each geom frame) and the whole-animal rigid 6x6 at qpos0."""
    if not ctx.added_mass:
        return {"added_mass": False}
    out = {"added_mass": True, "variant": ctx.variant, "geoms": {}}
    if m is None:
        return out
    for k, g in enumerate(ctx.geoms):
        out["geoms"][m.geom(g).name] = {
            "virtual_inertia_kgm2": ctx.lam[k, :3].round(4).tolist(),
            "virtual_mass_kg": ctx.lam[k, 3:].round(3).tolist(),
        }
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    rig = rigid_whole_animal(m, d, ctx)
    names = ["surge", "sway", "heave", "roll", "pitch", "yaw"]
    out["whole_animal_rigid_diag_at_com_mantle_axes"] = {
        n: {"dry": float(rig["dry"][k, k]), "added": float(rig["added"][k, k])} for k, n in enumerate(names)
    }
    return out


def rigid_whole_animal(m, d, ctx, body="mantle"):
    """Dry and added 6x6 spatial inertia of the whole animal with internal joints locked.

    Expressed at the mantle subtree centre of mass, in the mantle's axes, ordered [lin; rot].
    """
    b = m.body(body).id
    A = joint_added_mass(m, d, ctx)
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, M)
    R = d.xmat[b].reshape(3, 3)
    com = d.subtree_com[b]
    xpos = d.xpos[b]
    T = np.zeros((m.nv, 6))
    fj = m.body_dofadr[b]
    # free joint qvel: [world linear velocity of body origin; local angular velocity]
    for k in range(3):
        e = np.zeros(3)
        e[k] = 1.0
        T[fj : fj + 3, k] = R @ e
        T[fj : fj + 3, 3 + k] = np.cross(R @ e, xpos - com)
        T[fj + 3 : fj + 6, 3 + k] = e
    return {"dry": T.T @ M @ T, "added": T.T @ A @ T}
