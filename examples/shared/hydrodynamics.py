"""Water inertia and hydrostatics for the fully submerged swimmer (MuJoCo 3.10).

The ellipsoid model supplies drag, lift and the velocity-dependent added-mass terms.
It omits the reaction to acceleration. In each geom's rotating frame that reaction
is -Lambda * d(J qvel)/dt. Projecting back to the joints gives

    (M + sum J.T Lambda J) qacc = f_mujoco - sum J.T Lambda Jdot qvel.

Both terms matter even in still water. Adding real mass would also change gravity,
buoyancy and the measured centre of mass. See docs/investigations/swimmer_hold_2026_12
for the derivation, independent checks and the original experimental implementation.
"""

import mujoco
import numpy as np


def actuator_work(data: mujoco.MjData, dt: float) -> tuple[float, float]:
    """Signed and positive mechanical work (J) over one physics step of dt seconds.

    Read force and velocity together just after stepping, before a forward refresh.
    Count each actuator's positive power before braking by others can cancel it.
    """
    power = data.actuator_force * data.actuator_velocity
    return dt * float(power.sum()), dt * float(np.maximum(power, 0.0).sum())


class AddedMass:
    """Split-step integrator for the swimmer's ellipsoids in uniform still water.

    Construct once after setting the geometry and fluid coefficients. That fixes
    the participating geoms, their weights and the inertia slots: every step or
    refresh refuses a later change to geom_fluid[:, 0], geom_fluid[:, 6:12] or
    the set of participating geoms, so build a new solver after such an edit.
    MuJoCo reads the drag and lift coefficients itself, so those may change.
    Pose, velocity and water density are read every step, so resets, replay and
    dry controls need no history. While opt.density > 0, construction and every
    step or refresh refuse a current (nonzero opt.wind). Optional reaction
    recording retains only the last solved force for inspection and never feeds
    it back to the integrator.
    """

    def __init__(self, model: mujoco.MjModel, *, record_forces: bool = False):
        self.model = model
        self._require_still_water()
        self._coefficients, self._participating = self._added_mass_inputs()
        self._arrays = model.geom_fluid.tobytes(), model.body_mass.tobytes()
        fluid = model.geom_fluid
        self.geoms = np.flatnonzero(self._participating)
        bodies = model.geom_bodyid[self.geoms]
        self.roots = model.body_rootid[bodies]
        # MuJoCo spatial vectors are angular first. geom_fluid stores mass before inertia.
        params = fluid[self.geoms]
        self.weights = params[:, :1] * np.hstack((params[:, 9:12], params[:, 6:9]))

        # Each geom moves only with its ancestor DOFs. Pad those short lists so
        # all participating Jacobians can be evaluated in one batch, without dense nv x nv work.
        chains = []
        for body in bodies:
            chain: list[int] = []
            while body:
                start = model.body_dofadr[body]
                chain.extend(range(start, start + model.body_dofnum[body]))
                body = model.body_parentid[body]
            chains.append(sorted(chain))
        width = max(map(len, chains), default=0)
        self.dofs = np.zeros((len(chains), width), dtype=int)
        self.active = np.zeros_like(self.dofs, dtype=bool)
        for g, chain in enumerate(chains):
            self.dofs[g, : len(chain)] = chain
            self.active[g, : len(chain)] = True

        # Each chain contributes to the lower triangle of the CSR M, including
        # off-diagonal coupling.
        rows = np.repeat(np.arange(model.nv), model.M_rownnz)
        csr = np.full((model.nv, model.nv), -1, dtype=int)
        csr[rows, model.M_colind] = np.arange(model.nC)
        valid = self.active[:, :, None] & self.active[:, None, :]
        geom_indices, i, j = np.nonzero(np.tril(valid))
        self._blocks = np.empty((len(chains), width, width))
        self._entries = np.ravel_multi_index((geom_indices, i, j), self._blocks.shape)
        # Per-solver scratch storage. Only topology and density factors are cached.
        self._skew = np.zeros((len(chains), 3, 3))
        self._transform = np.zeros((len(chains), 6, 6))
        self._twists = np.empty((len(chains), width, 6))
        self._density = model.opt.density
        self._scale = np.sqrt(self._density * self.weights)[:, :, None]
        self._geom_index = slice(len(chains)) if np.array_equal(self.geoms, np.arange(len(chains))) else self.geoms
        self._root = self.roots[0] if self.roots.size and np.all(self.roots == self.roots[0]) else self.roots
        self.slots = csr[self.dofs[geom_indices, i], self.dofs[geom_indices, j]]
        if (self.slots < 0).any() or model.nM != model.nC:
            raise ValueError("Unsupported MuJoCo inertia layout for the swimmer")
        # MuJoCo 3.10 solves with the CSR M and fills the legacy qM for readers
        # with its own scatter, qM[mapM2M] = M. Invert that map once, so each step
        # updates qM with a gather.
        self.legacy_order = np.empty(model.nC, dtype=int)
        self.legacy_order[model.mapM2M] = np.arange(model.nC)

        self._translation_slots = None
        self._reaction: tuple[int, float, np.ndarray] | None = None
        if record_forces:
            # For a single free tree, the first three generalized forces are
            # world X/Y/Z forces. Reflect the lower triangle to gather those rows.
            if model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE or np.any(model.body_rootid[1:] != 1):
                raise ValueError("Force recording requires one free-root swimmer")
            self._translation_slots = np.where(csr[:3] >= 0, csr[:3], csr[:, :3].T)
            if (self._translation_slots < 0).any():
                raise ValueError("Missing free-root inertia entries")

    def acceleration_reaction(self, data: mujoco.MjData) -> np.ndarray:
        """Water reaction in world N at the last step's force evaluation, excluding qfrc_fluid.

        Read immediately after step() on the same data. The optional observation
        is invalidated by every new solve, including a forward() refresh.
        """
        if self._reaction is None or self._reaction[:2] != (id(data), data.time):
            raise ValueError("Call step with force recording enabled immediately before reading the reaction")
        return self._reaction[2]

    def _require_still_water(self) -> None:
        # MuJoCo subtracts opt.wind before its own fluid terms, but the bias below
        # projects absolute qvel. tolist() keeps this check cheap enough for every step.
        opt = self.model.opt
        if opt.density > 0 and any(opt.wind.tolist()):
            raise ValueError(
                "Added mass requires still water (opt.wind = 0 while density > 0): a current needs the "
                "water-relative velocity in the bias, and a varying one also the (rho V + Lambda) dw/dt force"
            )

    def _added_mass_inputs(self) -> tuple[np.ndarray, np.ndarray]:
        # Columns 0 and 6-11 hold the interaction coefficient and virtual mass and inertia.
        model = self.model
        fluid = model.geom_fluid
        participating = (fluid[:, 0] > 0) & (model.body_mass[model.geom_bodyid] > 0)
        return fluid[:, [0, *range(6, 12)]], participating

    def _require_fixed_added_mass(self) -> None:
        # A byte comparison of the whole arrays keeps the common case cheap. Only
        # after an edit, such as to a drag coefficient or a mass, compare the inputs.
        arrays = self.model.geom_fluid.tobytes(), self.model.body_mass.tobytes()
        if arrays == self._arrays:
            return
        coefficients, participating = self._added_mass_inputs()
        if not (
            np.array_equal(coefficients, self._coefficients) and np.array_equal(participating, self._participating)
        ):
            raise ValueError(
                "geom_fluid[:, 0], geom_fluid[:, 6:12] or the participating geoms changed after AddedMass "
                "fixed its geoms, weights and inertia slots; build a new solver"
            )
        self._arrays = arrays

    def _inertia_and_bias(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        # cdof and cdof_dot use world axes about the root's subtree COM.
        # Shift the twist to the geom centre and rotate into local axes.
        rotation = data.geom_xmat[self._geom_index].reshape(-1, 3, 3).transpose(0, 2, 1)
        r = data.geom_xpos[self._geom_index] - data.subtree_com[self._root]
        skew = self._skew
        skew[:, 0, 1], skew[:, 0, 2] = -r[:, 2], r[:, 1]
        skew[:, 1, 0], skew[:, 1, 2] = r[:, 2], -r[:, 0]
        skew[:, 2, 0], skew[:, 2, 1] = -r[:, 1], r[:, 0]
        transform = self._transform
        transform[:, :3, :3] = transform[:, 3:, 3:] = rotation
        transform[:, 3:, :3] = -(rotation @ skew)
        if self.model.opt.density != self._density:
            self._density = self.model.opt.density
            self._scale = np.sqrt(self._density * self.weights)[:, :, None]
        transform *= self._scale
        # Chain indices are fixed and valid. Non-raising take writes directly into out.
        np.take(data.cdof, self.dofs, axis=0, out=self._twists, mode="clip")
        jac = transform @ self._twists.transpose(0, 2, 1)
        jac *= self.active[:, None, :]
        transpose = jac.transpose(0, 2, 1)
        np.matmul(transpose, jac, out=self._blocks)
        added = np.bincount(self.slots, weights=self._blocks.ravel()[self._entries], minlength=self.model.nC)

        velocity = data.qvel[self.dofs] * self.active
        np.take(data.cdof_dot, self.dofs, axis=0, out=self._twists, mode="clip")
        spatial_bias = velocity[:, None, :] @ self._twists
        local_bias = transform @ spatial_bias.transpose(0, 2, 1)
        projected = transpose @ local_bias
        bias = np.bincount(self.dofs.ravel(), weights=projected.ravel(), minlength=self.model.nv)
        return added, bias

    def step(self, data: mujoco.MjData) -> None:
        """Advance one physics timestep, preserving the caller's external forces."""
        self._solve(data, advance=True)

    def forward(self, data: mujoco.MjData) -> None:
        """Refresh the current pose, wet accelerations and IMU without integrating."""
        self._solve(data, advance=False)

    def _solve(self, data: mujoco.MjData, *, advance: bool) -> None:
        model = self.model
        self._reaction = None
        if data.model is not model:
            raise ValueError("AddedMass must use data from its own model")
        self._require_still_water()
        self._require_fixed_added_mass()
        if not model.opt.density or not self.slots.size:
            if advance:
                mujoco.mj_step(model, data)
                if self._translation_slots is not None:
                    self._reaction = (id(data), data.time, np.zeros(3))
            else:
                mujoco.mj_forward(model, data)
            return
        if model.opt.integrator not in (mujoco.mjtIntegrator.mjINT_IMPLICITFAST, mujoco.mjtIntegrator.mjINT_EULER):
            raise ValueError("Added mass requires implicitfast or Euler split stepping")
        mujoco.mj_step1(model, data)
        added, bias = self._inertia_and_bias(data)
        data.M[:] += added
        data.qM[:] += added[self.legacy_order]
        mujoco.mj_factorM(model, data)
        applied = data.qfrc_applied.copy()
        try:
            data.qfrc_applied[:] -= bias
            if advance:
                mujoco.mj_step2(model, data)
                if self._translation_slots is not None:
                    # qacc is the solved pre-integration acceleration. Include
                    # both -A qacc and the moving-frame -J.T Lambda Jdot qvel.
                    reaction = -(added[self._translation_slots] @ data.qacc + bias[:3])
                    self._reaction = (id(data), data.time, reaction)
            else:
                # mj_forward would rebuild the dry inertia. Finish only the
                # acceleration stage, without a second control callback.
                mujoco.mj_fwdActuation(model, data)
                mujoco.mj_fwdAcceleration(model, data)
                mujoco.mj_fwdConstraint(model, data)
                # Refresh spatial acceleration before reading the IMU. The
                # previous substep may have left a cached post-constraint result.
                mujoco.mj_rnePostConstraint(model, data)
                mujoco.mj_sensorAcc(model, data)
                mujoco.mj_checkAcc(model, data)
        finally:
            data.qfrc_applied[:] = applied
