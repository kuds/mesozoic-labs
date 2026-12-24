"""Independent checks of the force balance in the swimmer's added-mass step."""

import mujoco
import numpy as np
import pytest

from examples.keuppia_levante.swim import load_swimmer as load_keuppia
from examples.nanaimoteuthis_haggarti.physics import load_swimmer
from examples.shared.hydrodynamics import AddedMass


@pytest.mark.parametrize("integrator", ["Euler", "implicitfast"])
def test_spinning_sphere_accelerates_with_half_the_displaced_water_mass(integrator):
    # A sphere in ideal flow has no added rotational inertia. Its spin must not
    # deflect translation, even though MuJoCo's velocity-only term does so.
    # Rotate its axes so MuJoCo keeps the swimmer's full inertia layout instead
    # of specializing this one body to a diagonal mass matrix.
    model = mujoco.MjModel.from_xml_string(
        f"""<mujoco>
        <option density="1025" viscosity="0" gravity="0 0 0" integrator="{integrator}"/>
        <worldbody><body><freejoint/>
          <geom type="ellipsoid" size=".2 .2 .2" euler="10 20 30" mass="10"
                fluidshape="ellipsoid" fluidcoef="0 0 0 0 0"/>
        </body></worldbody></mujoco>"""
    )
    data = mujoco.MjData(model)
    data.qfrc_applied[:3] = (4.0, 3.0, -5.0)
    data.xfrc_applied[1, :3] = (1.0, -2.0, 3.0)
    applied = data.qfrc_applied.copy()
    external = data.xfrc_applied.copy()
    water_mass = 1025 * 4 * np.pi * 0.2**3 / 3
    expected = (applied[:3] + external[1, :3]) / (10 + water_mass / 2)
    solver = AddedMass(model)
    # At rest there is no velocity derivative for implicitfast to integrate.
    solver.step(data)
    np.testing.assert_allclose(data.qvel[:3] / model.opt.timestep, expected, rtol=2e-6)
    data.qvel[:] = (0.5, 0.3, -0.2, -2.0, 0.0, 3.0)
    for _ in range(3):
        solver.step(data)
        # MuJoCo evaluates the ellipsoid's virtual mass by numerical quadrature.
        np.testing.assert_allclose(data.qacc[:3], expected, rtol=2e-6)
        np.testing.assert_allclose(data.qacc[3:], 0.0, atol=1e-12)
        np.testing.assert_array_equal(data.qfrc_applied, applied)
        np.testing.assert_array_equal(data.xfrc_applied, external)


@pytest.mark.parametrize("load", [load_swimmer, load_keuppia], ids=["nanaimoteuthis", "keuppia"])
def test_reused_sparse_solver_matches_fresh_dense_steps_after_resets(load):
    model = load()
    assert mujoco.mj_isSparse(model)
    dense = load()
    dense.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE
    solver = AddedMass(model, record_forces=True)
    states = [mujoco.MjData(model), mujoco.MjData(model)]
    rng = np.random.default_rng(32)
    # Reuse a single workspace across distinct poses and through a zero-density interval.
    for i, density in enumerate((1025, 980, 980, 0, 1025)):
        model.opt.density = dense.opt.density = density
        data = states[i % 2]
        mujoco.mj_resetData(model, data)
        data.qvel[:] = rng.uniform(-0.1, 0.1, model.nv)
        mujoco.mj_integratePos(model, data.qpos, data.qvel, 0.1)
        ref = mujoco.MjData(dense)
        ref.qpos[:] = data.qpos
        ref.qvel[:] = data.qvel
        fresh = AddedMass(dense, record_forces=True)
        solver.step(data)
        fresh.step(ref)
        np.testing.assert_allclose(data.qvel, ref.qvel, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(data.qacc, ref.qacc, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(
            solver.acceleration_reaction(data), fresh.acceleration_reaction(ref), rtol=1e-11, atol=1e-12
        )


@pytest.mark.parametrize("load", [load_swimmer, load_keuppia], ids=["nanaimoteuthis", "keuppia"])
def test_ideal_water_conserves_body_and_fluid_kinetic_energy(load):
    model = load()
    flags = mujoco.mjtDisableBit
    model.opt.disableflags |= flags.mjDSBL_GRAVITY | flags.mjDSBL_SPRING | flags.mjDSBL_DAMPER | flags.mjDSBL_ACTUATION
    model.geom_fluid[:, 1:6] = 0  # Keep virtual inertia but remove drag and lift.
    model.opt.viscosity = 0
    solver = AddedMass(model)
    data = mujoco.MjData(model)

    def inertia(pose, velocity, dt):
        data.qpos[:] = pose
        data.qvel[:] = velocity
        mujoco.mj_integratePos(model, data.qpos, velocity, dt)
        solver.forward(data)
        assert data.nefc == 0
        matrix = np.empty((model.nv, model.nv))
        mujoco.mj_fullM(model, data, matrix)
        return matrix

    rng = np.random.default_rng(42)
    h = 1e-5
    for _ in range(4):
        q = model.qpos0.copy()
        mujoco.mj_integratePos(model, q, rng.uniform(-0.4, 0.4, model.nv), 0.2)
        v = rng.uniform(-0.4, 0.4, model.nv)
        # d(½ vᵀ M v)/dt = 0. Differentiate M along v and evaluate acceleration at the center.
        rate = (inertia(q, v, h) - inertia(q, v, -h)) / (2 * h)
        mass = inertia(q, v, 0)
        np.linalg.cholesky(mass)  # Fails if the wet inertia is not positive definite.
        assert v @ mass @ data.qacc == pytest.approx(-0.5 * v @ rate @ v, rel=1e-6, abs=1e-11)


def test_turning_off_water_after_loading_restores_native_step():
    model = load_swimmer()
    solver = AddedMass(model)
    model.opt.density = model.opt.viscosity = 0
    native, test = mujoco.MjData(model), mujoco.MjData(model)
    native.ctrl[:] = test.ctrl[:] = (0.2, -0.1, -0.2, 0.1)
    for _ in range(10):
        solver.step(test)
        mujoco.mj_step(model, native)
    np.testing.assert_array_equal(test.qpos, native.qpos)
    np.testing.assert_array_equal(test.qvel, native.qvel)


def test_rejects_rk4_before_advancing_the_swimmer():
    model = load_swimmer()
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
    data = mujoco.MjData(model)
    with pytest.raises(ValueError, match="implicitfast or Euler"):
        AddedMass(model).step(data)
    assert data.time == 0


def test_refuses_a_current_in_water_but_not_in_the_native_fallback():
    # MuJoCo's fluid terms use velocity relative to opt.wind, but the solver's bias uses
    # absolute velocity. opt is mutable, so the refusal must hold after construction too.
    model = load_swimmer()
    model.opt.wind[:] = (0.1, 0, 0)
    with pytest.raises(ValueError, match="still water"):
        AddedMass(model)
    model.opt.wind[:] = 0
    solver = AddedMass(model)
    data = mujoco.MjData(model)
    model.opt.wind[2] = -0.05
    for solve in (solver.step, solver.forward):
        with pytest.raises(ValueError, match="still water"):
            solve(data)
    assert data.time == 0 and not data.qacc.any()
    # Without water the solver steps natively, and MuJoCo applies the wind itself.
    model.opt.density = 0
    native = mujoco.MjData(model)
    for _ in range(5):
        solver.step(data)
        mujoco.mj_step(model, native)
    np.testing.assert_array_equal(data.qpos, native.qpos)
    np.testing.assert_array_equal(data.qvel, native.qvel)


def test_refuses_stale_added_mass_inputs_but_follows_other_model_edits():
    # The geom set, weights and inertia slots are fixed at construction. On the body of
    # commit 5394b859, zeroing the fins' virtual mass and inertia afterwards gave a
    # 2.02 m straight, where a new solver gave 2.34 m.
    model = load_swimmer()
    solver = AddedMass(model)
    data = mujoco.MjData(model)
    blade = model.geom("left_blade").id
    fin = model.geom_bodyid[blade]
    fluid, mass = model.geom_fluid, model.body_mass
    original = fluid.copy(), mass.copy()
    # The interaction coefficient, the virtual mass and inertia, and a body's mass
    # dropping to zero, which removes its geoms from the solver.
    for array, index, value in ((fluid, (blade, 0), 0.5), (fluid, (blade, np.s_[6:12]), 0), (mass, fin, 0)):
        array[index] = value
        for solve in (solver.step, solver.forward):
            with pytest.raises(ValueError, match="build a new solver"):
                solve(data)
        fluid[:], mass[:] = original
    assert data.time == 0 and not data.qacc.any()
    # MuJoCo reads drag and lift, masses, gravity compensation and density itself.
    # After such edits, and after undoing a refused one, the solver matches a fresh one.
    model.geom_fluid[blade, 1:6] = (0.3, 0.2, 0.4, 0.8, 0.1)
    model.body_mass[fin] *= 1.1
    model.body_gravcomp[1:] = 1
    model.opt.density = 1000
    fresh, other = AddedMass(model), mujoco.MjData(model)
    data.ctrl[:] = other.ctrl[:] = (0.2, -0.1, -0.2, 0.1)
    for _ in range(10):
        solver.step(data)
        fresh.step(other)
    np.testing.assert_array_equal(data.qpos, other.qpos)
    np.testing.assert_array_equal(data.qvel, other.qvel)


@pytest.mark.parametrize("load", [load_swimmer, load_keuppia], ids=["nanaimoteuthis", "keuppia"])
def test_legacy_inertia_is_mujocos_own_scatter_of_the_wet_inertia(load):
    # MuJoCo 3.10 solves with the CSR M and fills the legacy qM for readers as
    # qM[mapM2M] = M. The solver keeps that relation after adding water inertia,
    # bit for bit as the row-wise lexsort it replaced.
    model = load()
    solver = AddedMass(model)
    rows = np.repeat(np.arange(model.nv), model.M_rownnz)
    lexsort = np.lexsort((-model.M_colind, rows))
    data = mujoco.MjData(model)
    rng = np.random.default_rng(3)
    for _ in range(4):
        mujoco.mj_resetData(model, data)
        data.qvel[:] = rng.uniform(-0.4, 0.4, model.nv)
        mujoco.mj_integratePos(model, data.qpos, data.qvel, 0.2)
        mujoco.mj_forward(model, data)
        dry = data.qM.copy()
        np.testing.assert_array_equal(dry[model.mapM2M], data.M)
        solver.forward(data)
        assert not np.array_equal(data.qM, dry)
        np.testing.assert_array_equal(data.qM[model.mapM2M], data.M)
        np.testing.assert_array_equal(data.qM, data.M[lexsort])
    # The solver follows the engine's map instead of assuming its layout.
    shuffled = rng.permutation(model.nC)
    model.mapM2M[:] = shuffled
    solver = AddedMass(model)
    solver.forward(data)
    np.testing.assert_array_equal(data.qM[shuffled], data.M)


def _local_velocities(model, initial, acceleration, dt):
    """Sample the moving geom frames along a path with the given instantaneous acceleration."""
    probe = mujoco.MjData(model)
    probe.qpos[:] = initial.qpos
    mujoco.mj_integratePos(model, probe.qpos, initial.qvel, dt)
    probe.qvel[:] = initial.qvel + dt * acceleration
    mujoco.mj_forward(model, probe)
    result = np.empty((model.ngeom, 6))
    for geom in range(model.ngeom):
        mujoco.mj_objectVelocity(model, probe, mujoco.mjtObj.mjOBJ_GEOM, geom, result[geom], 1)
    return result


def test_acceleration_reaction_balances_every_swimmer_dof():
    # Use the engine's local velocity and force APIs to check moving arms and
    # off-centre fins independently of the solver's sparse projection and bias.
    model = load_swimmer()
    initial = mujoco.MjData(model)
    rng = np.random.default_rng(42)
    initial.qvel[:] = rng.uniform(-0.4, 0.4, model.nv)
    mujoco.mj_integratePos(model, initial.qpos, initial.qvel, 0.2)
    initial.ctrl[:] = (0.1, -0.1, -0.05, 0.15)
    mujoco.mj_forward(model, initial)
    assert initial.nefc == 0
    data = mujoco.MjData(model)
    data.qpos[:] = initial.qpos
    data.qvel[:] = initial.qvel
    data.ctrl[:] = initial.ctrl
    solver = AddedMass(model, record_forces=True)
    solver.step(data)

    dt = 1e-6
    plus = _local_velocities(model, initial, data.qacc, dt)
    minus = _local_velocities(model, initial, data.qacc, -dt)
    acceleration = (plus - minus) / (2 * dt)
    reaction = np.zeros(model.nv)
    for geom in np.flatnonzero(model.geom_fluid[:, 0]):
        fluid = model.geom_fluid[geom]
        rotation = initial.geom_xmat[geom].reshape(3, 3)
        scale = -model.opt.density * fluid[0]
        force = rotation @ (scale * fluid[6:9] * acceleration[geom, 3:])
        torque = rotation @ (scale * fluid[9:12] * acceleration[geom, :3])
        mujoco.mj_applyFT(model, initial, force, torque, initial.geom_xpos[geom], model.geom_bodyid[geom], reaction)
    inertia = np.empty(model.nv)
    mujoco.mj_mulM(model, initial, inertia, data.qacc)
    np.testing.assert_allclose(inertia, initial.qfrc_smooth + reaction, rtol=1e-8, atol=1e-6)
    np.testing.assert_allclose(solver.acceleration_reaction(data), reaction[:3], rtol=1e-8, atol=1e-6)


def test_fin_coefficients_servo_gains_and_torque_limits():
    model = load_swimmer()
    for side in ("left", "right"):
        blade = model.geom(f"{side}_blade").id
        np.testing.assert_allclose(model.geom_fluid[blade, :6], [1, 0.5, 0.25, 0.5, 1, 0])
        for hinge, kp, kv, limit in (("flap", 30400, 1285, 2040), ("pitch", 5080, 239, 1640)):
            actuator = model.actuator(f"{side}_{hinge}_target")
            assert actuator.gainprm[0] == kp
            np.testing.assert_allclose(actuator.biasprm[:3], [0, -kp, -kv])
            assert actuator.forcelimited
            np.testing.assert_allclose(actuator.forcerange, [-limit, limit])


def test_servos_and_arm_springs_follow_the_inertia_they_move():
    # Stiffness, damping and force limits were chosen for the body of commit 5394b859. The first number of each row is
    # that body's inertia about the hinge in water, the mean over all hinges of the kind. The rule: the present body
    # has the same values times the growth of that inertia, so that servos and arms answer as before.
    model = load_swimmer()
    data = mujoco.MjData(model)
    AddedMass(model).forward(data)
    inertia = np.empty((model.nv, model.nv))
    mujoco.mj_fullM(model, data, inertia)
    joints = [model.joint(i) for i in range(1, model.njnt)]
    for kind, old_inertia, old in (
        ("_flap", 121.63, {"kp": 26800, "kv": 1133, "damping": 22, "limit": 1800}),
        ("_pitch", 14.534, {"kp": 5560, "kv": 262, "damping": 12, "limit": 1800}),
        ("_bend_1_", 398.03, {"stiffness": 250, "damping": 65}),
        ("_bend_2_", 75.78, {"stiffness": 95, "damping": 25}),
        ("_bend_3_", 4.347, {"stiffness": 15, "damping": 3}),
    ):
        group = [joint for joint in joints if kind in joint.name]
        growth = np.mean([inertia[joint.dofadr[0], joint.dofadr[0]] for joint in group]) / old_inertia
        assert len(group) == (2 if "kp" in old else 16)
        for joint in group:
            present = {"stiffness": joint.stiffness[0], "damping": joint.damping[0]}
            if "kp" in old:
                actuator = model.actuator(f"{joint.name}_target")
                _, kp, kv = -actuator.biasprm[:3]
                present |= {"kp": kp, "kv": kv, "limit": actuator.forcerange[1]}
            for name, value in old.items():
                assert present[name] == pytest.approx(growth * value, rel=0.01), (joint.name, name)


def test_rolled_swimmer_has_negative_buoyancy_but_no_righting_moment_about_its_com():
    model = load_swimmer()
    np.testing.assert_allclose(model.body_gravcomp[1:], 0.9995, rtol=0, atol=1e-12)
    data = mujoco.MjData(model)
    half_angle = np.deg2rad(10) / 2
    data.qpos[3:7] = (np.cos(half_angle), np.sin(half_angle), 0, 0)
    AddedMass(model).step(data)
    # The free joint expresses force in world axes and torque in mantle axes.
    # The residual weight has a nonzero lever arm about the root, but none
    # about the subtree centre of mass. Use the step's pre-integration frame.
    mantle = data.body("mantle")
    force = data.qfrc_smooth[:3]
    torque = mantle.xmat.reshape(3, 3) @ data.qfrc_smooth[3:6]
    offset = mantle.subtree_com - mantle.xpos
    np.testing.assert_allclose(force, [0, 0, -0.0005 * 9.81 * mujoco.mj_getTotalmass(model)], atol=1e-9)
    np.testing.assert_allclose(torque - np.cross(offset, force), 0, atol=1e-9)


def test_home_and_mantle_imu_use_water_acceleration_at_decision_boundaries():
    from examples.nanaimoteuthis_haggarti.training import FinHeadingEnv

    env = FinHeadingEnv()
    model, data = env.model, env.data
    assert model.nkey == 1
    np.testing.assert_array_equal(model.key("home").qpos, model.qpos0)
    np.testing.assert_array_equal(model.key("home").ctrl, np.zeros(model.nu))
    env.reset(options={"start_heading_deg": 0.0, "yaw_torque_N_m": 0.0})
    assert data.time == 0
    # Starting from rest, ~3.2 t of water in heave reduces the initial sink
    # acceleration from the dry 0.004905 m/s² to about 0.002622 m/s².
    assert data.qacc[2] == pytest.approx(-0.002622, abs=1e-6)
    np.testing.assert_allclose(data.sensor("mantle_accel").data, data.qacc[:3] - model.opt.gravity, atol=1e-10)
    env.step(np.array([0.5]))
    assert data.time == pytest.approx(env.decision_dt)
    np.testing.assert_allclose(data.sensor("mantle_gyro").data, data.qvel[3:6], atol=1e-10)
    np.testing.assert_allclose(data.sensor("mantle_orientation").data, data.qpos[3:7], atol=1e-10)
    orientation = data.body("mantle").xmat.reshape(3, 3)
    specific_force = orientation.T @ (data.qacc[:3] - model.opt.gravity)
    np.testing.assert_allclose(data.sensor("mantle_accel").data, specific_force, atol=1e-10)
    expected = data.sensordata.copy()
    acceleration = data.qacc.copy()
    applied = data.qfrc_applied.copy()
    # mj_step2 reports the pre-integration acceleration. It must agree with
    # the refresh at that same state, including after the fins have started.
    AddedMass(model).step(data)
    np.testing.assert_allclose(data.qacc, acceleration, atol=1e-10)
    np.testing.assert_allclose(data.sensordata, expected, atol=1e-10)
    np.testing.assert_array_equal(data.qfrc_applied, applied)
