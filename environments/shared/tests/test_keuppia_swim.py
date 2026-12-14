"""Free-body, force-limited swimming and timestep checks on the articulated octopus."""

import importlib

import mujoco
import numpy as np
import pytest

from examples.keuppia_levante import swim
from examples.keuppia_levante.swim import ACTION_NAMES, JET_N, NET_WEIGHT_FRACTION, TENDON_N, apply_action, load_swimmer
from examples.nanaimoteuthis_haggarti import physics
from examples.nanaimoteuthis_haggarti.motion import physics_fault
from examples.nanaimoteuthis_haggarti.physics import AddedMass


@pytest.fixture(scope="module")
def animal():
    return load_swimmer()


def test_open_water_keeps_all_arm_joints_without_a_mount(animal):
    assert animal.body("mantle").id == 1
    assert animal.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
    assert animal.nv == 6 + 8 * 10 * 2
    assert np.all(animal.jnt_type[1:] == mujoco.mjtJoint.mjJNT_HINGE)
    assert animal.neq == 0 and np.all(animal.body_rootid[1:] == 1)
    assert not np.any(animal.geom_bodyid == 0)
    assert animal.ngeom == 81 and np.all(animal.geom_fluid[:, 0] > 0)
    assert animal.opt.density == 1025 and animal.opt.viscosity == pytest.approx(0.00105)
    assert 0.23 < mujoco.mj_getTotalmass(animal) < 0.25
    np.testing.assert_allclose(animal.body_gravcomp[1:], 1 - NET_WEIGHT_FRACTION)


def test_net_weight_is_its_own_assumption_below_the_hover_ceiling(animal, monkeypatch):
    """The fin swimmer's lift-limited weight can change without moving this animal's."""
    # Unsourced (OPEN_WATER.md). Re-screen Hold before changing it.
    assert NET_WEIGHT_FRACTION == 0.0005
    weight = -animal.opt.gravity[2] * mujoco.mj_getTotalmass(animal)
    assert JET_N / weight == pytest.approx(0.0064, rel=0.01)
    assert NET_WEIGHT_FRACTION < JET_N / weight
    monkeypatch.setattr(physics, "NET_WEIGHT_FRACTION", 2 * physics.NET_WEIGHT_FRACTION)
    try:
        importlib.reload(swim)
        np.testing.assert_allclose(swim.load_swimmer().body_gravcomp[1:], 1 - NET_WEIGHT_FRACTION)
    finally:
        monkeypatch.undo()
        importlib.reload(swim)


def test_commands_only_change_tension_and_share_one_jet_budget(animal):
    d = mujoco.MjData(animal)
    qpos, qvel = d.qpos.copy(), d.qvel.copy()
    assert len(ACTION_NAMES) == 4
    apply_action(animal, d, [1, 1, -1, -1], 0)
    np.testing.assert_allclose(d.ctrl[:3], [0, TENDON_N, TENDON_N])
    np.testing.assert_allclose(d.ctrl[3:], JET_N * np.array([1, 1, -1]) / np.sqrt(3))
    apply_action(animal, d, [0, 0, 0, 1], 1)
    np.testing.assert_allclose(d.ctrl, [TENDON_N, 0, 0, 0, 0, 0])
    apply_action(animal, d, np.zeros(4), 2)
    assert not d.ctrl.any()
    for bad in ([1.1, 0, 0, 0], [0, 0, np.nan, 0], [0, 0, 0]):
        with pytest.raises(ValueError):
            apply_action(animal, d, bad, 3)
    np.testing.assert_array_equal(d.qpos, qpos)
    np.testing.assert_array_equal(d.qvel, qvel)
    assert not d.xfrc_applied.any() and not d.qfrc_applied.any()


def test_forward_jet_rotates_with_the_mantle(animal):
    d = mujoco.MjData(animal)
    # A quarter turn maps local +X to world +Y.
    d.qpos[3:7] = [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
    apply_action(animal, d, [1, 0, 0, 0], 0)
    AddedMass(animal).forward(d)
    np.testing.assert_allclose(d.qfrc_actuator[:3], [0, JET_N, 0], atol=1e-12)


def _swim(model, action, steps=5):
    d = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, d, model.key("home").id)
    solver = AddedMass(model, record_forces=True)
    solver.forward(d)
    body = d.body("mantle")
    start = body.subtree_com.copy()
    substeps = round(0.1 / model.opt.timestep)
    for k in range(steps):
        apply_action(model, d, action, k)
        for _ in range(substeps):
            solver.step(d)
        assert physics_fault(d, (k + 1) * 0.1) is None
        assert np.isfinite(solver.acceleration_reaction(d)).all()
        assert not d.ncon
        solver.forward(d)
    assert np.isfinite(d.sensor("mantle_accel").data).all()
    assert np.isfinite(d.sensor("mantle_gyro").data).all()
    yaw = np.degrees(np.arctan2(body.xmat[3], body.xmat[0]))
    return body.subtree_com - start, yaw, d.qpos[7:].copy()


def test_neutral_sinks_and_the_jet_can_trim_and_lift(animal):
    trim = -animal.opt.gravity[2] * NET_WEIGHT_FRACTION * mujoco.mj_getTotalmass(animal) / JET_N
    sink, _, _ = _swim(animal, [0, 0, 0, 0])
    level, _, _ = _swim(animal, [0, 0, trim, 0])
    lift, _, _ = _swim(animal, [0, 0, 0.5, 0])
    assert sink[2] < -0.0002 and lift[2] > 0.001
    assert np.linalg.norm(level) < 0.00002
    _, _, hinges = _swim(animal, [0, 0, 0, 1])
    assert hinges[::2].max() > 0.1


@pytest.mark.parametrize("side", [-1, 1])
def test_thrust_moves_the_whole_body_and_turns_both_ways_at_both_timesteps(animal, side):
    action = [1, side * 0.6, 0, 0]
    displacement, yaw, _ = _swim(animal, action)
    old = animal.opt.timestep
    try:
        animal.opt.timestep = 0.001
        reference, reference_yaw, _ = _swim(animal, action)
    finally:
        animal.opt.timestep = old
    assert displacement[0] > 0.004 and side * displacement[1] > 0.002
    assert side * yaw > 1
    np.testing.assert_allclose(displacement, reference, atol=0.0001)
    assert abs(yaw - reference_yaw) < 0.05
