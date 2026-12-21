"""Check the isolated Keuppia jet and lift probes against MuJoCo."""

import mujoco
import numpy as np
import pytest

from examples.keuppia_levante.swim import JET_N, apply_action, load_swimmer
from examples.keuppia_levante.validate_jet import NormalizedLift, lift, single_nozzle
from examples.shared.hydrodynamics import AddedMass


@pytest.mark.parametrize("motion", ["rest", "tow", "articulated"])
def test_kutta_lift_matches_mujoco_and_does_no_work(motion):
    model = load_swimmer()
    data = mujoco.MjData(model)
    if motion == "tow":
        data.qvel[:3] = 0.02 * np.array([1, 0, -1]) / np.sqrt(2)
    elif motion == "articulated":
        rng = np.random.default_rng(42)
        mujoco.mj_integratePos(model, data.qpos, rng.normal(size=model.nv), 0.05)
        data.qvel[:] = rng.normal(size=model.nv) * 0.1
    mujoco.mj_forward(model, data)
    native, normalized = lift(model, data)
    if motion == "rest":
        np.testing.assert_array_equal([native, normalized], 0.0)
    elif motion == "tow":
        # At 2 cm/s the native denominator floor strongly suppresses vertical lift.
        assert native[:, 2].sum() == pytest.approx(2.7818534e-5)
        assert normalized[:, 2].sum() == pytest.approx(1.1578484e-3)

    generalized = np.zeros(model.nv)
    twist = np.empty(6)
    for i, body in enumerate(model.geom_bodyid):
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_GEOM, i, twist, 0)
        np.testing.assert_allclose(np.stack([native[i], normalized[i]]) @ twist[3:], 0.0, atol=1e-14)
        mujoco.mj_applyFT(model, data, native[i], np.zeros(3), data.geom_xpos[i], body, generalized)

    with_lift = data.qfrc_fluid.copy()
    model.geom_fluid[:, 4] = 0
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(generalized, with_lift - data.qfrc_fluid, rtol=1e-9, atol=2e-13)


def test_single_nozzle_removes_torque_along_diagonal_thrust():
    model = load_swimmer()
    data = mujoco.MjData(model)
    apply_action(model, data, [0, 1, 1, 0], 0)
    mujoco.mj_forward(model, data)
    force = data.qfrc_actuator[:3].copy()
    assert np.linalg.norm(force) == pytest.approx(JET_N)
    assert abs(force @ data.qfrc_actuator[3:6]) / JET_N > 3e-4

    point = model.site("jet_forward").pos.copy()
    single_nozzle(model)
    mujoco.mj_forward(model, data)
    torque = data.qfrc_actuator[3:6]
    np.testing.assert_allclose(data.qfrc_actuator[:3], force)
    np.testing.assert_allclose(torque, np.cross(point, force), atol=1e-15)
    assert force @ torque == pytest.approx(0.0, abs=1e-15)


def test_normalized_lift_changes_wet_solve_once():
    model = load_swimmer()
    reference = mujoco.MjData(model)
    probe = mujoco.MjData(model)
    probe.qvel[:3] = reference.qvel[:3] = [0.015, 0, -0.015]
    mujoco.mj_forward(model, reference)
    native, normalized = lift(model, reference)
    for i, force in enumerate(normalized - native):
        mujoco.mj_applyFT(
            model, reference, force, np.zeros(3), reference.geom_xpos[i], model.geom_bodyid[i], reference.qfrc_applied
        )
    assert reference.qfrc_applied[2] > 0.001
    standard = AddedMass(model, record_forces=True)
    alternative = NormalizedLift(model, record_forces=True)
    standard.step(reference)
    alternative.step(probe)
    np.testing.assert_allclose(probe.qvel, reference.qvel, atol=1e-12)
    np.testing.assert_allclose(
        standard.acceleration_reaction(reference), alternative.acceleration_reaction(probe), atol=1e-12
    )
    np.testing.assert_array_equal(probe.qfrc_applied, 0)
