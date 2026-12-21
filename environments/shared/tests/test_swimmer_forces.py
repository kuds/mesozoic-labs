"""Check the swimmer's optional force record against a separate, unmodified MuJoCo state."""

import json

import mujoco
import numpy as np
import pytest

from examples.nanaimoteuthis_haggarti.motion import MotionTrace
from examples.nanaimoteuthis_haggarti.physics import load_swimmer
from examples.shared.hydrodynamics import AddedMass


@pytest.mark.parametrize("dt", [0.004, 0.001])
def test_force_intervals_reconcile_with_dry_dynamics_and_do_not_change_the_trajectory(dt):
    model = load_swimmer()
    model.opt.timestep = dt
    measured = AddedMass(model, record_forces=True)
    original = AddedMass(model)
    data, other, dry = (mujoco.MjData(model) for _ in range(3))
    for state in (data, other):
        # Rotate the start by 90 degrees. Forward must be world Y, not X.
        state.qpos[3:7] = np.array([1, 0, 0, 1]) / np.sqrt(2)
        state.qvel[:6] = [0.13, -0.21, 0.1, 0.1, 0.09, 0.07]
        state.qfrc_applied[:3] = [3, -2, 1]
    trace = MotionTrace(data, "hold", 0.1, record_forces=True)
    plain = MotionTrace(other, "hold", 0.1)
    assert trace.samples[0] == plain.samples[0]
    load = trace.report["forces"]
    assert load["weight_N"] - load["buoyancy_N"] == pytest.approx(13.94063, abs=1e-5)
    assert "forces" not in plain.report
    for target in ([0.2, -0.14, 0.05, -0.1], [-0.15, 0.1, -0.2, 0.12]):
        data.ctrl[:] = other.ctrl[:] = target
        reactions, waters, powers = [], [], []
        for _ in range(trace.nsub):
            dry.qpos[:] = other.qpos
            dry.qvel[:] = other.qvel
            dry.ctrl[:] = other.ctrl
            dry.qfrc_applied[:] = other.qfrc_applied
            # Native MuJoCo has velocity-dependent fluid forces but no
            # acceleration reaction. Recover the latter as the residual.
            mujoco.mj_forward(model, dry)
            assert dry.nefc == 0
            original.step(other)
            plain.after_step(other)
            measured.step(data)
            trace.after_step(data, measured)
            inertia = np.empty(model.nv)
            mujoco.mj_mulM(model, dry, inertia, other.qacc)
            reaction = inertia[:3] - dry.qfrc_smooth[:3]
            reactions.append(reaction)
            waters.append(reaction + dry.qfrc_fluid[:3])
            powers.append(dry.actuator_force * dry.actuator_velocity)
            np.testing.assert_array_equal(data.qpos, other.qpos)
            np.testing.assert_array_equal(data.qvel, other.qvel)
        row = trace.samples[-1]
        for key, value in plain.samples[-1].items():
            assert row[key] == value
        for name, series in (("water", waters), ("acceleration_reaction", reactions)):
            mean = np.mean(series, axis=0)
            assert row[f"{name}_forward_N"] == pytest.approx(mean[1], abs=1e-8)
            assert row[f"{name}_vertical_N"] == pytest.approx(mean[2], abs=1e-8)
        assert row["actuator_work_J"] == pytest.approx(dt * np.sum(powers))
        assert row["positive_actuator_work_J"] == pytest.approx(dt * np.maximum(powers, 0).sum())
        assert row["positive_actuator_work_J"] > row["actuator_work_J"]
    json.dumps(trace.report, allow_nan=False)


def test_reaction_cannot_be_read_from_a_different_state_or_after_a_refresh():
    model = load_swimmer()
    solver = AddedMass(model, record_forces=True)
    data = mujoco.MjData(model)
    solver.step(data)
    assert solver.acceleration_reaction(data)[2] > 0
    other = mujoco.MjData(model)
    other.time = data.time
    with pytest.raises(ValueError, match="immediately"):
        solver.acceleration_reaction(other)
    solver.forward(data)
    with pytest.raises(ValueError, match="immediately"):
        solver.acceleration_reaction(data)
    model.opt.density = model.opt.viscosity = 0
    solver.step(data)
    np.testing.assert_array_equal(solver.acceleration_reaction(data), np.zeros(3))
