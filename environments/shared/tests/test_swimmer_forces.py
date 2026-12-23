"""Check the swimmer's optional force record against a separate, unmodified MuJoCo state."""

import json

import mujoco
import numpy as np
import pytest

from environments.shared.swimmer_config import FIN, SPECIES
from examples.nanaimoteuthis_haggarti.motion import MotionTrace
from examples.nanaimoteuthis_haggarti.physics import load_swimmer
from examples.shared.hydrodynamics import AddedMass, actuator_work
from examples.shared.train_marine import Task


@pytest.mark.parametrize("dt", [0.004, 0.001])
def test_braking_cancels_net_work_only(dt):
    data = mujoco.MjData(load_swimmer())
    data.actuator_force[:] = [4, -3, 2, -1]
    data.actuator_velocity[:] = [1, -2, -6, 1]
    # The four powers are +4, +6, -12 and -1 W. Work is measured in joules.
    assert actuator_work(data, dt) == pytest.approx((-3 * dt, 10 * dt))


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
    assert load["weight_N"] - load["buoyancy_N"] == pytest.approx(15.51058, abs=1e-5)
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


def _impulse_errors(species, dt, monkeypatch):
    """Compare reported water load with the momentum of all bodies at decision boundaries."""
    task = Task(species)
    with task.factory(timestep_s=dt, record_forces=True, on_episode=lambda _: None) as env:
        model, data = env.model, env.data
        mass = mujoco.mj_getTotalmass(model)
        submerged_weight = -model.opt.gravity[2] * np.dot(model.body_mass, 1 - model.body_gravcomp)
        action = np.full(4, 0.8) if task.fin_hold else np.array([0.35, 0.1, 0.2, 0.4])
        env.reset(seed=9001)

        def momentum():
            mujoco.mj_subtreeVel(model, data)
            return mass * data.subtree_linvel[model.body("mantle").id, 2]

        advance = env.solver.step
        thrust, power = [], []

        def capture(state):
            advance(state)
            # Internal hinge and tendon forces sum to zero. Jet thrust acts on the root.
            thrust.append(state.qfrc_actuator[2])
            power.append(state.actuator_force * state.actuator_velocity)

        monkeypatch.setattr(env.solver, "step", capture)
        residuals, depth = [], []
        previous = momentum()
        for _ in range(round(2 / env.decision_dt)):
            thrust.clear()
            power.clear()
            _, _, terminated, truncated, info = env.step(action)
            assert not (terminated or truncated)
            samples = env.motion.samples if task.fin_hold else env.samples
            water = samples[-1]["water_vertical_N"]
            assert samples[-1]["positive_actuator_work_J"] == pytest.approx(dt * np.maximum(power, 0).sum())
            current = momentum()
            residuals.append((current - previous) / env.decision_dt + submerged_weight - np.mean(thrust) - water)
            depth.append(info["vertical_m"])
            previous = current
        # Retain the study's 100 ms momentum windows as control frequency changes.
        windows = np.reshape(residuals, (-1, round(0.1 / env.decision_dt))).mean(axis=1)
        return np.sqrt(np.mean(np.square(windows))), np.array(depth)


@pytest.mark.parametrize("species", SPECIES)
def test_recorded_water_load_converges_to_whole_animal_momentum_balance(species, monkeypatch):
    coarse, z2 = _impulse_errors(species, 0.002, monkeypatch)
    fine, z1 = _impulse_errors(species, 0.001, monkeypatch)
    # The sampled force precedes integration. A twofold timestep refinement
    # should roughly halve the RMS discrepancy. Also bound absolute error so
    # a poor pair cannot pass solely because one timestep is worse.
    assert fine < coarse * 0.55
    assert fine < (8.0 if species == FIN else 2e-6)  # N
    np.testing.assert_allclose(z1, z2, rtol=0, atol=0.0015 if species == FIN else 0.00003)
