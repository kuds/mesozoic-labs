"""Isolate jet moment and lift sensitivity on fresh Keuppia models, outside training."""

import json

import mujoco
import numpy as np

from examples.shared.hydrodynamics import AddedMass
from examples.shared.open_water import sample_swimmer
from examples.shared.swim_screen import hold_violations, limits

from .swim import ACTION_NAMES, JET_N, apply_action, load_swimmer


def single_nozzle(model):
    """Keep the thrust budget and directions but use one hypothetical funnel location."""
    for name in ACTION_NAMES[1:3]:
        model.site(name).pos[:] = model.site(ACTION_NAMES[0]).pos


def lift(model, data):
    """World Kutta force per shape, native and with a unit normal. Requires current kinematics."""
    # MuJoCo 3.10 engine_util_misc.c, mju_geomSemiAxes. Each arm is a capsule.
    axes = model.geom_size.copy()
    arm = model.geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE
    if np.any(~arm & (model.geom_type != mujoco.mjtGeom.mjGEOM_ELLIPSOID)):
        raise ValueError("Expected only capsules and ellipsoids")
    axes[arm, 2] = axes[arm, 0] + axes[arm, 1]
    axes[arm, 1] = axes[arm, 0]
    bodies = model.geom_bodyid
    offset = data.geom_xpos - data.subtree_com[model.body_rootid[bodies]]
    twist = data.cvel[bodies]
    world = twist[:, 3:] + np.cross(twist[:, :3], offset)
    rotation = data.geom_xmat.reshape(-1, 3, 3)
    velocity = (rotation.transpose(0, 2, 1) @ world[:, :, None])[:, :, 0]

    # Keep mj_viscousForces' projected area. Only change how its cosine is normalized.
    normal = np.square(np.roll(axes, 1, axis=1) * np.roll(axes, -1, axis=1)) * velocity
    speed = np.linalg.norm(velocity, axis=1)
    length = np.linalg.norm(normal, axis=1)
    projection = np.sum(normal * velocity, axis=1)
    area = np.pi * length / np.sqrt(np.maximum(mujoco.mjMINVAL, projection))
    unit = normal / np.where(length > 0, length, 1)[:, None]
    cosine = np.sum(unit * velocity, axis=1) / np.where(speed > 0, speed, 1)
    coefficient = model.geom_fluid[:, 0] * model.geom_fluid[:, 4] * model.opt.density
    local = np.cross(np.cross(unit, velocity), velocity) * (area * coefficient * cosine)[:, None]
    normalized = (rotation @ local[:, :, None])[:, :, 0]
    # The native unnormalized cross products cancel the denominator above its floor.
    ratio = np.minimum(1.0, speed * length**2 / mujoco.mjMINVAL)
    return normalized * ratio[:, None], normalized


class NormalizedLift(AddedMass):
    """Diagnostic for the Euler model. Implicit fluid derivatives would also need changing."""

    def _inertia_and_bias(self, data):
        model = self.model
        if model.opt.integrator != mujoco.mjtIntegrator.mjINT_EULER:
            raise ValueError("Lift probe requires Keuppia's Euler integrator")
        native, normalized = lift(model, data)
        correction = np.zeros(model.nv)
        torque = np.zeros(3)
        for i, force in enumerate(normalized - native):
            mujoco.mj_applyFT(model, data, force, torque, data.geom_xpos[i], model.geom_bodyid[i], correction)
        # After mj_step1, before acceleration. Keep the correction out of the
        # acceleration reaction and include it once in the total passive load.
        data.qfrc_fluid[:] += correction
        data.qfrc_passive[:] += correction
        return super()._inertia_and_bias(data)


def trial(dt, *, normalized=False, single=False, seconds=8.0):
    model = load_swimmer()
    model.opt.timestep = dt
    if single:
        single_nozzle(model)
    solver = (NormalizedLift if normalized else AddedMass)(model)
    command = [0.45, 0.0, 0.078, 0.0]
    trace = sample_swimmer(
        model,
        "mantle",
        lambda m, d: apply_action(m, d, command, 0),
        seconds,
        sample_hz=10.0,  # Fixed sampling rate of the independent scripted jet study.
        step=solver.step,
    )
    delta = trace.com - trace.com[0]
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * np.sum(trace.qpos[:, 4:6] ** 2, axis=1), -1, 1)))
    bounds = limits("keuppia_levante")
    # Forward travel is deliberate, so compare only depth and tilt.
    misses = (any(hold_violations(z, angle, 0, depth=bounds.depth).values()) for z, angle in zip(delta[:, 2], tilt))
    return dict(
        timestep_s=dt,
        normalized_lift=normalized,
        single_nozzle=single,
        action=command,
        displacement_m=delta[-1].tolist(),
        tilt_deg=float(tilt[-1]),
        first_trim_miss_s=next((float(t) for t, miss in zip(trace.time, misses) if miss), None),
    )


def main():
    tow = load_swimmer()
    data = mujoco.MjData(tow)
    data.qvel[:3] = 0.02 * np.array([1, 0, -1]) / np.sqrt(2)
    mujoco.mj_forward(tow, data)
    native, normalized = lift(tow, data)
    print(
        json.dumps(
            dict(
                tow_velocity_m_s=data.qvel[:3].tolist(),
                native_lift_z_N=float(native[:, 2].sum()),
                normalized_lift_z_N=float(normalized[:, 2].sum()),
            ),
            allow_nan=False,
        )
    )
    for single in (False, True):
        model = load_swimmer()
        if single:
            single_nozzle(model)
        data = mujoco.MjData(model)
        apply_action(model, data, [0, 1, 1, 0], 0)
        mujoco.mj_forward(model, data)
        force, moment = data.qfrc_actuator[:3], data.qfrc_actuator[3:6]
        print(json.dumps(dict(single_nozzle=single, diagonal_parallel_torque_Nm=float(force @ moment / JET_N))))
    for dt in (0.004, 0.001):
        for normalized, single in ((False, False), (True, False), (False, True)):
            print(json.dumps(trial(dt, normalized=normalized, single=single), allow_nan=False))


if __name__ == "__main__":
    main()
