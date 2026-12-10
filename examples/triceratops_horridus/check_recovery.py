"""Release the free adult at neutral and perturbed starts; measure its passive postural recovery."""

import json

import mujoco
import numpy as np

from .courses import foot_contacts
from .reference_walk import CONTROL_DT, FEET, MODEL_PATH


def stand(model, *, seconds, seed=None):
    data = mujoco.MjData(model)
    contacts = foot_contacts(model)
    tilt_jitter = 0.0
    if seed is not None:
        rng = np.random.default_rng(seed)
        # All angle perturbations are in radians. Give the root roll and
        # pitch but keep its spawn heading and horizontal position.
        roll, pitch = rng.uniform(-0.05, 0.05, size=2)
        tilt_jitter = float(np.hypot(roll, pitch))
        mujoco.mju_euler2Quat(data.qpos[3:7], np.array([roll, pitch, 0.0]), "xyz")
        hinge = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
        q = model.jnt_qposadr[hinge]
        data.qpos[q] = np.clip(data.qpos[q] + rng.uniform(-0.05, 0.05, len(q)), *model.jnt_range[hinge].T)
        data.qvel[:] = rng.uniform(-0.05, 0.05, model.nv)
        # Set the spawn height once, so the lowest pad just meets the plane.
        mujoco.mj_forward(model, data)
        data.qpos[2] -= contacts.measure(model, data).clearance.min()
    mujoco.mj_forward(model, data)
    trunk = model.body("trunk").id
    start = data.xpos[trunk, :2].copy()
    weight = -model.opt.gravity[2] * model.body_mass.sum()
    steps = round(CONTROL_DT / model.opt.timestep)
    max_drift = max_tilt = peak_nonpad = 0.0
    last_unstable_frame = -1
    for frame in range(round(seconds / CONTROL_DT)):
        mujoco.mj_step(model, data, nstep=steps)
        mujoco.mj_forward(model, data)
        sample = contacts.measure(model, data)
        tilt = np.rad2deg(np.arccos(np.clip(data.xmat[trunk, 8], -1, 1)))
        max_tilt = max(max_tilt, tilt)
        max_drift = max(max_drift, np.linalg.norm(data.xpos[trunk, :2] - start))
        peak_nonpad = max(peak_nonpad, sample.other_load)
        if sample.loads.min() <= 0.01 * weight or np.linalg.norm(data.qvel[:3]) >= 0.01 or tilt > 2.0:
            last_unstable_frame = frame
    assert not np.any(data.warning.number) and np.isfinite(data.qpos).all()
    # Frames are sampled at (index + 1) * CONTROL_DT.
    stable_from = (last_unstable_frame + 2) * CONTROL_DT
    return {
        "seed": seed,
        "duration_s": seconds,
        "initial_roll_pitch_norm_rad": tilt_jitter,
        "settled_by_s": stable_from if stable_from <= seconds else None,
        "held_last_second": bool(stable_from <= seconds - 1.0 and peak_nonpad < 1.0),
        "max_planar_drift_m": max_drift,
        "max_trunk_tilt_deg": max_tilt,
        "final_root_height_m": data.xpos[trunk, 2],
        "final_trunk_tilt_deg": tilt,
        "final_pad_loads_N": dict(zip(FEET, sample.loads, strict=True)),
        "max_nonpad_ground_load_N_at_100Hz": peak_nonpad,
    }


if __name__ == "__main__":
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    results = {
        "mujoco_version": mujoco.__version__,
        "neutral": stand(model, seconds=60),
        "perturbed": [stand(model, seconds=10, seed=seed) for seed in range(12)],
    }
    print(json.dumps(results, indent=2, allow_nan=False))
