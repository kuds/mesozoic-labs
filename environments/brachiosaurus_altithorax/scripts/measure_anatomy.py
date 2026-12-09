"""Measure the visible home pose and a 20 s noise-free stand in the anatomical environment."""

import json

import mujoco
import numpy as np

from environments.brachiosaurus_altithorax.anatomical.env import BrachiosaurusAltithoraxAnatomicalEnv
from environments.brachiosaurus_altithorax.scripts.reference_walk import MODEL
from environments.shared.gait.morphology import Morphology
from environments.shared.gait.recorder import SubstepContactRecorder
from environments.shared.surface_bounds import skin_bounds


def home_measurements(model, data):
    # The default viewer hides the collision proxies, and the dynamic
    # category excludes the floor. Deform the skin in the same home pose.
    scene = mujoco.MjvScene(model, maxgeom=model.ngeom + model.nskin + 100)
    mujoco.mjv_updateScene(
        model, data, mujoco.MjvOption(), None, mujoco.MjvCamera(), mujoco.mjtCatBit.mjCAT_DYNAMIC, scene
    )
    surfaces = []
    for geom in scene.geoms[: scene.ngeom]:
        if geom.rgba[3] <= 0:
            continue
        if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM:
            surfaces.append(skin_bounds(model, data, geom.objid))
        elif geom.objtype == mujoco.mjtObj.mjOBJ_SKIN:
            start = scene.skinvertadr[geom.objid]
            points = scene.skinvert.reshape(-1, 3)[start : start + scene.skinvertnum[geom.objid]]
            surfaces.append(np.array([points.min(axis=0), points.max(axis=0)]))
    bounds = np.stack(surfaces)
    size = bounds[:, 1].max(axis=0) - bounds[:, 0].min(axis=0)
    limb_spans = {
        "humerus": "fr_shin",
        "forearm": "fr_meta",
        "metacarpus": "fr_foot",
        "femur": "rr_shin",
        "lower_hindlimb": "rr_meta",
    }
    neck = sum(np.linalg.norm(model.body(name).pos) for name in ("neck_2", "neck_3", "neck_4", "head"))
    tail = sum(np.linalg.norm(model.body(name).pos) for name in ("tail_2", "tail_3", "tail_4"))
    return {
        "visible_xyz_spans_m": size.tolist(),
        "shoulder_hip_pivot_heights_m": [data.body(name).xpos[2] for name in ("fr_thigh", "rr_thigh")],
        "snout_site_height_m": data.site("head_tip").xpos[2],
        "pivot_spans_m": {bone: np.linalg.norm(model.body(distal).pos) for bone, distal in limb_spans.items()},
        "neck_base_to_head_pivot_centerline_m": neck,
        "tail_base_to_tip_site_centerline_m": tail + np.linalg.norm(model.site("tail_tip").pos),
        "animal_mass_kg": model.body("torso").subtreemass.item(),
    }


def measure():
    with BrachiosaurusAltithoraxAnatomicalEnv(reset_noise_scale=0) as env:
        env.max_episode_steps = round(20.0 / env.dt)
        recorder = SubstepContactRecorder(env, Morphology.from_env(env, MODEL))
        recorder.attach()
        env.reset(seed=0)
        home = home_measurements(env.model, env.data)
        action = np.zeros(env.action_space.shape)
        for step in range(1, env.max_episode_steps + 1):
            _, _, terminated, truncated, info = env.step(action)
            recorder.end_step()
            if terminated or (truncated and step < env.max_episode_steps):
                raise RuntimeError(f"Standing trial ended at {env.data.time:.3f} s: {info.get('termination_reason')}")
        trace = recorder.end_episode(truncated=truncated)
        settled = slice(round(8.0 / env.dt), None)
        loads = trace.leg_floor_mean[settled].mean(axis=0)
        fore = [trace.labels.index(leg) for leg in ("fr", "fl")]
        total = loads.sum() + trace.nonleg_floor_mean[settled].mean()
        return {
            "home": home,
            "final_snout_site_height_m": env.data.site("head_tip").xpos[2],
            "standing_duration_s": env.data.time,
            "mean_limb_floor_loads_8_to_20_s_n": dict(zip(trace.labels, loads, strict=True)),
            "forelimb_fraction_of_floor_load_8_to_20_s": loads[fore].sum() / total,
        }


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
