"""Shared passive viewer for MJCF dinosaur models.

Each species' ``scripts/view_model.py`` calls :func:`view_model` with its
species-specific parameters, eliminating duplicated viewer boilerplate.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import mujoco.viewer

from environments.shared.demo_skin import load_model_with_skin
from environments.shared.model_id import ModelId


@dataclass
class ViewerConfig:
    """Species-specific viewer parameters."""

    model_path: Path
    species_name: str
    height_label: str = "Pelvis height"
    camera_distance: float = 3.0
    camera_lookat_z: float = 0.5
    animal_root: str | None = None
    initial_keyframe: str | None = None
    # A skin pack exported from Blender (environments/shared/demo_skin.py) and the model it dresses.
    skin: tuple[ModelId, Path] | None = None


def view_model(cfg: ViewerConfig) -> None:
    """Load a MuJoCo model, print diagnostics, and launch the passive viewer."""
    print(f"Loading model from: {cfg.model_path}")

    if cfg.skin is None:
        model = mujoco.MjModel.from_xml_path(str(cfg.model_path))
    else:
        print(f"With the skin pack: {cfg.skin[1]}")
        model = load_model_with_skin(*cfg.skin)
    data = mujoco.MjData(model)
    if cfg.initial_keyframe is not None:
        mujoco.mj_resetDataKeyframe(model, data, model.key(cfg.initial_keyframe).id)

    print(f"\n{'=' * 50}")
    print(f"Model: {cfg.species_name}")
    print(f"{'=' * 50}")
    print(f"Bodies: {model.nbody}")
    print(f"Joints: {model.njnt}")
    print(f"Actuators: {model.nu}")
    print(f"Sensors: {model.nsensor}")
    print(f"Total DOF: {model.nv}")
    if cfg.animal_root is None:
        print(f"Total mass: {sum(model.body_mass):.2f} kg")
    else:
        print(f"Animal mass: {model.body_subtreemass[model.body(cfg.animal_root).id]:.2f} kg")
    print(f"Timestep: {model.opt.timestep * 1000:.1f} ms")
    print(f"{'=' * 50}\n")

    print("Joints:")
    for i in range(model.njnt):
        joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
        joint_type = ["free", "ball", "slide", "hinge"][model.jnt_type[i]]
        print(f"  [{i:2d}] {joint_name}: {joint_type}")

    print("\nActuators:")
    for i in range(model.nu):
        act_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        print(f"  [{i:2d}] {act_name}")

    mujoco.mj_forward(model, data)
    com = data.subtree_com[model.body(cfg.animal_root).id if cfg.animal_root is not None else 1]
    print(f"\nInitial CoM: x={com[0]:.3f}, y={com[1]:.3f}, z={com[2]:.3f}")
    print(f"{cfg.height_label}: {data.qpos[2]:.3f} m")

    print("\n" + "=" * 50)
    print("Launching viewer... (close window to exit)")
    print("=" * 50 + "\n")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = cfg.camera_distance
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -20
        viewer.cam.lookat[:] = [0, 0, cfg.camera_lookat_z]

        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()
