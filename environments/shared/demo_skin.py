"""Exchange render skins with Blender without touching a model's physics.

``export_rig`` writes a model's rest skeleton, current skins, a range-of-motion clip and optionally a
recorded motion for the Blender starter file. ``load_model_with_skin`` replaces the skins with an exported skin pack, a
folder holding ``skin.json`` and the ``.skn`` and PNG files it names. The packs are for viewing
and video. Training and the plant contract keep the model's own skins.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from environments.shared.model_id import ModelId
from environments.shared.paths import ENVIRONMENTS_ROOT

RIG_SCHEMA = "mesozoic.skin-rig/v1"
PACK_SCHEMA = "mesozoic.demo-skin/v1"
MANIFEST = "skin.json"
#: Frames each joint spends sweeping from rest to both limits and back.
CLIP_FRAMES = 12
#: Frame rate of an exported motion, the same as the Blender starter's timeline.
MOTION_FPS = 24
BIND_TOLERANCE_M = 1e-4
BIND_TOLERANCE_RAD = 1e-3


def _rest_data(model: mujoco.MjModel) -> mujoco.MjData:
    """The pose at qpos0, where the skins are bound."""
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    return data


def _body_poses(model: mujoco.MjModel, poses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World position and rotation of every body for each row of joint positions."""
    data = mujoco.MjData(model)
    positions = np.empty((len(poses), model.nbody - 1, 3))
    rotations = np.empty((len(poses), model.nbody - 1, 4))
    for index, qpos in enumerate(poses):
        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)
        positions[index], rotations[index] = data.xpos[1:], data.xquat[1:]
    return positions, rotations


def _range_of_motion(model: mujoco.MjModel) -> tuple[np.ndarray, list[str]]:
    """Joint positions as each hinge in turn sweeps its range, starting at rest."""
    poses, names = [model.qpos0.copy()], []
    for joint in range(model.njnt):
        if model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE or not model.jnt_limited[joint]:
            continue
        names.append(model.joint(joint).name)
        address = model.jnt_qposadr[joint]
        low, high = model.jnt_range[joint] - model.qpos0[address]
        for phase in np.arange(1, CLIP_FRAMES + 1) * 2 * np.pi / CLIP_FRAMES:
            swing = np.sin(phase)
            poses.append(model.qpos0.copy())
            poses[-1][address] += swing * (high if swing > 0 else -low)
    return np.array(poses), names


def _texture(model: mujoco.MjModel, material: int) -> np.ndarray | None:
    texture = model.mat_texid[material, mujoco.mjtTextureRole.mjTEXROLE_RGB]
    if texture < 0:
        return None
    shape = model.tex_height[texture], model.tex_width[texture], model.tex_nchannel[texture]
    start = model.tex_adr[texture]
    pixels: np.ndarray = model.tex_data[start : start + np.prod(shape)].reshape(shape)[:, :, :3].copy()
    return pixels


def export_rig(model_id: ModelId, output: Path, motion: np.ndarray | None = None) -> None:
    """Write the rest skeleton, the skins merged by material and the range-of-motion clip as one NPZ.

    motion adds a second clip from rows of joint positions recorded at MOTION_FPS.
    """
    model = mujoco.MjModel.from_xml_path(str(model_id.asset_path(ENVIRONMENTS_ROOT)))
    if not model.nskin:
        raise ValueError(f"{model_id} has no render skins to start from")
    data = _rest_data(model)
    options = mujoco.MjvOption()
    options.skingroup[:] = 1
    scene = mujoco.MjvScene(model, maxgeom=model.ngeom + model.nskin + 100)
    mujoco.mjv_updateScene(model, data, options, None, mujoco.MjvCamera(), mujoco.mjtCatBit.mjCAT_ALL.value, scene)

    weights = np.zeros((model.nskinvert, model.nbody - 1), dtype=np.float32)
    texcoords = np.zeros((model.nskinvert, 2), dtype=np.float32)
    faces, face_materials = [], []
    materials = [int(index) for index in np.unique(model.skin_matid)]
    for skin in range(model.nskin):
        first, count = model.skin_vertadr[skin], model.skin_vertnum[skin]
        for bone in range(model.skin_boneadr[skin], model.skin_boneadr[skin] + model.skin_bonenum[skin]):
            start = model.skin_bonevertadr[bone]
            span = slice(start, start + model.skin_bonevertnum[bone])
            weights[first + model.skin_bonevertid[span], model.skin_bonebodyid[bone] - 1] += model.skin_bonevertweight[
                span
            ]
        if (start := model.skin_texcoordadr[skin]) >= 0:
            texcoords[first : first + count] = model.skin_texcoord[start : start + count]
        start = model.skin_faceadr[skin]
        faces.append(model.skin_face[start : start + model.skin_facenum[skin]] + first)
        face_materials.append(np.full(model.skin_facenum[skin], materials.index(model.skin_matid[skin])))

    sweep, clip_joints = _range_of_motion(model)
    clips: dict[str, Any] = dict(zip(("clip_pos", "clip_quat"), _body_poses(model, sweep), strict=True))
    if motion is not None:
        clips.update(zip(("motion_pos", "motion_quat"), _body_poses(model, motion), strict=True))
    textures: dict[str, Any] = {
        f"texture_{i}": image for i, m in enumerate(materials) if (image := _texture(model, m)) is not None
    }
    meta = {
        "schema": RIG_SCHEMA,
        **model_id.record(),
        "bodies": [model.body(i).name for i in range(1, model.nbody)],
        "parents": (model.body_parentid[1:] - 1).tolist(),
        "materials": [
            {
                "name": model.mat(m).name.removeprefix("skin_"),
                "rgba": model.mat_rgba[m].tolist(),
                "specular": float(model.mat_specular[m]),
                "shininess": float(model.mat_shininess[m]),
            }
            for m in materials
        ],
        "clip_joints": clip_joints,
        "clip_frames_per_joint": CLIP_FRAMES,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        meta=json.dumps(meta),
        body_pos=data.xpos[1:],
        body_quat=data.xquat[1:],
        vertices=scene.skinvert.reshape(-1, 3)[: model.nskinvert],
        texcoords=texcoords,
        weights=weights / weights.sum(axis=1, keepdims=True),
        faces=np.concatenate(faces),
        face_materials=np.concatenate(face_materials),
        **clips,
        **textures,
    )


def _read_manifest(pack: Path, model_id: ModelId) -> list[dict[str, Any]]:
    path = pack / MANIFEST
    if not path.is_file():
        raise FileNotFoundError(f"{pack} is not a skin pack: it has no {MANIFEST}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema") != PACK_SCHEMA:
        raise ValueError(f"{path} has schema {manifest.get('schema')!r}, expected {PACK_SCHEMA!r}")
    if not model_id.matches(manifest):
        raise ValueError(f"{path} is a skin for {ModelId.from_record(manifest)}, not {model_id}")
    skins: list[dict[str, Any]] = manifest["skins"]
    if not skins:
        raise ValueError(f"{path} lists no skins")
    return skins


def _check_bind_pose(model: mujoco.MjModel, pack: Path) -> None:
    """Refuse a skin authored on a skeleton whose rest pose has since changed.

    A new spawn height shifts every body alike and leaves the skin right, so the common shift is ignored.
    """
    data = _rest_data(model)
    bodies = model.skin_bonebodyid
    shift = model.skin_bonebindpos - data.xpos[bodies]
    offset = np.linalg.norm(shift - np.median(shift, axis=0), axis=1)
    alignment = np.abs(np.sum(model.skin_bonebindquat * data.xquat[bodies], axis=1))
    turn = 2 * np.arccos(np.clip(alignment, 0, 1))
    moved = sorted({model.body(b).name for b in bodies[(offset > BIND_TOLERANCE_M) | (turn > BIND_TOLERANCE_RAD)]})
    if moved:
        raise ValueError(
            f"{pack} was made for a different skeleton: {', '.join(moved)} moved (up to {offset.max() * 1000:.1f} mm "
            f"and {np.rad2deg(turn.max()):.1f} degrees). Export the rig again and rebind the skin."
        )


def load_model_with_skin(model_id: ModelId, pack: Path) -> mujoco.MjModel:
    """Compile a model with its skins replaced by a skin pack. Its physics is unchanged."""
    pack = pack.resolve()
    entries = _read_manifest(pack, model_id)
    spec = mujoco.MjSpec.from_file(str(model_id.asset_path(ENVIRONMENTS_ROOT)))
    for skin in list(spec.skins):
        spec.delete(skin)
    for entry in entries:
        name = f"demo_{entry['name']}"
        material = spec.add_material(
            name=name, rgba=entry["rgba"], specular=entry["specular"], shininess=entry["shininess"]
        )
        if entry.get("texture"):
            # Blender tags its PNGs as sRGB. Left on auto, MuJoCo would decode them and draw them too dark.
            spec.add_texture(
                name=name,
                type=mujoco.mjtTexture.mjTEXTURE_2D,
                colorspace=mujoco.mjtColorSpace.mjCOLORSPACE_LINEAR,
                file=str(pack / entry["texture"]),
            )
            material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
        spec.add_skin(name=name, file=str(pack / entry["file"]), material=name, group=1)
    try:
        model = spec.compile()
    except ValueError as exc:
        raise ValueError(
            f"{pack} does not load on {model_id}: {exc}\n"
            "If a body was renamed or removed, export the rig again and rebind the skin."
        ) from exc
    _check_bind_pose(model, pack)
    return model
