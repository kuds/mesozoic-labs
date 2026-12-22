"""A skin pack replaces what a model looks like and nothing about how it moves."""

from __future__ import annotations

import json
import runpy
import shutil
import struct
import sys
import zlib
from types import SimpleNamespace
from unittest.mock import MagicMock

import mujoco
import mujoco.viewer
import numpy as np
import pytest

from environments.shared import demo_skin
from environments.shared.demo_skin import MANIFEST, PACK_SCHEMA, RIG_SCHEMA, export_rig, load_model_with_skin
from environments.shared.model_id import ModelId
from environments.shared.paths import ENVIRONMENTS_ROOT
from environments.shared.plant_contract.physics_layer import compiled_physics_payload
from environments.shared.scripts import demo_skin as cli

MODEL_ID = ModelId("tyrannosaurus_rex", "anatomical")
#: One skin per material here, some without a texture, over rigid geoms that stay visible.
PLAIN_MODEL_ID = ModelId("allosaurus_fragilis", "anatomical")


def _write_png(path, pixels):
    """Write 8-bit RGB with the sRGB tag that Blender adds, which MuJoCo would act on if left to."""

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    height, width, _ = pixels.shape
    rows = np.column_stack([np.zeros(height, np.uint8), pixels.reshape(height, -1)])
    header = struct.pack(">2I5B", width, height, 8, 2, 0, 0, 0)
    body = chunk(b"IHDR", header) + chunk(b"sRGB", b"\0") + chunk(b"IDAT", zlib.compress(rows.tobytes()))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + body + chunk(b"IEND", b""))


def _write_pack(model_id, folder):
    """Write the model's current skins as a pack, one skin per material, as the Blender exporter does."""
    export_rig(model_id, folder / "rig.npz")
    with np.load(folder / "rig.npz") as archive:
        rig = {name: archive[name] for name in archive.files}
    meta = json.loads(str(rig["meta"]))
    assert meta["schema"] == RIG_SCHEMA
    entries = []
    for index, material in enumerate(meta["materials"]):
        used, faces = np.unique(rig["faces"][rig["face_materials"] == index], return_inverse=True)
        weights = rig["weights"][used]
        bones = np.flatnonzero(weights.any(axis=0))
        with (folder / f"{material['name']}.skn").open("wb") as stream:
            stream.write(struct.pack("<4i", len(used), len(used), faces.size // 3, len(bones)))
            stream.write(rig["vertices"][used].astype("<f4").tobytes())
            stream.write(rig["texcoords"][used].astype("<f4").tobytes())
            stream.write(faces.astype("<i4").tobytes())
            for bone in bones:
                ids = np.flatnonzero(weights[:, bone])
                frame = *rig["body_pos"][bone], *rig["body_quat"][bone]
                stream.write(struct.pack("<40s7fi", meta["bodies"][bone].encode(), *frame, len(ids)))
                stream.write(ids.astype("<i4").tobytes())
                stream.write(weights[ids, bone].astype("<f4").tobytes())
        entry = {**material, "file": f"{material['name']}.skn"}
        if f"texture_{index}" in rig:
            entry["texture"] = f"{material['name']}.png"
            _write_png(folder / entry["texture"], rig[f"texture_{index}"])
        entries.append(entry)
    manifest = {"schema": PACK_SCHEMA, **model_id.record(), "skins": entries}
    (folder / MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    return rig, meta


def _model(model_id):
    return mujoco.MjModel.from_xml_path(str(model_id.asset_path(ENVIRONMENTS_ROOT)))


def _look(model, qpos):
    """Every skin vertex in this pose with its UV, material settings and texture color, in a fixed order."""
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    scene = mujoco.MjvScene(model, maxgeom=1000)
    everything = mujoco.mjtCatBit.mjCAT_ALL.value
    mujoco.mjv_updateScene(model, data, mujoco.MjvOption(), None, mujoco.MjvCamera(), everything, scene)
    rows = []
    for skin in range(model.nskin):
        first, count = model.skin_vertadr[skin], model.skin_vertnum[skin]
        points = scene.skinvert.reshape(-1, 3)[first : first + count]
        start = model.skin_texcoordadr[skin]
        uv = model.skin_texcoord[start : start + count] if start >= 0 else np.zeros((count, 2))
        material = model.skin_matid[skin]
        surface = [*model.mat_rgba[material], model.mat_specular[material], model.mat_shininess[material]]
        color = np.zeros((count, 3))
        if (image := demo_skin._texture(model, material)) is not None:
            texture = model.mat_texid[material, mujoco.mjtTextureRole.mjTEXROLE_RGB]
            assert model.tex_colorspace[texture] != mujoco.mjtColorSpace.mjCOLORSPACE_SRGB
            row = np.clip(uv[:, 1] * len(image), 0, len(image) - 1).astype(int)
            color = image[row, image.shape[1] // 2] / 255
        rows.append(np.column_stack([points, uv, np.tile(surface, (count, 1)), color]))
    table = np.vstack(rows)
    return table[np.lexsort(table.round(4).T)]


@pytest.mark.parametrize("model_id", [MODEL_ID, PLAIN_MODEL_ID], ids=str)
def test_a_pack_changes_the_skin_and_not_the_physics(model_id, tmp_path):
    _write_pack(model_id, tmp_path)
    model = _model(model_id)
    dressed = load_model_with_skin(model_id, tmp_path)

    names = [dressed.skin(i).name for i in range(dressed.nskin)]
    assert names and all(name.startswith("demo_") for name in names)
    np.testing.assert_equal(compiled_physics_payload(dressed), compiled_physics_payload(model))

    # Bend every joint: the pack must follow the skeleton and be colored just as the model's own skin is.
    pose = model.qpos0.copy()
    limited = np.flatnonzero(model.jnt_limited)
    pose[model.jnt_qposadr[limited]] = model.jnt_range[limited] @ [0.25, 0.75]
    np.testing.assert_allclose(_look(dressed, pose), _look(model, pose), atol=2e-4)


def test_the_rig_records_the_skeleton_and_every_joint_limit(tmp_path):
    export_rig(MODEL_ID, tmp_path / "rig.npz")
    model = _model(MODEL_ID)
    with np.load(tmp_path / "rig.npz") as rig:
        meta = json.loads(str(rig["meta"]))
        clip, rest = rig["clip_quat"], rig["body_quat"]
        np.testing.assert_allclose(rig["clip_pos"][0], rig["body_pos"])
    bodies, frames = meta["bodies"], meta["clip_frames_per_joint"]
    for body, parent in zip(bodies, meta["parents"], strict=True):
        assert model.body(model.body(body).parentid[0]).name == (bodies[parent] if parent >= 0 else "world")
    assert meta["clip_joints"] == [model.joint(i).name for i in range(1, model.njnt)]
    assert len(clip) == 1 + frames * len(meta["clip_joints"])
    for index, name in enumerate(meta["clip_joints"]):
        joint = model.joint(name)
        body = bodies.index(model.body(joint.bodyid[0]).name)
        sweep = clip[1 + index * frames : 1 + (index + 1) * frames, body]
        turned = 2 * np.arccos(np.clip(np.abs(sweep @ rest[body]), 0, 1))
        low, high = joint.range - joint.qpos0
        assert turned[[frames // 4 - 1, 3 * frames // 4 - 1]] == pytest.approx([high, -low], abs=1e-6), name


def _edited_model(monkeypatch, tmp_path, edit):
    """Point the loader at an edited copy of the model."""
    xml = edit(mujoco.MjSpec.from_file(str(MODEL_ID.asset_path(ENVIRONMENTS_ROOT))))
    path = MODEL_ID.asset_path(tmp_path / "environments")
    # The model reads its render skins and hide texture from here.
    shutil.copytree(MODEL_ID.asset_path(ENVIRONMENTS_ROOT).parent / "skins", path.parent / "skins")
    path.write_text(xml, encoding="utf-8")
    monkeypatch.setattr(demo_skin, "ENVIRONMENTS_ROOT", tmp_path / "environments")


def _move_neck(spec):
    spec.body("neck").pos += [0, 0, 0.01]
    return spec.to_xml()


def _raise_spawn(spec):
    spec.body("pelvis").pos += [0, 0, 0.05]
    return spec.to_xml()


def _turn_tail(spec):
    spec.body("tail_5").quat = [np.cos(np.deg2rad(5)), 0, np.sin(np.deg2rad(5)), 0]
    return spec.to_xml()


def _rename_tail(spec):
    return spec.to_xml().replace("tail_5", "tail_tip")


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (_move_neck, r"different skeleton: neck, skull moved \(up to 10\.0 mm and 0\.0 degrees\)"),
        (_turn_tail, r"different skeleton: tail_5 moved \(up to 0\.0 mm and 10\.0 degrees\)"),
        (_rename_tail, r"unknown body 'tail_5'[^\0]*export the rig again"),
    ],
)
def test_a_changed_skeleton_is_refused(edit, message, tmp_path, monkeypatch):
    _write_pack(MODEL_ID, tmp_path)
    _edited_model(monkeypatch, tmp_path, edit)
    with pytest.raises(ValueError, match=message):
        load_model_with_skin(MODEL_ID, tmp_path)


def test_a_new_spawn_height_keeps_the_skin(tmp_path, monkeypatch):
    _write_pack(MODEL_ID, tmp_path)

    _edited_model(monkeypatch, tmp_path, _raise_spawn)
    assert load_model_with_skin(MODEL_ID, tmp_path).nskin


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"species": "brachiosaurus_altithorax"}, "skin for brachiosaurus_altithorax/anatomical"),
        ({"schema": "other/v1"}, "has schema 'other/v1'"),
        ({"skins": []}, "lists no skins"),
    ],
)
def test_a_wrong_manifest_is_refused(change, message, tmp_path):
    manifest = {"schema": PACK_SCHEMA, **MODEL_ID.record(), "skins": [{}], **change}
    (tmp_path / MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_model_with_skin(MODEL_ID, tmp_path)


def test_a_folder_without_a_manifest_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="not a skin pack"):
        load_model_with_skin(MODEL_ID, tmp_path)


def _render_command(pack, output, *extra):
    command = ["render", "--species", MODEL_ID.species, "--embodiment", MODEL_ID.embodiment, "--skin", str(pack)]
    cli.main([*command, "--output", str(output), *extra])


@pytest.fixture
def video(monkeypatch):
    """Stands in for imageio, which only the viz extra installs."""
    module = SimpleNamespace(get_writer=MagicMock(), imwrite=MagicMock())
    monkeypatch.setitem(sys.modules, "imageio", SimpleNamespace(v2=module))
    monkeypatch.setitem(sys.modules, "imageio.v2", module)
    return module


@pytest.mark.parametrize("clock", ["times", "time"])
def test_a_trace_is_filmed_in_real_time(clock, tmp_path, monkeypatch, video):
    """A 100 Hz recording plays at 50 frames a second, so ten seconds of walking last ten seconds."""
    _write_pack(MODEL_ID, tmp_path)
    poses = np.repeat(np.arange(1000)[:, None], _model(MODEL_ID).nq, axis=1)
    np.savez(tmp_path / "walk.npz", qpos=poses, **{clock: np.arange(1000) / 100})
    monkeypatch.setattr(cli, "_frames", lambda model, poses, **view: poses)
    _render_command(tmp_path, tmp_path / "walk.mp4", "--trace", str(tmp_path / "walk.npz"))
    assert video.get_writer.call_args.kwargs["fps"] == 50
    shown = [call.args[0][0] for call in video.get_writer().__enter__().append_data.call_args_list]
    assert shown == list(range(0, 1000, 2))


@pytest.mark.parametrize(
    ("arrays", "message"),
    [
        ({"pose": np.zeros((5, 28))}, "needs qpos and times, and holds pose"),
        (
            {"qpos": np.zeros((5, 19)), "times": np.arange(5)},
            r"shape \(5, 19\); this model needs two or more rows of 28",
        ),
    ],
)
def test_an_unusable_trace_is_refused(arrays, message, tmp_path, video):
    _write_pack(MODEL_ID, tmp_path)
    np.savez(tmp_path / "walk.npz", **arrays)
    with pytest.raises(ValueError, match=message):
        _render_command(tmp_path, tmp_path / "walk.mp4", "--trace", str(tmp_path / "walk.npz"))


@pytest.mark.parametrize(("name", "extra"), [("still.mp4", []), ("walk.png", ["--trace", "walk.npz"])])
def test_the_output_type_must_match_the_request(name, extra, tmp_path):
    with pytest.raises(SystemExit):
        _render_command(tmp_path, tmp_path / name, *extra)


def test_a_still_shows_the_home_pose(tmp_path, monkeypatch, video):
    _write_pack(MODEL_ID, tmp_path)
    monkeypatch.setattr(cli, "_frames", lambda model, poses, **view: iter(poses))
    _render_command(tmp_path, tmp_path / "still.png")
    np.testing.assert_array_equal(video.imwrite.call_args.args[1], _model(MODEL_ID).key("home").qpos)


def test_the_main_light_casts_a_shadow(tmp_path, monkeypatch, video):
    _write_pack(MODEL_ID, tmp_path)
    monkeypatch.setattr(cli, "_frames", lambda model, poses, **view: iter([model.light_castshadow.copy()]))
    _render_command(tmp_path, tmp_path / "still.png")
    assert not _model(MODEL_ID).light_castshadow.any()
    assert video.imwrite.call_args.args[1].tolist() == [True, False]


def test_the_shadow_follows_the_animal(tmp_path, monkeypatch):
    """A light's shadow covers only the area around it, and films run for many meters."""
    _write_pack(MODEL_ID, tmp_path)
    monkeypatch.setattr(cli, "SHADOW_SIZE", 2048)
    home = _model(MODEL_ID).key("home").qpos
    away = home + np.eye(1, len(home))[0] * 25
    view = {"width": 160, "height": 90, "azimuth": 60.0, "elevation": -20.0}

    def film(shadow):
        model = load_model_with_skin(MODEL_ID, tmp_path)
        model.geom_matid[:] = -1  # A plain floor looks the same everywhere.
        if shadow:
            cli._cast_shadow(model)
        return [frame.astype(int) for frame in cli._frames(model, np.array([home, away]), **view)]

    bare = film(shadow=False)[0]
    near, far = film(shadow=True)
    assert ((bare - near).max(axis=2) > 20).sum() > 100
    assert (np.abs(near - far).max(axis=2) > 20).sum() < 20


@pytest.mark.parametrize("azimuth, elevation", [(90.0, 0.0), (0.0, -90.0), (180.0, -45.0)])
def test_the_camera_follows_the_whole_animal(azimuth, elevation, tmp_path):
    """The animal fills much of the frame, touches no edge, and stays put as it walks away."""
    _write_pack(MODEL_ID, tmp_path)
    model = load_model_with_skin(MODEL_ID, tmp_path)
    home = model.key("home").qpos
    away = home + np.eye(1, model.nq)[0] * 3
    model.geom_matid[:], model.geom_rgba[:, 3] = -1, 0  # Hide the floor, which would catch a shadow.
    view = {"width": 160, "height": 90, "azimuth": azimuth, "elevation": elevation}
    seen = [frame.astype(int) for frame in cli._frames(model, np.array([home, away]), **view)]
    model.mat_rgba[:, 3] = 0
    empty = next(cli._frames(model, np.array([home]), **view)).astype(int)
    for frame in seen:
        rows, columns = np.nonzero(np.abs(frame - empty).max(axis=2) > 8)
        assert 0 < rows.min() and rows.max() < 89 and 0 < columns.min() and columns.max() < 159
        assert max(np.ptp(columns), np.ptp(rows)) > 45
    assert np.abs(seen[0] - seen[1]).mean() < 2


def test_the_viewer_shows_the_pack(tmp_path, monkeypatch):
    _write_pack(MODEL_ID, tmp_path)
    launch = MagicMock()
    launch.return_value.__enter__.return_value.is_running.return_value = False
    monkeypatch.setattr(mujoco.viewer, "launch_passive", launch)
    script = ENVIRONMENTS_ROOT / MODEL_ID.species / "scripts" / "view_model.py"
    command = [str(script), "--embodiment", MODEL_ID.embodiment, "--skin", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", command)
    runpy.run_path(str(script), run_name="__main__")
    model = launch.call_args.args[0]
    names = [model.skin(i).name for i in range(model.nskin)]
    assert names and all(name.startswith("demo_") for name in names)


def test_the_rig_carries_a_recorded_motion_in_real_time(tmp_path):
    """Two seconds recorded at 100 Hz become 24 frames a second of the same movement."""
    model = _model(MODEL_ID)
    times = np.arange(201) / 100
    poses = np.tile(model.key("home").qpos, (len(times), 1))
    poses[:, 0] += 0.5 * times
    np.savez(tmp_path / "walk.npz", qpos=poses, times=times)
    command = ["rig", "--species", MODEL_ID.species, "--embodiment", MODEL_ID.embodiment]
    cli.main([*command, "--output", str(tmp_path / "rig.npz"), "--trace", str(tmp_path / "walk.npz")])
    data = mujoco.MjData(model)
    data.qpos[:] = model.key("home").qpos
    mujoco.mj_kinematics(model, data)
    with np.load(tmp_path / "rig.npz") as rig:
        travel = rig["motion_pos"] - data.xpos[1:]
        turned = np.abs(np.sum(rig["motion_quat"] * data.xquat[1:], axis=2))
    assert len(travel) == 49
    np.testing.assert_allclose(travel[:, :, 0], np.tile(np.arange(49) / 48, (model.nbody - 1, 1)).T, atol=1e-9)
    np.testing.assert_allclose(travel[:, :, 1:], 0, atol=1e-9)
    np.testing.assert_allclose(turned, 1, atol=1e-9)


def test_the_rig_command_writes_the_file(tmp_path):
    output = tmp_path / "new" / "rig.npz"
    cli.main(["rig", "--species", MODEL_ID.species, "--embodiment", MODEL_ID.embodiment, "--output", str(output)])
    assert output.is_file()
