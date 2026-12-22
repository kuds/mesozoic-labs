"""Build the finished animal: mesh, weights, textures and a .blend with the MuJoCo rig.

python make.py form OUT    sculpt and mesh the animal                                OUT/form.npz
python make.py rig OUT     the adult's skeleton, its walk and a sweep of the joints  OUT/rig.npz, OUT/walk.npz
python make.py skin OUT    weights, UV layout, textures and the adult's proportions  OUT/skin.npz, OUT/textures/
python make.py blend OUT   rig, meshes and materials in one file                     OUT/animal.blend

After exporting OUT/animal.blend with tools/export_skin.py:

python make.py model OUT PACK    the MuJoCo model that shows the skin pack, beside the pack
"""

import json
import shutil
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from PIL import Image

import adult
import animal
import arms
import head
import legs
import paint
import parts
import rigging
import skeleton
import unwrap

HERE = Path(__file__).resolve().parent
TEXTURE = 4096
#: Point to look at in metres, distance, azimuth, elevation, lens and f-stop, as in beauty.aim(). The last one renders.
CAMERAS = {"camera_face": ((3.60, 0, 3.12), 6.0, 40, 2, 70, 5.6), "camera_whole": ((0.15, 0, 1.90), 14.5, 46, 4, 45)}


def landmarks():
    """Where the painter finds the features the sculptors placed."""
    face, foot = head.LANDMARKS, legs.LANDMARKS
    return {
        "eye": face["eye"],
        "naris": face["naris"],
        "ear": face["ear"],
        "lip": face["lip"],
        "bosses": face["bosses"],
        "toes": foot["toes"],
    }


def make_form(out, size=1.0):
    low, high, voxel = animal.REGIONS["all"]
    field = animal.form()
    v, f = animal.build(field, low, high, voxel, detail=True)
    n = field.gradient(v)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    claws = animal.extras(low, high)["claw"]
    np.savez(out / "form.npz", v=v, f=f, openness=paint.shelter(field, v, n), claw_v=claws[0], claw_f=claws[1])
    print(f"{len(v):,} vertices on the hide, {len(claws[0]):,} on the claws")


def make_skin(out, size):
    """Move the sculpt to the adult's proportions, then unwrap and paint it. The result is in metres."""
    form = np.load(out / "form.npz")
    bodies = list(skeleton.bodies())
    v, f = form["v"], form["f"]
    weights = rigging.weights(v, f, bodies, loose=False)
    grown = adult.Adult(v, f, weights, bodies).fit()
    label = rigging.tidy(f, rigging.charts(v, f, weights, bodies), len(v))
    weights = rigging.weights(v, f, bodies)
    # The head and hands are seen closest, so they get the most pixels.
    density = np.array([1.75, 1.0, 0.85, 0.95, 1.15, 1.15, 1.15, 1.4])[label // 6]
    uv = unwrap.unwrap(grown, f, label, density)
    marks = landmarks()
    color, relief, lit = paint.bake(v, grown / adult.TYPICAL, f, uv, marks, size, form["openness"])
    images = out / "textures"
    images.mkdir(exist_ok=True)
    low, high = np.percentile(relief, [0.01, 99.99])
    gray = np.clip((relief - low) / (high - low), 0, 1)
    Image.fromarray(color).save(images / "hide_color.png")
    Image.fromarray(lit).save(images / "hide_mujoco.png")
    Image.fromarray((gray * 65535 + 0.5).astype(np.uint16)).save(images / "hide_relief.png")

    off = np.deg2rad(adult.SPEC["eye"]["direction_off_straight_ahead"])
    eye_v, eye_f, eye_uv = parts.eyeballs(adult.EYE, adult.EYE_RADIUS, (np.cos(off), np.sin(off), head.EYE_AXIS[2]))
    Image.fromarray(parts.eye_image()).save(images / "eyes.png")
    eye_w = np.tile(np.eye(len(bodies))[bodies.index("skull")], (len(eye_v), 1))
    claw_v, claw_f = form["claw_v"], form["claw_f"]
    claw_uv, claw_image = parts.paint_claws(claw_v, claw_f, legs.LANDMARKS["claw_bases"] + arms.LANDMARKS["claw_bases"])
    Image.fromarray(claw_image).save(images / "claws.png")
    np.savez(
        out / "skin.npz",
        depth=(high - low) * adult.TYPICAL,
        hide_v=grown, hide_f=f, hide_uv=uv, hide_w=weights,
        eyes_v=eye_v, eyes_f=eye_f, eyes_uv=eye_uv[eye_f], eyes_w=eye_w,
        claws_v=adult.claws(claw_v, parts.pieces(claw_f, len(claw_v))[1]), claws_f=claw_f, claws_uv=claw_uv, claws_w=parts.claw_weights(claw_v, claw_f, v, weights),
    )  # fmt: skip


def make_model(out, pack):
    """Write the display model with its skins, a standing pose and the camera beside the exported pack."""
    skins = json.loads((pack / "skin.json").read_text(encoding="utf-8"))["skins"]
    model = skeleton.load(out)
    path = pack.parent / "adult.xml"
    skeleton.write_model(path, pack.name, skins, [("standing", skeleton.standing(model))])
    shutil.copyfile(out / "walk.npz", pack.parent / "walk.npz")
    print(f"Wrote {path}")


def bind(obj, weights, bodies, armature):
    """Vertex groups in 1/1000 steps, so equal weights are set together."""
    steps = np.rint(weights * 1000).astype(int)
    for column in np.flatnonzero(steps.any(0)):
        group = obj.vertex_groups.new(name=bodies[column])
        order = np.argsort(steps[:, column], kind="stable")
        values, first = np.unique(steps[order, column], return_index=True)
        for value, ids in zip(values, np.split(order, first[1:])):
            if value:
                group.add(ids.tolist(), value / 1000, "REPLACE")
    obj.parent = armature
    obj.modifiers.new("Armature", "ARMATURE").object = armature


def make_blend(out, tools):
    sys.path.insert(0, str(tools))
    import beauty
    import build_starter

    skin = np.load(out / "skin.npz")
    with np.load(out / "rig.npz") as archive:
        rig = {name: archive[name] for name in archive.files}
    rig["vertices"], rig["weights"] = skin["hide_v"], skin["hide_w"]  # To draw the end bones as long as their skin.
    meta = json.loads(str(rig["meta"]))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    armature = build_starter.build_armature(meta, rig)
    target = build_starter.collection("Skin")
    images = out / "textures"
    hide = beauty.skin_material(
        "hide",
        beauty.picture(images / "hide_color.png"),
        beauty.picture(images / "hide_relief.png", "Non-Color"),
        float(skin["depth"]),
    )
    beauty.texture_node(hide, beauty.picture(images / "hide_mujoco.png"), (-700, 650), "MuJoCo")
    looks = {
        "hide": (hide, 0.10, 0.12),
        "eyes": (beauty.pictured_material("eyes", beauty.picture(images / "eyes.png"), 0.35, coat=1.0), 0.9, 0.95),
        "claws": (beauty.pictured_material("claws", beauty.picture(images / "claws.png"), 0.60), 0.30, 0.45),
    }
    for name, (material, specular, shininess) in looks.items():
        obj = unwrap.make_mesh(name, skin[f"{name}_v"], skin[f"{name}_f"], target)
        obj.data.uv_layers.new(name="UVMap").uv.foreach_set("vector", skin[f"{name}_uv"].astype(np.float32).ravel())
        material["mujoco_specular"], material["mujoco_shininess"] = specular, shininess
        obj.data.materials.append(material)
        bind(obj, skin[f"{name}_w"], meta["bodies"], armature)
    # A light copy of the hide for the exporter's --fill-weights.
    source = bpy.data.objects["hide"].copy()
    source.data, source.name = source.data.copy(), "reference"
    reference = build_starter.collection("Reference")
    reference.objects.link(source)
    bpy.context.view_layer.objects.active = source
    source.modifiers.new("Decimate", "DECIMATE").ratio = 0.15
    source.modifiers.move(1, 0)
    bpy.ops.object.modifier_apply(modifier="Decimate")
    source.data.materials.clear()
    source.display_type, source.hide_select, reference.hide_render = "WIRE", True, True
    bpy.context.view_layer.layer_collection.children["Reference"].hide_viewport = True

    build_starter.animate(meta, rig, armature)
    beauty.daylight()
    beauty.ground()
    anchor = beauty.follow(armature, "pelvis")
    for name, view in CAMERAS.items():
        beauty.add_camera(name, anchor)
        beauty.aim(*view)
    # The set is there for renders. Hide it while working on the animal.
    bpy.context.view_layer.layer_collection.children["Stage"].hide_viewport = True
    bpy.context.scene.render.filepath = "//render/"
    bpy.context.view_layer.objects.active = armature  # So that the Action Editor shows its animations.
    armature.select_set(True)
    bpy.context.scene.view_layers[0].update()
    bpy.ops.wm.save_as_mainfile(filepath=str((out / "animal.blend").resolve()), compress=True)


if __name__ == "__main__":
    stage, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(exist_ok=True)
    start = time.time()
    if stage == "form":
        make_form(out)
    elif stage == "skin":
        make_skin(out, int(sys.argv[3]) if len(sys.argv) > 3 else TEXTURE)
    elif stage == "rig":
        skeleton.write_rig(out)
    elif stage == "blend":
        make_blend(out, HERE.parents[1] / "tools")
    else:
        make_model(out, Path(sys.argv[3]))
    print(f"{stage}: {time.time() - start:.0f} s")
