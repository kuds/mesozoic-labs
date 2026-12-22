"""Build a starter .blend from a rig exported by mesozoic-labs.

    blender --background --factory-startup --python-exit-code 1 --python tools/build_starter.py -- \
        training_model/rig.npz training_model/starter.blend

The file holds the MuJoCo skeleton as an armature, the current skins ready to sculpt, an untouched
reference copy, and an animation that moves every joint through its range. A rig exported with a
recorded motion adds that as a second action. It never overwrites a .blend, which may hold finished
work.
"""

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

FPS = 24
#: Pixels along a texture's side: the hide covers most of the animal.
TEXTURE_SIZE = {"hide": 2048}
DEFAULT_TEXTURE_SIZE = 512
BAKE_MARGIN = 16


def frame_matrix(position, quaternion):
    return Matrix.LocRotScale(Vector(position), Quaternion(quaternion), None)


def collection(name):
    made = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(made)
    return made


def build_armature(meta, rig):
    names, parents = meta["bodies"], meta["parents"]
    heads = [Vector(p) for p in rig["body_pos"]]
    data = bpy.data.armatures.new("rig")
    armature = bpy.data.objects.new("rig", data)
    collection("Rig").objects.link(armature)
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")
    for i, name in enumerate(names):
        bone = data.edit_bones.new(name)
        bone.head = heads[i]
        # Point at the farthest child. An end bone reaches along its own skin instead.
        children = [heads[j] for j, parent in enumerate(parents) if parent == i]
        if not children:
            owned = rig["vertices"][rig["weights"][:, i] > 0.5]
            if len(owned):
                reach = np.linalg.norm(owned - rig["body_pos"][i], axis=1)
                children = [Vector(owned[reach.argmax()].tolist())]
            else:
                children = [heads[i] + (heads[i] - heads[parents[i]]) * 0.6]
        tail = max(children, key=lambda point: (point - heads[i]).length)
        bone.tail = tail if (tail - heads[i]).length > 0.01 else heads[i] + Vector((0, 0, 0.05))
        if parents[i] >= 0:
            bone.parent = data.edit_bones[names[parents[i]]]
    bpy.ops.object.mode_set(mode="OBJECT")
    # export_skin.py binds to these exact MuJoCo body frames, whichever way the bones are drawn.
    for i, name in enumerate(names):
        data.bones[name]["mujoco_pos"] = rig["body_pos"][i].tolist()
        data.bones[name]["mujoco_quat"] = rig["body_quat"][i].tolist()
    data.display_type = "STICK"
    armature.show_in_front = True
    armature["species"], armature["embodiment"] = meta["species"], meta["embodiment"]
    armature["bodies"] = json.dumps(names)
    return armature


def build_material(entry, pixels):
    material = bpy.data.materials.new(entry["name"])
    material["mujoco_specular"], material["mujoco_shininess"] = entry["specular"], entry["shininess"]
    shader = material.node_tree.nodes["Principled BSDF"]
    shader.inputs["Roughness"].default_value = 1 - entry["shininess"]
    if pixels is None:
        shader.inputs["Base Color"].default_value = (*(srgb_to_linear(c) for c in entry["rgba"][:3]), 1)
        return material
    height, width, _ = pixels.shape
    image = bpy.data.images.new(f"{entry['name']}_color", width, height, alpha=False)
    rgba = np.ones((height, width, 4), dtype=np.float32)
    rgba[:, :, :3] = pixels[::-1] / 255  # Blender stores the bottom row first.
    image.pixels.foreach_set(rgba.ravel())
    image.update()
    image.pack()
    node = material.node_tree.nodes.new("ShaderNodeTexImage")
    node.image, node.location = image, (-320, 280)
    material.node_tree.links.new(node.outputs["Color"], shader.inputs["Base Color"])
    return material


def srgb_to_linear(value):
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def build_mesh(name, rig, faces, bodies, armature, target):
    # MuJoCo splits a vertex on a UV seam. Join the copies, or the surface opens along the seams when it is subdivided.
    _, first, joined = np.unique(rig["vertices"].round(6), axis=0, return_index=True, return_inverse=True)
    used, local = np.unique(first[joined.reshape(-1)[faces]], return_inverse=True)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(rig["vertices"][used].tolist(), [], local.reshape(-1, 3).tolist())
    mesh.shade_smooth()
    uv = rig["texcoords"][faces.ravel()]
    uv[:, 1] = 1 - uv[:, 1]  # MuJoCo counts V from the top of the image.
    mesh.uv_layers.new(name="UVMap").uv.foreach_set("vector", uv.ravel())
    obj = bpy.data.objects.new(name, mesh)
    target.objects.link(obj)
    for j, body in enumerate(bodies):
        weights = rig["weights"][used, j]
        if weights.any():
            group = obj.vertex_groups.new(name=body)
            for vertex in np.flatnonzero(weights):
                group.add([int(vertex)], float(weights[vertex]), "REPLACE")
    obj.parent = armature
    modifier = obj.modifiers.new("Armature", "ARMATURE")
    modifier.object = armature
    return obj


def make_paintable(obj):
    """Unwrap a mesh and bake its colors into an ordinary image.

    The model colors its skin by looking each vertex up in a narrow strip, which cannot be painted.
    """
    material = obj.data.materials[0]
    nodes, links = material.node_tree.nodes, material.node_tree.links
    strip = next((node for node in nodes if node.type == "TEX_IMAGE"), None)
    if strip is None:
        return
    at = np.empty(len(obj.data.loops) * 2, dtype=np.float32)
    obj.data.uv_layers[0].uv.foreach_get("vector", at)
    a, b, c = at.reshape(-1, 3, 2).transpose(1, 0, 2)
    (x, y), (u, w) = (b - a).T, (c - a).T
    if min(strip.image.size) > 16 and np.abs(x * w - y * u).sum() / 2 < 0.9:
        return  # Unwrapped already: each part of the skin has its own part of the image.
    unwrapped = obj.data.uv_layers.new(name="Painted")
    obj.data.uv_layers.active = unwrapped
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(island_margin=0.005, correct_aspect=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    size = TEXTURE_SIZE.get(obj.name, DEFAULT_TEXTURE_SIZE)
    image = bpy.data.images.new(f"{obj.name}_paint", size, size, alpha=False)
    canvas = nodes.new("ShaderNodeTexImage")
    canvas.image, canvas.location = image, strip.location
    nodes.active = canvas
    bpy.ops.object.bake(type="DIFFUSE", pass_filter={"COLOR"}, margin=BAKE_MARGIN, margin_type="EXTEND")
    image.pack()
    obj.data.uv_layers.remove(obj.data.uv_layers["UVMap"])
    obj.data.uv_layers["Painted"].name = "UVMap"
    links.new(canvas.outputs["Color"], nodes["Principled BSDF"].inputs["Base Color"])
    bpy.data.images.remove(strip.image)
    nodes.remove(strip)


def key_poses(name, meta, rig, armature, positions, rotations):
    """Key the world pose of every body, one row per frame, as a new action."""
    names, parents = meta["bodies"], meta["parents"]
    undo_rest = [frame_matrix(p, q).inverted() for p, q in zip(rig["body_pos"], rig["body_quat"])]
    local = [armature.data.bones[body].matrix_local.copy() for body in names]
    armature.animation_data_create().action = None
    previous = {}
    for frame, (at, turned) in enumerate(zip(positions, rotations), start=1):
        moves = [frame_matrix(p, q) @ u for p, q, u in zip(at, turned, undo_rest)]
        for i, body in enumerate(names):
            base = moves[parents[i]] @ local[i] if parents[i] >= 0 else local[i]
            bone = armature.pose.bones[body]
            bone.rotation_mode = "QUATERNION"
            location, rotation, _ = (base.inverted() @ moves[i] @ local[i]).decompose()
            if body in previous:
                rotation.make_compatible(previous[body])
            previous[body] = rotation
            bone.location, bone.rotation_quaternion = location, rotation
            bone.keyframe_insert("location", frame=frame)
            bone.keyframe_insert("rotation_quaternion", frame=frame)
    action = armature.animation_data.action
    action.name, action.use_fake_user = name, True  # Keep it in the file while another action plays.
    action.use_frame_range, action.frame_start, action.frame_end = True, 1, len(positions)
    return action


def animate(meta, rig, armature):
    """Add the recorded motion, if the rig has one, and the clip that shows how the skin deforms."""
    scene = bpy.context.scene
    if "motion_pos" in rig:
        key_poses("recorded_motion", meta, rig, armature, rig["motion_pos"], rig["motion_quat"])
    key_poses("range_of_motion", meta, rig, armature, rig["clip_pos"], rig["clip_quat"])
    for i, joint in enumerate(meta["clip_joints"]):
        scene.timeline_markers.new(joint, frame=1 + i * meta["clip_frames_per_joint"])
    scene.render.fps = FPS
    scene.frame_start, scene.frame_end = 1, len(rig["clip_pos"])
    scene.frame_set(1)


def build(source, output):
    if output.exists():
        raise FileExistsError(f"{output} already exists. Choose another name, so no sculpting is lost.")
    with np.load(source) as archive:
        rig = {name: archive[name] for name in archive.files}
    meta = json.loads(str(rig["meta"]))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.view_settings.view_transform = "Standard"
    # Bake plain color by default. Baked light leaves dark lines at UV seams and where the limbs meet the body.
    scene.render.engine, scene.cycles.samples, scene.cycles.bake_type = "CYCLES", 16, "DIFFUSE"
    scene.render.bake.use_pass_direct = scene.render.bake.use_pass_indirect = False
    scene.render.bake.margin, scene.render.bake.margin_type = BAKE_MARGIN, "EXTEND"
    scene.world = bpy.data.worlds.new("World")
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
    armature = build_armature(meta, rig)
    skin, reference = collection("Skin"), collection("Reference")
    for i, entry in enumerate(meta["materials"]):
        mesh = build_mesh(entry["name"], rig, rig["faces"][rig["face_materials"] == i], meta["bodies"], armature, skin)
        mesh.data.materials.append(build_material(entry, rig.get(f"texture_{i}")))
        make_paintable(mesh)
    original = build_mesh("reference", rig, rig["faces"], meta["bodies"], armature, reference)
    original.display_type = "WIRE"
    original.hide_select = original.hide_render = True
    reference.hide_render = True
    bpy.context.view_layer.layer_collection.children["Reference"].hide_viewport = True
    animate(meta, rig, armature)
    for obj in bpy.context.selected_objects:
        obj.select_set(False)
    bpy.context.view_layer.objects.active = armature  # So that the Action Editor shows its animations.
    armature.select_set(True)
    output.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(output.resolve()), compress=True)
    print(f"Wrote {output}: {len(meta['bodies'])} bones, {len(meta['materials'])} meshes, {scene.frame_end} frames")


if __name__ == "__main__":
    arguments = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    if len(arguments) != 2:
        raise ValueError("Expected two arguments after --: the rig .npz and the .blend to write")
    build(Path(arguments[0]), Path(arguments[1]))
