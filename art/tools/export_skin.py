"""Export the meshes in the "Skin" collection as a MuJoCo skin pack.

In Blender, open this file in the Scripting workspace and press Run. It writes a "demo_skin" folder
beside the .blend. From a terminal:

    blender tyrannosaurus_rex/tyrannosaurus_rex.blend --background --python-exit-code 1 \
        --python tools/export_skin.py

Every mesh becomes one skin, exported as it looks in the viewport in its rest pose. Sculpting tools
that rebuild a mesh can drop its bone weights. --fill-weights copies the missing ones from the
nearest point on the original skin, as does setting FILL_WEIGHTS below.
"""

import argparse
import json
import struct
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.interpolate import poly_3d_calc

SCHEMA = "mesozoic.demo-skin/v1"
MANIFEST = "skin.json"
FILL_WEIGHTS = False
MIN_WEIGHT = 1e-3
MUJOCO_IMAGE = "MuJoCo"
DEFAULT_SPECULAR, DEFAULT_SHININESS = 0.05, 0.25
#: Object types that show geometry in Blender but have no mesh to export.
SHAPES = {"CURVE", "CURVES", "FONT", "META", "POINTCLOUD", "SURFACE", "VOLUME"}


class ExportError(Exception):
    """A problem in the .blend that the message explains how to fix."""


def find_rig():
    rigs = [o for o in bpy.context.scene.objects if o.type == "ARMATURE" and "species" in o]
    if not rigs:
        raise ExportError("The rig from the starter file is gone")
    if len(rigs) > 1:
        names = ", ".join(rig.name for rig in rigs)
        raise ExportError(
            f"Found {len(rigs)} rigs: {names}. Appending a mesh brings its old rig along. In the Outliner, right-click "
            "the old rig, choose ID Data > Remap Users and pick the new one. The old rig then disappears."
        )
    rig = rigs[0]
    bodies = json.loads(rig["bodies"])
    if missing := [name for name in bodies if name not in rig.data.bones]:
        raise ExportError(f"Bones deleted or renamed: {', '.join(missing)}. Undo that: the skeleton must match MuJoCo.")
    for name in bodies:
        if (rig.data.bones[name].head_local - Vector(rig.data.bones[name]["mujoco_pos"])).length > 1e-4:
            raise ExportError(f"Bone {name} was moved in Edit Mode. Undo that: the skeleton must match MuJoCo.")
    return rig, {name: column for column, name in enumerate(bodies)}


def find_meshes():
    skin = bpy.data.collections.get("Skin")
    objects = sorted(skin.all_objects, key=lambda o: o.name) if skin else []
    meshes = [o for o in objects if o.type == "MESH"]
    if not meshes:
        raise ExportError('Put the finished meshes in a collection named "Skin"')
    if hidden := [o.name for o in meshes if not o.visible_get()]:
        raise ExportError(f"Hidden: {', '.join(hidden)}. Show each mesh, or move it out of the Skin collection.")
    if shapes := [o.name for o in objects if o.type in SHAPES]:
        raise ExportError(
            f"Not a mesh: {', '.join(shapes)}. Use Object > Convert > Mesh, or move it out of the Skin collection."
        )
    if len({o.name.casefold() for o in meshes}) < len(meshes):
        raise ExportError("Two meshes have the same name apart from capital letters. Rename one.")
    for obj in meshes:
        if bpy.path.clean_name(obj.name) != obj.name:
            raise ExportError(f"Rename {obj.name!r}: its name becomes a file name, so use letters, digits, - and _")
    return meshes


def group_weights(obj, mesh, bones):
    """Vertex-by-bone weights. Groups that name no bone, such as sculpting masks, are ignored.

    For an evaluated mesh pass its evaluated object: modifiers can reorder the groups.
    """
    columns = {g.index: bones[g.name] for g in obj.vertex_groups if g.name in bones}
    weights = np.zeros((len(mesh.vertices), len(bones)), dtype=np.float32)
    for vertex in mesh.vertices:
        for group in vertex.groups:
            if group.group in columns:
                weights[vertex.index, columns[group.group]] += group.weight
    return weights


def reference_weights(points, bones):
    """The original skin's weights at the nearest place to each point."""
    original = bpy.data.objects.get("reference")
    if original is None:
        raise ExportError('The "reference" mesh is gone, so there is nothing to copy weights from')
    mesh = original.data
    source = group_weights(original, mesh, bones)
    corners = [v.co for v in mesh.vertices]
    triangles = [tuple(p.vertices) for p in mesh.polygons]
    tree = BVHTree.FromPolygons(corners, triangles)
    weights = np.empty((len(points), len(bones)), dtype=np.float32)
    for index, point in enumerate(points):
        location, _, triangle, _ = tree.find_nearest(Vector(point))
        ids = triangles[triangle]
        weights[index] = np.array(poly_3d_calc([corners[i] for i in ids], location)) @ source[list(ids)]
    return weights


def lost_bones(meshes, bones):
    """Bones that move the original skin, but have no vertex group on any mesh."""
    original = bpy.data.objects.get("reference")
    if original is None:
        return []
    moved = group_weights(original, original.data, bones).max(axis=0) > 0.5
    kept = {group.name for obj in meshes for group in obj.vertex_groups}
    return [name for name, column in bones.items() if moved[column] and name not in kept]


def split_corners(mesh, triangles, uv_map):
    """MuJoCo keeps one UV and one normal per vertex, so split vertices at UV seams and sharp edges."""
    corners = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corners)
    normals = np.empty(len(mesh.loops) * 3, dtype=np.float32)
    mesh.corner_normals.foreach_get("vector", normals)
    uv = np.zeros(len(mesh.loops) * 2, dtype=np.float32)
    if uv_map is not None:
        mesh.uv_layers[uv_map].uv.foreach_get("vector", uv)
    uv = uv.reshape(-1, 2)
    keys = np.column_stack([corners, np.rint(uv * 1e6), np.rint(normals.reshape(-1, 3) * 1e3)]).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    return corners[first], uv[first], inverse.reshape(-1)[triangles]


def write_skin(path, points, uv, faces, weights, rig, bones):
    uv = np.column_stack([uv[:, 0], 1 - uv[:, 1]])  # MuJoCo counts V from the top of the image.
    used = [(name, column) for name, column in bones.items() if weights[:, column].any()]
    with path.open("wb") as stream:
        stream.write(struct.pack("<4i", len(points), len(uv), len(faces), len(used)))
        for values, kind in ((points, "<f4"), (uv, "<f4"), (faces, "<i4")):
            stream.write(np.ascontiguousarray(values, dtype=kind).tobytes())
        for name, column in used:
            ids = np.flatnonzero(weights[:, column])
            frame = *rig.data.bones[name]["mujoco_pos"], *rig.data.bones[name]["mujoco_quat"]
            stream.write(struct.pack("<40s7fi", name.encode(), *frame, len(ids)))
            stream.write(ids.astype("<i4").tobytes())
            stream.write(weights[ids, column].astype("<f4").tobytes())


def linear_to_srgb(color):
    color = np.clip(color, 0, 1)
    return np.where(color <= 0.0031308, color * 12.92, 1.055 * color ** (1 / 2.4) - 0.055)


def save_texture(image, path):
    """Write the image's colors as an 8-bit PNG, whatever its original format."""
    if image.source == "TILED":
        raise ExportError(f"Image {image.name} uses UDIM tiles. MuJoCo needs one image per mesh.")
    width, height = image.size
    if not width or not height:
        raise ExportError(f"Image {image.name} has no pixels. Check that its file is not missing.")
    pixels = np.empty(width * height * image.channels, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    pixels = pixels.reshape(-1, image.channels)
    rgba = np.ones((width * height, 4), dtype=np.float32)
    rgba[:, :3] = pixels[:, :3] if image.channels >= 3 else pixels[:, :1]
    # Blender hands out 16-bit and float images in linear color, and 8-bit images as stored.
    space = image.colorspace_settings.name
    if image.is_float or space in ("Linear Rec.709", "Non-Color"):
        rgba[:, :3] = linear_to_srgb(rgba[:, :3])
    elif space != "sRGB":
        raise ExportError(f"Image {image.name} has color space {space}. Set it to sRGB.")
    copy = bpy.data.images.new("export", width, height, alpha=False)
    try:
        copy.pixels.foreach_set(rgba.ravel())
        copy.file_format, copy.filepath_raw = "PNG", str(path)
        copy.save()
    finally:
        bpy.data.images.remove(copy)


def source(socket):
    """The node feeding a socket, looking through reroutes, or None."""
    while socket.is_linked:
        node = socket.links[0].from_node
        if node.type != "REROUTE":
            return node
        socket = node.inputs[0]
    return None


def used_material(evaluated, mesh):
    indices = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("material_index", indices)
    slots = [slot.material for slot in evaluated.material_slots] or [None]
    materials = {slots[min(index, len(slots) - 1)] for index in np.unique(indices)}
    if None in materials:
        raise ExportError(f"{evaluated.name} has faces with no material")
    if len(materials) > 1:
        names = ", ".join(sorted(material.name for material in materials))
        raise ExportError(f"{evaluated.name} uses {len(materials)} materials: {names}. Separate it by material.")
    return materials.pop().original


def read_material(material, mesh):
    """The skin.json entries for a material, its image and the UV map that places the image."""
    output = material.node_tree.get_output_node("ALL")
    shader = source(output.inputs["Surface"]) if output else None
    if shader is None or shader.type != "BSDF_PRINCIPLED":
        raise ExportError(f"Material {material.name} needs a Principled BSDF connected to its Material Output")
    if shader.inputs["Alpha"].is_linked:
        raise ExportError(f"Material {material.name}: MuJoCo has one opacity per mesh. Unlink Alpha and set a number.")
    entry = {
        "rgba": [1.0, 1.0, 1.0, shader.inputs["Alpha"].default_value],
        "specular": float(material.get("mujoco_specular", DEFAULT_SPECULAR)),
        "shininess": float(material.get("mujoco_shininess", DEFAULT_SHININESS)),
    }
    # A material with bump or normal maps can keep a second, baked image for MuJoCo in a node of this name.
    node = material.node_tree.nodes.get(MUJOCO_IMAGE) or source(shader.inputs["Base Color"])
    if node is None:
        entry["rgba"][:3] = linear_to_srgb(np.array(shader.inputs["Base Color"].default_value[:3])).tolist()
        return entry, None, None
    if node.type != "TEX_IMAGE" or node.image is None:
        raise ExportError(
            f"Material {material.name}: MuJoCo needs a plain image in Base Color. Bake this material to an image, or "
            f"bake it to a second image in a node named {MUJOCO_IMAGE}."
        )
    placement = source(node.inputs["Vector"])
    if node.projection != "FLAT" or (placement is not None and placement.type != "UVMAP"):
        raise ExportError(
            f"Material {material.name}: MuJoCo places images by UV map only. Bake this material to an image first."
        )
    uv_map = placement.uv_map if placement else ""
    if not uv_map:
        uv_map = next((layer.name for layer in mesh.uv_layers if layer.active_render), "")
    if uv_map not in mesh.uv_layers:
        raise ExportError(f"Material {material.name} needs a UV map. Unwrap the mesh, or check the map's name.")
    return entry, node.image, uv_map


def export_mesh(obj, rig, bones, lost, depsgraph, output, fill):
    for modifier in obj.modifiers:
        if modifier.type == "ARMATURE" and modifier.object is not rig:
            raise ExportError(f"Set the Object of {obj.name}'s Armature modifier to {rig.name}")
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        if not mesh.polygons:
            raise ExportError(f"{obj.name} has no faces")
        material = used_material(evaluated, mesh)
        entry, image, uv_map = read_material(material, mesh)
        placement = rig.matrix_world.inverted() @ obj.matrix_world
        points = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", points)
        points = points.reshape(-1, 3) @ np.array(placement.to_3x3()).T + np.array(placement.translation)
        weights = group_weights(evaluated, mesh, bones)
        missing = np.flatnonzero(weights.sum(axis=1) < MIN_WEIGHT)
        if lost and len(missing) < len(points):
            # Vertices shared with a neighboring bone still have some weight, so a lost group is easy to miss.
            expected = reference_weights(points, bones)
            if torn := [name for name in lost if expected[:, bones[name]].max() > 0.5]:
                raise ExportError(
                    f"{obj.name} has no vertex group for {', '.join(torn)}. Undo its removal, or delete all bone groups "
                    f"of {obj.name} and use --fill-weights (FILL_WEIGHTS = True)."
                )
        if len(missing):
            if not fill:
                raise ExportError(
                    f"{obj.name} has {len(missing)} of {len(points)} vertices with no bone weights. "
                    "Paint them, or use --fill-weights (FILL_WEIGHTS = True) to copy them from the original skin."
                )
            weights[missing] = reference_weights(points[missing], bones)
        weights /= weights.sum(axis=1, keepdims=True)
        weights[weights < MIN_WEIGHT] = 0
        weights /= weights.sum(axis=1, keepdims=True)
        mesh.calc_loop_triangles()
        triangles = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("loops", triangles)
        corners, uv, faces = split_corners(mesh, triangles.reshape(-1, 3), uv_map)
        if placement.determinant() < 0:
            faces = faces[:, ::-1]
    finally:
        evaluated.to_mesh_clear()
    entry = {"name": obj.name, "file": f"{obj.name}.skn", **entry}
    if image is not None:
        entry["texture"] = f"{obj.name}.png"
        save_texture(image, output / entry["texture"])
    write_skin(output / entry["file"], points[corners], uv, faces, weights[corners], rig, bones)
    print(f"  {obj.name}: {len(corners):,} vertices, {len(faces):,} triangles, {len(missing):,} weights filled")
    return entry


def install(folder, output):
    """Move a finished pack into place, replacing only the files of an earlier export."""
    earlier = set()
    if (manifest := output / MANIFEST).is_file():
        entries = json.loads(manifest.read_text(encoding="utf-8"))["skins"]
        earlier = {MANIFEST, *(entry[key] for entry in entries for key in ("file", "texture") if key in entry)}
    files = sorted(folder.iterdir())
    if foreign := [file.name for file in files if (output / file.name).exists() and file.name not in earlier]:
        raise ExportError(f"{output} already holds {', '.join(foreign)}, not from an export. Choose another folder.")
    output.mkdir(parents=True, exist_ok=True)
    for file in files:
        file.replace(output / file.name)


def export(output, fill=False):
    meshes = find_meshes()
    rig, bones = find_rig()
    for obj in (*meshes, rig):
        if obj.mode not in ("OBJECT", "POSE"):
            raise ExportError(f"{obj.name} is in {obj.mode.title()} Mode. Switch to Object Mode first.")
    output.parent.mkdir(parents=True, exist_ok=True)
    previous = rig.data.pose_position
    rig.data.pose_position = "REST"
    try:
        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        for instance in depsgraph.object_instances:
            if instance.is_instance and instance.parent and instance.parent.original in meshes:
                raise ExportError(
                    f"{instance.parent.name} draws instances, which a mesh export leaves out. Turn on Realize Instances "
                    "in its modifier, or convert them to a mesh."
                )
        with tempfile.TemporaryDirectory(dir=output.parent) as folder:
            lost = lost_bones(meshes, bones)
            entries = [export_mesh(obj, rig, bones, lost, depsgraph, Path(folder), fill) for obj in meshes]
            manifest = {
                "schema": SCHEMA,
                "species": rig["species"],
                "embodiment": rig["embodiment"],
                "skins": entries,
            }
            (Path(folder) / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            install(Path(folder), output)
    finally:
        rig.data.pose_position = previous
        bpy.context.view_layer.update()
    print(f"Wrote {len(entries)} skins to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, help='Skin pack folder (default: "demo_skin" beside the .blend)')
    parser.add_argument("--fill-weights", action="store_true", default=FILL_WEIGHTS)
    # Blender passes script arguments after "--". Its Run button passes none.
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    if args.output is None:
        if not bpy.data.filepath:
            raise ExportError("Save the .blend first, or pass --output")
        args.output = Path(bpy.data.filepath).parent / "demo_skin"
    export(args.output.resolve(), args.fill_weights)


if __name__ == "__main__":
    main()
