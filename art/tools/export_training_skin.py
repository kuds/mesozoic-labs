"""Make the training model's skin from the finished adult.

    python export_training_skin.py ADULT.blend TRAINING_MODEL.xml OUTPUT_FOLDER --textures DEMO_SKIN_FOLDER

The training model is the adult at 21% scale with fewer joints and its legs a little further apart, so
the adult's skin is scaled, moved onto the training model's skeleton, bound to its bodies and thinned
out to stay small. It writes hide, claws and eyes as .skn and .png files. Put them in
environments/tyrannosaurus_rex/anatomical/assets/skins/ in mesozoic-labs. There, raise the T. rex's visual_revision
in configs/plant_versions.toml and run these, which record the new skin:

    python -m environments.shared.plant_contract --write
    python -m environments.shared.species_catalog
    python -m environments.shared.harnesses.digest_snapshot --block-optional-backends --write

Needs Python 3.13 with bpy 5.2.6, mujoco 3.10.0, numpy and pillow.
"""

import argparse
import struct
from pathlib import Path

import bpy
import mujoco
import numpy as np
from PIL import Image

SCALE = 0.21
#: Triangles and texture width to keep for each mesh.
KEEP = {"hide": (30_000, 1024), "claws": (5_000, 128), "eyes": (2_400, 128)}
LEG = ("thigh", "tibia", "metatarsus", "toe")


def training_body(bone):
    """The training model has one hinge per toe, at the bend the adult calls the tip."""
    if "_tip_" in bone:
        return bone.replace("_tip_", "_toe_")
    return bone.split("_toe_")[0] + "_metatarsus" if "_toe_" in bone else bone


def read_mesh(source, bodies):
    """Thin out one mesh. Return its vertices, UVs, triangles and body weights, split along UV seams."""
    work = source.copy()
    work.data = source.data.copy()
    bpy.context.scene.collection.objects.link(work)
    for modifier in list(work.modifiers):
        work.modifiers.remove(modifier)
    triangles = sum(len(polygon.vertices) - 2 for polygon in work.data.polygons)
    if KEEP[source.name][0] < triangles:
        thin = work.modifiers.new("thin", "DECIMATE")
        thin.ratio = KEEP[source.name][0] / triangles
        thin.use_collapse_triangulate = True
        if source.name == "hide":
            # Keep the edges of the UV charts. Where they move, one chart's colors stretch over the next.
            spots = {}
            for loop, spot in zip(work.data.loops, work.data.uv_layers[0].uv):
                spots.setdefault(loop.vertex_index, set()).add(tuple(round(x, 6) for x in spot.vector))
            seam = work.vertex_groups.new(name="seam")
            seam.add([vertex for vertex, found in spots.items() if len(found) > 1], 1, "REPLACE")
            thin.vertex_group, thin.invert_vertex_group = seam.name, True
    mesh = work.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    mesh.calc_loop_triangles()

    def read(items, name, width, kind):
        values = np.empty(len(items) * width, kind)
        items.foreach_get(name, values)
        return values.reshape(-1, width)

    corners = read(mesh.loops, "vertex_index", 1, np.int32)[:, 0]
    uv = read(mesh.uv_layers[0].uv, "vector", 2, np.float32)
    weights = np.zeros((len(mesh.vertices), len(bodies)), np.float32)
    column = {group.index: bodies.index(training_body(group.name)) for group in source.vertex_groups}
    for vertex in mesh.vertices:
        for group in vertex.groups:
            if group.group in column:
                weights[vertex.index, column[group.group]] += group.weight
    weights[weights < 0.004] = 0
    weights /= weights.sum(1, keepdims=True)
    # MuJoCo wants one UV per vertex, so a vertex on a seam becomes several.
    keys = np.column_stack([corners, np.rint(uv * 1e6)]).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    faces = inverse.reshape(-1)[read(mesh.loop_triangles, "loops", 3, np.int32)]
    faces = faces[(np.diff(np.sort(faces, 1), axis=1) > 0).all(1)]
    kept = corners[first]
    return read(mesh.vertices, "co", 3, np.float32)[kept], uv[first], faces, weights[kept]


def write_skin(path, vertices, uv, faces, weights, bodies, data):
    used = np.flatnonzero(weights.any(0))
    with path.open("wb") as out:
        out.write(struct.pack("<4i", len(vertices), len(uv), len(faces), len(used)))
        out.write(vertices.astype("<f4").tobytes())
        out.write(np.column_stack([uv[:, 0], 1 - uv[:, 1]]).astype("<f4").tobytes())
        out.write(faces.astype("<i4").tobytes())
        for body in used:
            bind = data.body(bodies[body])
            vertex = np.flatnonzero(weights[:, body])
            out.write(struct.pack("<40s7fi", bodies[body].encode(), *bind.xpos, *bind.xquat, len(vertex)))
            out.write(vertex.astype("<i4").tobytes())
            out.write(weights[vertex, body].astype("<f4").tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("adult", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--textures", type=Path, required=True, help="Folder with the adult's exported PNG files")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(args.model))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    bodies = [model.body(i).name for i in range(1, model.nbody)]
    bpy.ops.wm.open_mainfile(filepath=str(args.adult.resolve()))
    args.output.mkdir(parents=True, exist_ok=True)

    # How far out the model's legs slope from the hips down, compared with the adult's.
    hip, ankle = data.body("l_thigh").xpos, data.body("l_metatarsus").xpos
    adult_ankle = bpy.data.objects["rig"].data.bones["l_metatarsus"].head_local
    slope = (ankle[1] - SCALE * adult_ankle.y) / (hip[2] - ankle[2])
    print(f"The legs slope out by {np.degrees(np.arctan(slope)):.2f} degrees")

    for source in [thing for thing in bpy.data.collections["Skin"].all_objects if thing.type == "MESH"]:
        vertices, uv, faces, weights = read_mesh(source, bodies)
        vertices = vertices * SCALE
        for side, sign in (("l", 1), ("r", -1)):
            leg = weights[:, [name.startswith(tuple(f"{side}_{part}" for part in LEG)) for name in bodies]].sum(1)
            vertices[:, 1] += sign * slope * leg * (hip[2] - vertices[:, 2])
        write_skin(args.output / f"{source.name}.skn", vertices, uv, faces, weights, bodies, data)
        width = KEEP[source.name][1]
        with Image.open(args.textures / f"{source.name}.png") as picture:
            small = picture.convert("RGB").resize((width, width), Image.Resampling.LANCZOS)
        small.save(args.output / f"{source.name}.png", optimize=True)
        print(source.name, len(vertices), "vertices,", len(faces), "triangles")


if __name__ == "__main__":
    main()
