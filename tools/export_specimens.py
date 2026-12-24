"""Export the catalog's MuJoCo reference poses to metre-scale, Y-up GLBs.

Run python -m tools.export_specimens from the root of a checkout with the two archived
design commits. It needs the turntable script's Python dependencies, trimesh==4.10.0 and
gltfpack 1.3 on PATH. The models and their dimensions go into the website checkout named
by --site.
"""

import argparse
import json
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
import trimesh
from PIL import Image

from environments.shared.paths import REPOSITORY_ROOT as ROOT
from environments.shared.review_media import add_site_option, site_checkout
from tools.render_turntables import studio, subjects

ARCHIVED = {
    "triceratops-concept": "84a13e1e7729ff4e92f1376db6464975836b3bcc:hardware/triceratops_design_study/models/robot.xml",
    "triceratops-60cm-capsule": (
        "0a4ce5e9c60ccfabbd7f77110082a73e4744b01d:hardware/triceratops_build/sim/generated/trike60_C_closed_capsule.xml"
    ),
}
G = mujoco.mjtGeom
Y_UP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])


def skin_mesh(model, scene, index):
    start, count = scene.skinvertadr[index], scene.skinvertnum[index]
    span = slice(start, start + count)
    first = model.skin_faceadr[index]
    faces = model.skin_face[first : first + model.skin_facenum[index]]
    mesh = trimesh.Trimesh(
        vertices=scene.skinvert.reshape(-1, 3)[span],
        vertex_normals=scene.skinnormal.reshape(-1, 3)[span],
        faces=faces,
        process=False,
    )
    start = model.skin_texcoordadr[index]
    return mesh, model.skin_texcoord[start : start + count] if start >= 0 else None


def rigid_mesh(model, index):
    first = model.mesh_faceadr[index]
    span = slice(first, first + model.mesh_facenum[index])
    # MJCF indexes positions, normals and UVs separately. glTF indexes a complete vertex.
    faces = model.mesh_face[span]
    attrs = [faces, model.mesh_facenormal[span]]
    tex_start = model.mesh_texcoordadr[index]
    if tex_start >= 0:
        attrs.append(model.mesh_facetexcoord[span])
    keys, indices = np.unique(np.stack(attrs, axis=-1).reshape(-1, len(attrs)), axis=0, return_inverse=True)
    mesh = trimesh.Trimesh(
        vertices=model.mesh_vert[model.mesh_vertadr[index] + keys[:, 0]],
        vertex_normals=model.mesh_normal[model.mesh_normaladr[index] + keys[:, 1]],
        faces=indices.reshape(-1, 3),
        process=False,
    )
    return mesh, model.mesh_texcoord[tex_start + keys[:, 2]] if tex_start >= 0 else None


def primitive(geom):
    size = geom.size.astype(float)
    if geom.type in (G.mjGEOM_SPHERE, G.mjGEOM_ELLIPSOID):
        mesh = trimesh.creation.uv_sphere(count=[16, 24])
        mesh.apply_scale(size if geom.type == G.mjGEOM_ELLIPSOID else size[0])
    elif geom.type == G.mjGEOM_CAPSULE:
        mesh = trimesh.creation.capsule(radius=size[0], height=2 * size[2], count=[12, 20])
    elif geom.type == G.mjGEOM_CYLINDER:
        mesh = trimesh.creation.cylinder(radius=size[0], height=2 * size[2], sections=24)
    elif geom.type == G.mjGEOM_BOX:
        mesh = trimesh.creation.box(extents=2 * size)
        mesh.unmerge_vertices()  # Keep mechanical panels flat under directional lighting.
    else:
        raise ValueError(f"Unsupported visible geometry: {geom.type}")
    return mesh, None


def texture(model, tex_id):
    if tex_id < 0 or model.tex_type[tex_id] != mujoco.mjtTexture.mjTEXTURE_2D:
        return None
    start = model.tex_adr[tex_id]
    shape = (model.tex_height[tex_id], model.tex_width[tex_id], model.tex_nchannel[tex_id])
    pixels = model.tex_data[start : start + np.prod(shape)].reshape(shape)
    # MuJoCo uploads row zero at OpenGL v=0. Trimesh converts OpenGL UVs to glTF UVs.
    image = Image.fromarray(pixels[::-1])
    if min(image.size) >= 256 and image.mode == "RGB":
        image.format = "JPEG"
    return image


def export(name, path, temp, packer):
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    if model.nkey:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    scene = mujoco.MjvScene(model, maxgeom=model.ngeom + model.nskin + 100)
    mujoco.mjv_updateScene(model, data, studio(model), None, mujoco.MjvCamera(), mujoco.mjtCatBit.mjCAT_ALL, scene)
    result = trimesh.Scene()
    # Carry source and license information with the downloadable file.
    result.metadata["source"] = ARCHIVED[name] if name in ARCHIVED else path.relative_to(ROOT).as_posix()
    result.metadata["license"] = (ROOT / "LICENSE").read_text()
    if name == "compsognathus_longipes-robot":
        references = path.parents[1] / "references"
        result.metadata["upstreamNotice"] = (references / "NOTICE.md").read_text()
        result.metadata["upstreamLicense"] = (references / "LICENSE_Open_Duck_Mini").read_text()
        result.metadata["modification"] = "Reference pose converted to glTF with tessellated and simplified surfaces."
    get_texture = lru_cache(None)(lambda i: texture(model, i))
    ramp_materials = set()

    for geom in scene.geoms[: scene.ngeom]:
        if geom.rgba[3] <= 0:
            continue
        if geom.objtype == mujoco.mjtObj.mjOBJ_SKIN:
            mesh, uv = skin_mesh(model, scene, geom.objid)
        elif geom.objtype == mujoco.mjtObj.mjOBJ_GEOM:
            if geom.type == G.mjGEOM_MESH:
                mesh, uv = rigid_mesh(model, model.geom_dataid[geom.objid])
            else:
                mesh, uv = primitive(geom)
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = geom.mat, geom.pos
            mesh.apply_transform(pose)
        else:
            continue  # E.g. equality-constraint guide lines on the robots.

        mesh.apply_transform(Y_UP)
        rgba = geom.rgba.copy()
        rgba[:3] = np.where(rgba[:3] <= 0.04045, rgba[:3] / 12.92, ((rgba[:3] + 0.055) / 1.055) ** 2.4)
        image = None
        if geom.matid >= 0 and uv is not None:
            image = get_texture(model.mat_texid[geom.matid, mujoco.mjtTextureRole.mjTEXROLE_RGB])
            uv = uv * model.mat_texrepeat[geom.matid]
        material_name = model.material(geom.matid).name if geom.matid >= 0 else None
        if image is not None and min(image.size) <= 32:
            ramp_materials.add(material_name)
        material = trimesh.visual.material.PBRMaterial(
            name=material_name,
            baseColorFactor=rgba,
            baseColorTexture=image,
            metallicFactor=0.0,
            roughnessFactor=0.78,
            doubleSided=True,
            alphaMode="BLEND" if rgba[3] < 1 else "OPAQUE",
        )
        mesh.visual = trimesh.visual.TextureVisuals(uv=uv if image else None, material=material)
        result.add_geometry(mesh)

    low, high = result.bounds
    dimension = dict(zip(("length", "height", "width"), np.round(high - low, 6).tolist(), strict=True))
    result.apply_translation([-(low[0] + high[0]) / 2, -low[1], -(low[2] + high[2]) / 2])
    raw, packed = temp / "raw.glb", temp / f"{name}.glb"

    def set_ramp_sampling(gltf):
        # Narrow lookup textures encode colors rather than surface detail. Mipmapping them
        # blends unrelated shades according to triangle size, breaking up the dorsal stripes.
        if ramp_materials:
            samplers = gltf.setdefault("samplers", [])
            sampler = len(samplers)
            samplers.append({"minFilter": 9729, "magFilter": 9729})  # GL_LINEAR
            for material in gltf["materials"]:
                lookup = material["pbrMetallicRoughness"].get("baseColorTexture")
                if lookup and material.get("name") in ramp_materials:
                    gltf["textures"][lookup["index"]]["sampler"] = sampler

    raw.write_bytes(
        trimesh.exchange.gltf.export_glb(result, include_normals=True, tree_postprocessor=set_ramp_sampling)
    )
    # Preserve shape within gltfpack's surface error bound while reducing dense CAD and sucker meshes.
    sampling = ["-si", "0.7"]
    if name == "compsognathus_longipes-robot":
        sampling = ["-si", "0.025", "-sp"]
    elif name in {"brachiosaurus_altithorax-anatomical", "velociraptor_mongoliensis-anatomical"}:
        # Keep the Brachiosaurus' sampled withers and neck outline visible in close-up, and the bars of the
        # Velociraptor's wings, which are colored vertex by vertex and smear when vertices are merged.
        sampling = ["-si", "1"]
    elif name.startswith(("keuppia_", "nanaimoteuthis_")):
        sampling = ["-si", "0.56"]
    subprocess.run(
        [packer, "-i", raw, "-o", packed, *sampling, "-se", "0.001", "-vp", "16", "-cc", "-ce", "ext", "-ke"],
        check=True,
    )
    return dimension


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="export only these plate basenames")
    parser.add_argument("--gltfpack", default="gltfpack", help="path to the gltfpack executable")
    add_site_option(parser)
    args = parser.parse_args()
    site = site_checkout(args.site)
    output = site / "static/models"
    dimensions_path = site / "src/data/modelDimensions.generated.json"
    models = dict(subjects(None))
    names = list(dict.fromkeys(args.names)) or sorted(models.keys() | ARCHIVED.keys())
    if unknown := set(names) - models.keys() - ARCHIVED.keys():
        parser.error(f"Unknown specimen(s): {', '.join(sorted(unknown))}")
    output.mkdir(exist_ok=True)
    # Stage outside the static tree so a failed export or concurrent site build
    # cannot expose intermediate meshes.
    with TemporaryDirectory(dir=site) as stage:
        temp = Path(stage)
        updated = {}
        for name in names:
            if name in ARCHIVED:
                path = temp / "archived.xml"
                path.write_bytes(subprocess.check_output(["git", "show", ARCHIVED[name]], cwd=ROOT))
            else:
                path = models[name]
            updated[name] = export(name, path, temp, args.gltfpack)
            print(name, updated[name], flush=True)
        dimensions = json.loads(dimensions_path.read_text()) if args.names and dimensions_path.exists() else {}
        dimensions.update(updated)
        manifest = temp / dimensions_path.name
        manifest.write_text(json.dumps(dimensions, indent=2, sort_keys=True) + "\n")
        for name in names:
            packed = temp / f"{name}.glb"
            packed.replace(output / packed.name)
        manifest.replace(dimensions_path)


if __name__ == "__main__":
    main()
