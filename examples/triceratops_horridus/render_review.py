"""Render the adult reconstruction at matched poses and replay the measured walk.

Generate the NPZ with check_anatomy --hold 3 --cycles 6 --trace. Both models
receive the same saved qpos when the observations and lighting are compared.
"""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from PIL import Image

from environments.shared.paths import REPOSITORY_ROOT
from environments.shared.review_media import HEIGHT, WIDTH, plate, write_replay
from environments.shared.surface_bounds import mesh_points

from .measure_proportions import deformed_skins
from .reference_walk import MODEL_PATH, PERIOD

BASE = "d847cc7db17234e500332bc185d0a16b8f9de603"
FIGURES = MODEL_PATH.parent / "data"
VIDEO = REPOSITORY_ROOT / "website/static/videos/triceratops_horridus_anatomical_reference_walk.mp4"
VIEWS = {"Side": (90, 0, 10.95), "Front": (180, -2, 11.9), "Three-quarter": (122, -11, 11.7)}


def studio(model):
    model.vis.global_.offwidth = WIDTH
    model.vis.global_.offheight = HEIGHT
    model.vis.global_.fovy = 22
    model.vis.headlight.ambient[:] = 0.45
    model.vis.headlight.diffuse[:] = 0.55
    model.vis.headlight.specular[:] = 0.08
    for tex in np.flatnonzero(model.tex_type == mujoco.mjtTexture.mjTEXTURE_SKYBOX):
        count = model.tex_width[tex] * model.tex_height[tex]
        start = model.tex_adr[tex]
        channels = model.tex_nchannel[tex]
        model.tex_data[start : start + count * channels].reshape(count, channels)[:, :3] = [233, 236, 231]
    options = mujoco.MjvOption()
    options.sitegroup[:] = 0
    return options


def pose(model, data, qpos):
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)


def frame(renderer, data, options, view, shadows, target=None, floor_ticks=False):
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = view
    camera.lookat[:] = [data.qpos[0] - 0.45, data.qpos[1], 1.50] if target is None else target
    renderer.update_scene(data, camera=camera, scene_option=options)
    scene = renderer.scene
    for flag in ("mjRND_REFLECTION", "mjRND_HAZE", "mjRND_FOG"):
        scene.flags[getattr(mujoco.mjtRndFlag, flag)] = False
    scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = shadows
    if shadows:
        # Track the directional light's shadow map along the course. The sun angle stays fixed.
        for light in scene.lights[: scene.nlight]:
            if light.castshadow and light.type == mujoco.mjtLightType.mjLIGHT_DIRECTIONAL:
                light.pos[:2] += data.qpos[:2]
    if floor_ticks:
        # The 1 m marks are rendered in fixed world coordinates. They have no collision geoms.
        for x in range(int(np.floor(data.qpos[0])) - 6, int(np.ceil(data.qpos[0])) + 7):
            mujoco.mjv_initGeom(
                scene.geoms[scene.ngeom],
                mujoco.mjtGeom.mjGEOM_BOX,
                np.array([0.015, 0.15, 0.002]),
                np.array([x, -1.15, 0.002]),
                np.eye(3).ravel(),
                np.array([0.38, 0.40, 0.36, 1.0]),
            )
            scene.ngeom += 1
    return Image.fromarray(renderer.render())


def review_instants(trace):
    time = trace["time"]
    start = float(trace["walk_start_s"])
    loaded = trace["contacts"][:, trace["feet"].tolist().index("right_fore")]
    changes = np.diff(np.r_[True, loaded, True].astype(int))
    for off, on in zip(np.flatnonzero(changes < 0), np.flatnonzero(changes > 0), strict=True):
        if time[off] >= start + 0.8 + 2 * PERIOD and on < len(time) and time[on] - time[off] >= 0.12:
            return {"standing": np.argmin(abs(time - start / 2)), "mid-stride": (on + off) // 2}
    raise ValueError("Trace needs a complete right forefoot swing after the two warm-up strides")


def tail_root_turn(model, data):
    """Measure the ventral contour on the barrel and tail, excluding limbs."""
    patches = [verts[faces] for name, verts, faces in deformed_skins(model, data) if name == "axial_hide"]
    if not patches:
        for name in ("ribcage_skin", "tail_skin_1", "tail_skin_2", "tail_skin_3"):
            geom = model.geom(name).id
            vertices = mesh_points(model, data, geom)
            mesh = model.geom_dataid[geom]
            start = model.mesh_faceadr[mesh]
            patches.append(vertices[model.mesh_face[start : start + model.mesh_facenum[mesh]]])
    triangles = np.concatenate(patches)
    first = triangles.reshape(-1, 3)
    last = np.roll(triangles, -1, axis=1).reshape(-1, 3)
    heights = []
    for x in data.body("caudals_1").xpos[0] + 0.05 * np.arange(-8, 9):
        crosses = ((first[:, 0] <= x) & (x < last[:, 0])) | ((last[:, 0] <= x) & (x < first[:, 0]))
        a, b = first[crosses], last[crosses]
        fraction = (x - a[:, 0]) / (b[:, 0] - a[:, 0])
        heights.append(np.min(a[:, 2] + fraction * (b[:, 2] - a[:, 2])))
    slopes = np.arctan(np.diff(heights) / 0.05)
    return np.rad2deg(np.abs(np.diff(slopes))).max()


def skin_clearance(model, trace):
    """Track the same axial surface vertices in every saved state."""
    data = mujoco.MjData(model)
    scene = mujoco.MjvScene(model, maxgeom=model.ngeom + model.nskin + 50)
    options, camera = mujoco.MjvOption(), mujoco.MjvCamera()
    skin = model.skin("axial_hide").id
    start, count = scene.skinvertadr[skin], scene.skinvertnum[skin]
    vertices = scene.skinvert.reshape(-1, 3)[start : start + count]

    def update(qpos):
        pose(model, data, qpos)
        mujoco.mjv_updateScene(model, data, options, None, camera, mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)

    update(model.qpos0)
    x = vertices[:, 0]
    tail = x < data.body("caudals_1").xpos[0]
    trunk = ~tail & (x <= data.body("cervicals").xpos[0])
    heights = []
    for qpos in trace["qpos"]:
        update(qpos)
        heights.append((vertices[trunk, 2].min(), vertices[tail, 2].min()))
    for name, values in zip(("belly", "tail"), np.transpose(heights), strict=True):
        index = np.argmin(values)
        print(f"{name} skin min {values[index]:.4f} m at {trace['time'][index]:.2f} s")


def matched_plates(trace, model, output):
    baseline_xml = subprocess.check_output(
        ["git", "-C", str(REPOSITORY_ROOT), "show", f"{BASE}:{MODEL_PATH.relative_to(REPOSITORY_ROOT)}"]
    )
    before = mujoco.MjModel.from_xml_string(baseline_xml.decode())

    def joints(plant):
        return [(plant.joint(i).name, int(plant.jnt_type[i])) for i in range(plant.njnt)]

    if joints(before) != joints(model):
        raise ValueError("Before/after joint layouts differ")
    indices = review_instants(trace)
    details = {
        "Skull and frill": ("standing", (118, -9, 6.0), "skull", (0.12, 0, 0.30)),
        "Flank scales": ("standing", (90, -2, 1.55), "trunk", (-0.24, -0.72, 0.05)),
        "Forefoot": ("standing", (127, -22, 2.30), "right_fore_sole", (0.02, 0, 0.17)),
        "Hindfoot": ("standing", (128, -22, 2.55), "right_hind_sole", (0.03, 0, 0.19)),
        "Tail and rump": ("mid-stride", (89, -5, 6.5), "caudals_1", (-0.75, 0, -0.10)),
        "Shoulder and neck": ("mid-stride", (110, -13, 6.3), "cervicals", (-0.25, -0.18, -0.20)),
    }
    panels = {}
    for revision, plant in enumerate((before, model)):
        data = mujoco.MjData(plant)
        options = studio(plant)
        with mujoco.Renderer(plant, height=HEIGHT, width=WIDTH) as renderer:
            for name, idx in indices.items():
                pose(plant, data, trace["qpos"][idx])
                for view, camera in VIEWS.items():
                    panels[name, view, revision] = frame(renderer, data, options, camera, False)
                angle = tail_root_turn(plant, data)
                print(f"{('before', 'revised')[revision]} {name} tail-root turn {angle:.1f} degrees")
                panels[name, "shadows", revision] = frame(renderer, data, options, VIEWS["Three-quarter"], True)
                for detail, (instant, camera, landmark, offset) in details.items():
                    if instant == name:
                        xyz = data.site(landmark).xpos if landmark.endswith("_sole") else data.body(landmark).xpos
                        panels[detail, revision] = frame(renderer, data, options, camera, False, xyz + offset)

    output.mkdir(exist_ok=True, parents=True)
    columns = [f"Before   {BASE[:7]}", "Revised"]
    for name, idx in indices.items():
        rows = [(view, [panels[name, view, i] for i in range(2)]) for view in VIEWS]
        title = f"Triceratops horridus   /   {name.capitalize()} at {trace['time'][idx]:.2f} s"
        plate(title, columns, rows).save(output / f"matched_{name}.webp", quality=94, method=6)
    rows = [(f"{label}   /   {spec[0]}", [panels[label, i] for i in range(2)]) for label, spec in details.items()]
    plate("Reconstruction details", columns, rows).save(output / "matched_details.webp", quality=94, method=6)
    lighting_rows = [
        (f"{label}   /   {name}", [panels[name, "shadows", i], panels[name, "Three-quarter", i]])
        for name in indices
        for i, label in enumerate(columns)
    ]
    plate("Effect of cast shadows", ["Shadows on", "Shadows off"], lighting_rows).save(
        output / "matched_lighting.webp", quality=94, method=6
    )


def replay(trace, model, destination):
    options = studio(model)
    data = mujoco.MjData(model)
    order = [trace["feet"].tolist().index(leg) for leg in ("left_hind", "left_fore", "right_hind", "right_fore")]
    with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:

        def render_sample(i):
            pose(model, data, trace["qpos"][i])
            return frame(renderer, data, options, VIEWS["Three-quarter"], True, floor_ticks=True)

        write_replay(
            trace["time"],
            trace["contacts"][:, order],
            float(trace["walk_start_s"]),
            render_sample,
            destination,
            "Measured foot contact   ·   normal load > 1% body weight   ·   floor marks 1 m apart",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    with np.load(args.trace) as archive:
        trace = dict(archive)
    skin_clearance(model, trace)
    matched_plates(trace, model, FIGURES)
    with TemporaryDirectory(dir=VIDEO.parent) as temp:
        clip = Path(temp) / VIDEO.name
        replay(trace, model, clip)
        clip.replace(VIDEO)


if __name__ == "__main__":
    main()
