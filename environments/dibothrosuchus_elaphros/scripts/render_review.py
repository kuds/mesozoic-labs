"""Render matched anatomy plates and the measured stand-to-walk replay.

Both revisions use the same recorded joint coordinates. Only the camera follows
the trunk in the replay. The physics run that produced the archive is unedited.
"""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from PIL import Image

from environments.dibothrosuchus_elaphros.scripts.measure_anatomy import section
from environments.shared.paths import REPOSITORY_ROOT
from environments.shared.review_media import HEIGHT, WIDTH, add_site_option, plate, site_checkout, write_replay

SPECIES = Path(__file__).resolve().parents[1]
MODEL = SPECIES / "anatomical/assets/dibothrosuchus_elaphros_anatomical.xml"
BASE = "a9344c940562a17108bf7ddb4d0d84f2b7db32ea"
STEM = "dibothrosuchus_elaphros_anatomical_reference_walk"
VIEWS = {"Side": (90, 0, 1.94), "Front": (180, -2, 1.85), "Three-quarter": (125, -12, 2.0)}


def studio(model):
    """Neutralize background colors and reflections while keeping the animal's materials."""
    model.vis.global_.offwidth = WIDTH
    model.vis.global_.offheight = HEIGHT
    model.vis.global_.fovy = 22
    model.vis.headlight.ambient[:] = 0.42
    model.vis.headlight.diffuse[:] = 0.4
    model.vis.headlight.specular[:] = 0.07
    for tex in range(model.ntex):
        address = model.tex_adr[tex]
        channels = model.tex_nchannel[tex]
        size = model.tex_width[tex] * model.tex_height[tex] * channels
        rgb = model.tex_data[address : address + size].reshape(-1, channels)[:, :3]
        if model.tex_type[tex] == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            rgb[:] = [233, 236, 231]
        elif model.texture(tex).name == "grid":
            light = rgb[:, 0] > np.median(rgb[:, 0])
            rgb[:] = [156, 158, 152]
            rgb[light] = [164, 166, 157]
    options = mujoco.MjvOption()
    options.sitegroup[:] = 0
    return options


def frame(renderer, data, options, view, shadows, lookat=None):
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = view
    camera.lookat[:] = [data.qpos[0] - 0.14, data.qpos[1], 0.21] if lookat is None else lookat
    renderer.update_scene(data, camera=camera, scene_option=options)
    for flag in ("mjRND_REFLECTION", "mjRND_HAZE", "mjRND_FOG"):
        renderer.scene.flags[getattr(mujoco.mjtRndFlag, flag)] = False
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = shadows
    return Image.fromarray(renderer.render())


def pose(model, data, qpos):
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)


def skin_clearance(model, trace):
    """Minimum visible belly and tail heights over every recorded control step."""
    data = mujoco.MjData(model)
    scene = mujoco.MjvScene(model, maxgeom=model.ngeom + model.nskin + 100)
    options, camera = mujoco.MjvOption(), mujoco.MjvCamera()
    skin = model.skin("axial_hide").id
    start = scene.skinvertadr[skin]
    vertices = scene.skinvert.reshape(-1, 3)[start : start + scene.skinvertnum[skin]]

    def update(qpos):
        pose(model, data, qpos)
        mujoco.mjv_updateScene(model, data, options, None, camera, mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)

    update(model.key("home").qpos)
    x = vertices[:, 0]
    tail = x < data.body("tail_1").xpos[0]
    trunk = ~tail & (x <= data.body("neck").xpos[0])
    heights = []
    for qpos in trace["qpos"]:
        update(qpos)
        heights.append((vertices[trunk, 2].min(), vertices[tail, 2].min()))
    for name, column in zip(("belly", "tail"), np.transpose(heights), strict=True):
        index = np.argmin(column)
        print(f"{name} skin minimum {column[index]:.4f} m at {trace['time'][index]:.2f} s")


def neck_corner(model, data, scene):
    """Largest change of dorsal tangent across adjacent 10 mm neck-base chords."""
    planes = data.qpos[0] + np.arange(150, 291, 10) / 1000
    heights = np.full(len(planes), -np.inf)
    for skin in range(model.nskin):
        if model.skin(skin).name not in {"trunk_skin", "neck_skin", "axial_hide"}:
            continue
        start, count = scene.skinvertadr[skin], scene.skinvertnum[skin]
        points = scene.skinvert.reshape(-1, 3)[start : start + count]
        lo, hi = points[:, 0].min(), points[:, 0].max()
        for i, x in enumerate(planes):
            if lo < x < hi:
                heights[i] = max(heights[i], section(model, skin, points, x)[:, 2].max())
    if not np.all(np.isfinite(heights)):
        raise ValueError("Neck profile does not span all sampling planes")
    slopes = np.arctan(np.diff(heights) / np.diff(planes))
    return np.rad2deg(abs(np.diff(slopes))).max()


def review_plates(trace, model, out):
    original = subprocess.check_output(
        ["git", "-C", str(REPOSITORY_ROOT), "show", f"{BASE}:{MODEL.relative_to(REPOSITORY_ROOT)}"]
    )
    before = mujoco.MjModel.from_xml_string(original.decode())

    def joints(m):
        return [(m.joint(i).name, int(m.jnt_type[i])) for i in range(m.njnt)]

    if joints(before) != joints(model):
        raise ValueError("The baseline joint ordering differs from the replay")
    time, walk_start = trace["time"], float(trace["walk_start_s"])
    loaded = trace["contacts"][:, trace["feet"].tolist().index("LF")].astype(bool)
    swings = np.flatnonzero(loaded[:-1] & ~loaded[1:] & (time[:-1] > walk_start + 2)) + 1
    start = swings[0]
    landing = start + np.flatnonzero(loaded[start:])[0]
    instants = {"standing": np.searchsorted(time, walk_start / 2), "mid-stride": (start + landing) // 2}
    closeups = {
        "Skull and nape": ((101, -10, 0.35), "skull", (0.055, 0, 0.015)),
        "Cervical and dorsal armor": ((95, -52, 0.85), "torso", (0.052, 0, 0.040)),
        "Forefoot": ((130, -26, 0.21), "fr_foot", (0.014, 0, 0.008)),
        "Hindfoot": ((120, -26, 0.24), "rr_foot", (0.016, 0, 0.009)),
    }
    views = {}
    for rev, plant in enumerate([before, model]):
        data = mujoco.MjData(plant)
        options = studio(plant)
        with mujoco.Renderer(plant, height=HEIGHT, width=WIDTH) as renderer:
            for name, idx in instants.items():
                pose(plant, data, trace["qpos"][idx])
                for view in VIEWS:
                    views[name, view, rev] = frame(renderer, data, options, VIEWS[view], shadows=False)
                angle = neck_corner(plant, data, renderer.scene)
                print(f"{[BASE[:7], 'revised'][rev]} {name} neck-base turn {angle:.1f} deg")
                if name == "standing":
                    for detail, (camera, body, offset) in closeups.items():
                        target = data.body(body).xpos + offset
                        views[detail, rev] = frame(renderer, data, options, camera, False, target)
                    views["shadows", rev] = frame(renderer, data, options, VIEWS["Three-quarter"], shadows=True)
    for name, idx in instants.items():
        title = f"Dibothrosuchus elaphros   /   {name.capitalize()} at {time[idx]:.2f} s"
        rows = [(view, [views[name, view, rev] for rev in range(2)]) for view in VIEWS]
        sheet = plate(title, [f"Before   {BASE[:7]}", "Revised"], rows)
        sheet.save(out / f"matched_{name}.webp", quality=94, method=6)
    detail_rows = [(name, [views[name, rev] for rev in range(2)]) for name in closeups]
    plate("Standing reconstruction details", [f"Before   {BASE[:7]}", "Revised"], detail_rows).save(
        out / "matched_details.webp", quality=94, method=6
    )
    rows = [
        (name, [views["shadows", rev], views["standing", "Three-quarter", rev]])
        for rev, name in enumerate((f"Before   {BASE[:7]}", "Revised"))
    ]
    plate("Standing surface and silhouette", ["Cast shadows on", "Cast shadows off"], rows).save(
        out / "matched_lighting.webp", quality=94, method=6
    )


def replay(trace, model, destination, poster):
    options = studio(model)
    data = mujoco.MjData(model)
    order = [trace["feet"].tolist().index(limb) for limb in ("LH", "LF", "RH", "RF")]
    with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:

        def render_sample(index):
            pose(model, data, trace["qpos"][index])
            return frame(renderer, data, options, VIEWS["Three-quarter"], shadows=True)

        write_replay(
            trace["time"],
            trace["contacts"][:, order],
            float(trace["walk_start_s"]),
            render_sample,
            destination,
            "Measured foot contact   ·   mean normal load > 1% of body weight",
            poster,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="Measured replay NPZ")
    add_site_option(parser)
    args = parser.parse_args()
    videos = site_checkout(args.site) / "static/videos"
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    with np.load(args.trace) as archive:
        trace = dict(archive)
    skin_clearance(model, trace)
    review_plates(trace, model, SPECIES / "data")
    with TemporaryDirectory(dir=videos) as tmp:
        clip, poster = Path(tmp) / f"{STEM}.mp4", Path(tmp) / f"{STEM}.jpg"
        replay(trace, model, clip, poster)
        clip.replace(videos / clip.name)
        poster.replace(videos.parent / "img/posters" / poster.name)


if __name__ == "__main__":
    main()
