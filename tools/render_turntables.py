"""Render the rotating specimen plates used on the Animals pages.

Run python -m tools.render_turntables from the repository root, with the repository's
MuJoCo dependencies and FFmpeg with libx264. The images and videos go into the website
checkout named by --site. The adult Triceratops retains its original public media name.
"""

import argparse
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from PIL import Image

from environments.shared.paths import REPOSITORY_ROOT as ROOT
from environments.shared.review_media import add_site_option, keep_ramps, site_checkout

WIDTH, HEIGHT = 800, 450
FPS, SECONDS = 24, 30
# The sRGB light and dark specimen panels in the site stylesheet.
LIGHT, DARK = (243, 243, 235), (34, 46, 39)
# Elevated three-quarter views keep the fins and the fan of arms visible on small cards.
CEPHALOPOD_VIEWS = {
    "nanaimoteuthis_haggarti-anatomical": (248, -29),
    "keuppia_levante-robot": (113, -32),
}
# The suckers and arm tips of the one animal and the feathers of the other are finer than a pixel. Each frame is
# rendered at twice its size and averaged, so that they do not flicker as the animal turns.
OVERSAMPLE = {"nanaimoteuthis_haggarti-anatomical": 2, "velociraptor_mongoliensis-anatomical": 2}


def subjects(triceratops_xml):
    for path in sorted((ROOT / "environments").glob("*/*/assets/*.xml")):
        species = path.parents[2].name
        version = path.parents[1].name
        if path.stem == f"{species}_{version}":
            if species == "triceratops_horridus" and version == "anatomical":
                yield "triceratops-anatomical", triceratops_xml or path
            else:
                yield f"{species}-{version}", path
    yield "stegosaurus_stenops-anatomical", ROOT / "examples/stegosaurus_stenops/model.xml"
    for name in CEPHALOPOD_VIEWS:
        yield name, ROOT / "examples" / name.rsplit("-", 1)[0] / "model.xml"


def studio(model):
    options = mujoco.MjvOption()
    options.sitegroup[:] = 0
    options.tendongroup[:] = 0
    # Keep the animal's visible surfaces: hide the floor (the world body's geoms) in group 5. The default
    # options already hide geom groups 3-5, where the models keep their collision proxies.
    for i, body in enumerate(model.geom_bodyid):
        if body == 0:
            model.geom_group[i] = 5

    model.vis.global_.offwidth = WIDTH
    model.vis.global_.offheight = HEIGHT
    model.vis.global_.fovy = 19
    model.vis.quality.offsamples = 4
    model.vis.headlight.ambient[:] = 0.50
    model.vis.headlight.diffuse[:] = 0.52
    model.vis.headlight.specular[:] = 0.08
    return options


def set_background(model, color):
    for tex in np.flatnonzero(model.tex_type == mujoco.mjtTexture.mjTEXTURE_SKYBOX):
        count = model.tex_width[tex] * model.tex_height[tex]
        address = model.tex_adr[tex]
        channels = model.tex_nchannel[tex]
        model.tex_data[address : address + count * channels].reshape(count, channels)[:, :3] = color


def orbit_camera(model, data, scene, options, elevation, fit_full_orbit=False):
    # Use the world-space bounds of both rigid geometry and deformed skins.
    corners = []
    for i, group in enumerate(model.geom_group):
        if not options.geomgroup[group] or model.geom_rgba[i, 3] == 0:
            continue
        rotation = data.geom_xmat[i].reshape(3, 3)
        center = data.geom_xpos[i] + rotation @ model.geom_aabb[i, :3]
        extent = abs(rotation) @ model.geom_aabb[i, 3:]
        corners.extend([center - extent, center + extent])
    points = np.asarray(corners).reshape(-1, 3)
    if scene.nskin:
        points = np.vstack([points, scene.skinvert.reshape(-1, 3)])
    low, high = points.min(axis=0), points.max(axis=0)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (low + high) / 2
    camera.elevation = elevation
    # Fit the broadside view and the longest diagonal at this camera elevation.
    centered = points - camera.lookat
    radius = np.linalg.norm(centered[:, :2], axis=1)
    slope = np.tan(np.deg2rad(model.vis.global_.fovy / 2))
    elevation = np.deg2rad(abs(camera.elevation))
    half_height = np.max(abs(centered[:, 2]) * np.cos(elevation) + radius * np.sin(elevation))
    camera.distance = max(radius.max() * HEIGHT / WIDTH, half_height) * 1.09 / slope + 0.32 * radius.max()
    if fit_full_orbit:
        # Perspective fit over every possible camera azimuth. A point near the camera
        # projects farther off-centre than the same point viewed from the opposite side.
        z = centered[:, 2]
        cosine, sine = np.cos(elevation), np.sin(elevation)
        vertical = 1.08 / slope
        horizontal = vertical * HEIGHT / WIDTH
        distances = [radius * np.hypot(cosine, horizontal) + z * sine]
        for sign in (-1, 1):
            distances.append(radius * abs(cosine - sign * vertical * sine) + z * (sine + sign * vertical * cosine))
        camera.distance = np.max(distances)
    return camera


def render_orbit(model, data, options, destination, azimuth, elevation, fit_full_orbit, oversample=1):
    """Encode one full turn and return its first frame as rendered, before the averaging."""
    ffmpeg = os.environ.get("FFMPEG", "ffmpeg")
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-g",
        str(FPS // 2),  # Keep drag-to-rotate seeks within half a second of a keyframe.
        "-preset",
        "slow",
        "-crf",
        "24",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "iec61966-2-1",
        "-color_range",
        "tv",
        "-pix_fmt",
        "yuv420p",
        "-bsf:v",
        "h264_metadata=colour_primaries=1:transfer_characteristics=13:matrix_coefficients=1",
        "-movflags",
        "+faststart+write_colr",
        str(destination),
    ]
    with mujoco.Renderer(model, width=oversample * WIDTH, height=oversample * HEIGHT) as renderer:
        renderer.update_scene(data, scene_option=options)
        scene = renderer.scene
        keep_ramps(renderer)
        for flag in ("mjRND_FOG", "mjRND_HAZE", "mjRND_REFLECTION", "mjRND_SHADOW"):
            scene.flags[getattr(mujoco.mjtRndFlag, flag)] = False
        camera = orbit_camera(model, data, scene, options, elevation, fit_full_orbit)
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            with encoder.stdin:
                for frame in range(FPS * SECONDS):
                    camera.azimuth = azimuth + 360 * frame / (FPS * SECONDS)
                    mujoco.mjv_updateCamera(model, data, camera, scene)
                    mujoco.mjv_makeLights(model, data, scene)
                    rgb = renderer.render()
                    if frame == 0:
                        first = rgb.copy()
                    encoder.stdin.write(Image.fromarray(rgb).reduce(oversample).tobytes())
            if encoder.wait():
                raise RuntimeError(f"FFmpeg failed to encode {destination}")

    return first


def transparent_plate(light, dark):
    # The difference between the two backgrounds gives edge coverage at each pixel.
    alpha = np.clip(1 - np.mean((light - dark) / (light[0, 0] - dark[0, 0]), axis=2), 0, 1)[..., None]
    rgb = np.divide(dark - dark[0, 0] * (1 - alpha), alpha, out=np.zeros_like(dark), where=alpha > 0)
    rgba = np.concatenate((rgb, alpha * 255), axis=2).clip(0, 255).round().astype("uint8")
    return Image.fromarray(rgba)


def save_card(plate, size, destination):
    """Fit the visible animal to a transparent card."""
    width, height = size
    specimen = plate.crop(plate.getchannel("A").getbbox())
    scale = min(width * 0.91 / specimen.width, height * 0.88 / specimen.height)
    specimen = specimen.resize(
        (round(specimen.width * scale), round(specimen.height * scale)), Image.Resampling.LANCZOS
    )
    card = Image.new("RGBA", size)
    card.paste(specimen, ((width - specimen.width) // 2, (height - specimen.height) // 2))
    card.save(destination, quality=94, method=6)


def render_wide_card(model, data, options, view, destination):
    """Photograph the opening view at four times the turntable's width for a 1600 x 800 card."""
    size = 4 * WIDTH, 4 * HEIGHT
    model.vis.global_.offwidth, model.vis.global_.offheight = size
    plates = []
    for background in (LIGHT, DARK):
        set_background(model, background)
        with mujoco.Renderer(model, width=size[0], height=size[1]) as renderer:
            keep_ramps(renderer)
            renderer.update_scene(data, scene_option=options)
            for flag in ("mjRND_FOG", "mjRND_HAZE", "mjRND_REFLECTION", "mjRND_SHADOW"):
                renderer.scene.flags[getattr(mujoco.mjtRndFlag, flag)] = False
            camera = orbit_camera(model, data, renderer.scene, options, view[1])
            camera.azimuth = view[0]
            mujoco.mjv_updateCamera(model, data, camera, renderer.scene)
            mujoco.mjv_makeLights(model, data, renderer.scene)
            plates.append(renderer.render().astype(float))
    save_card(transparent_plate(*plates), (1600, 800), destination)


def render_adult_profile(model, data, options, destination):
    """Crop the orthographic profile to the exact silhouette for the metre scale."""
    width, height = 1920, 1000
    model.vis.global_.offwidth, model.vis.global_.offheight = width, height
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation = 90, 0
    camera.distance = 12
    camera.lookat[:] = model.stat.center
    model.vis.global_.orthographic = True
    model.vis.global_.fovy = 5.0  # orthographic vertical span in metres
    plates = []
    for background in (LIGHT, DARK):
        set_background(model, background)
        with mujoco.Renderer(model, width=width, height=height) as renderer:
            renderer.update_scene(data, camera=camera, scene_option=options)
            for flag in ("mjRND_FOG", "mjRND_HAZE", "mjRND_REFLECTION", "mjRND_SHADOW"):
                renderer.scene.flags[getattr(mujoco.mjtRndFlag, flag)] = False
            plates.append(renderer.render().astype(float))
    plate = transparent_plate(*plates)
    bounds = plate.getchannel("A").getbbox()
    if bounds is None or min(bounds[:2]) == 0 or bounds[2] == width or bounds[3] == height:
        raise ValueError("Adult profile exceeds the orthographic frame")
    profile = plate.crop(bounds)
    for pixels, suffix in ((1600, ""), (800, "-800")):
        size = pixels, round(pixels * profile.height / profile.width)
        profile.resize(size, Image.Resampling.LANCZOS).save(
            destination / f"triceratops-adult-profile{suffix}.webp", quality=94, method=6
        )


def render(path, name, site):
    if name == "keuppia_levante-robot":
        # The tabletop experiment has no skybox. Add one to the studio scene so
        # the light/dark plates and their transparent poster share the site palette.
        spec = mujoco.MjSpec.from_file(str(path))
        spec.add_texture(
            type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
            name="studio_sky",
            width=4,
            height=24,
        )
        model = spec.compile()
    else:
        model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    if model.nkey:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    options = studio(model)
    if name in {"triceratops-anatomical", "compsognathus_longipes-robot", "tyrannosaurus_rex-anatomical"}:
        model.vis.headlight.ambient[:] = 0.59
        model.vis.headlight.diffuse[:] = 0.55
    if name == "compsognathus_longipes-robot":
        # Keep the silhouette of the charcoal chassis visible on a dark panel.
        np.maximum(model.mat_rgba[:, :3], 0.17, out=model.mat_rgba[:, :3])
        np.maximum(model.geom_rgba[:, :3], 0.17, out=model.geom_rgba[:, :3])
    # Stage outside the static tree so an interrupted render or concurrent site build
    # preserves published assets and cannot expose intermediate files.
    with TemporaryDirectory(dir=site) as temp:
        stage = Path(temp)
        view = CEPHALOPOD_VIEWS.get(name, (102, -11))
        oversample = OVERSAMPLE.get(name, 1)
        model.vis.global_.offwidth, model.vis.global_.offheight = oversample * WIDTH, oversample * HEIGHT
        plates = []
        for background, suffix in ((LIGHT, ""), (DARK, "-dark")):
            set_background(model, background)
            clip = stage / f"{name}{suffix}.mp4"
            plates.append(render_orbit(model, data, options, clip, *view, name in CEPHALOPOD_VIEWS, oversample))

        poster = transparent_plate(*(plate.astype(float) for plate in plates))
        poster.reduce(oversample).save(stage / f"{name}.webp", quality=92, method=6)
        card_dir = site / "static" / "img" / "animals"
        if name in CEPHALOPOD_VIEWS or name in {"dibothrosuchus_elaphros-anatomical", "triceratops-anatomical"}:
            # Cards also need a static image. Fit the opening view to the card independently
            # of the larger margins that keep all angles of the orbit inside its frame.
            save_card(poster, (WIDTH, HEIGHT), card_dir / f"{name}.webp")
        if name in {"tyrannosaurus_rex-anatomical", "velociraptor_mongoliensis-anatomical"}:
            render_wide_card(model, data, options, view, card_dir / f"{name}.webp")
        if name == "triceratops-anatomical":
            render_adult_profile(model, data, options, card_dir)
        for asset in stage.iterdir():
            asset.replace(site / "static" / "videos" / "turntables" / asset.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--triceratops-xml", type=Path, help="override the checked-in adult reference XML")
    parser.add_argument("names", nargs="*", help="render only the named specimen plates")
    add_site_option(parser)
    args = parser.parse_args()
    site = site_checkout(args.site)
    models = dict(subjects(args.triceratops_xml))
    if unknown := set(args.names) - models.keys():
        parser.error(f"missing source for: {', '.join(sorted(unknown))}")
    (site / "static" / "videos" / "turntables").mkdir(parents=True, exist_ok=True)
    for name in args.names or models:
        print(f"Rendering {name}", flush=True)
        render(models[name], name, site)


if __name__ == "__main__":
    main()
