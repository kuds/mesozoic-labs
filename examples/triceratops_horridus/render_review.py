"""Draw the adult Triceratops beside its previous body, plot its walk and film it.

Run python -m examples.triceratops_horridus.render_review from the repository root, with matplotlib, Pillow and an
FFmpeg build with libx264. Without --only it draws every part.

    anatomy    both bodies from three sides, with the centers of their joints
    plates     both bodies standing, in mid-stride and from close by
    views      the present body alone, with its simplified bones, its head and its feet
    footfalls  touchdowns and ground forces of the level walk
    courses    the trunk's path through two turns, and the touchdowns on the seven mounds
    film       a stand and the walk that follows it, for the website checkout named by --site

The plates and the film show one trial. It is recorded here, or read from a file that check_anatomy --hold 3
--cycles 6 --trace FILE saved.

The previous body and its walking controller come from commit BASE. The two bodies have legs of different lengths, so
one saved pose cannot put the feet of both on the floor. Each body therefore stands and walks in a trial of its own.

An earlier version of this script drew the pictures in data/ for the review of December 10, 2026. They belong to that
review and stay as they are.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import mujoco
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

from environments.shared.paths import REPOSITORY_ROOT
from environments.shared.review_media import (
    FOOT_ROWS,
    HEIGHT,
    WIDTH,
    add_site_option,
    plate,
    site_checkout,
    write_replay,
)
from environments.shared.surface_bounds import mesh_points, transverse_section
from examples.shared.footfalls import swing_events

from .check_anatomy import check_reference_walk, inspect_scene
from .check_terrain import inspect_course
from .check_turns import check_turn, run_turn
from .courses import COURSES, TURN_COURSES, foot_contacts
from .measure_proportions import deformed_skins, measurements
from .reference_walk import CONTROL_DT, FEET, MODEL_PATH, PERIOD

PARTS = ("anatomy", "plates", "views", "footfalls", "courses", "film")
BASE = "5394b8596451a4cbdb9f52b3dd32b40708548e4f"  # the last revision of the adult with physics r1
BODIES = "Previous body, physics r1", "Revised body, physics r2"
FIGURES = REPOSITORY_ROOT / "docs/reviews/triceratops_horridus_2026_12"
EXAMPLE = Path(__file__).parent
VIDEO = "triceratops_horridus_anatomical_reference_walk.mp4"
HOLD_S, CYCLES = 3.0, 6  # of the trial that the plates and the film show

PAPER, INK, MUTED, RULE = "#fbfaf5", "#1b3236", "#4f6b62", "#b5bab4"
SKY, FLOOR = (222, 229, 227), (0.57, 0.59, 0.60)
FORE, HIND = "#146a94", "#b5532c"
LEGS = {
    f"{side}_{leg}": (FORE if leg == "fore" else HIND, [f"{side}_{leg}_{part}" for part in ("upper", "lower", end)])
    for side in ("left", "right")
    for leg, end in (("fore", "manus"), ("hind", "pes"))
}
AXIS = (INK, ["cervicals", "skull"]), (INK, ["caudals_1", "caudals_2", "caudals_3"])


class View(NamedTuple):
    """A camera whose picture spans *span* meters from bottom to top at the distance of its target."""

    azimuth: float
    elevation: float
    target: tuple[float, ...]
    span: float
    fovy: float = 6.0  # seen from far away, so that near and far parts keep nearly one scale

    def around(self, point):
        """The same view with its target measured from *point*."""
        return self._replace(target=tuple(np.add(point, self.target)))

    def camera(self):
        camera = mujoco.MjvCamera()
        camera.azimuth, camera.elevation, camera.lookat[:] = self.azimuth, self.elevation, self.target
        camera.distance = self.span / 2 / np.tan(np.deg2rad(self.fovy / 2))
        return camera


class Studio:
    """One model under review lighting, posed and photographed at any size."""

    def __init__(self, path):
        model = self.model = mujoco.MjModel.from_xml_path(str(path))
        self.data = mujoco.MjData(model)
        model.vis.global_.offwidth, model.vis.global_.offheight = 2100, 1000
        # The light's shadow map covers 5.4 m to each side of its axis. At 4.6 m its edge left dark specks on the floor.
        model.vis.quality.shadowsize = 8192
        model.vis.map.shadowclip = 5.4 / model.stat.extent
        model.vis.headlight.ambient[:] = 0.40
        model.vis.headlight.diffuse[:] = 0.42
        model.vis.headlight.specular[:] = 0.04
        for tex in np.flatnonzero(model.tex_type == mujoco.mjtTexture.mjTEXTURE_SKYBOX):
            start, channels = model.tex_adr[tex], model.tex_nchannel[tex]
            size = model.tex_width[tex] * model.tex_height[tex] * channels
            model.tex_data[start : start + size].reshape(-1, channels)[:, :3] = SKY
        model.mat_rgba[model.material("ground").id, :3] = FLOOR
        self.renderers = {}
        self.pose(model.qpos0)

    def pose(self, qpos):
        self.data.qpos[:] = qpos
        mujoco.mj_forward(self.model, self.data)

    def place(self, landmark):
        """Position of a body, or of the site under a sole."""
        return (self.data.site if landmark.endswith("_sole") else self.data.body)(landmark).xpos

    def render(self, size, view, *, bones=False, shadows=False, ids=False, ticks=False):
        """Draw the hide or the simplified bones at twice the size, in color or as object numbers."""
        if size not in self.renderers:
            self.renderers[size] = mujoco.Renderer(self.model, width=2 * size[0], height=2 * size[1])
        renderer = self.renderers[size]
        options = mujoco.MjvOption()
        options.sitegroup[:] = 0
        if bones:
            options.geomgroup[:], options.skingroup[:] = 0, 0
            options.geomgroup[4] = 1
        if ids:
            renderer.enable_segmentation_rendering()
        else:
            renderer.disable_segmentation_rendering()
        self.model.vis.global_.fovy = view.fovy
        renderer.update_scene(self.data, camera=view.camera(), scene_option=options)
        scene = renderer.scene
        for flag in ("mjRND_REFLECTION", "mjRND_HAZE", "mjRND_FOG"):
            scene.flags[getattr(mujoco.mjtRndFlag, flag)] = False
        scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = shadows
        for light in scene.lights[: scene.nlight]:
            # The shadow map is centered on the light's axis, so the light travels with the animal.
            if light.castshadow:
                light.pos[:2] += self.data.qpos[:2]
        if ticks:
            # Marks 1 m apart that stay in place in the world. They are only drawn and touch nothing.
            for x in range(int(np.floor(self.data.qpos[0])) - 6, int(np.ceil(self.data.qpos[0])) + 7):
                mujoco.mjv_initGeom(
                    scene.geoms[scene.ngeom],
                    mujoco.mjtGeom.mjGEOM_BOX,
                    np.array([0.015, 0.15, 0.002]),
                    np.array([x, -1.15, 0.002]),
                    np.eye(3).ravel(),
                    np.array([0.38, 0.40, 0.36, 1.0]),
                )
                scene.ngeom += 1
        return renderer.render()

    def project(self, size, points):
        """Pixels of world points in the last picture of this size, before it is shrunk."""
        eyes = self.renderers[size].scene.camera
        forward, up = np.array(eyes[0].forward), np.array(eyes[0].up)
        relative = np.atleast_2d(points) - (np.array(eyes[0].pos) + eyes[1].pos) / 2
        scale = 2 * size[1] * eyes[0].frustum_near / (eyes[0].frustum_top - eyes[0].frustum_bottom)
        scale = scale / (relative @ forward)
        return np.column_stack((size[0] + relative @ np.cross(forward, up) * scale, size[1] - relative @ up * scale))

    def photograph(self, size, view, *, bones=0.0, joints=(), heights=()):
        """Light the animal evenly and let it cast its shadow on the floor alone, which keeps its shape readable.

        *bones* is the share of the simplified bones in a blend with the hide. *joints* lists colors with the bodies
        whose joint centers they mark. A line behind the animal shows each of the *heights* in meters.
        """
        ids = self.render(size, view, ids=True)
        floor = (ids[:, :, 0] == self.model.geom("ground").id) & (ids[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM)
        behind = ((ids[:, :, 0] < 0) | floor)[:, :, None]
        shaded = self.render(size, view, shadows=True)
        picture = np.where(behind, shaded, self.render(size, view)).astype(float)
        for height in heights:
            y = round(self.project(size, (0, 0, height))[0, 1])
            line = 0.65 * picture[y - 1 : y + 1] + 0.35 * np.array(ImageColor.getrgb(INK))
            picture[y - 1 : y + 1] = np.where(behind[y - 1 : y + 1], line, picture[y - 1 : y + 1])
        if bones:
            weight = bones * (self.render(size, view, bones=True, ids=True)[:, :, :1] >= 0)
            picture = (1 - weight) * picture + weight * self.render(size, view, bones=True)
        image = Image.fromarray(np.round(picture).astype(np.uint8))
        draw = ImageDraw.Draw(image)
        for color, bodies in joints:
            points = [tuple(point) for point in self.project(size, [self.data.body(body).xpos for body in bodies])]
            draw.line(points, fill=PAPER, width=11, joint="curve")
            draw.line(points, fill=color, width=6, joint="curve")
            for x, y in points:
                draw.ellipse((x - 12, y - 12, x + 12, y + 12), fill=PAPER)
                draw.ellipse((x - 8, y - 8, x + 8, y + 8), fill=color)
        return image.resize(size, Image.Resampling.LANCZOS)

    def close(self):
        for renderer in self.renderers.values():
            renderer.close()


def font(size, bold=False):
    for name in (f"LiberationSans-{'Bold' if bold else 'Regular'}.ttf", f"DejaVuSans{'-Bold' if bold else ''}.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def new_sheet(size, subject):
    sheet = Image.new("RGB", size, PAPER)
    draw = ImageDraw.Draw(sheet)
    draw.text((46, 24), "Triceratops horridus", font=font(47, True), fill=INK)
    draw.text((size[0] - 46, 48), subject, font=font(20), fill=MUTED, anchor="ra")
    draw.line((46, 96, size[0] - 46, 96), fill=RULE)
    return sheet, draw


def panel(sheet, draw, left, top, title, photo, caption=""):
    draw.text((left, top), title, font=font(24, True), fill=INK)
    sheet.paste(photo, (left, top + 36))
    draw.text((left, top + 36 + photo.height + 10), caption, font=font(17), fill=MUTED)


def height_labels(draw, left, floor, scale):
    """Name the lines 1, 2 and 3 m above the *floor* of a picture with *scale* pixels per meter."""
    for height in (1, 2, 3):
        draw.text((left + 8, floor - height * scale - 3), f"{height} m", font=font(15), fill=INK, anchor="ls")


def joint_legend(draw, left, middle):
    for color, words in (
        (HIND, "Hip, knee and ankle"),
        (FORE, "Shoulder, elbow and wrist"),
        (INK, "Neck, skull and tail"),
    ):
        draw.ellipse((left, middle - 7, left + 14, middle + 7), fill=color)
        draw.text((left + 23, middle), words, font=font(18), fill=INK, anchor="lm")
        left += 23 + round(draw.textlength(words, font=font(18))) + 32


def previous_checkout(directory):
    """Write the model, the settings and the scripts of commit BASE into *directory*."""
    archive = directory / "base.tar"
    folders = "configs", "environments", "examples"
    subprocess.run(["git", "-C", str(REPOSITORY_ROOT), "archive", "-o", str(archive), BASE, *folders], check=True)
    with tarfile.open(archive) as files:
        files.extractall(directory / "base", filter="data")
    return directory / "base"


def previous_walk(checkout, destination):
    """Repeat the stand and the walk with the body, the controller and the checks of commit BASE."""
    command = [sys.executable, "-m", "examples.triceratops_horridus.check_anatomy"]
    command += ["--hold", str(HOLD_S), "--cycles", str(CYCLES), "--trace", str(destination)]
    environment = {**os.environ, "PYTHONPATH": str(checkout)}
    subprocess.run(command, cwd=checkout, env=environment, stdout=subprocess.DEVNULL, check=True)


def load(path):
    with np.load(path) as archive:
        return dict(archive)


def bend(data, bodies):
    """Inner angle in degrees between the two long bones of a leg."""
    upper, middle, lower = (data.body(body).xpos for body in bodies)
    a, b = upper - middle, lower - middle
    return np.degrees(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))


def anatomy(paths, destination):
    """Show both bodies in the home pose from three sides at one scale, with the centers of their joints."""
    scale, below, tall = 92, 0.30, 326  # pixels per meter, meters shown below the floor, height of each picture
    span = tall / scale
    level = span / 2 - below
    sheet, draw = new_sheet((1620, 1010), "Adult anatomical model  /  home pose")
    near = [LEGS["right_hind"], LEGS["right_fore"], *AXIS]
    for row, (path, name) in enumerate(zip(paths, BODIES, strict=True)):
        studio, size = Studio(path), measurements(path)
        hip, shoulder = (studio.data.body(f"right_{leg}_upper").xpos[2] for leg in ("hind", "fore"))
        length, frill = size["Body, beak to tail tip (horizontal)"], size["Maximum frill plate width"]
        knee, elbow = (bend(studio.data, LEGS[f"right_{leg}"][1]) for leg in ("hind", "fore"))
        top = 113 + 418 * row
        side = View(90, -1.5, (-0.30, 0, level), span)
        photo = studio.photograph((728, tall), side, joints=near, heights=(1, 2, 3))
        words = f"Hip joint {hip:.2f} m and shoulder joint {shoulder:.2f} m above the floor, {length:.2f} m from beak to tail tip"
        panel(sheet, draw, 46, top, name, photo, words)
        photo = studio.photograph(
            (236, tall), View(180, -1.5, (0, 0, level), span), joints=LEGS.values(), heights=(1, 2, 3)
        )
        panel(sheet, draw, 796, top, "Front", photo, f"Frill {frill:.2f} m wide")
        photo = studio.photograph((520, tall), View(138, -6, (-0.05, 0, level), span), joints=near)
        words = f"Inner angle of the knee {knee:.0f}°, of the elbow {elbow:.0f}°"
        panel(sheet, draw, 1054, top, "Three-quarter", photo, words)
        height_labels(draw, 46, top + 36 + tall - below * scale, scale)
        studio.close()
    joint_legend(draw, 46, 971)
    words = "Dots mark the centers of the joints. All six pictures have the same scale."
    draw.text((1574, 971), words, font=font(18), fill=MUTED, anchor="rm")
    sheet.save(destination, optimize=True)


def review_instants(trace):
    """Pick the middle of the stand and the middle of a right forefoot swing after the two startup strides."""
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
    stations = data.body("caudals_1").xpos[0] + 0.05 * np.arange(-8, 9)
    heights = [transverse_section(triangles, x)[:, :, 2].min() for x in stations]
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
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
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


VIEWS = {
    "Side": View(90, -1.5, (-0.36, 0, 1.55), 3.9),
    "Front": View(180, -1.5, (0, 0, 1.55), 3.9),
    "Three-quarter": View(138, -8, (-0.05, 0, 1.40), 3.9),
}
# Close views: the moment, and the camera with its target measured from a body or the sole of a foot.
DETAILS = {
    "Skull and frill": ("standing", "skull", View(118, -9, (0.35, 0, 0.10), 2.40)),
    "Flank": ("standing", "trunk", View(90, -2, (-0.24, -0.72, 0.05), 0.62)),
    "Right forefoot": ("standing", "right_fore_sole", View(127, -22, (0.02, 0, 0.17), 0.90)),
    "Right hind foot": ("standing", "right_hind_sole", View(128, -22, (0.03, 0, 0.19), 0.95)),
    "Tail and rump": ("mid-stride", "caudals_1", View(90, -5, (-0.75, 0, -0.10), 2.70)),
    "Shoulder and neck": ("mid-stride", "right_fore_upper", View(110, -13, (0.0, 0, 0.10), 2.30)),
}


def plates(paths, traces, output):
    """Pair the two bodies in the stand, in mid-stride and from close by, each in its own trial."""
    panels, times = {}, {}
    for body, path, trace in zip(BODIES, paths, traces, strict=True):
        studio = Studio(path)
        for name, index in review_instants(trace).items():
            studio.pose(trace["qpos"][index])
            times[name, body] = trace["time"][index]
            turn = tail_root_turn(studio.model, studio.data)
            print(f"{body}, {name}: the lower outline turns by {turn:.1f} degrees at the root of the tail")
            for label, view in VIEWS.items():
                panels[label, name, body] = studio.photograph((WIDTH, HEIGHT), view.around((*studio.data.qpos[:2], 0)))
            for label, (instant, landmark, view) in DETAILS.items():
                if instant == name:
                    panels[label, body] = studio.photograph((WIDTH, HEIGHT), view.around(studio.place(landmark)))
        studio.close()
    for name in ("standing", "mid-stride"):
        columns = [f"{body}   /   {times[name, body]:.2f} s" for body in BODIES]
        rows = [(label, [panels[label, name, body] for body in BODIES]) for label in VIEWS]
        sheet = plate(f"Triceratops horridus   /   {name.capitalize()}", columns, rows)
        sheet.save(output / f"matched_{name}.webp", quality=90, method=6)
    rows = [(f"{label}   /   {spec[0]}", [panels[label, body] for body in BODIES]) for label, spec in DETAILS.items()]
    sheet = plate("Triceratops horridus   /   Details, each pair at one scale", BODIES, rows)
    sheet.save(output / "matched_details.webp", quality=90, method=6)


def views(destination):
    """Show the present body from all sides at one scale, with its simplified bones, its head and its feet."""
    studio = Studio(MODEL_PATH)
    wide, narrow, scale, below = (752, 340), (364, 340), 752 / 7.9, 0.35
    span = wide[1] / scale
    level = span / 2 - below
    sheet, draw = new_sheet((1620, 1398), "Adult anatomical model, physics r2  /  home pose")
    side = View(-90, -1.5, (-0.30, 0, level), span)
    panel(sheet, draw, 46, 115, "Left side", studio.photograph(wide, side, heights=(1, 2, 3)))
    joints = [LEGS["left_hind"], LEGS["left_fore"], *AXIS]
    bones = studio.photograph(wide, side, bones=0.75, joints=joints, heights=(1, 2, 3))
    panel(sheet, draw, 822, 115, "Bones and joints", bones)
    for left, title, azimuth in ((46, "Front", 180), (434, "Rear", 0)):
        end = View(azimuth, -1.5, (0, 0, level), span)
        panel(sheet, draw, left, 529, title, studio.photograph(narrow, end, heights=(1, 2, 3)))
    for left, top in ((46, 115), (822, 115), (46, 529), (434, 529)):
        height_labels(draw, left, top + 36 + wide[1] - below * scale, scale)
    # The camera's own light would bleach the floor and the back.
    lamp = studio.model.vis.headlight.diffuse.copy()
    studio.model.vis.headlight.diffuse[:] = 0.1
    above = View(90, -89.9, (-0.30, 0, 1.0), span)
    panel(sheet, draw, 822, 529, "From above", studio.photograph(wide, above))
    studio.model.vis.headlight.diffuse[:] = lamp
    for left, size, title, landmark, view in (
        (46, wide, "Head", "skull", View(122, -7, (0.40, 0, 0.05), 2.10)),
        (822, narrow, "Right forefoot", "right_fore_sole", View(140, -22, (0.04, 0, 0.20), 0.88)),
        (1210, narrow, "Right hind foot", "right_hind_sole", View(140, -22, (0.04, 0, 0.20), 0.88)),
    ):
        panel(sheet, draw, left, 943, title, studio.photograph(size, view.around(studio.place(landmark))))
    joint_legend(draw, 46, 1342)
    for middle, words in (
        (1342, "The colors, the fine shape of the skin and the direction of the brow horns are choices."),
        (1368, "The pose, the tilt of the head and the outline of the body are partly choices."),
    ):
        draw.text((1574, middle), words, font=font(18), fill=MUTED, anchor="rm")
    studio.close()
    sheet.save(destination, quality=90)


class Page:
    """A figure laid out in pixels from its upper left corner."""

    def __init__(self, width, height, title, subtitle):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK})
        self.plt, self.width, self.height = plt, width, height
        self.figure = plt.figure(figsize=(width / 100, height / 100), dpi=100, facecolor=PAPER)
        self.text(115, 84, title, 41, weight="bold")
        self.text(115, 141, subtitle, 23.5, MUTED)
        self.rule(190)

    def text(self, x, y, words, size, color=INK, **options):
        place = x / self.width, 1 - y / self.height
        self.figure.text(*place, words, fontsize=size, color=color, va="center", **options)

    def rule(self, y):
        ends = [115 / self.width, 1 - 71 / self.width], [1 - y / self.height] * 2
        self.figure.add_artist(self.plt.Line2D(*ends, color="#d3e0d8", lw=1.5))

    def axes(self, left, top, width, height):
        box = left / self.width, 1 - (top + height) / self.height, width / self.width, height / self.height
        plot = self.figure.add_axes(box, facecolor=PAPER)
        plot.grid(color="#dde4dd", lw=1)
        plot.set_axisbelow(True)
        plot.tick_params(length=5, color="#d3e0d8", labelcolor=MUTED, labelsize=15)
        for side, spine in plot.spines.items():
            spine.set_visible(side in ("left", "bottom"))
            spine.set_color("#d3e0d8")
        return plot

    def legend(self, y, handles):
        self.figure.legend(
            handles=handles,
            loc="center right",
            bbox_to_anchor=(1 - 71 / self.width, 1 - y / self.height),
            ncols=len(handles),
            frameon=False,
            fontsize=15.5,
            handletextpad=0.6,
        )

    def save(self, destination):
        self.figure.savefig(destination, facecolor=PAPER)
        self.plt.close(self.figure)


STYLES = {"fore": ("Forefoot", FORE, "o"), "hind": ("Hind foot", HIND, "^")}


def mark_touchdowns(plot, soles, landings):
    """Draw every landing of the forefeet and of the hind feet, given as lists of samples in the order of FEET."""
    for leg, (name, color, marker) in STYLES.items():
        places = [soles[steps, i, :2] for i, steps in enumerate(landings) if FEET[i].endswith(leg)]
        plot.scatter(
            *np.concatenate(places).T, s=110, color=color, marker=marker, zorder=3, label=name, edgecolor=PAPER, lw=1.2
        )


def footfalls(temp, destination):
    """Plot where the feet land in the measured level walk and how much of the weight each of them carries."""
    report = inspect_scene(MODEL_PATH, trace_path=temp / "level.npz")["walk"]
    check_reference_walk(report)
    trace = load(temp / "level.npz")
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    contacts, sites = foot_contacts(model), [model.site(f"{foot}_sole").id for foot in FEET]
    shares = trace["loads"] / (-model.opt.gravity[2] * model.body_mass.sum())
    # The report counts whole strides after the two startup strides.
    first = len(trace["time"]) - round(report["duration_s"] / CONTROL_DT) - 1
    times, shares = trace["time"][first:], shares[first:]
    trunk, soles, gaps = [], [], []
    for qpos in trace["qpos"][first:]:
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        trunk.append(data.body("trunk").xpos.copy())
        soles.append(data.site_xpos[sites].copy())
        gaps.append(contacts.measure(model, data).clearance)
    trunk, soles, gaps = map(np.array, (trunk, soles, gaps))
    landings = [swing_events(shares[:, i] > 0.01, gaps[:, i])[0] for i in range(len(FEET))]
    if [len(steps) for steps in landings] != [report["feet"][foot]["complete_swings"] for foot in FEET]:
        raise RuntimeError("The figure and the report count different touchdowns")
    origin = np.array([min(soles[steps[0], i, 0] for i, steps in enumerate(landings)), trunk[:, 1].mean(), 0])
    trunk, soles = trunk - origin, soles - origin

    page = Page(1800, 1346, "Triceratops horridus", "Foot placement and ground force during the scripted level walk")
    page.text(115, 246, "Touchdowns seen from above", 22, weight="bold")
    words = (
        f"All {len(np.concatenate(landings))} touchdowns of twelve strides. The animal walks to the right, so its left feet are "
        "at the top. Both axes share one scale."
    )
    page.text(115, 287, words, 15.5, MUTED)
    track = page.axes(202, 330, 1450, 236)
    # One scale on both axes, so the tracks have their true shape.
    ends = np.array([-0.2, max(soles[steps[-1], i, 0] for i, steps in enumerate(landings)) + 0.2])
    half = (ends[1] - ends[0]) * 236 / 1450 / 2
    track.set(xlim=ends, ylim=(-half, half), yticks=(-0.5, 0, 0.5))
    track.plot(*trunk[:, :2].T, color="#9fb0aa", lw=1.8, zorder=1, label="Path of the trunk")
    mark_touchdowns(track, soles, landings)
    track.set_xlabel("Forward from the first touchdown (m)", fontsize=15)
    track.set_ylabel("Lateral (m)", fontsize=15)
    page.legend(236, track.get_legend_handles_labels()[0])

    page.text(115, 668, "Vertical ground force", 22, weight="bold")
    words = (
        "Share of the body weight on each foot in three strides, 100 samples per second. Symbols mark the touchdowns."
    )
    page.text(115, 709, words, 15.5, MUTED)
    window = times[0] + 3 * PERIOD, times[0] + 6 * PERIOD
    for row, side in enumerate(("left", "right")):
        force = page.axes(202, 746 + 192 * row, 1450, 160)
        for leg, (_, color, marker) in STYLES.items():
            i = FEET.index(f"{side}_{leg}")
            steps = [step for step in landings[i] if window[0] <= times[step] <= window[1]]
            force.plot(times, shares[:, i], color=color, lw=2.2)
            force.scatter(
                times[steps], shares[steps, i], s=85, color=color, marker=marker, zorder=3, edgecolor=PAPER, lw=1.5
            )
        force.set(xlim=window, ylim=(0, 0.58), yticks=(0, 0.25, 0.5))
        force.set_ylabel(f"{side.capitalize()} feet", fontsize=15)
        if row == 0:
            force.tick_params(labelbottom=False)
    force.set_xlabel("Simulation time (s)", fontsize=15)

    page.rule(1176)
    page.text(115, 1212, f"Whole trial, {report['duration_s']:.1f} s", 17, weight="bold")
    stride = np.median([foot["median_stride_m"] for foot in report["feet"].values()])
    words = (
        f"{report['forward_speed_m_s']:.3f} m/s",
        f"{stride:.2f} m median stride",
        f"tracks {report['mean_fore_track_width_m']:.2f} m wide in front, {report['mean_hind_track_width_m']:.2f} m behind",
    )
    page.text(420, 1212, "   ·   ".join(words), 17)
    if report["contact_sequence_agreement"] != 1.0 or report["minimum_loaded_feet"] != 3:
        raise RuntimeError("The caption below does not describe this trial")
    words = (
        "The feet land in the order left hind, left fore, right hind, right fore, and at least three of them always carry "
        f"weight. The forefeet carry {report['fore_load_fraction']:.0%} of it."
    )
    page.text(115, 1260, words, 15.5, MUTED)
    notes = f"MuJoCo {mujoco.__version__}", "Physics revision 2", "Scripted controller"
    page.text(115, 1296, "   ·   ".join(notes), 14.5, MUTED)
    page.save(destination)


def courses(temp, destination):
    """Plot the trunk's path through both turns, and the touchdowns of two controllers on the same seven mounds."""
    page = Page(1800, 1190, "Triceratops horridus", "Turns and uneven ground with the scripted walk")
    page.text(115, 246, "Turns of 5 m radius", 22, weight="bold")
    page.text(115, 287, "13 strides on the arc, then 4 straight ahead", 15.5, MUTED)
    turns = page.axes(181, 330, 418, 704)
    for direction, course in TURN_COURSES.items():
        recording = temp / f"turn_{direction}.npz"
        result = run_turn(course, trace_path=recording)
        check_turn(result)
        if (abs(course.radius_m), course.turn_s, course.exit_s) != (5, 13 * PERIOD, 4 * PERIOD):
            raise RuntimeError("The caption of the turns does not describe this course")
        trace, first = load(recording), direction == "left"
        path, entry = trace["trunk"][:, :2], round(course.entry_s / CONTROL_DT)
        turns.plot(*path.T, color=INK, lw=2.2, zorder=3, label="Path of the trunk" if first else None)
        # The requested circle touches the path where the turn begins.
        heading = trace["yaw"][entry]
        angles = heading + np.radians(np.linspace(0, result["path"]["swept_angle_deg"], 100))
        center = path[entry] + course.radius_m * np.array([-np.sin(heading), np.cos(heading)])
        arc = center + course.radius_m * np.column_stack((np.sin(angles), -np.cos(angles)))
        turns.plot(*arc.T, "--", color=MUTED, lw=2, zorder=2, label="Requested arc" if first else None)
        words = f"{direction.capitalize()}, {abs(result['path']['heading_change_deg']):.1f}°"
        turns.text(path[-1, 0] + 0.35, path[-1, 1] - 0.1, words, fontsize=15, va="center")
    turns.set(xlim=(-0.6, 8.9), ylim=(-8, 8))
    turns.set_xlabel("Forward (m)", fontsize=15)
    turns.set_ylabel("Lateral (m)", fontsize=15)
    turns.legend(loc="lower left", frameon=False, fontsize=15)

    course, limits = COURSES["uneven"], ((-1.5, 12), (-1.75, 1.75))
    grid = np.meshgrid(np.linspace(*limits[0], 1040), np.linspace(*limits[1], 270))
    for top, baseline in ((246, True), (704, False)):
        recording = temp / f"mounds_{top}.npz"
        report = inspect_course(course, baseline=baseline, trace_path=recording)
        trace = load(recording)
        weight = trace["loads"].sum(axis=1).mean()
        landings = [swing_events(trace["loads"][:, i] > 0.01 * weight, trace["clearance"][:, i])[0] for i in range(4)]
        past = report["hind_soles_past_course_end_m"]
        if baseline:
            title = "Seven mounds, controller for level ground"
            words = f"It drifts {report['maximum_lateral_drift_m']:.2f} m sideways, and the hind feet end {-past:.2f} m short of the course's end."
        else:
            title = "Seven mounds, controller that knows their height"
            words = f"It loads {len(report['loaded_mounds'])} of 7 mounds, and the hind feet end {past:.2f} m past the course's end."
        if report["passed"] == baseline:
            raise RuntimeError("The captions of the mound courses do not describe these trials")
        page.text(690, top, title, 22, weight="bold")
        page.text(690, top + 41, words, 15.5, MUTED)
        plot = page.axes(690, top + 84, 1039, 270)
        plot.contourf(
            *grid, course.height(*grid), levels=(0.001, 0.02, 0.04, 0.06), colors=("#ece6d6", "#ddd3b8", "#c9bb94")
        )
        plot.plot(*trace["qpos"][:, :2].T, color=INK, lw=2, zorder=2, label="Path of the trunk")
        mark_touchdowns(plot, trace["soles"], landings)
        plot.set(xlim=limits[0], ylim=limits[1], yticks=(-1, 0, 1))
        plot.set_xlabel("Forward (m)", fontsize=15)
    highest = 100 * max(mound.height for mound in course.mounds)
    shade = page.plt.Rectangle(
        (0, 0), 1, 1, color="#ddd3b8", label=f"Mounds of up to {highest:.0f} cm, darker where higher"
    )
    page.legend(1140, [*plot.get_legend_handles_labels()[0], shade])
    page.save(destination)


def follow(path, seconds):
    """Average a camera target over one window, so that the animal's own surge and sway remain visible."""
    half = round(seconds / CONTROL_DT / 2)
    # The walk starts from rest and ends in full stride, so the target stands still before it and moves on after it.
    onward = path[-1] + np.arange(1, half + 1)[:, None] * (path[-1] - path[-1 - 2 * half]) / (2 * half)
    padded = np.concatenate([np.repeat(path[:1], half, 0), path, onward])
    total = np.cumsum(np.concatenate([np.zeros_like(path[:1]), padded]), axis=0)
    width = 2 * half + 1
    return (total[width:] - total[:-width]) / width


def film(trace, destination):
    """Film the stand and the walk from the front right, above the record of the loaded feet."""
    studio = Studio(MODEL_PATH)
    size, view, target = (WIDTH, HEIGHT), View(122, -11, (0.2, 0, 1.22), 4.4, 22), follow(trace["qpos"][:, :2], PERIOD)

    def render_sample(index):
        studio.pose(trace["qpos"][index])
        photo = studio.render(size, view.around((*target[index], 0)), shadows=True, ticks=True)
        return Image.fromarray(photo).resize(size, Image.Resampling.LANCZOS)

    write_replay(
        trace["time"],
        trace["contacts"][:, [FEET.index(row.lower().replace(" ", "_")) for row in FOOT_ROWS]],
        float(trace["walk_start_s"]),
        render_sample,
        destination,
        "Measured foot contact   ·   normal load > 1% body weight   ·   floor marks 1 m apart",
    )
    studio.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace", type=Path, nargs="?", help="saved stand and walk; recorded here when omitted")
    parser.add_argument("--only", choices=PARTS, action="append", help="draw this part; repeat it for several parts")
    add_site_option(parser)
    args = parser.parse_args()
    parts = args.only or PARTS
    videos = site_checkout(args.site) / "static/videos" if "film" in parts else None
    FIGURES.mkdir(parents=True, exist_ok=True)
    # Drawn beside the published files and moved there when complete, so an interrupted run leaves them whole.
    with TemporaryDirectory(dir=FIGURES) as stage:
        temp = Path(stage)
        base = previous_checkout(temp) if {"anatomy", "plates"} & set(parts) else temp
        paths = base / Path(MODEL_PATH).relative_to(REPOSITORY_ROOT), MODEL_PATH
        if "anatomy" in parts:
            anatomy(paths, temp / "anatomy.png")
            (temp / "anatomy.png").replace(FIGURES / "anatomy.png")
        if "views" in parts:
            views(temp / "anatomy.jpg")
            (temp / "anatomy.jpg").replace(EXAMPLE / "anatomy.jpg")
        if "footfalls" in parts:
            footfalls(temp, temp / "footfalls.png")
            (temp / "footfalls.png").replace(FIGURES / "footfalls.png")
        if "courses" in parts:
            courses(temp, temp / "walking_courses.png")
            (temp / "walking_courses.png").replace(EXAMPLE / "walking_courses.png")
        if {"plates", "film"} & set(parts):
            recording = args.trace or temp / "walk.npz"
            if args.trace is None:
                measured = inspect_scene(MODEL_PATH, cycles=CYCLES, hold_s=HOLD_S, trace_path=recording)
                check_reference_walk(measured["walk"], cycles=CYCLES)
            trace = load(recording)
        if "plates" in parts:
            skin_clearance(mujoco.MjModel.from_xml_path(str(MODEL_PATH)), trace)
            previous_walk(base, temp / "previous.npz")
            plates(paths, (load(temp / "previous.npz"), trace), temp)
            for name in ("standing", "mid-stride", "details"):
                (temp / f"matched_{name}.webp").replace(FIGURES / f"matched_{name}.webp")
        if videos:
            film(trace, temp / VIDEO)
            shutil.copyfile(temp / VIDEO, videos / VIDEO)


if __name__ == "__main__":
    main()
