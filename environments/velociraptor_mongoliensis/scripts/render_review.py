"""Film the reference walk and draw the anatomy and footfall figures of the anatomical Velociraptor.

Run python -m environments.velociraptor_mongoliensis.scripts.render_review from the repository root,
with matplotlib, Pillow and an FFmpeg build with libx264. It repeats one audited walk (reset seed 0,
0.05 noise, 16 s) and draws every film frame and footfall from that trial. Name the parts to draw only
some of them: film, anatomy, details, footfalls. The comparison with the previous body and the footfalls
go into docs/reviews, the views of the present body into the environment's data folder and the film into
the website checkout named by --site.
"""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from environments.shared.gait import events
from environments.shared.gait.constants import CONTACT_THRESHOLD_N, DEBOUNCE_S
from environments.shared.paths import REPOSITORY_ROOT
from environments.shared.review_media import add_site_option, keep_ramps, site_checkout
from environments.velociraptor_mongoliensis.anatomical.env import VelociraptorMongoliensisAnatomicalEnv
from environments.velociraptor_mongoliensis.scripts.audit_motion import run
from environments.velociraptor_mongoliensis.scripts.reference_walk import PERIOD

MODEL = Path(VelociraptorMongoliensisAnatomicalEnv.MODEL_PATH)
# The last revision of the model with physics r6, for the comparison plate.
BASE = "5394b8596451a4cbdb9f52b3dd32b40708548e4f"
REVISIONS = ("6", "7")
FIGURES = REPOSITORY_ROOT / "docs/reviews/velociraptor_mongoliensis_2026_12"
DATA = Path(__file__).resolve().parents[1] / "data"
STEM = "velociraptor_mongoliensis_anatomical_reference_walk"
PARTS = ("film", "anatomy", "details", "footfalls")
SEED, NOISE, SECONDS, WARMUP = 0, 0.05, 16.0, 4.0
FPS = 25

PAPER, INK, MUTED, RULE = "#fbfaf5", "#1b3236", "#4f6b62", "#b5bab4"
# Floor colors before lighting. The studio's lights add up to 1.4 on level ground.
SKY, TILES, PLAIN = (222, 229, 227), ((140, 146, 147), (127, 134, 135)), ((145, 151, 152),) * 2
RIGHT, LEFT = "#b5532c", "#146a94"


def font(size, bold=False):
    for name in (f"LiberationSans-{'Bold' if bold else 'Regular'}.ttf", f"DejaVuSans{'-Bold' if bold else ''}.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


class Studio:
    """One model under review lighting, posed and photographed at any size."""

    def __init__(self, model, tiles=TILES):
        self.model, self.data = model, mujoco.MjData(model)
        model.vis.global_.offwidth, model.vis.global_.offheight = 2100, 1100
        model.vis.quality.offsamples = 0  # photograph() smooths the edges itself
        model.vis.headlight.ambient[:] = 0.40
        model.vis.headlight.diffuse[:] = 0.42
        model.vis.headlight.specular[:] = 0.04
        # A single sun casts the shadow. The model's own lights cast none.
        model.light_castshadow[model.light("daylight").id] = True
        for tex in range(model.ntex):
            start, channels = model.tex_adr[tex], model.tex_nchannel[tex]
            size = model.tex_width[tex] * model.tex_height[tex] * channels
            rgb = model.tex_data[start : start + size].reshape(-1, channels)[:, :3]
            if model.tex_type[tex] == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
                rgb[:] = SKY
            elif model.texture(tex).name == "grid":
                light = rgb[:, 0] > (int(rgb[:, 0].min()) + int(rgb[:, 0].max())) / 2
                rgb[light], rgb[~light] = tiles
        model.mat_texrepeat[model.material("grid_mat").id] = model.geom("floor").size[0] * 2  # 0.5 m tiles
        self.options = mujoco.MjvOption()
        self.options.sitegroup[:] = 0
        self.renderers = {}

    def pose(self, qpos):
        self.data.qpos[:] = qpos
        mujoco.mj_forward(self.model, self.data)

    def photograph(self, size, azimuth, elevation, distance, lookat, fovy, near=None):
        """Draw at twice the size and shrink the picture, which keeps the narrow feathers from flickering.

        The sun's shadow map spans 1.75 m each way of the body, because its edge draws specks on the floor and has to
        stay out of view. So coarse a map draws dark spikes on smooth skin. A close-up therefore gets a finer one, which
        spans ``near`` meters each way of the place it shows.
        """
        if (size, near) not in self.renderers:
            self.model.vis.map.shadowclip = (near or 1.75) / self.model.stat.extent
            self.model.vis.quality.shadowsize = 8192 if near else 4096
            self.renderers[size, near] = mujoco.Renderer(self.model, width=2 * size[0], height=2 * size[1])
            keep_ramps(self.renderers[size, near])
        renderer = self.renderers[size, near]
        camera = mujoco.MjvCamera()
        camera.azimuth, camera.elevation, camera.distance = azimuth, elevation, distance
        camera.lookat[:] = lookat
        self.model.vis.global_.fovy = fovy
        renderer.update_scene(self.data, camera=camera, scene_option=self.options)
        for flag in ("mjRND_REFLECTION", "mjRND_HAZE", "mjRND_FOG"):
            renderer.scene.flags[getattr(mujoco.mjtRndFlag, flag)] = False
        # The sun stands on the camera's side of the animal, and its axis runs through the middle of the shadow map.
        middle = np.asarray(lookat) if near else self.data.body("pelvis").xpos
        for light in renderer.scene.lights[: renderer.scene.nlight]:
            if light.castshadow:
                light.dir[1] *= -1 if azimuth < 0 else 1
                light.pos[:] = middle - 3 * np.asarray(light.dir)
        return Image.fromarray(renderer.render()).resize(size, Image.Resampling.LANCZOS)

    def skin_length(self):
        """Tail feathers to snout along x, over every skin vertex in the present pose."""
        scene = mujoco.MjvScene(self.model, maxgeom=self.model.ngeom + self.model.nskin + 100)
        camera = mujoco.MjvCamera()
        mujoco.mjv_updateScene(self.model, self.data, self.options, None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene)
        return np.ptp(scene.skinvert.reshape(-1, 3)[:, 0])

    def close(self):
        for renderer in self.renderers.values():
            renderer.close()


def record(directory):
    """Walk once through the audit, which also measures the trial that the film shows."""
    path = directory / "walk.npz"
    trial = argparse.Namespace(mode="walk", xml=None, noise=NOISE, seconds=SECONDS, warmup=WARMUP)
    measured = run(trial, SEED, trace_path=path)
    if measured["terminated"]:
        raise RuntimeError(f"The reference walk fell after {measured['elapsed_s']} s")
    with np.load(path) as archive:
        return dict(archive), measured


def follow(path, seconds, dt):
    """Average a camera target over one stride, so that the animal's own surge and sway remain visible."""
    half = round(seconds / dt / 2)
    # The walk starts from rest and ends in full stride, so the target stands still before it and moves on after it.
    onward = path[-1] + np.arange(1, half + 1)[:, None] * (path[-1] - path[-1 - 2 * half]) / (2 * half)
    padded = np.concatenate([np.repeat(path[:1], half, 0), path, onward])
    total = np.cumsum(np.concatenate([np.zeros_like(path[:1]), padded]), axis=0)
    width = 2 * half + 1
    return (total[width:] - total[:-width]) / width


def film(trace, destination, poster):
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    studio = Studio(model)
    weight = model.body_subtreemass[model.body("pelvis").id] * -model.opt.gravity[2]
    times, labels = trace["times"], trace["labels"].tolist()
    loads = trace["loads"][:, [labels.index("r"), labels.index("l")]] / weight
    target = follow(trace["pelvis"][:, :2], PERIOD, times[0])

    size = (1408, 666)
    page = Image.new("RGB", size, PAPER)
    draw = ImageDraw.Draw(page)
    draw.text((22, 13), "Velociraptor mongoliensis", font=font(35, True), fill=INK)
    draw.text((1386, 24), f"Reference walk  /  reset seed {SEED}", font=font(20), fill=MUTED, anchor="ra")
    draw.line((22, 64, 1386, 64), fill=RULE)
    draw.text((22, 79), "Walk", font=font(20, True), fill=INK)
    draw.text((973, 79), "Foot placement", font=font(20, True), fill=INK)
    draw.text((1386, 609), "Ground force in body weights (BW)   ·   1× speed", font=font(18), fill=MUTED, anchor="ra")
    command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    command += ["-s", f"{size[0]}x{size[1]}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264"]
    command += ["-preset", "slow", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(destination)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        assert encoder.stdin is not None
        with encoder.stdin:
            for index in range(0, len(times), round(1 / FPS / times[0])):
                studio.pose(trace["qpos"][index])
                x, y = target[index]
                sheet = page.copy()
                sheet.paste(studio.photograph((944, 471), 108, -9, 4.6, (x - 0.07, y, 0.33), 12.5), (22, 109))
                sheet.paste(studio.photograph((413, 471), 140, -20, 3.0, (x + 0.068, y + 0.025, 0.05), 8.2), (973, 109))
                text = ImageDraw.Draw(sheet)
                text.text((22, 607), f"{times[index]:.2f} s", font=font(22, True), fill=INK)
                for left, name, load in zip((208, 448), ("Right foot", "Left foot"), loads[index]):
                    text.text((left, 606), name, font=font(21), fill=INK)
                    text.text((left + (110 if left == 208 else 96), 606), f"{load:.2f} BW", font=font(21), fill=INK)
                if index == round(WARMUP / times[0]):  # The poster shows the walk under way.
                    sheet.resize((960, 454), Image.Resampling.LANCZOS).save(poster, quality=90)
                encoder.stdin.write(sheet.tobytes())
        if encoder.wait():
            raise RuntimeError("FFmpeg failed to encode the reference walk")
    studio.close()


def new_sheet(size, subject):
    sheet = Image.new("RGB", size, PAPER)
    draw = ImageDraw.Draw(sheet)
    right = size[0] - 46
    draw.text((46, 24), "Velociraptor mongoliensis", font=font(47, True), fill=INK)
    draw.text((right, 48), subject, font=font(20), fill=MUTED, anchor="ra")
    draw.line((46, 96, right, 96), fill=RULE)
    return sheet, draw


def panel(sheet, draw, left, top, title, photo, caption=""):
    draw.text((left, top), title, font=font(24, True), fill=INK)
    sheet.paste(photo, (left, top + 36))
    draw.text((left, top + 36 + photo.height + 12), caption, font=font(17), fill=MUTED)


def scale_bar(draw, left, top, pixels_per_meter):
    draw.text((left, top), "0.5 m", font=font(14, True), fill=INK)
    draw.rectangle((left, top + 19, left + round(0.5 * pixels_per_meter), top + 22), fill=INK)


def camera_distance(span, fovy):
    """How far away a camera shows *span* meters from the bottom to the top of its picture."""
    return span / 2 / np.tan(np.deg2rad(fovy / 2))


def anatomy(destination):
    """Compare the home poses of the previous and the present model through the same cameras."""
    source = subprocess.check_output(
        ["git", "-C", str(REPOSITORY_ROOT), "show", f"{BASE}:{MODEL.relative_to(REPOSITORY_ROOT)}"]
    )
    models = mujoco.MjModel.from_xml_string(source.decode()), mujoco.MjModel.from_xml_path(str(MODEL))
    sheet, draw = new_sheet((1520, 996), "Anatomical model  /  MuJoCo home pose")
    wide, foot = (700, 343), (336, 343)
    span, fovy = 1.0, 6.0
    for column, (model, revision) in enumerate(zip(models, REVISIONS, strict=True)):
        studio = Studio(model, PLAIN)
        studio.pose(model.key("home").qpos)
        hip = studio.data.joint("r_hip_pitch").xanchor[2]
        length = studio.skin_length()
        left = 46 + 728 * column
        name = ("Previous", "Revised")[column]
        profile = studio.photograph(wide, 90, -1.5, camera_distance(span, fovy), (-0.07, 0, 0.37), fovy)
        caption = (
            f"Right side, same camera and scale. Hip {hip:.3f} m above the floor, {length:.3f} m long with feathers"
        )
        panel(sheet, draw, left, 115, f"{name} model, physics r{revision}", profile, caption)
        scale_bar(draw, left + 26, 459, wide[1] / span)
        toe = studio.data.body("r_toe_d3").xpos
        close = studio.photograph(foot, 140, -30, 2.0, (toe[0] + 0.026, toe[1] + 0.005, 0.040), 7, 0.40)
        panel(sheet, draw, (774, 1139)[column], 555, f"{name} foot", close, "Right foot, same camera and scale")
        if column:
            quarter = studio.photograph(wide, 122, -9, 4.2, (0.02, 0, 0.32), 12.5)
            panel(sheet, draw, 46, 555, "Revised three-quarter view", quarter, "Camera turned toward the head")
        studio.close()
    sheet.save(destination, optimize=True)


def details(destination):
    """Show the present model from three sides at one scale, with its head, wing, foot and tail from close by."""
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    studio = Studio(model, PLAIN)
    studio.pose(model.key("home").qpos)
    sheet, draw = new_sheet((1600, 1528), f"Anatomical model, physics r{REVISIONS[1]}  /  MuJoCo home pose")
    long, square, low, short, third = (1010, 470), (470, 470), (1010, 300), (470, 300), (484, 340)
    scale, fovy = 1010 / 1.90, 6.0

    def view(size, azimuth, elevation, y=0.0):
        distance = camera_distance(size[1] / scale, fovy)
        return studio.photograph(size, azimuth, elevation, distance, (-0.18, y, 0.36), fovy)

    panel(sheet, draw, 46, 115, "Left side", view(long, -90, -1.5))
    scale_bar(draw, 72, 583, scale)
    panel(sheet, draw, 1084, 115, "Front", view(square, 180, -1.5))
    # Seen from above, the camera's own light would bleach the floor and the back.
    lamp = model.vis.headlight.diffuse.copy()
    model.vis.headlight.diffuse[:] = 0
    panel(sheet, draw, 46, 653, "From above", view(low, 90, -89.9, y=0.09), "The three views share one scale")
    model.vis.headlight.diffuse[:] = lamp
    panel(sheet, draw, 1084, 653, "Tail feathers", studio.photograph(short, 40, -38, 3.0, (-0.45, 0, 0.46), 8.5))
    toe = studio.data.body("r_toe_d3").xpos + (0.026, 0.005, 0.022)
    for left, title, view in (
        (46, "Head and neck", (118, -5, 3.0, (0.47, 0, 0.60), 6.4, 0.28)),
        (558, "Folded wing", (98, -6, 3.0, (0.15, -0.10, 0.26), 7.6, 0.40)),
        (1070, "Right foot", (140, -26, 2.0, toe, 5.6, 0.40)),
    ):
        panel(sheet, draw, left, 1049, title, studio.photograph(third, *view))
    note = "Colors and feather shapes are choices, because no fossil of this species preserves them."
    draw.text((46, 1470), note, font=font(17), fill=MUTED)
    studio.close()
    sheet.save(destination, quality=90)


def footfalls(trace, measured, destination):
    """Plot the measured landings and foot loads. The audit's own touchdown count checks the marks."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model = mujoco.MjModel.from_xml_path(str(MODEL))
    weight = model.body_subtreemass[model.body("pelvis").id] * -model.opt.gravity[2]
    times, labels = trace["times"], trace["labels"].tolist()
    dt, loads = times[0], trace["loads"] / weight
    styles = {"r": ("Right foot", RIGHT, "s"), "l": ("Left foot", LEFT, "o")}
    landings = []
    for side in styles:
        foot = labels.index(side)
        down = events.debounce(trace["loads"][:, foot] > CONTACT_THRESHOLD_N, events.steps_for(DEBOUNCE_S, dt))
        steps = events.rising_edges(down)
        count = int(np.sum(steps >= round(WARMUP / dt)))
        if count != measured["feet"][side]["touchdowns"]:
            raise RuntimeError(f"{count} {side} landings drawn, {measured['feet'][side]['touchdowns']} audited")
        landings += [(int(step), foot, side) for step in steps]
    window = 5.0, 9.0
    shown = [item for item in sorted(landings) if window[0] <= times[item[0]] <= window[1]]
    places = np.array([trace["foot_pos"][step, foot, :2] for step, foot, _ in shown])
    places[:, 0] -= places[0, 0]
    places[:, 1] -= (places[:, 1].max() + places[:, 1].min()) / 2

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK})
    figure = plt.figure(figsize=(18, 12.3), dpi=100, facecolor=PAPER)

    def text(x, y, words, size, color=INK, **options):
        figure.text(x / 1800, 1 - y / 1230, words, fontsize=size, color=color, va="center", **options)

    def rule(y):
        figure.add_artist(plt.Line2D([115 / 1800, 1729 / 1800], [1 - y / 1230] * 2, color="#d3e0d8", lw=1.5))

    def axes(left, top, width, height):
        plot = figure.add_axes((left / 1800, 1 - (top + height) / 1230, width / 1800, height / 1230), facecolor=PAPER)
        plot.grid(color="#dde4dd", lw=1)
        plot.set_axisbelow(True)
        plot.tick_params(length=5, color="#d3e0d8", labelcolor=MUTED, labelsize=15)
        for side, spine in plot.spines.items():
            spine.set_visible(side in ("left", "bottom"))
            spine.set_color("#d3e0d8")
        return plot

    text(115, 84, "Velociraptor mongoliensis", 41, weight="bold")
    text(115, 141, "Foot placement and ground force during the reference walk", 23.5, MUTED)
    rule(190)
    text(115, 246, "Successive touchdowns", 22, weight="bold")
    words = "Marks locate the pad at the base of the toes at touchdown. The line joins them in order. Both axes share one scale."
    text(115, 287, words, 15.5, MUTED)
    track = axes(202, 330, 1450, 236)
    # One scale on both axes, so the zigzag has the true shape of the trackway.
    track.set_xlim(-0.08, places[-1, 0] + 0.08)
    half = (track.get_xlim()[1] - track.get_xlim()[0]) * 236 / 1450 / 2
    track.set_ylim(-half, half)
    track.plot(*places.T, color="#9fb0aa", lw=1.8, zorder=1)
    for side, (name, color, marker) in styles.items():
        rows = [i for i, item in enumerate(shown) if item[2] == side]
        track.scatter(*places[rows].T, s=150, color=color, marker=marker, zorder=2, label=name, edgecolor=PAPER, lw=1.5)
    track.set_yticks([-0.05, 0, 0.05])
    track.set_xlabel("Forward from first shown touchdown (m)", fontsize=15)
    track.set_ylabel("Lateral (m)", fontsize=15)
    figure.legend(
        *track.get_legend_handles_labels(),
        loc="center right",
        bbox_to_anchor=(1729 / 1800, 1 - 236 / 1230),
        ncols=2,
        frameon=False,
        fontsize=15.5,
        handletextpad=0.6,
    )

    text(115, 668, "Vertical ground force", 22, weight="bold")
    words = (
        f"Each value is the mean foot load over a {dt:.2f} s control step. Symbols mark the same touchdowns as above."
    )
    text(115, 709, words, 15.5, MUTED)
    force = axes(202, 746, 1450, 225)
    for side, (_, color, marker) in styles.items():
        foot = labels.index(side)
        force.plot(times, loads[:, foot], color=color, lw=2.2)
        steps = [step for step, _, landed in shown if landed == side]
        force.scatter(
            times[steps], loads[steps, foot], s=85, color=color, marker=marker, zorder=3, edgecolor=PAPER, lw=1.5
        )
    force.set_xlim(*window)
    force.set_ylim(0, 1.6)
    force.set_yticks([0, 0.5, 1.0, 1.5])
    force.set_xlabel("Simulation time (s)", fontsize=15)
    force.set_ylabel("Body weights", fontsize=15)

    rule(1060)
    total = sum(foot["touchdowns"] for foot in measured["feet"].values())
    if measured["alternating_touchdown_fraction"] != 1.0:
        raise RuntimeError("The touchdowns do not alternate, so the caption would be wrong")
    share = sum(load for name, load in measured["floor_impulse_share"].items() if name.endswith("mtp_pad"))
    text(115, 1096, f"Full evaluation, {WARMUP:.0f}–{SECONDS:.0f} s", 17, weight="bold")
    summary = (
        f"{total} alternating touchdowns",
        f"{measured['opposite_foot_step_x_m_median']:.3f} m median forward step",
        f"{measured['opposite_foot_width_y_m_median']:.3f} m median track width",
        f"{measured['forward_speed_mps']:.3f} m/s",
    )
    text(450, 1096, "   ·   ".join(summary), 17)
    words = f"The pads carried {share:.0%} of the vertical impulse and the two walking toes of each foot shared {1 - share:.0%}."
    text(115, 1144, words, 15.5, MUTED)
    notes = f"MuJoCo {mujoco.__version__}", f"Physics revision {REVISIONS[1]}", f"Reset seed {SEED}", "Model meters"
    text(115, 1180, "   ·   ".join(notes), 14.5, MUTED)
    figure.savefig(destination, facecolor=PAPER)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", nargs="*", help=f"{', '.join(PARTS[:-1])} or {PARTS[-1]}; all of them when omitted")
    add_site_option(parser)
    args = parser.parse_args()
    parts = set(args.parts or PARTS)
    if unknown := parts.difference(PARTS):
        parser.error(f"unknown part(s): {', '.join(sorted(unknown))}")
    static = site_checkout(args.site) / "static" if "film" in parts else None
    FIGURES.mkdir(parents=True, exist_ok=True)
    # Stage beside the published files, so an interrupted run leaves them whole.
    with TemporaryDirectory(dir=FIGURES) as stage:
        temp = Path(stage)
        if "anatomy" in parts:
            anatomy(temp / "anatomy.png")
            (temp / "anatomy.png").replace(FIGURES / "anatomy.png")
        if "details" in parts:
            details(temp / "anatomical_review.jpg")
            (temp / "anatomical_review.jpg").replace(DATA / "anatomical_review.jpg")
        if parts & {"film", "footfalls"}:
            trace, measured = record(temp)
        if "footfalls" in parts:
            footfalls(trace, measured, temp / "footfalls.png")
            (temp / "footfalls.png").replace(FIGURES / "footfalls.png")
        if static:
            with TemporaryDirectory(dir=static.parent) as film_stage:
                clip, poster = Path(film_stage) / f"{STEM}.mp4", Path(film_stage) / f"{STEM}.jpg"
                film(trace, clip, poster)
                clip.replace(static / "videos" / clip.name)
                poster.replace(static / "img/posters" / poster.name)


if __name__ == "__main__":
    main()
