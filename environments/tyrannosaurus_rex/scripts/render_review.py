"""Film the reference walk and draw the anatomy and footfall figures of the anatomical T. rex.

Run python -m environments.tyrannosaurus_rex.scripts.render_review from the repository root,
with matplotlib, Pillow and an FFmpeg build with libx264. It repeats the audited walk (reset
seed 0, 0.05 noise, 16 s), then draws every film frame and footfall from that one trial.
Name the parts to draw only some of them: film, anatomy, footfalls. The figures go into
docs/reviews and the film into the website checkout named by --site.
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
from environments.shared.review_media import add_site_option, site_checkout
from environments.tyrannosaurus_rex.anatomical.env import TyrannosaurusRexAnatomicalEnv
from environments.tyrannosaurus_rex.scripts.audit_motion import run

MODEL = Path(TyrannosaurusRexAnatomicalEnv.MODEL_PATH)
# The last revision of the model with physics r12, for the comparison plate.
BASE = "63103872d3bb025af54be59ad063c5d1e22d69f4"
REVISIONS = ("12", "13")
FIGURES = REPOSITORY_ROOT / "docs/reviews/tyrannosaurus_rex_2026_12"
STEM = "tyrannosaurus_rex_anatomical_reference_walk"
SEED, NOISE, SECONDS, WARMUP = 0, 0.05, 16.0, 4.0
FPS = 25

PAPER, INK, MUTED, RULE = "#fbfaf5", "#1b3236", "#4f6b62", "#b5bab4"
# Floor colors before lighting. The studio's lights add up to 1.4 on level ground.
SKY, TILES = (222, 229, 227), ((140, 146, 147), (127, 134, 135))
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
        model.vis.global_.offwidth, model.vis.global_.offheight = 1600, 1000
        model.vis.quality.offsamples = 4
        # The sun's shadow map spans 1.8 m each way, which holds the animal and its shadow.
        model.vis.quality.shadowsize = 4096
        model.vis.map.shadowclip = 1.8 / model.stat.extent
        model.vis.headlight.ambient[:] = 0.40
        model.vis.headlight.diffuse[:] = 0.42
        model.vis.headlight.specular[:] = 0.04
        # A single sun casts the shadow. The model's own lights cast none.
        self.sun = model.light("daylight").id
        model.light_castshadow[self.sun] = True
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

    def photograph(self, size, azimuth, elevation, distance, lookat, fovy):
        if size not in self.renderers:
            self.renderers[size] = mujoco.Renderer(self.model, width=size[0], height=size[1])
        renderer = self.renderers[size]
        camera = mujoco.MjvCamera()
        camera.azimuth, camera.elevation, camera.distance = azimuth, elevation, distance
        camera.lookat[:] = lookat
        self.model.vis.global_.fovy = fovy
        renderer.update_scene(self.data, camera=camera, scene_option=self.options)
        for flag in ("mjRND_REFLECTION", "mjRND_HAZE", "mjRND_FOG"):
            renderer.scene.flags[getattr(mujoco.mjtRndFlag, flag)] = False
        # The shadow map is centered on the sun, so the sun travels with the animal.
        for light in renderer.scene.lights[: renderer.scene.nlight]:
            if light.castshadow:
                light.pos[:2] += self.data.qpos[:2]
        return Image.fromarray(renderer.render())

    def skin_length(self):
        """Tail tip to snout along x, over every skin vertex in the present pose."""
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
    measured = run(seed=SEED, noise=NOISE, seconds=SECONDS, warmup=WARMUP, trace_path=path)
    if measured["terminated"]:
        raise RuntimeError(f"The reference walk fell after {measured['elapsed_s']} s")
    with np.load(path) as archive:
        return dict(archive), measured


def follow(path, seconds, dt):
    """Average a camera target over one window, so that the animal's own surge and sway remain visible."""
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
    target = follow(trace["pelvis"][:, :2], 0.82, times[0])

    size = (1408, 666)
    page = Image.new("RGB", size, PAPER)
    draw = ImageDraw.Draw(page)
    draw.text((22, 13), "Tyrannosaurus rex", font=font(35, True), fill=INK)
    draw.text((1386, 24), "Reference walk  /  reset seed 0", font=font(20), fill=MUTED, anchor="ra")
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
                sheet.paste(studio.photograph((944, 471), 108, -9, 4.9, (x - 0.06, y, 0.40), 20), (22, 109))
                sheet.paste(studio.photograph((413, 471), 122, -13, 2.6, (x + 0.08, y, 0.21), 16), (973, 109))
                text = ImageDraw.Draw(sheet)
                text.text((22, 607), f"{times[index]:.2f} s", font=font(22, True), fill=INK)
                for left, name, load in zip((208, 448), ("Right foot", "Left foot"), loads[index]):
                    text.text((left, 606), name, font=font(21), fill=INK)
                    text.text((left + (110 if left == 208 else 96), 606), f"{load:.2f} BW", font=font(21), fill=INK)
                if index == 0:
                    sheet.resize((960, 454), Image.Resampling.LANCZOS).save(poster, quality=90)
                encoder.stdin.write(sheet.tobytes())
        if encoder.wait():
            raise RuntimeError("FFmpeg failed to encode the reference walk")
    studio.close()


def anatomy(destination):
    """Compare the home poses of the previous and the present model through the same cameras."""
    source = subprocess.check_output(
        ["git", "-C", str(REPOSITORY_ROOT), "show", f"{BASE}:{MODEL.relative_to(REPOSITORY_ROOT)}"]
    )
    models = mujoco.MjModel.from_xml_string(source.decode()), mujoco.MjModel.from_xml_path(str(MODEL))
    sheet = Image.new("RGB", (1520, 996), PAPER)
    draw = ImageDraw.Draw(sheet)
    draw.text((46, 24), "Tyrannosaurus rex", font=font(47, True), fill=INK)
    draw.text((1474, 48), "Anatomical model  /  MuJoCo home pose", font=font(20), fill=MUTED, anchor="ra")
    draw.line((46, 96, 1474, 96), fill=RULE)

    def panel(left, top, title, photo, caption):
        draw.text((left, top), title, font=font(24, True), fill=INK)
        sheet.paste(photo, (left, top + 36))
        draw.text((left, top + 36 + photo.height + 12), caption, font=font(17), fill=MUTED)

    floor = ((145, 151, 152), (145, 151, 152))
    wide, foot = (700, 343), (336, 343)
    span, fovy = 1.72, 6.0
    distance = span / 2 / np.tan(np.deg2rad(fovy / 2))
    for column, (model, revision) in enumerate(zip(models, REVISIONS, strict=True)):
        studio = Studio(model, floor)
        studio.pose(model.key("home").qpos)
        hip = studio.data.joint("r_hip_pitch").xanchor[2]
        length = studio.skin_length()
        left = 46 + 728 * column
        name = ("Previous", "Revised")[column]
        profile = studio.photograph(wide, 90, -1.5, distance, (-0.12, 0, 0.66), fovy)
        panel(
            left,
            115,
            f"{name} model, physics r{revision}",
            profile,
            f"Right profile, same camera and scale. Hip {hip:.3f} m above the floor, skin {length:.3f} m long",
        )
        draw.text((left + 26, 459), "0.5 m", font=font(14, True), fill=INK)
        bar = round(0.5 * wide[1] / span)
        draw.rectangle((left + 26, 478, left + 26 + bar, 481), fill=INK)
        toe = studio.data.body("r_toe_d3").xpos
        close = studio.photograph(foot, 140, -34, 2.0, (toe[0] + 0.03, toe[1], 0.045), 11)
        panel((774, 1139)[column], 555, f"{name} foot", close, "Right foot, same camera and scale")
        if column:
            quarter = studio.photograph(wide, 122, -9, 5.6, (-0.10, 0, 0.40), 14)
            panel(46, 555, "Revised three-quarter view", quarter, "Camera turned toward the head")
        studio.close()
    sheet.save(destination, optimize=True)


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

    text(115, 84, "Tyrannosaurus rex", 41, weight="bold")
    text(115, 141, "Foot placement and ground force during the reference walk", 23.5, MUTED)
    rule(190)
    text(115, 246, "Successive touchdowns", 22, weight="bold")
    text(
        115,
        287,
        "Marks locate each plantar pad at touchdown. The line joins them in order. Both axes share one scale.",
        15.5,
        MUTED,
    )
    track = axes(202, 330, 1450, 236)
    # One scale on both axes, so the zigzag has the true shape of the trackway.
    track.set_xlim(-0.15, places[-1, 0] + 0.15)
    half = (track.get_xlim()[1] - track.get_xlim()[0]) * 236 / 1450 / 2
    track.set_ylim(-half, half)
    track.plot(*places.T, color="#9fb0aa", lw=1.8, zorder=1)
    for side, (name, color, marker) in styles.items():
        rows = [i for i, item in enumerate(shown) if item[2] == side]
        track.scatter(*places[rows].T, s=150, color=color, marker=marker, zorder=2, label=name, edgecolor=PAPER, lw=1.5)
    track.set_yticks([-0.1, 0, 0.1])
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
    text(
        115,
        709,
        f"Each value is the mean foot load over a {dt:.2f} s control step. Symbols mark the same touchdowns as above.",
        15.5,
        MUTED,
    )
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
    share = sum(load for name, load in measured["floor_impulse_share"].items() if name.endswith("plantar_geom"))
    text(115, 1096, f"Full evaluation, {WARMUP:.0f}–{SECONDS:.0f} s", 17, weight="bold")
    summary = (
        f"{total} alternating touchdowns",
        f"{measured['opposite_foot_step_x_m_median']:.2f} m median forward step",
        f"{measured['opposite_foot_width_y_m_median']:.2f} m median track width",
        f"{measured['forward_speed_mps']:.3f} m/s",
    )
    text(470, 1096, "   ·   ".join(summary), 17)
    text(
        115,
        1144,
        f"The plantar pads carried {share:.0%} of the vertical impulse and the three forward toes shared {1 - share:.0%}.",
        15.5,
        MUTED,
    )
    notes = f"MuJoCo {mujoco.__version__}", f"Physics revision {REVISIONS[1]}", f"Reset seed {SEED}", "Model metres"
    text(115, 1180, "   ·   ".join(notes), 14.5, MUTED)
    figure.savefig(destination, facecolor=PAPER)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", nargs="*", help="film, anatomy or footfalls; all three when omitted")
    add_site_option(parser)
    args = parser.parse_args()
    parts = set(args.parts) or {"film", "anatomy", "footfalls"}
    if unknown := parts - {"film", "anatomy", "footfalls"}:
        parser.error(f"unknown part(s): {', '.join(sorted(unknown))}")
    static = site_checkout(args.site) / "static" if "film" in parts else None
    FIGURES.mkdir(parents=True, exist_ok=True)
    # Stage beside the published files, so an interrupted run leaves them whole.
    with TemporaryDirectory(dir=FIGURES) as stage:
        temp = Path(stage)
        if "anatomy" in parts:
            anatomy(temp / "anatomy.png")
            (temp / "anatomy.png").replace(FIGURES / "anatomy.png")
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
