"""Draw the still pictures of the giant octopus for its web page, its README and the review of its proportions.

Run python -m examples.nanaimoteuthis_haggarti.render_review from the repository root, with the test and viz extras.
Name the parts to draw only some of them:

detail      the close-up of the arm crown for the web page, into the website checkout named by --site
comparison  the previous and the revised body side by side, into docs/media
anatomy     both bodies at one scale under the outline of the evidence, into docs/reviews
crown       the view into the arm crown, into docs/reviews

The files of the previous body come from the history of this repository, so a shallow clone has to fetch that commit
first. render.py makes the replay, and tools.render_turntables the rotating views and the card.
"""

import argparse
import io
import subprocess
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from environments.shared.paths import REPOSITORY_ROOT
from environments.shared.review_media import add_site_option, site_checkout
from examples.nanaimoteuthis_haggarti.build_surfaces import FIN_FRONT, FIN_REAR, STATIONS, SUCKERS
from tools.render_turntables import set_background, studio

EXAMPLE = Path(__file__).resolve().parent.relative_to(REPOSITORY_ROOT)
# The last revision of the body before it followed living finned octopuses, for the comparisons.
BASE = "5394b8596451a4cbdb9f52b3dd32b40708548e4f"
# Distance of the drawn mouth behind the mantle tip on that body. The present one is the last row of STATIONS.
PREVIOUS_MOUTH = 2.624
MEDIA = REPOSITORY_ROOT / "docs/media"
FIGURES = REPOSITORY_ROOT / "docs/reviews/nanaimoteuthis_haggarti_2026_12"
PARTS = ("detail", "comparison", "anatomy", "crown")

#: Outline of the closed arms and web in a glide, behind the mouth: distance behind the mantle tip, half width, half
#: height. An estimate from living finned octopuses, like STATIONS. It also encloses the water between the arms.
CLOSED_CROWN = np.array(
    [
        (2.19, 0.515, 0.448),
        (2.5, 0.513, 0.458),
        (3.0, 0.474, 0.443),
        (3.5, 0.490, 0.459),
        (4.0, 0.500, 0.469),
        (4.5, 0.483, 0.454),
        (5.0, 0.462, 0.435),
        (5.5, 0.424, 0.400),
        (6.0, 0.393, 0.371),
        (6.5, 0.360, 0.341),
        (7.0, 0.341, 0.324),
        (7.5, 0.371, 0.353),
        (8.0, 0.391, 0.372),
    ]
)

PAGE, PLATE, INK, MUTED, RULE, ACCENT = "#f6f5ec", (234, 236, 224), "#14261b", "#494f44", "#b5bab4", "#19503e"
EVIDENCE = "#0b6fa4"
#: Every photograph is rendered at this multiple of its size and averaged, so that suckers and cirri stay clean.
OVERSAMPLE = 3
#: Azimuth, elevation, distance, look-at point and field of view. The deep, dark tube needs more light than the skin.
CLOSE_UP = (4, -4, 1.25, (-4.6, 0, 0), 62)
INSIDE = (0, 0, 1.1, (-4.4, 0, 0), 62)
INSIDE_LIGHT = 1.5


def font(size, style="Regular", family="LiberationSans"):
    for name in (f"{family}-{style}.ttf", "DejaVuSans-Bold.ttf" if style == "Bold" else "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


class Studio:
    """One model in its neutral pose under the lamps of the website's turntable."""

    def __init__(self, path):
        self.model = mujoco.MjModel.from_xml_path(str(path))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.options = studio(self.model)
        self.lamp = self.model.vis.headlight.ambient.copy(), self.model.vis.headlight.diffuse.copy()
        set_background(self.model, PLATE)
        self.model.vis.map.znear = 0.004  # Some cameras stand between the arms.
        self.tip = self.data.site("mantle_tip").xpos[0]

    def photograph(self, size, azimuth, elevation, distance, lookat, fovy, orthographic=False, light=1.0):
        """Return the picture at OVERSAMPLE times *size*. The orthographic camera takes *fovy* in meters."""
        headlight = self.model.vis.headlight
        headlight.ambient[:], headlight.diffuse[:] = light * self.lamp[0], light * self.lamp[1]
        width, height = OVERSAMPLE * size[0], OVERSAMPLE * size[1]
        view = self.model.vis.global_
        view.offwidth, view.offheight, view.fovy, view.orthographic = width, height, fovy, orthographic
        camera = mujoco.MjvCamera()
        camera.azimuth, camera.elevation, camera.distance = azimuth, elevation, distance
        camera.lookat[:] = lookat
        with mujoco.Renderer(self.model, width=width, height=height) as renderer:
            renderer.update_scene(self.data, camera=camera, scene_option=self.options)
            for flag in ("mjRND_FOG", "mjRND_HAZE", "mjRND_REFLECTION", "mjRND_SHADOW"):
                renderer.scene.flags[getattr(mujoco.mjtRndFlag, flag)] = False
            return Image.fromarray(renderer.render())

    def skins(self):
        """Every skin vertex in the present pose, by the name of the skin."""
        scene = mujoco.MjvScene(self.model, maxgeom=self.model.ngeom + self.model.nskin + 100)
        camera = mujoco.MjvCamera()
        mujoco.mjv_updateScene(self.model, self.data, self.options, None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene)
        points = scene.skinvert.reshape(-1, 3)
        starts = zip(scene.skinvertadr, scene.skinvertnum, strict=True)
        return {self.model.skin(i).name: points[start : start + count] for i, (start, count) in enumerate(starts)}


def restore_previous(directory):
    """Unpack the model files of BASE, skins included, and return the path of the model."""
    files = [str(EXAMPLE / name) for name in ("model.xml", "surfaces.xml", "visual")]
    command = ["git", "-C", str(REPOSITORY_ROOT), "archive", "--format=zip", BASE, *files]
    archive = subprocess.check_output([*command, "examples/shared/still_seawater.xml"])
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        bundle.extractall(directory)
    return Path(directory) / EXAMPLE / "model.xml"


def page(size, title, note):
    """An empty sheet with its heading."""
    sheet = Image.new("RGB", size, PAGE)
    draw = ImageDraw.Draw(sheet)
    draw.text((46, 24), title, font=font(47, "Bold"), fill=INK)
    draw.text((size[0] - 46, 48), note, font=font(20), fill=MUTED, anchor="ra")
    draw.line((46, 96, size[0] - 46, 96), fill=RULE)
    return sheet, draw


def scale_bar(draw, left, bottom, meter):
    """Mark one meter, *meter* pixels long, in the lower left corner of a photograph."""
    draw.rectangle((left + 18, bottom - 20, left + 18 + meter, bottom - 17), fill=INK)
    draw.text((left + 18, bottom - 40), "1 m", font=font(15, "Bold"), fill=INK)


def strokes(line, broken, dash):
    """A line in one piece, or cut into dashes of the length *dash*. Each piece is a short line again."""
    if not broken:
        return [line]
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    starts = np.arange(0, along[-1], 1.6 * dash)
    places = [np.linspace(start, min(start + dash, along[-1]), 9) for start in starts]
    return [np.column_stack([np.interp(place, along, axis) for axis in line.T]) for place in places]


def outline(tip, half):
    """Lines of the evidence in meters, and whether each is broken. *half* picks the half width or the half height."""
    body = np.column_stack([tip - STATIONS[:, 0], STATIONS[:, half]])
    arms = np.column_stack([tip - CLOSED_CROWN[:, 0], CLOSED_CROWN[:, half]])
    lines = [(np.concatenate([body[::-1] * [1, -1], body]), False)]
    lines += [(arms * [1, side], True) for side in (1, -1)]
    if half == 1:  # Only the view from above shows the shape of the fins. Their roots lie inside the body.
        fin = np.concatenate([FIN_FRONT[1:], FIN_REAR[1:][::-1]])
        lines += [(fin * [1, side], False) for side in (1, -1)]
    return lines


def detail(destination, revised):
    photo = revised.photograph((1400, 730), *CLOSE_UP, light=INSIDE_LIGHT)
    photo.reduce(OVERSAMPLE).save(destination, quality=90, method=6)


def comparison(destination, previous, revised):
    """Both bodies through the same three cameras."""
    sheet = Image.new("RGB", (1464, 1274), PAGE)
    draw = ImageDraw.Draw(sheet)
    draw.text((36, 14), "Nanaimoteuthis haggarti", font=font(47, "Italic", "LiberationSerif"), fill=INK)
    draw.text((1428, 57), "8 m  ·  Free swimmer", font=font(21, "Bold"), fill=ACCENT, anchor="rs")
    rows = (
        ("Whole animal", (250, -22, 13.8, (-2.05, 0, 0), 19)),
        ("Head and fins", (250, -22, 8.2, (0.1, 0, 0), 19)),
        ("View into the arm crown", (10, 6, 2.9, (-5.0, 0, 0), 45)),
    )
    for column, (name, body) in enumerate((("Previous model", previous), ("Revised model", revised))):
        left = 36 + 706 * column
        draw.text((left, 76), name, font=font(25, "Bold"), fill=INK)
        for row, (label, view) in enumerate(rows):
            top = 118 + 374 * row
            sheet.paste(body.photograph((686, 358), *view).reduce(OVERSAMPLE), (left, top))
            if not column:
                width = draw.textlength(label, font=font(15, "Bold"))
                draw.rectangle((left + 9, top + 9, left + 25 + width, top + 34), fill=PAGE)
                draw.text((left + 17, top + 13), label, font=font(15, "Bold"), fill=ACCENT)
    notes = "MuJoCo · Neutral pose · Camera and lighting matched within each row"
    draw.text((36, 1246), f"{notes} · Previous model at commit {BASE[:8]}", font=font(18), fill=MUTED)
    sheet.save(destination, quality=90, method=6)


def anatomy(destination, previous, revised):
    """Both bodies from the side and from above, at 100 pixels to the meter, under one outline."""
    scale, width, left_end = 100, 840, -6.25
    zoom = scale * OVERSAMPLE
    sheet, draw = page((1800, 1040), "Nanaimoteuthis haggarti", "Anatomical model  /  MuJoCo neutral pose")
    views = (("from the side", 2, 0, 1.5, 300, 112), ("from above", 1, -90, 1.75, 350, 508))
    columns = (("Previous", "Arms", previous, PREVIOUS_MOUTH), ("Revised", "Arms and web", revised, STATIONS[-1, 0]))
    for column, (name, arms, body, mouth) in enumerate(columns):
        left = 46 + 868 * column
        skins = body.skins()
        points = np.concatenate(list(skins.values()))
        across, high = np.ptp(points[points[:, 0] < body.tip - mouth], axis=0)[1:]
        captions = (
            f"{np.ptp(points[:, 0]):.2f} m long. Mouth {mouth:.2f} m behind the mantle tip. "
            f"{arms} {high:.2f} m from top to bottom.",
            f"Fins {np.ptp(skins['paired_fins'][:, 1]):.2f} m from tip to tip. {arms} {across:.2f} m across.",
        )
        for (view, half, elevation, up, height, top), caption in zip(views, captions, strict=True):
            middle = (left_end + width / scale / 2, 0, 0)
            photo = body.photograph((width, height), 90, elevation, 12, middle, height / scale, orthographic=True)
            pen = ImageDraw.Draw(photo)
            pieces = []
            for line, broken in outline(body.tip, half):
                pixels = np.column_stack([line[:, 0] - left_end, up - line[:, 1]]) * zoom
                pieces += strokes(pixels, broken, 0.13 * zoom)
            # A pale edge keeps the line visible on the dark skin.
            for color, thickness in ((PAGE, 4), (EVIDENCE, 2)):
                for piece in pieces:
                    pen.line(piece.ravel().tolist(), fill=color, width=thickness * OVERSAMPLE, joint="curve")
            draw.text((left, top), f"{name} body, {view}", font=font(24, "Bold"), fill=INK)
            sheet.paste(photo.reduce(OVERSAMPLE), (left, top + 36))
            draw.text((left, top + 36 + height + 10), caption, font=font(18), fill=MUTED)
            scale_bar(draw, left, top + 36 + height, scale)
        # The arms hide the mouth, so a mark below the body shows its place.
        x = left + (body.tip - mouth - left_end) * scale
        draw.line((x, 366, x, 410), fill=INK, width=2)
        draw.text((x, 414), "mouth", font=font(15, "Bold"), fill=INK, anchor="ma")
    legend = ((46, "Mantle, head and fins", False), (330, "Closed arms and web with the water between", True))
    for x, words, broken in legend:
        for piece in strokes(np.array([(x, 973), (x + 60, 973)], dtype=float), broken, 13):
            draw.line(piece.ravel().tolist(), fill=EVIDENCE, width=3)
        draw.text((x + 76, 962), words, font=font(18), fill=INK)
    note = "Outlines estimated from living finned octopuses and enlarged to 8 m. Only lower jaws of this animal are fossil."
    draw.text((46, 994), note, font=font(18), fill=MUTED)
    sheet.save(destination, optimize=True)


def crown(destination, previous, revised):
    """The arm crown from behind, at one scale for both bodies, and a closer view into the revised one."""
    sheet, draw = page((1800, 780), "View into the arm crown", "Nanaimoteuthis haggarti  /  MuJoCo neutral pose")
    side, span = 556, 3.4
    behind = (0, 0, 12, (-3, 0, 0), span, True)
    cirri = SUCKERS[SUCKERS[:, 2] > 0, 2]
    row = f"Each arm bears {len(SUCKERS)} suckers in one row, up to {1000 * SUCKERS[:, 1].max():.0f} mm across,"
    pairs = f"and {len(cirri)} pairs of cirri, up to {cirri.max():.1f} m long."
    panels = (
        ("Previous body, from behind", previous, behind, ["One arm lies on the upper midline and one on the lower."]),
        ("Revised body, from behind", revised, behind, ["Same scale. No arm lies on a midline."]),
        ("Revised body, closer", revised, (*INSIDE, False, INSIDE_LIGHT), [row, pairs]),
    )
    for column, (title, body, view, captions) in enumerate(panels):
        left = 46 + 576 * column
        draw.text((left, 112), title, font=font(24, "Bold"), fill=INK)
        sheet.paste(body.photograph((side, side), *view).reduce(OVERSAMPLE), (left, 148))
        for line, caption in enumerate(captions):
            draw.text((left, 714 + 24 * line), caption, font=font(18), fill=MUTED)
        if view is behind:
            scale_bar(draw, left, 148 + side, side / span)
    sheet.save(destination, optimize=True)


def publish(picture, destination, *bodies, stage=None):
    """Draw beside the published file and replace it at the end, so an interrupted run leaves it whole."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=stage or destination.parent) as temp:
        picture(Path(temp) / destination.name, *bodies)
        (Path(temp) / destination.name).replace(destination)
    print(f"{destination} {destination.stat().st_size:,} bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parts", nargs="*", help=f"{', '.join(PARTS)}; all of them when omitted")
    add_site_option(parser)
    args = parser.parse_args()
    parts = set(args.parts) or set(PARTS)
    if unknown := parts - set(PARTS):
        parser.error(f"unknown part(s): {', '.join(sorted(unknown))}")
    site = site_checkout(args.site) if "detail" in parts else None
    revised = Studio(REPOSITORY_ROOT / EXAMPLE / "model.xml")
    if site:
        publish(detail, site / "static/img/animals/nanaimoteuthis_haggarti-detail.webp", revised, stage=site)
    pairs = {
        "comparison": (comparison, MEDIA / "nanaimoteuthis_haggarti-comparison.webp"),
        "anatomy": (anatomy, FIGURES / "anatomy.png"),
        "crown": (crown, FIGURES / "crown.png"),
    }
    if wanted := [pairs[part] for part in PARTS if part in parts & pairs.keys()]:
        with TemporaryDirectory() as history:
            previous = Studio(restore_previous(history))
        for picture, destination in wanted:
            publish(picture, destination, previous, revised)


if __name__ == "__main__":
    main()
