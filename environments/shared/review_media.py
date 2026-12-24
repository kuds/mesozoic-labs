"""Matched reconstruction plates, synchronized quadruped contact overlays and the website option of the media tools."""

import argparse
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from environments.shared.paths import REPOSITORY_ROOT

#: The website checkout that the media tools write into, unless --site names another.
DEFAULT_SITE = REPOSITORY_ROOT.parent / "website"

WIDTH, HEIGHT, FPS = 800, 400, 25
FOOT_ROWS = ("Left hind", "Left fore", "Right hind", "Right fore")
PAPER, INK, ACCENT = "#f6f6f0", "#26332f", "#267460"


def add_site_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--site", type=Path, default=DEFAULT_SITE, help="website checkout to write into (default: %(default)s)"
    )


def site_checkout(site: Path) -> Path:
    """Stop before any rendering when *site* is not a checkout of the website."""
    if not (site / "docusaurus.config.ts").is_file():
        raise SystemExit(f"No website checkout at {site}. Clone the website there, or name its folder with --site.")
    return site.resolve()


def keep_ramps(renderer: mujoco.Renderer) -> None:
    """Draw narrow color ramps at full resolution, as tools/export_specimens.py exports them.

    A skin looks up its tones in a ramp a few pixels wide. OpenGL draws small surfaces from reduced copies of their
    texture, and a reduced ramp mixes in tones that the surface does not have. Call this right after the renderer is
    made, while its OpenGL context is current.
    """
    from OpenGL import GL  # installed with MuJoCo

    model = renderer.model
    for index in range(model.ntex):
        flat = model.tex_type[index] == mujoco.mjtTexture.mjTEXTURE_2D
        if flat and min(model.tex_width[index], model.tex_height[index]) <= 32:
            GL.glBindTexture(GL.GL_TEXTURE_2D, int(renderer._mjr_context.texture[index]))
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def plate(title, columns, rows):
    """Each row contains a pair of registered images captured at the same instant."""
    margin, gutter, header, label = 16, 8, 79, 29
    sheet = Image.new("RGB", (2 * WIDTH + 2 * margin + gutter, header + len(rows) * (HEIGHT + label) + margin), PAPER)
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, 8), title, fill=INK, font=font(25))
    for i, name in enumerate(columns):
        draw.text((margin + i * (WIDTH + gutter), 46), name, fill=ACCENT, font=font(19))
    for j, (name, pair) in enumerate(rows):
        top = header + j * (HEIGHT + label)
        draw.text((margin, top), name, fill=INK, font=font(16))
        for i, photo in enumerate(pair):
            sheet.paste(photo, (margin + i * (WIDTH + gutter), top + label))
    return sheet


def contact_panel(time, contacts, load_label):
    """Rasterize the entire measured contact record independently of video frame rate."""
    panel = Image.new("RGB", (WIDTH, 160), PAPER)
    draw = ImageDraw.Draw(panel)
    x0, x1 = 124, WIDTH - 16
    draw.text((14, 6), load_label, font=font(16), fill=INK)
    times = np.linspace(time[0], time[-1], x1 - x0 + 1)
    indices = np.minimum(np.searchsorted(time, times), len(time) - 1)
    for i, label in enumerate(FOOT_ROWS):
        y = 36 + i * 25
        draw.text((14, y - 3), label, fill=INK, font=font(15))
        draw.rectangle((x0, y, x1, y + 13), fill="#d9dfd7")
        for col in np.flatnonzero(contacts[indices, i]):
            draw.line((x0 + col, y, x0 + col, y + 13), fill=ACCENT)
    for t in range(0, int(time[-1]) - 1, 5):
        x = x0 + round((x1 - x0) * t / time[-1])
        draw.text((x, 135), f"{t} s", font=font(13), fill=INK)
    draw.text((x1, 135), f"{time[-1]:.1f} s", anchor="ra", font=font(13), fill=INK)
    return panel, x0, x1


def write_replay(times, contacts, walk_start, render_sample, destination, load_label, poster=None):
    """Encode poses and contacts sampled on one clock. Contact columns follow FOOT_ROWS."""
    panel, x0, x1 = contact_panel(times, contacts, load_label)
    dims = (WIDTH, HEIGHT + panel.height)
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{dims[0]}x{dims[1]}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(destination),
    ]
    title_font = font(18)
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        with encoder.stdin:
            for t in np.arange(0, times[-1], 1 / FPS):
                # Use the nearest actual sample (never interpolate across touchdowns).
                idx = int(np.argmin(np.abs(times - t)))
                photo = render_sample(idx)
                page = Image.new("RGB", dims, PAPER)
                page.paste(photo)
                page.paste(panel, (0, HEIGHT))
                draw = ImageDraw.Draw(page)
                cursor = x0 + round((x1 - x0) * (times[idx] - times[0]) / (times[-1] - times[0]))
                draw.line((cursor, HEIGHT + 29, cursor, HEIGHT + 126), fill="#a4311f", width=3)
                for i, loaded in enumerate(contacts[idx]):
                    y = HEIGHT + 36 + 25 * i
                    draw.ellipse((97, y, 110, y + 13), fill=ACCENT if loaded else PAPER, outline=ACCENT)
                phase = "Stand" if times[idx] < walk_start else "Reference walk"
                label = f"{phase}   /   {times[idx]:5.2f} s"
                draw.rectangle((10, 10, 25 + draw.textlength(label, font=title_font), 42), fill=PAPER)
                draw.text((17, 14), label, font=title_font, fill=INK)
                if t == 0 and poster is not None:
                    page.save(poster, quality=90)
                encoder.stdin.write(page.tobytes())
        if encoder.wait():
            raise RuntimeError("FFmpeg failed to encode the stand-to-walk replay")
