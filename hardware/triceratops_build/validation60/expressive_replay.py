"""Render the four expressive trials after solving their full dynamics."""

import argparse
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LP_NUM_THREADS", "2")

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

if __package__:
    from .expression import NOMINAL, measure, smooth
    from .hide import costume
else:
    from expression import NOMINAL, measure, smooth
    from hide import costume


FPS, W, H = 25, 1280, 720
# start, duration (s), labels
SCENES = {
    "notice": (0.16, 6.92, "A curious glance", "Head, jaw and eyelids"),
    "amble": (0.56, 6.80, "An unhurried walk", "Four beats per stride"),
    "follow": (0.16, 7.92, "Looking into a turn", "Left arc"),
    "purposeful": (0.64, 9.96, "Picking up the pace", "Four beats per stride"),
}


def camera(name, progress, track):
    cam = mj.MjvCamera()
    cam.lookat[:] = [*track, 0.285]
    u = smooth(progress)
    if name == "notice":
        cam.lookat[:] = [0.349, -0.020, 0.44]
        cam.azimuth, cam.elevation, cam.distance = 102 + 19 * u, -7, 0.716 + 0.055 * u
    elif name == "amble":
        cam.azimuth, cam.elevation, cam.distance = 120 - 21 * u, -9, 1.59 - 0.09 * u
    elif name == "follow":
        cam.azimuth, cam.elevation, cam.distance = 156 + 9 * u, -17, 1.74 - 0.08 * u
    else:
        cam.azimuth, cam.elevation, cam.distance = 88 + 22 * u, -7, 1.50 + 0.06 * u
    return cam


def annotate(render, index, name, row):
    im = Image.fromarray(render)
    pen = ImageDraw.Draw(im, "RGBA")
    _, _, title, subtitle = SCENES[name]
    if name == "follow":
        subtitle += f"   /   {np.rad2deg(row['yaw_rad_s']):.1f}°/s mean"
    elif name != "notice":
        subtitle += f"   /   {row['mps']:.3f} m/s mean"

    def text(x, y, string, size, weight="Regular", anchor="lm", fill="#1d3633"):
        font = ImageFont.truetype(f"DejaVuSans{'-Bold' if weight == 'Bold' else ''}.ttf", size)
        pen.text((x, y), string, font=font, anchor=anchor, fill=fill)

    pen.rounded_rectangle((32, 30, 76, 74), radius=22, fill="#1d413b")
    text(54, 52, f"{index:02d}", 17, "Bold", "mm", "#fcfbeb")
    text(91, 42, title, 24, "Bold")
    text(92, 70, subtitle, 17)
    text(W - 38, 40, "TRICERATOPS    /    60 CM", 16, "Bold", "rm")
    text(W - 38, 65, "Simulation   •   Real time", 16, anchor="rm")
    return im


def render(out, proof=False):
    if proof:
        out.mkdir(exist_ok=True, parents=True)
    m = costume()
    d = mj.MjData(m)
    options = mj.MjvOption()
    options.geomgroup[5] = 0
    options.sitegroup[:] = 0
    options.flags[mj.mjtVisFlag.mjVIS_RANGEFINDER] = 0
    if not proof:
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
            f"{W}x{H}",
            "-framerate",
            str(FPS),
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "16",
            "-threads",
            "2",
            "-movflags",
            "+faststart",
            str(out),
        ]
        process = subprocess.Popen(command, stdin=subprocess.PIPE)
    with mj.Renderer(m, H, W) as rnd:
        for index, (name, (start, duration, _, _)) in enumerate(SCENES.items(), 1):
            poses = []
            row, _ = measure(NOMINAL, name, frames=poses)
            if row["fell"] or row["body_contact"] or row["self_contact"] or row["any_air_ms"]:
                raise ValueError(f"Review {name} before rendering")
            print(name, row["mps"], row["landings"], flush=True)
            positions = np.array(poses)
            n = round(FPS * duration)
            for i in range(n):
                if proof and i not in (0, n // 5, 2 * n // 5, n // 2, 3 * n // 4, n - 1):
                    continue
                k = round((start + i / FPS) / NOMINAL.dt)
                d.qpos[:] = positions[k]
                mj.mj_forward(m, d)
                # Track travel while leaving the lateral weight transfers visible.
                track = positions[max(k - 490, 0) : k + 491, :2].mean(axis=0)
                cam = camera(name, i / (n - 1), track)
                rnd.update_scene(d, camera=cam, scene_option=options)
                im = annotate(rnd.render(), index, name, row)
                if proof:
                    im.save(out / f"{index}-{i:03}.png")
                else:
                    process.stdin.write(im.tobytes())
    if not proof:
        process.stdin.close()
        if process.wait():
            raise RuntimeError("Could not encode replay")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--proof", action="store_true", help="Write sample frames to a directory instead of encoding")
    args = p.parse_args()
    render(args.out, args.proof)
