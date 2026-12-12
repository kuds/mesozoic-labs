"""Render one uninterrupted nominal TrikeEnv hold with the passive skin."""

import argparse
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LP_NUM_THREADS", "2")

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .hide import costume
from .idle_check import DURATION, hold, make_env

FPS, W, H = 25, 960, 540
TITLES = {"idle": "Standing quietly", "curious": "A curious look", "graze": "Browsing", "alert": "On alert"}


def poses(model):
    """Sample the same zero-action episode as idle_check at exact video frame times."""

    def joints(m):
        return [(m.joint(i).name, m.jnt_type[i]) for i in range(m.njnt)]

    trace = []

    def capture(env, info):
        cue = info["expression"]
        index = trace[-1][1] + (cue != trace[-1][2]) if trace else 1
        trace.append((env.data.qpos.copy(), index, cue, info["tilt_deg"]))

    env = make_env(mode="auto", seed=600)
    try:
        if joints(model) != joints(env.model) or env.action_space.shape != (12,):
            raise ValueError("Check the costume joints and the leg action layout")
        stride = round(1 / (FPS * env.dt))
        if not np.isclose(stride * env.dt, 1 / FPS):
            raise ValueError("Frame times must fall on control steps")
        info = hold(env, on_step=capture)
        if info["termination"] or len(trace) != DURATION * FPS * stride:
            raise RuntimeError(f"Idle hold ended at {info['time_s']} s ({info['termination'] or 'truncated'})")
        return trace[stride - 1 :: stride]
    finally:
        env.close()


def annotate(frame, index, cue, tilt):
    im = Image.fromarray(frame)
    pen = ImageDraw.Draw(im)
    title = "Settling back" if cue == "idle" and index > 1 else TITLES[cue]

    def text(x, y, label, size, bold=False, anchor="lm", fill="#1d3633"):
        font = ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
        pen.text((x, y), label, font=font, anchor=anchor, fill=fill)

    pen.ellipse((24, 22, 62, 60), fill="#1d413b")
    text(43, 41, f"{index:02d}", 15, True, "mm", "#fcfbeb")
    text(74, 30, title, 20, True)
    text(75, 54, f"12 zero leg actions   •   Chassis tilt {tilt:.2f}°", 14)
    text(W - 26, 28, "TRICERATOPS    /    60 CM", 14, True, "rm")
    text(W - 26, 50, "Simulation   •   Real time", 14, anchor="rm")
    return im


def render(out):
    model = costume()
    trace = poses(model)
    data = mj.MjData(model)
    options = mj.MjvOption()
    options.geomgroup[5] = 0
    options.sitegroup[:] = 0
    options.flags[mj.mjtVisFlag.mjVIS_RANGEFINDER] = 0
    # A fixed camera keeps the feet, tail and full sweep of the horns in view.
    cam = mj.MjvCamera()
    cam.lookat[:] = [0.035, 0, 0.293]
    cam.azimuth, cam.elevation, cam.distance = 114, -7, 1.40
    command = (
        f"ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgb24 -s {W}x{H} -framerate {FPS} -i - "
        "-an -vcodec libx264 -pix_fmt yuv420p -crf 16 -threads 2 -movflags +faststart"
    )
    with (
        mj.Renderer(model, H, W) as renderer,
        subprocess.Popen([*command.split(), str(out)], stdin=subprocess.PIPE) as encoder,
    ):
        for qpos, index, cue, tilt in trace:
            data.qpos[:] = qpos
            mj.mj_forward(model, data)
            renderer.update_scene(data, camera=cam, scene_option=options)
            encoder.stdin.write(annotate(renderer.render(), index, cue, tilt).tobytes())
    if encoder.returncode:
        raise RuntimeError("Could not encode idle replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    render(parser.parse_args().out)
