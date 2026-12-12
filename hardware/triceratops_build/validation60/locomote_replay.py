"""Render a continuous 20 s locomotion simulation of the 60 cm build.

Seed 1201 requests 0.1125 m/s straight ahead for the full trial. The replay
shows the stride-mean speed, forward distance and four simulated foot loads.
Use direct PPO by default or --guided for a gait-assisted checkpoint.
"""

import argparse
import os
import subprocess
from pathlib import Path
from typing import NamedTuple

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LP_NUM_THREADS", "1")

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .hide import costume
from .hold_replay import BAND, FPS, H, W
from .locomote import make_env
from .locomote_eval import SECONDS, trial

SPEED = 0.1125


class Frame(NamedTuple):
    qpos: np.ndarray
    time: float
    speed: float
    distance: float
    loads: np.ndarray


def poses(model, env, policy):
    def joints(m):
        return [(m.joint(i).name, m.jnt_type[i]) for i in range(m.njnt)]

    if joints(model) != joints(env.model):
        raise ValueError("Check the costume joint layout")
    stride = round(1 / (FPS * env.dt))
    if not np.isclose(stride * env.dt, 1 / FPS):
        raise ValueError("Frame times must fall on control steps")
    trace = []

    def capture(e, info):
        d = e.data
        trace.append(
            Frame(
                d.qpos.copy(),
                info["time_s"],
                info["actual_v_x_mean"],
                d.xpos[e._chassis, 0],
                d.sensordata[e._touch_adr].copy(),
            )
        )

    result = trial(env, policy, seed=1201, speed=SPEED, offset=0.0, on_step=capture)
    if not result["complete"] or len(trace) != SECONDS * FPS * stride:
        raise RuntimeError(f"Locomotion trial ended early. Review the result before replaying it. {result}")
    print(result, flush=True)
    return trace[stride - 1 :: stride]


def annotate(frame, sample, guided, scale, refined=False):
    im = Image.new("RGB", (W, H), "#193d39")
    im.paste(Image.fromarray(frame), (0, BAND))
    pen = ImageDraw.Draw(im)

    def text(x, y, label, size=15, bold=False, color="#f9f6e9", anchor="lm"):
        font = ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
        pen.text((x, y), label, font=font, anchor=anchor, fill=color)

    text(24, 22, "Gait + PPO" if guided else "PPO", 21, True)
    if refined:
        text(168, 23, "Refined", 14, color="#abe1bd")
    text(24, 47, "60 cm   /   Real-time simulation", 14)
    for x, label, value in (
        (350, "Command", f"{SPEED:.4f} m/s"),
        (530, "Stride mean", f"{sample.speed:.4f} m/s"),
        (705, "Distance", f"{sample.distance:z.3f} m"),
        (870, "Time", f"{sample.time:.2f} s"),
    ):
        text(x, 20, label, 14, color="#abe1bd", anchor="mm")
        text(x, 46, value, 18, True, anchor="mm")

    for i, (name, load) in enumerate(zip(("Left fore", "Right fore", "Left hind", "Right hind"), sample.loads)):
        x = 24 + i * (W // 4)
        text(x, H - 45, name)
        text(x + 192, H - 45, f"{load:.1f} N", bold=True, anchor="rm")
        pen.rounded_rectangle((x, H - 26, x + 192, H - 17), radius=4, fill="#44635e")
        width = round(192 * load / scale)
        if width > 0:
            pen.rounded_rectangle((x, H - 26, x + width, H - 17), radius=min(4, width // 2), fill="#abe1bd")
    return im


def render(out, run_dir, guided=False, refined=False):
    from .train_locomote import load_policy

    model = costume()
    guided = guided or refined
    env = make_env(guided=guided, refined=refined)
    try:
        trace = poses(model, env, load_policy(run_dir, env))
    finally:
        env.close()

    # Smooth only the camera's forward travel. Lateral drift and weight shifts stay visible.
    window = np.hanning(2 * FPS + 1)
    x = np.pad([sample.distance for sample in trace], FPS, mode="edge")
    track = np.convolve(x, window / window.sum(), mode="valid")
    scale = max(100, 10 * np.ceil(max(sample.loads.max() for sample in trace) / 10))
    data = mj.MjData(model)
    options = mj.MjvOption()
    options.geomgroup[5] = 0
    options.sitegroup[:] = 0
    options.flags[mj.mjtVisFlag.mjVIS_RANGEFINDER] = 0
    cam = mj.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = 120, -11, 1.42
    lights_x = model.light_pos[:, 0].copy()
    command = (
        f"ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgb24 -s {W}x{H} -framerate {FPS} -i - "
        "-an -vcodec libx264 -pix_fmt yuv420p -crf 16 -threads 1 -movflags +faststart"
    )
    with (
        mj.Renderer(model, H - 2 * BAND, W) as renderer,
        subprocess.Popen([*command.split(), str(out)], stdin=subprocess.PIPE) as encoder,
    ):
        for sample, position in zip(trace, track, strict=True):
            data.qpos[:] = sample.qpos
            # Keep the directional shadow map centered on the body throughout the walk.
            model.light_pos[:, 0] = lights_x + position
            mj.mj_forward(model, data)
            cam.lookat[:] = [position + 0.055, 0, 0.275]
            renderer.update_scene(data, camera=cam, scene_option=options)
            encoder.stdin.write(annotate(renderer.render(), sample, guided, scale, refined).tobytes())
    if encoder.returncode:
        raise RuntimeError("Could not encode locomotion replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="Output MP4, 960 × 540 at 25 fps (requires ffmpeg)")
    parser.add_argument("--run-dir", type=Path, required=True, help="Trusted local locomotion PPO run")
    parser.add_argument("--guided", action="store_true", help="Replay gait-assisted PPO residuals")
    parser.add_argument(
        "--refined", action="store_true", help="Use revised roll timing and walking gains (implies --guided)"
    )
    args = parser.parse_args()
    render(args.out, args.run_dir, args.guided, args.refined)
