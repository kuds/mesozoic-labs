"""Render the nominal neutral hold with four measured disturbances."""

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
from .hold_check import PULSES, WIDTH, trial
from .idle_replay import FPS, H, W

SECONDS, FORCE, BAND = 12, 10, 68
DIRECTIONS = {(1, 0): "Forward", (-1, 0): "Backward", (0, 1): "Left", (0, -1): "Right"}


def poses(model, policy=None):
    trace = []
    origin = None

    def capture(env, info):
        nonlocal origin
        if not trace:
            if not np.isclose(env.dt * FPS, 0.5) or [model.joint(i).name for i in range(model.njnt)] != [
                env.model.joint(i).name for i in range(env.model.njnt)
            ]:
                raise ValueError("Check the sample rate and costume joint layout")
        d, t = env.data, info["time_s"]
        if origin is None and t >= 0.5:
            origin = d.qpos[:2].copy()
        drift = None if origin is None else 1000 * np.linalg.norm(d.qpos[:2] - origin)
        active = np.any(d.xfrc_applied[env._chassis, :2])
        trace.append(
            (d.qpos.copy(), t, info["hold_settled"], info["tilt_deg"], drift, d.sensordata[env._touch_adr], active)
        )

    result = trial(seed=600, force=FORCE, seconds=SECONDS, on_step=capture, policy=policy)
    if not result["passed"] or len(trace) != SECONDS * FPS * 2:
        raise RuntimeError(result)
    if policy is not None:
        print(result, flush=True)
    # Each video frame represents two control steps. Sample at its midpoint.
    return trace[::2]


def ppo_poses(model, run_dir):
    """Load a trusted checkpoint and frozen observation statistics as in hold_eval."""
    from hardware.triceratops_build.rl.hold import hold_env

    from .hold_eval import load_policy

    env = hold_env(SECONDS, residuals=True)
    try:
        policy, steps = load_policy(run_dir, env)
        return poses(model, policy), steps
    finally:
        env.close()


def annotate(frame, t, quiet, tilt, drift, loads, active, steps=None):
    im = Image.new("RGB", (W, H), "#193d39")
    im.paste(Image.fromarray(frame), (0, BAND))
    pen = ImageDraw.Draw(im)

    def text(x, y, string, size=15, bold=False, color="#f9f6e9", anchor="lm"):
        font = ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
        pen.text((x, y), string, font=font, anchor=anchor, fill=color)

    text(24, 22, "Neutral hold" if steps is None else "PPO hold", 21, True)
    if steps is not None:
        text(147, 23, f"{steps:,} steps", 14, color="#abe1bd")
    text(24, 47, "60 cm   /   Real-time simulation", 14)
    text(300, 22, f"{t:.2f} s", 18, True)
    text(300, 47, "Quiet" if quiet else "Settling", color="#abe1bd" if quiet else "#ffcb84")
    text(W - 24, 22, f"Tilt   {tilt:.3f}°", anchor="rm")
    text(W - 24, 47, "Drift   —" if drift is None else f"Drift   {drift:.3f} mm", anchor="rm")
    pulse = next(((i, x, y) for i, (start, x, y) in enumerate(PULSES, 1) if start < t <= start + 1), None)
    if pulse:
        index, x, y = pulse
        label = f"{index} / 4    {DIRECTIONS[x, y]} push"
        state = "Applied" if active else "Released"
        detail = f"{FORCE} N   •   {WIDTH * 1000:.0f} ms   •   {state}"
    else:
        label = "Four-way push test"
        detail = "Standing at rest" if t < PULSES[0][0] else "Holding position"
    pen.rounded_rectangle((434, 7, 714, 61), radius=9, fill="#aa481f" if active else "#2f5752")
    text(574, 22, label, 16, True, anchor="mm")
    text(574, 46, detail, 14, anchor="mm")

    for i, (name, load) in enumerate(zip(("Left fore", "Right fore", "Left hind", "Right hind"), loads)):
        x = 24 + i * (W // 4)
        text(x, H - 45, name)
        text(x + 192, H - 45, f"{load:.1f} N", bold=True, anchor="rm")
        pen.rounded_rectangle((x, H - 26, x + 192, H - 17), radius=4, fill="#44635e")
        pen.rounded_rectangle((x, H - 26, x + 192 * load / 60, H - 17), radius=4, fill="#abe1bd")
    return im


def render(out, run_dir=None):
    model = costume()
    trace, steps = (poses(model), None) if run_dir is None else ppo_poses(model, run_dir)
    data = mj.MjData(model)
    options = mj.MjvOption()
    options.geomgroup[5] = 0
    options.sitegroup[:] = 0
    options.flags[mj.mjtVisFlag.mjVIS_RANGEFINDER] = 0
    cam = mj.MjvCamera()
    cam.lookat[:] = [0.035, 0, 0.277]
    cam.azimuth, cam.elevation, cam.distance = 119, -7, 1.36
    command = (
        f"ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgb24 -s {W}x{H} -framerate {FPS} -i - "
        "-an -vcodec libx264 -pix_fmt yuv420p -crf 16 -threads 2 -movflags +faststart"
    )
    with (
        mj.Renderer(model, H - 2 * BAND, W) as renderer,
        subprocess.Popen([*command.split(), str(out)], stdin=subprocess.PIPE) as encoder,
    ):
        for qpos, *readings in trace:
            data.qpos[:] = qpos
            mj.mj_forward(model, data)
            renderer.update_scene(data, camera=cam, scene_option=options)
            encoder.stdin.write(annotate(renderer.render(), *readings, steps=steps).tobytes())
    if encoder.returncode:
        raise RuntimeError("Could not encode hold replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--run-dir", type=Path, help="Use a trusted local neutral PPO run instead of zero actions")
    args = parser.parse_args()
    render(args.out, args.run_dir)
