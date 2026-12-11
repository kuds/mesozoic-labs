"""Render selected 15.5 kg simulation excerpts. Requires Pillow, DejaVu Sans and ffmpeg.

Run python validation60/replay.py /tmp/Triceratops-60cm.mp4 on an EGL-capable host.
Add --burst for the short run from standing, its stop and a slow-motion replay.
The trial callback observes the simulated state without changing its inputs or timing.
"""

import argparse
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LP_NUM_THREADS", "1")

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

if __package__:
    from .burst import RAMP, STRIDES
    from .trials import CASES, CORNERS, GAITS, build, trial
else:
    from burst import RAMP, STRIDES
    from trials import CASES, CORNERS, GAITS, build, trial

CASE = next(c for c in CASES if c.name == "design")
FPS, W, H, TOP, SCENE = 25, 960, 540, 60, 396
DARK, TEAL, LIGHT = "#102633", "#61e6c6", "#c3d6e1"
# motion, title, first steady-state time (s), output frames, azimuth, elevation, distance
CLIPS = (
    ("stand", "Stand", 3.0, 55, 128, -19, 1.20),
    ("walk", "Walk", 3.0, 105, 107, -12, 1.12),
    ("brisk", "Brisk walk", 3.0, 90, 97, -11, 1.10),
    ("left", "Left pivot", 3.0, 145, 145, -53, 1.74),
    ("trot", "Trot", 3.0, 100, 99, -10, 1.10),
    ("run", "Run experiment", 3.0, 60, 104, -10, 1.10),
)


def record(name, **kwargs):
    """Use contact data from the position stage, before mj_step integrates qpos."""
    poses, hits, airborne = [], [], []
    soles = None

    def capture(i, m, d):
        nonlocal soles
        if i == 0:
            soles = [m.geom(c + "_sole").id for c in CORNERS]
            poses.append(m.qpos0.copy())
        poses.append(d.qpos.copy())
        # Only sole-to-floor contacts are possible in the screened clips, verified below.
        pairs = d.contact.geom
        hits.append([s in pairs for s in soles])
        airborne.append(d.ncon == 0)

    summary = trial(CASE, name, capture=capture, **kwargs)
    if summary["fell"] or summary["body_contact"] or summary["self_contact"]:
        raise ValueError(f"{name} requires review before replay")
    return summary, np.array(poses[:-1]), np.array(hits), np.array(airborne)


def caption(frame, fonts, row, title, contacts, air, i, slow):
    poster = Image.new("RGB", (W, H), DARK)
    poster.paste(Image.fromarray(frame), (0, TOP))
    pen = ImageDraw.Draw(poster)

    def text(x, y, label, size, color="white", anchor="lm"):
        pen.text((x, y), label, font=fonts[size], fill=color, anchor=anchor)

    text(22, 29, "SIMULATION", 17, TEAL)
    text(164, 29, f"Triceratops   /   60 cm   /   {row['mass_kg']:.1f} kg", 17, LIGHT)
    text(935, 29, f"{'0.25×' if slow else '1×'}   •   {i * CASE.dt:.2f} s", 17, LIGHT, "rm")
    name = row["motion"]
    if "ramp_s" in row:
        elapsed = i * CASE.dt - 0.5 - CASE.delay
        if elapsed < 0:
            title = "Ready"
        elif elapsed < RAMP:
            title = "Accelerating"
        elif elapsed < RAMP + row["full_s"]:
            title = "Running burst"
        elif elapsed < row["command_s"]:
            title = "Slowing down"
        else:
            title = "Return to stand"
        metric = f"{row['x_m']:.2f} m travelled" if not slow else f"{row['mps']:.3f} m/s mean"
        if slow:
            title = "Flight replay"
    elif name == "stand":
        metric = "Four-foot hold"
    elif name == "left":
        metric = f"{row['yaw_rad_s']:.3f} rad/s mean"
    else:
        metric = f"{row['mps']:.3f} m/s mean"
    text(22, 482, title, 24, "#ffcd7e" if name == "run" else "white")
    text(23, 514, metric, 17, LIGHT)
    text(300, 482, "Floor contact", 17, LIGHT)
    if air[i]:
        text(300, 514, "AIRBORNE", 17, "#ffcd7e")
    else:
        text(300, 514, f"{contacts[i].sum()} of 4 feet", 17, TEAL)
    # Display one second of contact history, with a time cursor on the rendered frame.
    for n, label in enumerate(("L fore", "R fore", "L hind", "R hind")):
        y = 467 + 20 * n
        text(467, y + 1, label, 13)
        pen.ellipse((521, y - 5, 531, y + 5), fill=TEAL if contacts[i, n] else "#516977")
        pen.rectangle((552, y - 5, 936, y + 5), fill="#294351")
        half = round(0.5 / CASE.dt)
        lo = max(0, i - half)
        edges = np.diff(np.r_[0, contacts[lo : i + half, n], 0].astype(int))
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            x0 = 552 + (lo - i + half) * 192 / half
            pen.rectangle((x0 + a * 192 / half, y - 5, x0 + b * 192 / half, y + 5), fill=TEAL)
    pen.line((744, 458, 744, 536), fill="#ffb355", width=3)
    return poster


def replay(stream, burst=False):
    fonts = {n: ImageFont.truetype("DejaVuSans-Bold.ttf" if n == 24 else "DejaVuSans.ttf", n) for n in (13, 17, 24)}
    clips = (("run", "Burst", 0.0, 0, 100, -13, 1.76),) if burst else CLIPS
    for name, title, start, count, az, el, dist in clips:
        if burst:
            row, qpos, hits, air = record(name, cycles=STRIDES, burst_ramp=RAMP)
            count = round(len(qpos) * CASE.dt * FPS)
        else:
            row, qpos, hits, air = record(name)
        print(title, row["mps"], row["yaw_rad_s"], row["flight_ms"], flush=True)
        m = build(CASE, GAITS[name])
        # Render a separate scene so the display configuration cannot alter the trial.
        m.vis.quality.shadowsize = 1024
        m.vis.quality.offsamples = 0
        d = mj.MjData(m)
        camera = mj.MjvCamera()
        camera.distance = dist
        camera.elevation = el
        opt = mj.MjvOption()
        opt.sitegroup[:] = 0
        with mj.Renderer(m, width=W, height=SCENE) as renderer:
            for slow in [False, True] if name == "run" else [False]:
                for index in range(96 if slow else count):
                    t = (2.12 if burst and slow else start) + index / (FPS * (4 if slow else 1))
                    i = round(t / CASE.dt)
                    d.qpos[:] = qpos[i]
                    mj.mj_forward(m, d)
                    if (d.ncon == 0) != air[i]:
                        raise ValueError(f"Contact phase mismatch in {name} at {t}")
                    camera.azimuth = az - (18 * index / count if name == "stand" else 0)
                    if burst:
                        row["x_m"] = max(0, qpos[i, 0] - qpos[round((0.5 + CASE.delay) / CASE.dt), 0])
                    if burst and not slow:
                        camera.lookat[:2] = (row["travel_x_m"] / 2 - 0.04, 0)
                    else:
                        camera.lookat[:2] = qpos[i - 120 : i + 121, :2].mean(axis=0)
                    if burst and slow:
                        camera.distance, camera.elevation = 1.03, -7
                    camera.lookat[2] = 0.285
                    renderer.update_scene(d, camera, scene_option=opt)
                    renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = False
                    frame = caption(renderer.render(), fonts, row, title, hits, air, i, slow)
                    stream.write(frame.tobytes())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--burst", action="store_true")
    args = p.parse_args()
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-crf",
        "17",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(args.output),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        with encoder.stdin as stream:
            replay(stream, args.burst)
    if encoder.returncode:
        raise subprocess.CalledProcessError(encoder.returncode, cmd)


if __name__ == "__main__":
    main()
