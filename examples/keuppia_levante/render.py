"""Render the tendon trial from two named MuJoCo cameras."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from examples.shared.replay_gif import font, save_gif

from .build import MODEL_PATH
from .validate import run_trial


def render(path: Path):
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    # Zoom the fixed overhead camera onto the active arm, keeping the display overview at left.
    model.cam_pos[model.camera("overhead").id] = [0.100, 0.037, 0.30]
    options = mujoco.MjvOption()
    options.sitegroup[:] = 0
    options.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = 0
    width, height = 320, 220
    frames = []
    tip_history = []
    bg, ink, accent = "#1a2425", "#f3f1e9", "#f5bf74"
    timestamp = 0.0
    with mujoco.Renderer(model, width=width, height=height) as renderer:

        def record(model, data):
            nonlocal timestamp
            if data.time + 1e-8 < timestamp:
                return
            timestamp += 0.08  # 12.5 fps, taking every second sample from the 25 Hz trial
            tip = data.site("arm0_tip").xpos.copy()
            tip_history.append(tip)
            sheet = Image.new("RGB", (2 * width, height + 85), bg)
            draw = ImageDraw.Draw(sheet)
            draw.text((10, 8), "Keuppia levante", font=font(20), fill=ink)
            draw.text((2 * width - 10, 11), f"{data.time:.2f} s", anchor="rt", font=font(15), fill=ink)
            for column, (camera, label) in enumerate(
                (("exhibit", "Tabletop view"), ("overhead", "Active arm from above"))
            ):
                renderer.update_scene(data, camera=camera, scene_option=options)
                sheet.paste(Image.fromarray(renderer.render()), (column * width, 38))
                draw.text((column * width + 9, height + 41), label, font=font(12), fill=ink)
                # Project the measured tip through MuJoCo's fixed perspective camera.
                cam = model.camera(camera).id
                local = data.cam_xmat[cam].reshape(3, 3).T @ (tip - data.cam_xpos[cam])
                focal = 0.5 * height / np.tan(np.radians(model.cam_fovy[cam]) / 2)
                if local[2] < 0:
                    px = column * width + width / 2 + focal * local[0] / -local[2]
                    py = 38 + height / 2 - focal * local[1] / -local[2]
                    draw.ellipse((px - 4, py - 4, px + 4, py + 4), outline=accent, width=2)
            draw.text(
                (10, height + 63),
                f"Tension (N)    A {data.ctrl[0]:.2f}    B {data.ctrl[1]:.2f}    C {data.ctrl[2]:.2f}",
                font=font(13),
                fill=accent,
            )
            frames.append(sheet)

        report = run_trial(model, on_frame=record)
    for sheet, tip in zip(frames, tip_history):
        displacement = np.linalg.norm(tip - report["settled_tip_m"]) * 1000
        ImageDraw.Draw(sheet).text(
            (width + 10, height + 63),
            f"Tip offset from settled pose   {displacement:.1f} mm",
            font=font(13),
            fill=accent,
        )
    save_gif(path, frames, interval_ms=80, colors=(bg, ink, accent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.output)


if __name__ == "__main__":
    main()
