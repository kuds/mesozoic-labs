"""Replay four recorded fin trials and plot the center-of-mass trajectory in world coordinates."""

import argparse
from math import ceil, floor, log10
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from examples.shared.replay_gif import font, save_gif

MODES = ("locked", "straight", "left", "right")
COLORS = ("#dae0e1", "#6ddbd7", "#f4b463", "#a4adff")
LABELS = ("Fins locked", "Straight stroke", "Turn left", "Turn right")
BG = "#101d25"
TEXT = "#edf4f6"
SUBTEXT = "#a5b9c2"
# Skin that is too small in the frames to enter the sampled palette: folds, the pale eye region, undersides of the fins.
SKIN = ("#543139", "#835861", "#8f646e", "#a27a83", "#a87a62", "#c08f7f")
TILE_W, TILE_H = 260, 150
# Each view is rendered at four times its size and averaged, so that folds and arm tips do not flicker.
OVERSAMPLE = 4
LABEL_H = 24
PANEL_W = 216
HEADER_H, FOOT_H = 37, 28
WIDTH = 2 * TILE_W + PANEL_W
HEIGHT = HEADER_H + 2 * (TILE_H + LABEL_H) + FOOT_H


def trajectory_map(draw, positions, headings, index, bounds):
    x_min, y_min, span = bounds
    x, y, size = TILE_W * 2 + 12, HEADER_H + 69, PANEL_W - 24
    draw.text((x, HEADER_H + 6), "Center-of-mass path", font=font(15), fill=TEXT)
    draw.text((x, HEADER_H + 29), "Fixed overhead view", font=font(11), fill=SUBTEXT)

    def pixel(world_x, world_y):
        return (x + (world_x - x_min) / span * size, y + size - (world_y - y_min) / span * size)

    # A common metric scale and origin keep even a small yaw response interpretable.
    step = 10 ** floor(log10(span / 2))
    if span / step > 8:
        step *= 2
    for start, axis in ((x_min, 0), (y_min, 1)):
        for tick in np.arange(ceil(start / step) * step, start + span, step):
            if axis == 0:
                where = pixel(tick, 0)[0]
                draw.line((where, y, where, y + size), fill="#2a3943")
            else:
                where = pixel(0, tick)[1]
                draw.line((x, where, x + size, where), fill="#2a3943")
    for mode, color in zip(MODES, COLORS):
        path = positions[mode]
        points = [pixel(*point) for point in path[: index + 1]]
        if len(points) > 1:
            draw.line(points, fill=color, width=2)
        px, py = points[-1]
        hx, hy = headings[mode][index]
        draw.ellipse((px - 2.3, py - 2.3, px + 2.3, py + 2.3), fill=color)
        draw.line((px, py, px + 9 * hx, py - 9 * hy), fill=color, width=2)
    ruler_y = y + size + 15
    ruler_w = size * step / span
    draw.line((x, ruler_y, x + ruler_w, ruler_y), fill=SUBTEXT, width=2)
    draw.text((x + ruler_w + 6, ruler_y - 7), f"{step:g} m", font=font(12), fill=TEXT)
    draw.text((x, ruler_y + 16), "Dots mark centers of mass.", font=font(11), fill=SUBTEXT)
    draw.text((x, ruler_y + 32), "Stems show body heading.", font=font(11), fill=SUBTEXT)


def render(trajectory: Path, output: Path):
    model = mujoco.MjModel.from_xml_path(str(Path(__file__).with_name("model.xml")))
    data = mujoco.MjData(model)
    mantle = model.body("mantle").id
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = 76, -33, 6.6
    # Lift the dark skin from the dark water.
    model.vis.headlight.ambient[:] = 0.62
    model.vis.headlight.diffuse[:] = 0.80
    options = mujoco.MjvOption()
    # Hide the decorative seabed in the tracking cameras. The plot retains the world reference.
    model.geom_group[model.geom("seabed").id] = 5
    options.geomgroup[5] = 0
    options.sitegroup[:] = 0
    options.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = 0
    with np.load(trajectory, allow_pickle=False) as recording:
        time = recording["time"]
        # Choose recorded states nearest 10 samples per simulated second. Include both endpoints.
        targets = np.linspace(time[0], time[-1], max(2, round((time[-1] - time[0]) * 10) + 1))
        indices = np.abs(time[:, None] - targets).argmin(axis=0)
        poses = {mode: recording[mode][indices] for mode in MODES}
        sample_time = time[indices]
    positions, headings = {}, {}
    for mode, states in poses.items():
        points, directions = [], []
        for pose in states:
            data.qpos[:] = pose
            mujoco.mj_forward(model, data)
            points.append(data.subtree_com[mantle, :2].copy())
            directions.append(data.xmat[mantle].reshape(3, 3)[:2, 0].copy())
        positions[mode] = np.array(points)
        headings[mode] = np.array(directions)
    all_points = np.vstack(list(positions.values()))
    low, high = all_points.min(axis=0), all_points.max(axis=0)
    span = max(0.1, np.max(high - low)) * 1.22
    bounds = (*((high + low - span) / 2), span)
    frames = []
    with mujoco.Renderer(model, width=OVERSAMPLE * TILE_W, height=OVERSAMPLE * TILE_H) as renderer:
        for index, t in enumerate(sample_time):
            sheet = Image.new("RGB", (WIDTH, HEIGHT), BG)
            draw = ImageDraw.Draw(sheet)
            draw.text((10, 7), "Nanaimoteuthis haggarti", font=font(19), fill=TEXT)
            draw.text((WIDTH - 12, 10), f"{t:.1f} s  /  {sample_time[-1]:.1f} s", anchor="rt", font=font(14), fill=TEXT)
            for tile, (mode, color, label) in enumerate(zip(MODES, COLORS, LABELS)):
                col, row = tile % 2, tile // 2
                x, y = col * TILE_W, HEADER_H + row * (TILE_H + LABEL_H)
                draw.ellipse((x + 11, y + 7, x + 18, y + 14), fill=color)
                draw.text((x + 24, y + 3), label, font=font(13), fill=TEXT)
                data.qpos[:] = poses[mode][index]
                mujoco.mj_forward(model, data)
                forward = data.xmat[mantle].reshape(3, 3)[:, 0]
                cam.lookat[:] = data.xpos[mantle] - 2.4 * forward
                renderer.update_scene(data, camera=cam, scene_option=options)
                sheet.paste(Image.fromarray(renderer.render()).reduce(OVERSAMPLE), (x, y + LABEL_H))
            trajectory_map(draw, positions, headings, index, bounds)
            draw.text(
                (10, HEIGHT - 21),
                "MuJoCo  |  synchronized trials  |  tracking cameras, fixed world axes",
                font=font(12),
                fill=SUBTEXT,
            )
            frames.append(sheet)
    save_gif(output, frames, interval_ms=100, colors=(*COLORS, BG, TEXT, SUBTEXT, "#2a3943", *SKIN))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.trajectory, args.output)


if __name__ == "__main__":
    main()
