"""Export a model's rig for Blender, and film a finished skin pack.

    python -m environments.shared.scripts.demo_skin rig --species tyrannosaurus_rex \
        --embodiment anatomical --trace walk.npz --output rig.npz
    python -m environments.shared.scripts.demo_skin render --species tyrannosaurus_rex \
        --embodiment anatomical --skin demo_skin --output still.png
    python -m environments.shared.scripts.demo_skin render --species tyrannosaurus_rex \
        --embodiment anatomical --skin demo_skin --trace walk.npz --output walk.mp4

``--trace`` replays the joint positions and times saved by a motion audit, such as
``environments.tyrannosaurus_rex.scripts.audit_motion --trace walk.npz``. With ``rig`` it adds the
motion to the Blender starter file. Rendering needs the ``viz`` extra.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import mujoco
import numpy as np

from environments.shared.demo_skin import MOTION_FPS, export_rig, load_model_with_skin
from environments.shared.paths import ENVIRONMENTS_ROOT
from environments.shared.species_names import add_model_arguments, parsed_model_id

MAX_FPS = 60
SHADOW_SIZE = 8192


def _frames(
    model: mujoco.MjModel, poses: np.ndarray, *, width: int, height: int, azimuth: float, elevation: float
) -> Iterator[np.ndarray]:
    """Render each pose with a camera that follows the root and frames the whole skin."""
    model.vis.global_.offwidth, model.vis.global_.offheight = width, height
    model.vis.quality.offsamples = 8
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation = azimuth, elevation
    turn, tilt = np.deg2rad([azimuth, elevation])
    forward = np.array([np.cos(tilt) * np.cos(turn), np.cos(tilt) * np.sin(turn), np.sin(tilt)])
    right = np.array([np.sin(turn), -np.cos(turn), 0.0])
    axes = np.column_stack([forward, right, np.cross(right, forward)])
    root = model.jnt_bodyid[0]
    offset = None
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        for qpos in poses:
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            if offset is None:
                renderer.update_scene(data, camera=camera)
                points = renderer.scene.skinvert.reshape(-1, 3)[: model.nskinvert]
                low, high = points.min(axis=0), points.max(axis=0)
                offset = (low + high) / 2 - data.xpos[root]
                slope = np.tan(np.deg2rad(model.vis.global_.fovy / 2))
                half_length, half_height = np.linalg.norm((high - low)[:2]) / 2, (high - low)[2] / 2
                usual = 1.2 * max(half_length * height / width, half_height) / slope + 0.5 * half_length
                # From above or head on, the length runs up the frame and the near end looks larger.
                depth, across, up = ((points - (low + high) / 2) @ axes).T
                fit = 1.1 * np.maximum(np.abs(across) * height / width, np.abs(up)) / slope - depth
                camera.distance = max(usual, fit.max())
            camera.lookat[:] = data.xpos[root] + offset
            renderer.update_scene(data, camera=camera)
            yield renderer.render()


def _read_trace(path: Path, nq: int) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as trace:
        clock = "times" if "times" in trace else "time"  # The audits use either name.
        if "qpos" not in trace or clock not in trace:
            raise ValueError(f"{path} is not a motion trace: it needs qpos and times, and holds {', '.join(trace)}")
        poses, times = trace["qpos"], trace[clock]
    if poses.ndim != 2 or poses.shape[1] != nq or len(poses) != len(times) or len(times) < 2:
        raise ValueError(f"{path} records qpos of shape {poses.shape}; this model needs two or more rows of {nq}")
    return poses, times


def _resampled(poses: np.ndarray, times: np.ndarray, rate: float) -> np.ndarray:
    """The recorded joint positions at an even frame rate."""
    grid = np.arange(times[0], times[-1] + 1e-9, 1 / rate)
    return np.column_stack([np.interp(grid, times, column) for column in poses.T])


def _cast_shadow(model: mujoco.MjModel) -> None:
    """Let the brightest light cast a shadow, which the models leave off, so the animal stands on the ground."""
    if not model.nlight:
        return
    light = model.light_diffuse.sum(axis=1).argmax()
    model.light_castshadow[light] = True
    model.vis.quality.shadowsize = SHADOW_SIZE
    if model.light_bodyid[light] == 0:
        # The shadow covers only the area near its light, so the light travels with the animal.
        root = model.jnt_bodyid[0]
        model.light_mode[light] = mujoco.mjtCamLight.mjCAMLIGHT_TRACK
        model.light_bodyid[light] = root
        model.light_pos0[light] -= model.body_pos[root]


def _render(args: argparse.Namespace, model: mujoco.MjModel) -> None:
    import imageio.v2 as imageio

    _cast_shadow(model)
    view = dict(width=args.width, height=args.height, azimuth=args.azimuth, elevation=args.elevation)
    if args.trace is None:
        pose = model.key("home").qpos if model.nkey else model.qpos0
        imageio.imwrite(args.output, next(_frames(model, np.array([pose]), **view)))
        return
    poses, times = _read_trace(args.trace, model.nq)
    rate = round(1 / np.median(np.diff(times)), 3)
    step = int(np.ceil(rate / MAX_FPS))
    with imageio.get_writer(args.output, fps=rate / step, codec="libx264", macro_block_size=2, quality=9) as writer:
        for frame in _frames(model, poses[::step], **view):
            writer.append_data(frame)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    rig = commands.add_parser("rig", help="Export the skeleton, current skins and a motion clip for Blender")
    render = commands.add_parser("render", help="Render a skin pack as a PNG still or, with --trace, an MP4")
    for command in (rig, render):
        add_model_arguments(command)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--trace", type=Path, help="NPZ saved by a motion audit")
    render.add_argument("--skin", type=Path, required=True, help="Skin pack folder exported from Blender")
    render.add_argument("--width", type=int, default=1280)
    render.add_argument("--height", type=int, default=720)
    render.add_argument("--azimuth", type=float, default=60.0)
    render.add_argument("--elevation", type=float, default=-8.0)
    args = parser.parse_args(argv)
    model_id = parsed_model_id(parser, args)
    if args.command == "rig":
        if args.output.suffix != ".npz":
            parser.error("rig --output must end in .npz")
        motion = None
        if args.trace is not None:
            nq = mujoco.MjModel.from_xml_path(str(model_id.asset_path(ENVIRONMENTS_ROOT))).nq
            motion = _resampled(*_read_trace(args.trace, nq), MOTION_FPS)
        export_rig(model_id, args.output, motion)
        return
    expected = ".png" if args.trace is None else ".mp4"
    if args.output.suffix != expected:
        parser.error(f"--output must end in {expected} {'without' if args.trace is None else 'with'} --trace")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _render(args, load_model_with_skin(model_id, args.skin))


if __name__ == "__main__":
    main()
