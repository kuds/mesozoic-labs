"""Watch or film the adult T. rex in MuJoCo.

    python view.py                          # walk in a window
    python view.py --still                  # stand
    python view.py --film walk.mp4          # save the walk as a video
    python view.py --film pose.png --still  # save a picture

This needs mujoco and numpy, and imageio and imageio-ffmpeg to save files. On macOS, open the window with mjpython.
"""

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent


def frames(model, still):
    """One row of joint positions per picture, and the pictures per second."""
    if still:
        return model.key("standing").qpos[None], 1.0
    with np.load(HERE / "walk.npz") as walk:
        return walk["qpos"], 1 / float(walk["times"][1])


def watch(model, poses, fps):
    import mujoco.viewer

    data = mujoco.MjData(model)
    # Keep walking on when the recorded strides start over.
    distance = (poses[-1][0] - poses[0][0]) * len(poses) / max(len(poses) - 1, 1)
    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as window:
        window.cam.type, window.cam.trackbodyid = mujoco.mjtCamera.mjCAMERA_TRACKING, model.body("pelvis").id
        window.cam.distance = 15
        start = time.monotonic()
        while window.is_running():
            rounds, frame = divmod(int((time.monotonic() - start) * fps), len(poses))
            data.qpos[:] = poses[frame]
            data.qpos[0] += rounds * distance
            mujoco.mj_forward(model, data)
            window.sync()
            time.sleep(0.5 / max(fps, 24))


def film(model, poses, fps, path, camera, size):
    import imageio.v2 as imageio

    width, height = size
    data = mujoco.MjData(model)
    options = {"fps": fps, "quality": 8, "macro_block_size": 2} if path.suffix != ".png" else {}
    with mujoco.Renderer(model, height, width) as renderer, imageio.get_writer(path, **options) as writer:
        for pose in poses:
            data.qpos[:] = pose
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            writer.append_data(renderer.render())
    print(f"Wrote {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--still", action="store_true", help="Stand instead of walking")
    parser.add_argument("--film", type=Path, help="Save a .mp4, or a .png with --still, instead of opening a window")
    parser.add_argument("--camera", default="beside", choices=["beside", "ahead"])
    parser.add_argument("--size", type=int, nargs=2, default=[1920, 1080], metavar=("WIDTH", "HEIGHT"))
    args = parser.parse_args()
    if args.film and args.still != (args.film.suffix == ".png"):
        parser.error("Use --film with a .mp4 for the walk, or with --still and a .png for a picture")
    if not (HERE / "demo_skin").is_dir():
        parser.error("There is no demo_skin folder yet. Export the skin first, as the README describes under Export")
    model = mujoco.MjModel.from_xml_path(str(HERE / "adult.xml"))
    poses, fps = frames(model, args.still)
    if args.film:
        film(model, poses, fps, args.film, args.camera, args.size)
    else:
        watch(model, poses, fps)
