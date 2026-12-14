"""Prepare the SB3 notebook runtime before importing the training code.

Only the standard library is available when Colab first imports this module.
MuJoCo reads its renderer settings on import. Test them in a child before
the kernel imports it, so a broken EGL driver need not take down the kernel.
"""

from __future__ import annotations

import ctypes.util
import importlib
import os
import subprocess
import sys
from pathlib import Path


def setup(repo_root: Path, *, in_colab: bool) -> None:
    """Install and test the selected checkout in Colab, or report local versions."""
    if in_colab:
        has_gpu = _choose_renderer()
        _install(repo_root)
        _check_renderer(has_gpu)
        if os.environ.get("MUJOCO_GL") == "osmesa":
            _check_cpu_training(repo_root)
    else:
        print("Running locally. REPO_REF selects only the Colab checkout.")

    import gymnasium as gym
    import mujoco

    print(f"MuJoCo version: {mujoco.__version__}")
    print(f"Gymnasium version: {gym.__version__}")
    print(f"Repo root: {repo_root}")


def _check_cpu_training(repo_root: Path) -> None:
    """Catch native import failures in a child before the kernel loads OSMesa."""
    from environments.shared.sb3_runtime import configure_tensorboard

    configure_tensorboard()
    probe = (
        "from environments.shared.sb3_runtime import configure_tensorboard\n"
        "configure_tensorboard()\n"
        "import mujoco, stable_baselines3\n"
        "from torch.utils.tensorboard import SummaryWriter\n"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", probe], cwd=repo_root, capture_output=True, text=True, timeout=300, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("CPU training imports timed out. Restart the Colab session and rerun setup.") from exc
    if result.returncode:
        last = (result.stderr.strip().splitlines() or ["no error output"])[-1]
        raise RuntimeError(
            f"CPU training failed its isolated MuJoCo and SB3 import check (exit {result.returncode}): {last}. "
            "Restart the Colab session and run setup first, or select a GPU runtime."
        )
    print("CPU training checked: MuJoCo and SB3 loaded together with TensorBoard logging enabled.")


def _install(repo_dir: Path) -> None:
    # Install with the checked-out installer, so the steps match the code: it removes legacy gym
    # packages, installs the project with its extras under constraints.txt in one resolver pass
    # (keeping Colab's CUDA torch), and verifies the versions. Older REPO_REFs predate it.
    install_script = repo_dir / "notebook_support" / "colab" / "install.py"
    if install_script.is_file():
        subprocess.run([sys.executable, str(install_script)], check=True)
    else:
        pip = [sys.executable, "-m", "pip", "install", "-q"]
        old_requirements = repo_dir / "notebooks" / "requirements-colab.txt"
        subprocess.run(
            [sys.executable, "-m", "pip", "uninstall", "-y", "-q", "gym", "gym-notices", "shimmy", "dopamine-rl"],
            check=True,
        )
        if old_requirements.is_file():
            subprocess.run([*pip, "-r", str(old_requirements)], check=True)
        else:
            legacy_pins = [
                "mujoco==3.10.0",
                "gymnasium==1.3.0",
                "stable-baselines3[extra]==2.9.0",
                "mediapy",
                "matplotlib",
                "imageio-ffmpeg",
            ]
            subprocess.run([*pip, *legacy_pins], check=True)
        subprocess.run([*pip, "--no-deps", "-e", str(repo_dir)], check=True)
    importlib.invalidate_caches()
    print("Colab setup complete.")


def _ensure_osmesa() -> bool:
    """Try to install the CPU renderer if this runtime lacks it."""
    if ctypes.util.find_library("OSMesa") is None:
        subprocess.run(["apt-get", "-qq", "update"], check=False)
        subprocess.run(["apt-get", "-qq", "install", "-y", "libosmesa6"], check=False)
    return ctypes.util.find_library("OSMesa") is not None


def _choose_renderer() -> bool:
    """Configure EGL on GPU runtimes and OSMesa elsewhere. Return whether we found a GPU."""
    try:
        gpu_probe = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60, check=False)
        # A driver that is installed but cannot reach a GPU exits non-zero, whatever it prints.
        has_gpu = gpu_probe.returncode == 0 and "GPU" in (gpu_probe.stdout or "")
    except (OSError, subprocess.SubprocessError):
        has_gpu = False
    if "mujoco" in sys.modules and os.environ.get("MUJOCO_GL"):
        # MuJoCo read MUJOCO_GL when this session imported it, and the replays' child processes must render as it
        # does: a rerun keeps the renderer the session chose (the render check below says whether it renders).
        print(
            f"MuJoCo is already imported in this session with MUJOCO_GL={os.environ['MUJOCO_GL']}; keeping it "
            "(Runtime > Restart session, then this cell, chooses again)."
        )
    elif has_gpu:
        os.environ["MUJOCO_GL"] = "egl"
        os.environ.pop("PYOPENGL_PLATFORM", None)
        nvidia_icd_config_path = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
        if not os.path.exists(nvidia_icd_config_path):
            os.makedirs(os.path.dirname(nvidia_icd_config_path), exist_ok=True)
            with open(nvidia_icd_config_path, "w") as f:
                f.write('{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}')
    else:
        if _ensure_osmesa():
            os.environ["MUJOCO_GL"] = "osmesa"
            os.environ["PYOPENGL_PLATFORM"] = "osmesa"
            renderer_note = (
                "the replays render in software (OSMesa): minutes per node for a light model, hours for a heavy one"
            )
        else:
            # mujoco does not even import with MUJOCO_GL=osmesa and no OSMesa library; with EGL it imports, and
            # through Mesa EGL may still render on the CPU (the render check below says whether it does).
            os.environ["MUJOCO_GL"] = "egl"
            os.environ.pop("PYOPENGL_PLATFORM", None)
            renderer_note = (
                "OSMesa (libosmesa6) could not be installed, so the replays try EGL, which may not render here"
            )
        print(
            f"WARNING: this runtime has no GPU. Training runs on the CPU and {renderer_note}. "
            "For the GPU the notebook is set up for: Runtime > Change runtime type > L4 or T4 GPU."
        )

    return has_gpu


# A render error is printed on one line, the probe's last (PyOpenGL's errors span several), and the probe exits
# before a half-built context's destructor can print an error of its own after it.
_RENDER_PROBE = (
    "import os, sys\n"
    "import mujoco\n"
    "print('mujoco imported', flush=True)\n"
    "try:\n"
    "    model = mujoco.MjModel.from_xml_string("
    '\'<mujoco><worldbody><light pos="0 0 1"/><geom type="sphere" size=".1"/></worldbody></mujoco>\')\n'
    "    data = mujoco.MjData(model)\n"
    "    mujoco.mj_forward(model, data)\n"
    "    renderer = mujoco.Renderer(model, 64, 64)\n"
    "    renderer.update_scene(data)\n"
    "    print(int(renderer.render().max()), flush=True)\n"
    "    renderer.close()\n"
    "except Exception as exc:\n"
    "    print(' '.join(f'{type(exc).__name__}: {exc}'.split()), file=sys.stderr, flush=True)\n"
    "    os._exit(1)\n"
)


def _render_probe() -> tuple[bool, str | None]:
    """Whether a child process imported MuJoCo, and how its frame failed (None when it rendered one)."""
    try:
        probe = subprocess.run(
            [sys.executable, "-c", _RENDER_PROBE], capture_output=True, text=True, timeout=300, check=False
        )
    except subprocess.TimeoutExpired:
        return True, "no frame within 300 s"
    if probe.returncode == 0:
        return True, None
    how = f"killed by signal {-probe.returncode}" if probe.returncode < 0 else f"exit code {probe.returncode}"
    last = ((probe.stderr or "").strip().splitlines() or ["no output"])[-1]
    return "mujoco imported" in (probe.stdout or ""), f"{how}: {last}"


def _check_renderer(has_gpu: bool) -> None:
    """Render one frame, retry a broken EGL renderer in software, and flag missing libraries."""
    probe_imported, probe_failure = _render_probe()
    egl_failure = None
    # OSMesa in EGL's place, while MuJoCo is not yet imported here (it reads MUJOCO_GL when it is imported).
    if (
        probe_imported
        and probe_failure is not None
        and os.environ["MUJOCO_GL"] == "egl"
        and "mujoco" not in sys.modules
    ):
        if _ensure_osmesa():
            egl_failure = probe_failure
            os.environ["MUJOCO_GL"] = "osmesa"
            os.environ["PYOPENGL_PLATFORM"] = "osmesa"
            _, osmesa_failure = _render_probe()
            if osmesa_failure is None:
                probe_failure = None
            else:
                # Neither renders: back to EGL, with which MuJoCo imports, and both failures said.
                os.environ["MUJOCO_GL"] = "egl"
                os.environ.pop("PYOPENGL_PLATFORM", None)
                probe_failure = f"{egl_failure}; OSMesa, tried next, failed too: {osmesa_failure}"
                egl_failure = None
    if probe_failure is None and egl_failure is not None:
        print(
            f"Rendering checked: EGL could not render a frame here ({egl_failure}), so MuJoCo renders with "
            "MUJOCO_GL=osmesa, in software on the CPU. Training and the gates are unaffected; the replays are slower "
            "(minutes per node for a light model, hours for a heavy one)."
        )
    elif probe_failure is None:
        print(f"Rendering checked: MuJoCo renders a frame with MUJOCO_GL={os.environ['MUJOCO_GL']}.")
    elif not probe_imported:
        raise RuntimeError(
            f"MuJoCo does not import with MUJOCO_GL={os.environ['MUJOCO_GL']} ({probe_failure}), so this session "
            "cannot train. Restart the session (Runtime > Restart session) and run this cell again, or switch to a GPU "
            "runtime (Runtime > Change runtime type > L4 or T4 GPU)."
        )
    else:
        render_remedy = (
            "Restart the session (Runtime > Restart session) and run this cell again; if it still fails, start a new "
            "runtime (Runtime > Disconnect and delete runtime)"
            if has_gpu
            else "Switch to a GPU runtime before training (Runtime > Change runtime type > L4 or T4 GPU)"
        )
        print(
            f"WARNING: MuJoCo could not render a frame with MUJOCO_GL={os.environ['MUJOCO_GL']} ({probe_failure}). "
            "Training and the gates are unaffected, but each node's replays will fail (its media_status.json "
            "records how), and a run whose target passes is sealed complete without them: a complete bundle is "
            f"immutable, so media repair cannot add them afterwards. {render_remedy}."
        )
