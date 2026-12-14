"""Installation, headless rendering and local runtime setup for the SB3 notebook."""

from __future__ import annotations

import ast
import importlib
import inspect
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from notebook_support.colab import setup as colab_setup


@pytest.mark.parametrize(("gpu", "renderer"), [(True, "egl"), (True, "osmesa"), (False, "osmesa")])
def test_setup_checks_the_renderer_after_install(tmp_path, monkeypatch, capsys, gpu, renderer):
    calls = []

    def choose():
        calls.append("choose")
        return gpu

    def check_renderer(has_gpu):
        calls.append(("check", has_gpu))
        monkeypatch.setenv("MUJOCO_GL", renderer)

    monkeypatch.setattr(colab_setup, "_choose_renderer", choose)
    monkeypatch.setattr(colab_setup, "_install", lambda root: calls.append(("install", root)))
    monkeypatch.setattr(colab_setup, "_check_renderer", check_renderer)
    monkeypatch.setattr(colab_setup, "_check_cpu_training", lambda root: calls.append(("cpu", root)))
    colab_setup.setup(tmp_path, in_colab=True)
    expected = ["choose", ("install", tmp_path), ("check", gpu)]
    if renderer == "osmesa":
        expected.append(("cpu", tmp_path))
    assert calls == expected
    output = capsys.readouterr().out
    assert "MuJoCo version:" in output and "Gymnasium version:" in output
    assert f"Repo root: {tmp_path}" in output


def test_osmesa_aborted_sb3_import_stops_setup_with_a_diagnostic(tmp_path, monkeypatch):
    from environments.shared import sb3_runtime

    def abort(command, **kwargs):
        assert command[:2] == [sys.executable, "-c"]
        assert command[2].index("configure_tensorboard()") < command[2].index("import mujoco, stable_baselines3")
        assert kwargs["cwd"] == tmp_path
        return subprocess.CompletedProcess(
            command, -6, stderr="LLVM ERROR: inconsistency in registered CommandLine options"
        )

    monkeypatch.setattr(sb3_runtime, "sys", types.SimpleNamespace(modules={}))
    monkeypatch.setenv("MUJOCO_GL", "osmesa")
    monkeypatch.setattr(subprocess, "run", abort)
    with pytest.raises(RuntimeError, match="LLVM ERROR.*Restart the Colab session"):
        colab_setup._check_cpu_training(tmp_path)
    assert "tensorboard.compat.notf" in sb3_runtime.sys.modules


def test_tensorboard_mode_is_scoped_to_osmesa_and_safe_to_repeat(monkeypatch):
    from environments.shared import sb3_runtime

    modules = {}
    monkeypatch.setattr(sb3_runtime, "sys", types.SimpleNamespace(modules=modules))
    monkeypatch.setenv("MUJOCO_GL", "egl")
    sb3_runtime.configure_tensorboard()
    assert not modules
    monkeypatch.setenv("MUJOCO_GL", "osmesa")
    sb3_runtime.configure_tensorboard()
    marker = modules["tensorboard.compat.notf"]
    sb3_runtime.configure_tensorboard()
    assert modules == {"tensorboard.compat.notf": marker}


def test_cpu_sb3_can_log_events_without_importing_tensorflow(tmp_path):
    """Use a clean interpreter so a previous test's already-imported SB3 cannot mask the bug."""
    if any(importlib.util.find_spec(name) is None for name in ("stable_baselines3", "tensorboard")):
        pytest.skip("requires the training extra")

    (tmp_path / "tensorflow.py").write_text('raise RuntimeError("TensorFlow conflicts with OSMesa")')
    script = """
import sys
from environments.shared.sb3_runtime import configure_tensorboard
configure_tensorboard()
from stable_baselines3.common.logger import TensorBoardOutputFormat
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
log = TensorBoardOutputFormat(sys.argv[1])
log.write({"train/score": 42.0}, {"train/score": ()}, step=7)
log.close()
event, = EventAccumulator(sys.argv[1]).Reload().Scalars("train/score")
assert (event.step, event.value) == (7, 42.0)
assert "tensorflow" not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "logs")],
        cwd=tmp_path,
        env=dict(os.environ, MUJOCO_GL="osmesa", PYTHONPATH=str(Path(__file__).resolve().parents[3])),
        check=True,
        timeout=300,
    )


@pytest.mark.parametrize("checkout", ["installer", "requirements_file", "neither"])
def test_sb3_colab_install_runs_the_checked_out_installer_or_an_old_refs_fallback(
    tmp_path, monkeypatch, capsys, checkout
):
    """After the checkout, setup runs the checked-out ``notebook_support/colab/install.py`` (tested by
    test_colab_install.py). A REPO_REF older than it gets the earlier installs: pip -r of its
    ``notebooks/requirements-colab.txt``, else the fixed pin list, then the project without its dependencies."""
    notebooks = tmp_path / "notebooks"
    installer = tmp_path / "notebook_support" / "colab" / "install.py"
    if checkout == "installer":
        installer.parent.mkdir(parents=True)
        installer.write_text("")
    elif checkout == "requirements_file":
        notebooks.mkdir()
        (notebooks / "requirements-colab.txt").write_text("mujoco==3.10.0\n")
    commands = []
    invalidated = []

    def fake_run(command, **kwargs):
        assert kwargs.get("check") is True
        commands.append(command)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(importlib, "invalidate_caches", lambda: invalidated.append(True))
    colab_setup._install(tmp_path)

    pip = [sys.executable, "-m", "pip", "install", "-q"]
    if checkout == "installer":
        assert commands == [[sys.executable, str(installer)]]
    else:
        purge = [sys.executable, "-m", "pip", "uninstall", "-y", "-q", "gym", "gym-notices", "shimmy", "dopamine-rl"]
        if checkout == "requirements_file":
            dependencies = [*pip, "-r", str(notebooks / "requirements-colab.txt")]
        else:
            dependencies = [
                *pip,
                "mujoco==3.10.0",
                "gymnasium==1.3.0",
                "stable-baselines3[extra]==2.9.0",
                "mediapy",
                "matplotlib",
                "imageio-ffmpeg",
            ]
        assert commands == [purge, dependencies, [*pip, "--no-deps", "-e", str(tmp_path)]]
    assert invalidated, "setup must invalidate import caches after installing"
    # The renderer is chosen (EGL on a GPU, else OSMesa) before installation and checked afterwards.
    assert capsys.readouterr().out.rstrip().endswith("Colab setup complete.")


def test_sb3_colab_install_checks_no_versions_itself():
    """The version check is the installer's (with packaging, in install.py), not a parser in the cell."""
    source = ast.unparse(ast.parse(inspect.getsource(colab_setup._install)))
    for token in ("importlib.metadata", "_pin_mismatches", "_ver_tuple", "shutil.which"):
        assert token not in source, f"the SB3 setup cell's install block still uses {token}"
    assert len(source.splitlines()) <= 25, "the install block grew; the installer script is where steps belong"


class TestSetupRenderer:
    @pytest.fixture(autouse=True)
    def fresh_kernel(self, monkeypatch):
        """Let setup see a fresh kernel even when pytest has imported mujoco."""
        monkeypatch.setattr(colab_setup, "sys", types.SimpleNamespace(executable=sys.executable, modules={}))

    @pytest.fixture
    def render_runtime(self, monkeypatch):
        """The render check's view of a Colab runtime: its child probe (by ``MUJOCO_GL``), ``apt-get`` and OSMesa."""
        import ctypes.util

        monkeypatch.setenv("MUJOCO_GL", "egl")
        monkeypatch.setenv("PYOPENGL_PLATFORM", "")
        monkeypatch.delenv("PYOPENGL_PLATFORM")
        state: dict[str, Any] = {
            "probe": {},
            "stderr": "",
            "imports": True,
            "osmesa": None,
            "apt_installs": True,
            "commands": [],
            "probes": [],
            "probed_with": [],
        }

        def fake_run(command, **kwargs):
            state["commands"].append(list(command))
            assert kwargs.get("check") is False
            if command[0] == "apt-get":
                if "install" in command and state["apt_installs"]:
                    state["osmesa"] = "libOSMesa.so.8"
                return subprocess.CompletedProcess(command, 0 if state["apt_installs"] else 100, stdout="", stderr="")
            assert command[:2] == [sys.executable, "-c"] and kwargs["timeout"] == 300
            state["probes"].append(list(command))
            backend = os.environ["MUJOCO_GL"]
            state["probed_with"].append(backend)
            if backend == "osmesa":
                assert os.environ.get("PYOPENGL_PLATFORM") == "osmesa"
            returncode = state["probe"][backend]
            if returncode is None:
                raise subprocess.TimeoutExpired(command, kwargs["timeout"])
            stdout = "mujoco imported\n" + ("255\n" if returncode == 0 else "") if state["imports"] else ""
            return subprocess.CompletedProcess(command, returncode, stdout=stdout, stderr=state["stderr"])

        monkeypatch.setattr(subprocess, "run", fake_run)
        monkeypatch.setattr(ctypes.util, "find_library", lambda name: state["osmesa"] if name == "OSMesa" else None)
        return state

    @pytest.fixture
    def runtime(self, monkeypatch):
        """The setup cell's view of a Colab runtime: ``nvidia-smi``, ``apt-get`` and the OSMesa library, faked."""
        import ctypes.util

        for name in ("MUJOCO_GL", "PYOPENGL_PLATFORM"):
            # Set, then deleted, so monkeypatch restores the variable (or its absence) after the cell has set it.
            monkeypatch.setenv(name, "")
            monkeypatch.delenv(name)
        state: dict[str, Any] = {"gpu": None, "gpu_rc": 0, "osmesa": None, "apt_installs": True, "commands": []}

        def fake_run(command, **kwargs):
            state["commands"].append(list(command))
            if command[0] == "nvidia-smi":
                if state["gpu"] is None:
                    raise FileNotFoundError("nvidia-smi")
                return subprocess.CompletedProcess(command, state["gpu_rc"], stdout=state["gpu"], stderr="")
            assert kwargs.get("check") is False, "an apt-get failure must not stop the setup"
            if "install" in command and state["apt_installs"]:
                state["osmesa"] = "libOSMesa.so.8"
            return subprocess.CompletedProcess(command, 0 if state["apt_installs"] else 100, stdout="", stderr="")

        monkeypatch.setattr(subprocess, "run", fake_run)
        monkeypatch.setattr(ctypes.util, "find_library", lambda name: state["osmesa"] if name == "OSMesa" else None)
        vendor = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
        real_exists = os.path.exists
        monkeypatch.setattr(os.path, "exists", lambda path: path == vendor or real_exists(path))
        return state

    def test_a_gpu_runtime_renders_with_egl(self, runtime, capsys):
        runtime["gpu"] = "GPU 0: NVIDIA L4 (UUID: GPU-0)\n"
        has_gpu = colab_setup._choose_renderer()
        assert has_gpu is True
        assert os.environ["MUJOCO_GL"] == "egl" and "PYOPENGL_PLATFORM" not in os.environ
        assert runtime["commands"] == [["nvidia-smi", "-L"]]
        assert "WARNING" not in capsys.readouterr().out

    @pytest.mark.parametrize("installed", [False, True], ids=["osmesa_missing", "osmesa_installed"])
    def test_a_runtime_without_a_gpu_renders_with_osmesa_and_says_so(self, runtime, capsys, installed):
        runtime["osmesa"] = "libOSMesa.so.8" if installed else None
        has_gpu = colab_setup._choose_renderer()
        assert has_gpu is False
        assert os.environ["MUJOCO_GL"] == "osmesa" and os.environ["PYOPENGL_PLATFORM"] == "osmesa"
        apt = [command for command in runtime["commands"] if command[0] == "apt-get"]
        assert apt == (
            [] if installed else [["apt-get", "-qq", "update"], ["apt-get", "-qq", "install", "-y", "libosmesa6"]]
        )
        printed = capsys.readouterr().out
        assert "WARNING: this runtime has no GPU" in printed and "Change runtime type" in printed
        assert "software (OSMesa)" in printed

    def test_osmesa_that_cannot_be_installed_falls_back_to_egl_which_imports(self, runtime, capsys):
        # mujoco does not import with MUJOCO_GL=osmesa and no library (PyOpenGL logs the failed load and returns
        # None); EGL imports, and may render through Mesa.
        runtime["apt_installs"] = False
        has_gpu = colab_setup._choose_renderer()
        assert has_gpu is False
        assert os.environ["MUJOCO_GL"] == "egl" and "PYOPENGL_PLATFORM" not in os.environ
        printed = capsys.readouterr().out
        assert "WARNING: this runtime has no GPU" in printed and "could not be installed" in printed

    def test_an_nvidia_smi_that_lists_no_gpu_is_no_gpu(self, runtime):
        runtime["gpu"] = "No devices were found\n"
        has_gpu = colab_setup._choose_renderer()
        assert has_gpu is False and os.environ["MUJOCO_GL"] == "osmesa"

    def test_an_nvidia_smi_that_fails_is_no_gpu_whatever_it_prints(self, runtime):
        # A driver that cannot reach its GPU exits non-zero; its output can still name the GPU.
        runtime["gpu"], runtime["gpu_rc"] = "GPU 0: NVIDIA L4 (UUID: GPU-0)\nUnable to determine the device handle\n", 9
        has_gpu = colab_setup._choose_renderer()
        assert has_gpu is False and os.environ["MUJOCO_GL"] == "osmesa"

    def test_a_gpu_runtime_drops_an_osmesa_platform_left_from_before(self, runtime, monkeypatch):
        # EGL with PYOPENGL_PLATFORM=osmesa imports MuJoCo without its Renderer.
        monkeypatch.setenv("PYOPENGL_PLATFORM", "osmesa")
        runtime["gpu"] = "GPU 0: NVIDIA L4 (UUID: GPU-0)\n"
        colab_setup._choose_renderer()
        assert os.environ["MUJOCO_GL"] == "egl" and "PYOPENGL_PLATFORM" not in os.environ

    @pytest.mark.parametrize("gpu", ["GPU 0: NVIDIA L4 (UUID: GPU-0)\n", None], ids=["gpu", "no_gpu"])
    def test_a_rerun_after_mujoco_is_imported_keeps_the_renderer_the_session_chose(
        self, runtime, monkeypatch, capsys, gpu
    ):
        # The render check switched this session to OSMesa (EGL did not render) and MuJoCo was imported since: the
        # replays' children must keep rendering as this process does.
        monkeypatch.setenv("MUJOCO_GL", "osmesa")
        monkeypatch.setenv("PYOPENGL_PLATFORM", "osmesa")
        runtime["gpu"] = gpu
        colab_setup.sys.modules["mujoco"] = types.ModuleType("mujoco")
        has_gpu = colab_setup._choose_renderer()
        assert has_gpu is (gpu is not None)
        assert os.environ["MUJOCO_GL"] == "osmesa" and os.environ["PYOPENGL_PLATFORM"] == "osmesa"
        assert not [command for command in runtime["commands"] if command[0] == "apt-get"]
        printed = capsys.readouterr().out
        assert "MuJoCo is already imported in this session with MUJOCO_GL=osmesa; keeping it" in printed
        assert "WARNING" not in printed

    @pytest.mark.parametrize(
        ("returncode", "stderr", "expected"),
        [
            (0, "", "Rendering checked: MuJoCo renders a frame with MUJOCO_GL=egl."),
            (-11, "", "WARNING: MuJoCo could not render a frame with MUJOCO_GL=egl (killed by signal 11: no output)."),
            (
                1,
                "Traceback\nmujoco.FatalError: gladLoadGL error\n",
                "(exit code 1: mujoco.FatalError: gladLoadGL error)",
            ),
            (None, "", "(no frame within 300 s)"),
        ],
        ids=["renders", "crashes", "fails", "hangs"],
    )
    def test_the_render_check_runs_one_frame_in_a_child(
        self, render_runtime, monkeypatch, capsys, returncode, stderr, expected
    ):
        # No OSMesa to fall back on (its install fails), so the EGL check's outcome is the cell's.
        render_runtime["osmesa"], render_runtime["apt_installs"] = None, False
        render_runtime["probe"] = {"egl": returncode}
        render_runtime["stderr"] = stderr
        colab_setup._check_renderer(has_gpu=False)
        assert [command[:2] for command in render_runtime["probes"]] == [[sys.executable, "-c"]]
        printed = capsys.readouterr().out
        assert expected in printed
        assert os.environ["MUJOCO_GL"] == "egl" and "PYOPENGL_PLATFORM" not in os.environ
        if returncode != 0:
            assert "Training and the gates are unaffected" in printed
            # The repair cell cannot add replays to a run sealed complete: the warning says to switch first.
            assert "sealed complete without them" in printed and "Switch to a GPU runtime before training" in printed

    def test_on_a_gpu_runtime_a_renderer_that_fails_is_not_fixed_by_switching_to_a_gpu(self, render_runtime, capsys):
        render_runtime["osmesa"], render_runtime["apt_installs"] = None, False
        render_runtime["probe"] = {"egl": -11}
        colab_setup._check_renderer(has_gpu=True)
        printed = capsys.readouterr().out
        assert "WARNING: MuJoCo could not render a frame with MUJOCO_GL=egl (killed by signal 11" in printed
        assert "Restart the session (Runtime > Restart session)" in printed and "Switch to a GPU" not in printed

    @pytest.mark.parametrize("has_gpu", [True, False], ids=["gpu", "no_gpu"])
    @pytest.mark.parametrize("installed", [True, False], ids=["osmesa_installed", "osmesa_missing"])
    def test_egl_that_does_not_render_falls_back_to_osmesa(self, render_runtime, capsys, has_gpu, installed):
        render_runtime["osmesa"] = "libOSMesa.so.8" if installed else None
        render_runtime["probe"] = {"egl": 1, "osmesa": 0}
        render_runtime["stderr"] = "Traceback\nmujoco.FatalError: an OpenGL platform library has not been loaded\n"
        colab_setup._check_renderer(has_gpu=has_gpu)
        assert os.environ["MUJOCO_GL"] == "osmesa" and os.environ["PYOPENGL_PLATFORM"] == "osmesa"
        assert render_runtime["probed_with"] == ["egl", "osmesa"]
        apt = [command for command in render_runtime["commands"] if command[0] == "apt-get"]
        assert apt == (
            [] if installed else [["apt-get", "-qq", "update"], ["apt-get", "-qq", "install", "-y", "libosmesa6"]]
        )
        printed = capsys.readouterr().out
        assert (
            "Rendering checked: EGL could not render a frame here (exit code 1: mujoco.FatalError: an OpenGL platform "
            "library has not been loaded), so MuJoCo renders with MUJOCO_GL=osmesa" in printed
        )
        assert "WARNING" not in printed

    def test_when_osmesa_does_not_render_either_egl_stays_and_both_failures_are_said(self, render_runtime, capsys):
        render_runtime["osmesa"] = "libOSMesa.so.8"
        render_runtime["probe"] = {"egl": 1, "osmesa": -6}
        render_runtime["stderr"] = "Traceback\nmujoco.FatalError: gladLoadGL error\n"
        colab_setup._check_renderer(has_gpu=False)
        assert os.environ["MUJOCO_GL"] == "egl" and "PYOPENGL_PLATFORM" not in os.environ
        printed = capsys.readouterr().out
        assert (
            "WARNING: MuJoCo could not render a frame with MUJOCO_GL=egl (exit code 1: mujoco.FatalError: gladLoadGL "
            "error; OSMesa, tried next, failed too: killed by signal 6: mujoco.FatalError: gladLoadGL error)" in printed
        )

    def test_no_switch_once_mujoco_is_imported_here(self, render_runtime, capsys):
        # MuJoCo reads MUJOCO_GL when it is imported, so a switch after that would not reach this process.
        render_runtime["osmesa"] = "libOSMesa.so.8"
        render_runtime["probe"] = {"egl": 1, "osmesa": 0}
        colab_setup.sys.modules["mujoco"] = types.ModuleType("mujoco")
        colab_setup._check_renderer(has_gpu=False)
        assert os.environ["MUJOCO_GL"] == "egl" and render_runtime["probed_with"] == ["egl"]
        assert "WARNING: MuJoCo could not render a frame with MUJOCO_GL=egl" in capsys.readouterr().out

    def test_a_mujoco_that_does_not_import_stops_the_setup(self, render_runtime, monkeypatch, capsys):
        monkeypatch.setenv("MUJOCO_GL", "osmesa")
        monkeypatch.setenv("PYOPENGL_PLATFORM", "osmesa")
        error = "AttributeError: 'NoneType' object has no attribute 'glGetError'"
        render_runtime["probe"] = {"osmesa": 1}
        render_runtime["imports"] = False
        render_runtime["stderr"] = f"Traceback\n{error}\n"
        with pytest.raises(RuntimeError, match="MuJoCo does not import with MUJOCO_GL=osmesa") as raised:
            colab_setup._check_renderer(has_gpu=False)
        assert error in str(raised.value) and "cannot train" in str(raised.value)
        assert "Training and the gates are unaffected" not in capsys.readouterr().out
        assert render_runtime["probed_with"] == ["osmesa"]

    def test_the_render_check_is_skipped_locally(self, monkeypatch, capsys):
        monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: pytest.fail("ran the render check locally"))
        colab_setup.setup(Path.cwd(), in_colab=False)
        assert "Running locally" in capsys.readouterr().out

    def test_the_probe_prints_a_render_error_on_one_line(self, tmp_path):
        # PyOpenGL's EGLError spans several lines; the cell reads the probe's last stderr line.
        fake = tmp_path / "fake_mujoco"
        (fake / "mujoco").mkdir(parents=True)
        (fake / "mujoco" / "__init__.py").write_text(
            "class _Model:\n"
            "    pass\n"
            "class MjModel:\n"
            "    @staticmethod\n"
            "    def from_xml_string(xml):\n"
            "        return _Model()\n"
            "def MjData(model):\n"
            "    return None\n"
            "def mj_forward(model, data):\n"
            "    pass\n"
            "class EGLError(Exception):\n"
            "    pass\n"
            "class _Context:\n"
            "    def __del__(self):\n"
            "        print('AttributeError: a destructor speaking last', file=__import__('sys').stderr)\n"
            "def Renderer(model, width, height):\n"
            "    context = _Context()\n"
            "    raise EGLError(\"EGLError(\\n\\terr = EGL_BAD_ACCESS,\\n\\tbaseOperation = 'eglMakeCurrent'\\n)\")\n",
            encoding="utf-8",
        )
        result = subprocess.run(
            [sys.executable, "-c", colab_setup._RENDER_PROBE],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
            env={**os.environ, "PYTHONPATH": str(fake)},
        )
        assert result.returncode == 1 and result.stdout.strip() == "mujoco imported"
        last = result.stderr.strip().splitlines()[-1]
        assert last == "EGLError: EGLError( err = EGL_BAD_ACCESS, baseOperation = 'eglMakeCurrent' )", result.stderr

    @pytest.mark.skipif(not os.environ.get("MUJOCO_GL"), reason="renders only where a headless backend is set up")
    def test_the_render_check_renders_here(self):
        result = subprocess.run(
            [sys.executable, "-c", colab_setup._RENDER_PROBE], capture_output=True, text=True, timeout=300, check=False
        )
        assert result.returncode == 0, result.stderr
        imported, frame = result.stdout.strip().splitlines()
        assert imported == "mujoco imported"
        assert int(frame) > 0, "the frame shows the lit sphere"
