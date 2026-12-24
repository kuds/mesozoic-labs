"""Every media tool stops before rendering without a website checkout, and its pictures keep a skin's own tones."""

import importlib
import itertools
import sys

import mujoco
import numpy as np
import pytest

from environments.shared.review_media import keep_ramps


@pytest.mark.parametrize(
    ("module", "arguments"),
    [
        ("tools.render_turntables", ()),
        ("tools.export_specimens", ()),
        ("environments.dibothrosuchus_elaphros.scripts.render_review", ("trace.npz",)),
        ("environments.velociraptor_mongoliensis.scripts.render_review", ("film",)),
        ("environments.tyrannosaurus_rex.scripts.render_review", ("film",)),
        ("examples.nanaimoteuthis_haggarti.render_review", ("detail",)),
        ("examples.triceratops_horridus.render_review", ("trace.npz",)),
    ],
)
def test_media_tools_name_a_missing_website_checkout(monkeypatch, tmp_path, module, arguments) -> None:
    if module == "tools.export_specimens":
        pytest.importorskip("trimesh")
    main = importlib.import_module(module).main
    monkeypatch.setattr(sys, "argv", [module, *arguments, "--site", str(tmp_path)])
    with pytest.raises(SystemExit, match="No website checkout at .*--site"):
        main()
    assert not list(tmp_path.iterdir())


def test_keep_ramps_draws_a_distant_surface_in_its_own_tone() -> None:
    """A cube takes its tone from the dark middle of a ramp with white edges, and it must not turn lighter far away."""
    vertices = " ".join(f"{x} {y} {z}" for x, y, z in itertools.product((-1, 1), repeat=3))
    middle = " ".join(["0.5 0  0.5 1"] * 4)
    model = mujoco.MjModel.from_xml_string(f"""
      <mujoco>
        <asset>
          <texture name="ramp" type="2d" builtin="flat" width="8" height="128"/>
          <material name="skin" texture="ramp" emission="1"/>
          <mesh name="cube" vertex="{vertices}" texcoord="{middle}"/>
        </asset>
        <worldbody><geom type="mesh" mesh="cube" material="skin"/></worldbody>
      </mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 90, 0, 40
    ramp = model.tex_data[: 8 * 128 * 3].reshape(128, 8, 3)

    def tone(edges: int, helper: bool) -> float:
        ramp[:], ramp[:, 2:6] = edges, 60
        with mujoco.Renderer(model, width=64, height=48) as renderer:
            if helper:
                keep_ramps(renderer)
            renderer.update_scene(data, camera=camera)
            return float(renderer.render()[24, 32].mean())

    try:
        own_tone = tone(edges=60, helper=False)
    except Exception:  # noqa: BLE001
        pytest.skip("this machine has no OpenGL context")
    assert tone(edges=255, helper=False) > own_tone + 20  # what the helper is for
    assert np.isclose(tone(edges=255, helper=True), own_tone, atol=2)
