"""Check the visible MuJoCo surfaces in the same scene data the viewer uses."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

EXAMPLES = Path(__file__).resolve().parents[3] / "examples"


@pytest.mark.parametrize(
    ("species", "joint", "skin"),
    [
        ("keuppia_levante", "arm0_0_yaw", "arm0_mantle"),
        ("nanaimoteuthis_haggarti", "left_flap", "paired_fins"),
    ],
)
def test_articulated_skin_is_finite_and_follows_the_driven_limb(species, joint, skin):
    model = mujoco.MjModel.from_xml_path(str(EXAMPLES / species / "model.xml"))
    data = mujoco.MjData(model)
    scene = mujoco.MjvScene(model, maxgeom=1000)
    options, camera = mujoco.MjvOption(), mujoco.MjvCamera()
    moving = model.skin(skin).id
    first, count = model.skin_vertadr[moving], model.skin_vertnum[moving]
    assert options.skingroup[model.skin_group[moving]]

    def limb_vertices():
        mujoco.mj_forward(model, data)
        mujoco.mjv_updateScene(model, data, options, None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene)
        vertices = scene.skinvert.reshape(-1, 3)
        assert np.isfinite(vertices).all() and np.isfinite(scene.skinnormal).all()
        return vertices[first : first + count].copy()

    rest = limb_vertices()
    data.joint(joint).qpos[0] += 0.3  # Radians, within either model's joint range.
    travel = np.linalg.norm(limb_vertices() - rest, axis=1)
    assert travel.max() > 0.01 * model.stat.extent
