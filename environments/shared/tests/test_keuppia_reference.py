"""Keep the published tabletop model in sync and exercise its three-tendon transmission."""

import mujoco
import numpy as np

from examples.keuppia_levante.build import ARM_LENGTH, MODEL_PATH, write_model
from examples.keuppia_levante.validate import run_trial


def test_tabletop_model_matches_builder_and_specimen_dimensions(tmp_path):
    generated = tmp_path / "model.xml"
    write_model(generated)
    assert generated.read_bytes() == MODEL_PATH.read_bytes()
    model = mujoco.MjModel.from_xml_path(str(generated))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(2 * model.geom("mantle").size[:2], [0.112, 0.063])
    np.testing.assert_allclose(data.site("arm0_tip").xpos[0] - data.site("mantle_rear").xpos[0], 0.316)
    for arm in range(8):
        chain = [data.body(f"arm{arm}_{i}").xpos.copy() for i in range(10)]
        chain.append(data.site(f"arm{arm}_tip").xpos.copy())
        arc_length = np.linalg.norm(np.diff(chain, axis=0), axis=1).sum()
        np.testing.assert_allclose(arc_length, ARM_LENGTH, atol=1e-6)
    assert model.nu == model.ntendon == 3
    assert np.all(model.actuator_trntype == mujoco.mjtTrn.mjTRN_TENDON)
    assert np.all(model.actuator_gear[:, 0] == -1)
    assert np.all(model.actuator_ctrlrange[:, 0] == 0)


def test_scripted_pull_and_return():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    report = run_trial(model)
    assert report["passed"], report
