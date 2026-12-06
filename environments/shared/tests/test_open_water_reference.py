"""Regression checks for a submerged free body and the giant's scripted fin trials."""

import mujoco
import numpy as np

from examples.nanaimoteuthis_haggarti.validate import MODEL_PATH, MODES, run_validation
from examples.shared.open_water import SwimTrace


def test_metrics_respect_starting_heading_and_the_yaw_wrap():
    angles = np.radians([175.0, 179.0, -175.0])
    forward = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(3)))
    along = forward[0, :2]
    left = np.array([-along[1], along[0]])
    xy = np.array([along * s + left * s / 2 for s in (0, 1, 2)])
    trace = SwimTrace(np.arange(3), np.empty((3, 0)), np.column_stack((xy, [0, -1, 0])), forward, 0)
    metrics = trace.metrics()
    np.testing.assert_allclose(
        [metrics["forward_m"], metrics["lateral_m"], metrics["yaw_deg"], metrics["max_vertical_excursion_m"]],
        [2, 1, 10, 1],
    )


def test_swimmer_uses_only_internal_fin_actuators_and_still_water():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    assert model.joint("root").type == mujoco.mjtJoint.mjJNT_FREE
    assert model.opt.density == 1025 and model.opt.viscosity > 0
    np.testing.assert_array_equal(model.opt.wind, [0, 0, 0])
    assert model.nu > 0
    assert np.all(model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
    actuated = [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]]
    assert actuated == ["left_flap", "left_pitch", "right_flap", "right_pitch"]
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    tips = [i for i in range(model.nsite) if model.site(i).name.startswith("arm_tip_")]
    assert len(tips) == 8
    span = data.site("mantle_tip").xpos[0] - data.site_xpos[tips, 0].min()
    np.testing.assert_allclose(span, 8.0, atol=0.02)


def test_open_water_propulsion_and_mirrored_turns(tmp_path):
    output = tmp_path / "swim.npz"
    result = run_validation(output)
    assert result["passed"], {k: v for k, v in result["metrics"].items() if k != "locked"}
    with np.load(output) as trace:
        assert set(trace.files) == {"time", *MODES}
        assert trace["time"][0] == 0 and np.isclose(trace["time"][-1], result["duration_s"])
        for name in MODES:
            assert len(trace[name]) == len(trace["time"])
            np.testing.assert_array_equal(trace[name][0], trace["locked"][0])
    left = result["metrics"]["left"]
    right = result["metrics"]["right"]
    np.testing.assert_allclose(left["yaw_deg"], -right["yaw_deg"], rtol=0.05, atol=1)
