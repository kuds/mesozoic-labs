"""Physics-clock hinge measurements and the distinction between model motion and part flex."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from environments.shared.gait.robot_joints import JointCapture
from environments.shared.model_id import ModelId


def test_triceratops_ankle_uses_the_preintegration_angle_and_its_own_episode_spring():
    mujoco = pytest.importorskip("mujoco")
    from environments.shared.species_registry import env_class

    with env_class(ModelId("triceratops_horridus", "robot"))() as env:
        env.reset(seed=3042)
        model, data = env.model, env.data
        joint = model.joint("fl_ankle")
        data.qpos[joint.qposadr] = np.deg2rad(10)
        data.qvel[joint.dofadr] = 0
        mujoco.mj_step(model, data)
        assert data.qpos[joint.qposadr][0] != pytest.approx(np.deg2rad(10))
        capture = JointCapture(env)
        capture.sample(env)
        env.reset(seed=3043)
        joint.stiffness[:] = 1.0
        joint.range[:] = [-1, 1]
        rows = {r["joint"]: r for r in capture.rows(settle_steps=1)}

    ankle = rows["fl_ankle"]
    assert ankle["stiffness_nm_per_rad"] == pytest.approx(2.032)
    assert ankle["min_lower_travel_deg"] == pytest.approx(32)
    assert ankle["min_upper_travel_deg"] == pytest.approx(12)
    assert ankle["min_travel_deg"] == pytest.approx(12)
    assert ankle["peak_spring_deflection_deg"] == pytest.approx(10)
    assert ankle["peak_spring_nm"] == pytest.approx(2.032 * np.deg2rad(10))
    assert ankle["peak_damping_nm"] == 0
    assert ankle["link_flex_deg"] is None
    assert ankle["startup_peak_spring_nm"] == ankle["peak_spring_nm"]
    assert ankle["settled_peak_spring_nm"] is None
    assert rows["fl_pitch"]["peak_spring_deflection_deg"] is None
    assert rows["fl_pitch"]["peak_spring_nm"] is None
    json.dumps(rows, allow_nan=False)


def test_repeated_strikes_survive_the_settle_boundary_and_exclude_joint_friction():
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(
        """<mujoco><worldbody><body>
        <joint name="ankle" range="-22 22" frictionloss=".05" stiffness="2.032" damping=".1"/>
        <geom type="sphere" size=".1"/>
        </body></worldbody></mujoco>"""
    )
    data = mujoco.MjData(model)
    env = SimpleNamespace(model=model, data=data, frame_skip=2)
    capture = JointCapture(env)
    expected = []
    for angle in (30, 29, 28, -30, 0, -25, -26):
        data.qpos[0] = np.deg2rad(angle)
        data.qvel[0] = 0
        mujoco.mj_step(model, data)
        selected = data.efc_type == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT
        reaction = data.efc_J[selected] @ data.efc_force[selected]  # 1 DOF
        expected.append(reaction)
        capture.sample(env)

    assert expected[0] < 0 < expected[3]
    assert abs(expected[-1]) != pytest.approx(abs(data.qfrc_constraint[0]))
    (row,) = capture.rows(settle_steps=1)
    assert row["duration_s"] == pytest.approx(7 * model.opt.timestep)
    assert row["min_travel_deg"] == pytest.approx(-8)
    assert row["peak_stop_nm"] == pytest.approx(np.abs(expected).max())
    assert row["stop_impulse_nms"] == pytest.approx(np.abs(expected).sum() * model.opt.timestep)
    assert row["stop_dwell_ms"] == pytest.approx(6 * model.opt.timestep * 1000)
    assert row["stop_strikes"] == 3
    assert row["startup_stop_strikes"] == 1
    assert row["settled_stop_strikes"] == 2
    assert row["settled_stop_dwell_ms"] == pytest.approx(4 * model.opt.timestep * 1000)


def test_unlimited_hinge_has_no_travel_or_strike_margin_and_multistage_is_refused():
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(
        """<mujoco><worldbody><body>
        <joint name="free_hinge" damping=".1" stiffness="2" springref="5"/>
        <geom type="sphere" size=".1"/>
        </body></worldbody></mujoco>"""
    )
    data = mujoco.MjData(model)
    env = SimpleNamespace(model=model, data=data, frame_skip=1)
    capture = JointCapture(env)
    assert capture.rows(0)[0]["peak_damping_nm"] is None
    data.qvel[0] = -2.0
    mujoco.mj_step(model, data)
    capture.sample(env)
    (row,) = capture.rows(0)
    assert row["limited"] is False
    assert row["min_travel_deg"] is None
    assert row["peak_stop_nm"] is None
    assert row["stop_strikes"] is None
    assert row["peak_spring_deflection_deg"] == pytest.approx(5)
    assert row["settled_peak_damping_nm"] == pytest.approx(0.2)
    assert row["startup_duration_s"] is None
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
    with pytest.raises(ValueError, match="single-stage"):
        JointCapture(env)
