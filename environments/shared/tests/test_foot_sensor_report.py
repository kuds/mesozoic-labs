"""Foot sensor readings, floor reaction and body weight on the manifest models."""

from __future__ import annotations

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from environments.shared.config import build_env
from environments.shared.model_id import ModelId
from environments.shared.scripts import foot_sensor_report
from environments.shared.species_names import model_ids


@pytest.mark.parametrize("model_id", model_ids(), ids=str)
def test_settled_foot_sensor_report(model_id):
    row = foot_sensor_report.report(model_id)
    assert row["n_floor_contacts"] > 0
    assert row["sensor_over_contact"] == pytest.approx(1.0, rel=0.05)
    assert row["contact_over_weight"] == pytest.approx(1.0, rel=0.05)


def test_model_gravity_and_floor_force_with_silent_sensors(monkeypatch):
    model_id = ModelId("tyrannosaurus_rex", "anatomical")
    env = build_env(model_id, 1, reset_noise_scale=0.0)
    env.model.opt.gravity[2] = -7
    expected = env.model.body("pelvis").subtreemass[0] * 7
    monkeypatch.setattr(foot_sensor_report, "build_env", lambda *args, **kwargs: env)
    monkeypatch.setattr(env, "_foot_contact_forces", lambda: (0.0, 0.0))

    row = foot_sensor_report.report(model_id, settle_steps=10)
    assert row["animal_weight_n"] == pytest.approx(expected)
    assert row["contact_total_n"] > 0
    assert row["sensor_over_contact"] == 0.0


def test_unnamed_floor_ignores_scenery():
    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <geom type="plane" size="0 0 1"/>
          <body pos="0 0 .09"><freejoint/><geom type="sphere" size=".1"/></body>
          <body pos="1 0 .09"><freejoint/><geom type="sphere" size=".1"/></body>
        </worldbody></mujoco>
    """)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    morphology = SimpleNamespace(
        is_floor=np.array([True, False, False]),
        is_animal=np.array([False, True, False]),
        geom_foot=np.array([-1, 0, -1]),
    )
    force, count = foot_sensor_report._floor_vertical_force(SimpleNamespace(model=model, data=data), morphology)
    assert data.ncon == 2
    assert count == 1
    assert force > 0
