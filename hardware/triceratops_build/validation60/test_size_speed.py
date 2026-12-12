"""Checks for the size comparison and the limits of the original gaits."""

import csv
from pathlib import Path

import numpy as np
import pytest

if __package__:
    from . import size_speed as experiment
else:
    import size_speed as experiment


def test_mass_and_hip_height():
    tr = experiment.tr
    stand = tr.GAITS["stand"]
    assert experiment.scaled_xml(experiment.DESIGN, stand, 60, "ledger") == tr.model_xml(experiment.DESIGN, stand)
    for cm, mode, kg in ((50, "ledger", 14.21), (80, "fixed_mass", 15.5), (80, "ledger", 19.358)):
        xml = experiment.scaled_xml(experiment.DESIGN, stand, cm, mode)
        model = tr.mj.MjModel.from_xml_string(xml)
        assert model.body_mass.sum() == pytest.approx(kg, abs=0.001)
        data = tr.mj.MjData(model)
        tr.mj.mj_forward(model, data)
        assert data.body("left_hind_upper_link").xpos[2] == pytest.approx(0.32 * cm / 60)
        np.testing.assert_allclose(model.actuator_forcerange[:3, 1], (21, 21, 37.8))


def test_speed_trials_cover_requested_combinations():
    with (Path(__file__).parent / "results/size-speed.csv").open() as f:
        table = list(csv.DictReader(f))
    assert len(table) == 86
    for plan, row in zip(experiment.scenarios(), table, strict=True):
        assert plan == (
            row["study"],
            int(row["frill_cm"]),
            row["gait"],
            float(row["command_mps"]) if row["command_mps"] else None,
        )
    assert sum(r["status"] == "outside_IK_reach" for r in table) == 6
    assert sum(r["status"] == "fall" for r in table) == 1


def test_compare_two_profiles():
    walk, trot = [experiment.evaluate(("speed", 60, name, 0.3)) for name in ("brisk", "trot")]
    assert walk["steady_x4_rpm"] > 83 > trot["steady_x4_rpm"]
    assert walk["gear_fraction"] > 1 > trot["gear_fraction"]
    assert all(abs(row["mps"] - 0.30) < 0.015 for row in (walk, trot))
