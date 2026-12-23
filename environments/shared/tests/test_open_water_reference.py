"""Regression checks for a submerged free body and the giant's scripted fin trials."""

import copy
import json

import mujoco
import numpy as np
import pytest

from examples.nanaimoteuthis_haggarti import validate
from examples.nanaimoteuthis_haggarti.physics import load_swimmer
from examples.nanaimoteuthis_haggarti.validate import MODES, RECORD_PATH, record_differences, run_validation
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
    model = load_swimmer()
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
    # The committed record, input hashes included, must describe this checkout (validate.py --check).
    assert record_differences(result, json.loads(RECORD_PATH.read_text(encoding="utf-8"))) == []
    with np.load(output) as trace:
        assert set(trace.files) == {"time", *MODES}
        assert trace["time"][0] == 0 and np.isclose(trace["time"][-1], result["duration_s"])
        for name in MODES:
            assert len(trace[name]) == len(trace["time"])
            np.testing.assert_array_equal(trace[name][0], trace["locked"][0])
    # The operative swimmer should sink without a stroke. Both neutral controls
    # separately exclude unintended motion from numerical drift or dry actuation.
    metrics = result["metrics"]
    assert -0.18 < metrics["locked"]["vertical_m"] < -0.15
    assert metrics["neutral_locked"]["max_com_displacement_m"] < 1e-9
    assert metrics["fluid_off"]["max_com_displacement_m"] < 0.001
    assert 2.52 < metrics["straight"]["forward_m"] < 2.55
    left = result["metrics"]["left"]
    right = result["metrics"]["right"]
    assert 10.8 < left["yaw_deg"] < 11.2
    np.testing.assert_allclose(left["yaw_deg"], -right["yaw_deg"], atol=1e-6)
    np.testing.assert_allclose(left["lateral_m"], -right["lateral_m"], atol=1e-6)


def test_record_check_wants_equal_hashes_and_floats_within_tolerance(monkeypatch, capsys):
    record = json.loads(RECORD_PATH.read_text(encoding="utf-8"))
    computed = copy.deepcopy(record)
    straight = computed["metrics"]["straight"]
    # Roundoff passes: a symmetric metric of about 1e-16 needs the absolute tolerance.
    straight["lateral_m"] = 5e-10
    straight["forward_m"] *= 1 + 5e-10
    assert record_differences(computed, record) == []
    straight["forward_m"] *= 1 + 1e-8
    straight["max_cross_track_m"] = 2e-9
    computed["physics_sha256"] = computed["physics_sha256"][:-1] + "0"
    computed["visual_sha256"]["surfaces.xml"] = "0" * 64
    computed["checks"]["left_turn"] = False
    computed["metrics"]["left"]["max_contacts"] = 1
    computed["solver"] = "native"
    del computed["timestep_s"]
    differences = record_differences(computed, record)
    assert [line.split(":")[0] for line in differences] == [
        "checks.left_turn",
        "metrics.left.max_contacts",
        "metrics.straight.forward_m",
        "metrics.straight.max_cross_track_m",
        "physics_sha256",
        "solver",
        "timestep_s",
        "visual_sha256.surfaces.xml",
    ]
    assert "solver: computed 'native', not recorded" in differences
    assert "timestep_s: recorded 0.004, not computed" in differences

    # --check prints the differences and exits nonzero, without the physics in this test.
    monkeypatch.setattr(validate, "run_validation", lambda trajectory, timestep_factor: computed)
    assert validate.main(["--check"]) == 1
    out = capsys.readouterr().out
    assert "validation.json differs from this checkout in 8 field(s)" in out
    assert f"physics_sha256: recorded {record['physics_sha256']!r}" in out
    monkeypatch.setattr(validate, "run_validation", lambda trajectory, timestep_factor: record)
    assert validate.main(["--check"]) == 0
    assert "validation.json matches this checkout" in capsys.readouterr().out
    # The record is at 4 ms, so a 1 ms run cannot be checked against it.
    with pytest.raises(SystemExit) as refused:
        validate.main(["--check", "--timestep-factor", "0.25"])
    assert refused.value.code == 2


def test_check_reads_the_record_before_output_replaces_it(tmp_path, monkeypatch, capsys):
    """--check --output validation.json regenerates the record and still lists what changed."""
    record = json.loads(RECORD_PATH.read_text(encoding="utf-8"))
    stale = copy.deepcopy(record)
    stale["metrics"]["straight"]["forward_m"] += 0.5
    # A checkout whose record is stale, with run_validation's result standing in for this one.
    path = tmp_path / "examples" / "nanaimoteuthis_haggarti" / RECORD_PATH.name
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(stale), encoding="utf-8")
    monkeypatch.setattr(validate, "MODEL_PATH", path.with_name("model.xml"))
    monkeypatch.setattr(validate, "RECORD_PATH", path)
    monkeypatch.setattr(validate, "run_validation", lambda trajectory, timestep_factor: record)
    assert validate.main(["--check", "--output", str(path)]) == 1
    out = capsys.readouterr().out
    assert "differs from this checkout in 1 field(s)" in out and "metrics.straight.forward_m" in out
    assert json.loads(path.read_text(encoding="utf-8")) == record
    assert validate.main(["--check", "--output", str(path)]) == 0


def test_native_fluid_forces_still_omit_the_added_mass_acceleration_term():
    # Guard against double-counting if a MuJoCo upgrade adds the acceleration
    # reaction that physics.AddedMass supplies for the swimmer.
    model = load_swimmer()
    blade = model.geom("left_blade").id
    # Lamb's added mass for broadside motion of the 0.73 x 1.33 m fin is almost four times its own mass.
    heave_added_mass = model.opt.density * model.geom_fluid[blade, 8]
    assert 3.5 < heave_added_mass / model.body_mass[model.geom_bodyid[blade]] < 4.2
    size = " ".join(map(str, model.geom_size[blade]))
    lone = mujoco.MjModel.from_xml_string(
        f"""<mujoco><option density="1025" viscosity="0.00105" gravity="0 0 0"/><worldbody><body>
        <freejoint/><geom type="ellipsoid" size="{size}" density="1025" fluidshape="ellipsoid"/>
        </body></worldbody></mujoco>"""
    )
    data = mujoco.MjData(lone)
    data.qfrc_applied[2] = 100.0
    mujoco.mj_forward(lone, data)
    # Pushed broadside from rest, the fin accelerates with its dry mass alone.
    np.testing.assert_allclose(100.0 / data.qacc[2], lone.body_mass[1], rtol=1e-9)
