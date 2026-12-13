"""Drive ratings follow the hardware scenario rather than randomized episode caps."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from environments.shared.gait.robot_health import evaluation_rows
from environments.shared.gait.robot_ratings import PeakLimit, _peak_headroom, rating_metrics, rating_profile
from environments.shared.model_id import ModelId

TRIKE = ModelId("triceratops_horridus", "robot")
BIPED = ModelId("compsognathus_longipes", "robot")


@pytest.mark.parametrize("model_id", [TRIKE, BIPED])
def test_revision_two_bindings_match_every_mjcf_actuator(model_id):
    mujoco = pytest.importorskip("mujoco")
    environments = Path(__file__).resolve().parents[2]
    model = mujoco.MjModel.from_xml_path(str(model_id.asset_path(environments)))
    profile = rating_profile(model_id, 2)
    json.dumps(profile, allow_nan=False)
    assert model_id.matches(profile)
    drives = profile["drives"]
    assert len(drives) == model.nu == 12
    for i in range(model.nu):
        drive = drives[model.actuator(i).name]
        assert drive["joint"] == model.joint(model.actuator_trnid[i, 0]).name
        assert drive["joint_peak_envelope"] == ()
        assert drive["drive_turns_per_joint_turn"] == 1
    if model_id == TRIKE:
        assert {key for key, row in drives.items() if row["component"] == "X6-60"} == {"fl_flexion", "fr_flexion"}
        assert drives["rl_flexion"]["efficiency"] == 0.9
        assert drives["fl_roll"]["component"] == "X4"
        assert drives["fl_roll"]["efficiency"] == 1.0
        folded = profile["unmodeled_servo_saturation"]
        assert len(folded) == 4
        for joint in folded:
            assert model.joint(joint).stiffness[0] > 0
    else:
        assert {key for key, row in drives.items() if row["component"] == "STS3250-C001"} == {
            "left_hip_roll_act",
            "right_hip_roll_act",
        }
        assert drives["left_ankle_roll_act"]["component"] == "STS3215-C018"
        assert drives["left_knee_act"]["rated_output_nm"] == 0.980665
        assert drives["left_knee_act"]["voltage_v"] != drives["left_knee_act"]["rating_voltage_v"]


def test_stationary_load_has_signed_reserve_and_no_peak_duration_claim():
    torque = np.full(5000, -7.5)
    rms = {"rms_nm": 7.5, "rolling_1s_rms_nm": 7.5, "rolling_5s_rms_nm": 7.5}
    for joint, reference in (("rl_pitch", 7.5), ("rr_flexion", 6.75), ("fl_flexion", 10.8)):
        row = rating_metrics(TRIKE, 2, joint, torque, np.zeros_like(torque), 0.001, rms)
        assert row["rating_status"] == "provisional"
        assert row["continuous_nm"] == pytest.approx(reference)
        for prefix in ("continuous", "rolling_1s", "rolling_5s"):
            assert row[prefix + "_utilization"] == pytest.approx(7.5 / reference)
            assert row[prefix + "_headroom"] == pytest.approx(1.0 - 7.5 / reference)
        assert row["peak_headroom"] is None
        assert "neck_pitch" in row["unmodeled_servo_saturation"]
        if joint == "fl_flexion":
            assert row["motoring_headroom"] is None
        else:
            assert row["motoring_headroom"] is not None


def test_same_hardware_different_simulation_caps_and_incomplete_windows():
    load = np.full(1000, 18.0)
    rows = []
    for cap in (18.0, 21.0):
        trace = SimpleNamespace(
            dt=0.02,
            frame_skip=20,
            actuator_force_limits=np.array([[-cap, cap]]),
            actuator_force_substep=load.reshape(-1, 20, 1),
        )
        (sim,) = evaluation_rows(trace, ("fl_roll",), settle_steps=0)
        assert sim["peak_fraction"] == pytest.approx(18 / cap)
        rows.append(rating_metrics(TRIKE, 2, "fl_roll", load, None, 0.001, sim))
    assert rows[0] == rows[1]
    assert rows[0]["continuous_headroom"] == rows[0]["rolling_1s_headroom"] == pytest.approx(1 - 18 / 7.5)
    assert rows[0]["rolling_5s_headroom"] is None
    assert rows[0]["motoring_headroom"] is None


def test_motoring_curve_uses_coincident_signed_speed_and_excludes_braking():
    # Same magnitude, opposite sign is braking on the fastest sample.
    rpm = np.array([0.0, 83.0, -97.0, 150.0])
    torque = np.array([14.0, 16.0, -12.0, -19.0])

    def compare():
        return rating_metrics(TRIKE, 2, "fl_pitch", torque, rpm * math.pi / 30, 0.001, {})

    assert compare()["motoring_headroom"] == pytest.approx(1 - 12.0 / 10.5)
    torque[-1] = 1.0
    assert compare()["motoring_headroom"] is None
    assert compare()["motoring_out_of_range"] is True
    rpm[-1] = np.nan
    assert compare()["motoring_out_of_range"] is None


def test_peak_limit_needs_duration_direction_and_speed_evidence():
    limits = (PeakLimit(duration_s=0.002, max_speed_rad_s=2.0, positive_nm=10.0, negative_nm=4.0),)
    load = np.array([8.0, -5.0])
    speed = np.array([-1.5, 2.0])
    assert _peak_headroom(limits, load, speed, 0.001) == -0.25
    assert _peak_headroom(limits, load, speed, 0.002) is None
    assert _peak_headroom(limits, load, speed * 2, 0.001) is None


@pytest.mark.parametrize(
    ("model_id", "revision", "actuator", "status"),
    [
        (BIPED, 2, "left_knee_act", "reference_only"),
        (BIPED, 2, "left_knee", "unavailable"),
        (TRIKE, 1, "fl_pitch", "unavailable"),
        (TRIKE, None, "fl_pitch", "unavailable"),
        (ModelId(TRIKE.species, "anatomical"), 2, "fl_pitch", "unavailable"),
    ],
)
def test_missing_or_inapplicable_allowances_do_not_report_healthy(model_id, revision, actuator, status):
    row = rating_metrics(model_id, revision, actuator, np.ones(20), np.zeros(20), 0.001, {"rms_nm": 1})
    assert row["rating_status"] == status
    assert (
        row["continuous_nm"] is row["continuous_headroom"] is row["motoring_headroom"] is row["peak_headroom"] is None
    )
    assert "safe" not in row
    json.dumps(row, allow_nan=False)


def test_vendor_estimates_stay_separate_from_calibration_and_limit_screens():
    speed = np.array([83.0, -84.0, 0, -120.0]) * math.pi / 30
    torque = np.array([0, 1.8, -1.8, 0])
    x4 = rating_metrics(TRIKE, 2, "fl_pitch", torque, speed, 0.001, {})
    assert x4["reference_above_rated_speed_ms"] == 2  # includes unloaded and braking
    assert x4["reference_phase_rms_a"] == pytest.approx(math.sqrt(0.5))
    assert x4["reference_copper_mean_w"] == pytest.approx(0.3)
    assert x4["reference_copper_energy_j"] == pytest.approx(0.0012)
    assert "phase_peak_a" not in x4 and "case_peak_c" not in x4
    x6 = rating_metrics(TRIKE, 2, "fl_flexion", np.full(4, 2.1 * 0.9), speed, 0.001, {})
    assert x6["reference_copper_mean_w"] == pytest.approx(1.5 * 0.41)
    assert x6["reference_above_rated_speed_ms"] is None
    for model, rev, name in ((TRIKE, 1, "fl_pitch"), (BIPED, 2, "left_knee_act")):
        row = rating_metrics(model, rev, name, torque, speed, 0.001, {})
        assert row["reference_phase_rms_a"] is row["reference_copper_mean_w"] is None
