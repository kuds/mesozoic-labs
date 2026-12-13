"""Regression cases for the Release C ratings after migration to hardware.toml."""

from dataclasses import replace

import numpy as np
import pytest

from environments.shared.gait.robot_ratings import _motoring, rating_metrics, rating_profile
from environments.shared.model_id import ModelId
from environments.shared.robot_hardware import resolve_hardware

TRIKE = ModelId("triceratops_horridus", "robot")
COMPY = ModelId("compsognathus_longipes", "robot")


@pytest.mark.parametrize("model", [TRIKE, COMPY])
def test_revision_two_export_and_fixed_loads(model):
    hardware = resolve_hardware(model, 2)
    assert hardware is not None
    export = rating_profile(model, 2, hardware=hardware)
    assert export == rating_profile(model, 2)
    assert export["hardware_digest"] == hardware.digest
    assert export["hardware_revision"] == hardware.hardware_revision
    assert len(export["drives"]) == 12

    # Every drive experiences the same 5 s profile with motoring, braking and a hold.
    torque = np.tile([3.0, -3.0, 3.0, -3.0], 1250)
    speed = np.tile([0.0, 12.0, 1.0, -1.0], 1250)
    for name, drive in export["drives"].items():
        rms = dict(rms_nm=3.0, rolling_1s_rms_nm=3.0, rolling_5s_rms_nm=3.0)
        row = rating_metrics(model, 2, name, torque, speed, 0.001, rms, hardware=hardware)
        assert row["peak_headroom"] is None
        if model == COMPY:
            roll = name in {"left_hip_roll_act", "right_hip_roll_act"}
            assert drive["rated_output_nm"] == (1.569064 if roll else 0.980665)
            assert drive["no_load_rad_s"] == (7.873666 if roll else 4.717106)
            assert row["continuous_headroom"] is row["reference_copper_mean_w"] is None
            continue
        elbow = name in {"fl_flexion", "fr_flexion"}
        efficiency = 0.9 if name.endswith("_flexion") else 1.0
        reference = (12.0 if elbow else 7.5) * efficiency
        current = 3 / ((2.1 if elbow else 1.8) * efficiency)
        assert row["rolling_5s_headroom"] == pytest.approx(1 - 3 / reference)
        assert row["reference_copper_mean_w"] == pytest.approx(1.5 * (0.41 if elbow else 0.40) * current**2)
        assert row["reference_above_rated_speed_ms"] == (None if elbow else 1250)
        if elbow:
            assert row["motoring_headroom"] is None
        else:
            assert row["motoring_headroom"] == pytest.approx(1 - 3 / (21 * efficiency))


def test_failed_resolution_never_reloads_a_rating_for_the_same_model():
    profile = rating_profile(TRIKE, 2, hardware=None)
    assert profile["drives"] == {} and profile["hardware_digest"] is None
    row = rating_metrics(TRIKE, 2, "fl_roll", np.ones(2), np.zeros(2), 0.001, {}, hardware=None)
    assert row["rating_status"] == "unavailable"
    assert row["reference_copper_mean_w"] is None


def test_export_rejects_a_profile_from_another_robot_or_revision():
    hardware = resolve_hardware(TRIKE, 2)
    assert hardware is not None
    for model, revision in ((COMPY, 2), (TRIKE, 1)):
        with pytest.raises(ValueError, match="different robot or physics revision"):
            rating_profile(model, revision, hardware=hardware)


def test_partial_speed_curve_does_not_extend_past_its_knots():
    hardware = resolve_hardware(TRIKE, 2)
    assert hardware is not None
    drive = replace(hardware.drives["fl_roll"], motoring_rpm_nm=((0.0, 5.0), (100.0, 2.0)))
    assert _motoring(drive, np.ones(1), np.array([101 * np.pi / 30])) == (None, True)
