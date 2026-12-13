"""Strict hardware preflight and advisory resolution without training."""

from __future__ import annotations

import json

import pytest

from environments.shared import robot_hardware as hw
from environments.shared.model_id import ModelId
from environments.shared.result_bundle.hashing import canonical_json_sha256
from environments.shared.scripts.validate_robot_hardware import main

TRIKE = ModelId("triceratops_horridus", "robot")
COMPY = ModelId("compsognathus_longipes", "robot")


@pytest.fixture
def original():
    return hw.profile_path(TRIKE).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "source,replacement",
    [
        ("robot-hardware/v1", "robot-hardware/v9"),
        ("triceratops_horridus", "fixture_test"),
        ("physics_revision = 2", "physics_revision = 2.0"),
        ("physics_revision = 2", "physics_revision = 3"),
        ("joint_output", "drive_output"),
        ("discharge_only", "discharging"),
        ('hardware_revision = "fore128-r2"', 'hardware_revision = ""'),
        ("main = 48.0", "main = nan"),
        ("main = 48.0", "main = true"),
        ("main = 48.0", "main = " + "9" * 400),
        ("peak_output_nm = 30.0", "peak_output_nm = 2.0"),
        ("peak_output_nm", "peak_output_kg_cm"),
        ("ambient_c = 27.0", "ambient_c = -274"),
        ('rail = "main"', 'rail = "other"'),
        ("provisional", "certified"),
        ("phase_rms", "peak"),
        ("[83.0, 21.0]", "[0, 21]"),
        ("[83.0, 21.0]", "[83]"),
        ('joint = "fl_roll"', 'joint = "fl_pitch"'),
        ('component = "X4"', 'component = "unlisted"'),
        ("efficiency = 0.9", "efficiency = 1.5"),
        ("efficiency = 0.9", "drive_turns_per_joint_turn = 2"),
        ('"fl_ankle", "fr_ankle"', '"fl_ankle", "fl_ankle"'),
        ('["fl_ankle", "fr_ankle", "rl_ankle", "rr_ankle"]', "[]"),
        ("[rails]", 'excluded_parts = ["fl_pushrod"]\n[rails]'),
        ("[rails]", 'excluded_actuators = ["fl_pitch"]\n[rails]'),
        ('actuator = "fl_flexion"', 'actuator = "fl_roll"'),
        ('source = "ROBOT_PART_LOADS/v1"', 'typo = "unknown"'),
    ],
)
def test_reject_invalid_profile(tmp_path, original, source, replacement):
    assert source in original
    path = tmp_path / "hardware.toml"
    path.write_text(original.replace(source, replacement, 1), encoding="utf-8")
    with pytest.raises(ValueError):
        hw.load_hardware(path, TRIKE, 2)


def test_content_digest_covers_resolved_values_and_survives_json(tmp_path, original, monkeypatch, caplog):
    path = tmp_path / "hardware.toml"
    monkeypatch.setattr(hw, "profile_path", lambda model_id: path)
    assert hw.resolve_hardware(TRIKE, 2) is None
    assert "raw loads" in caplog.text
    path.write_text(original, encoding="utf-8")
    first = hw.resolve_hardware(TRIKE, 2)
    snapshot = json.loads(json.dumps(first.record(), allow_nan=False))
    assert first.digest == canonical_json_sha256(snapshot)
    with pytest.raises(TypeError):
        first.drives["extra"] = first.drives["fl_roll"]
    path.write_text("# Comment\n" + original.replace("48.0", "48"), encoding="utf-8")
    assert hw.resolve_hardware(TRIKE, 2).digest == first.digest
    path.write_text(original.replace("48.0", "47.5"), encoding="utf-8")
    assert hw.resolve_hardware(TRIKE, 2).digest != first.digest
    assert first.drives["fl_roll"].voltage_v == 48.0
    assert hw.resolve_hardware(TRIKE, 1) is None
    assert hw.resolve_hardware(TRIKE, None) is None
    assert hw.resolve_hardware(ModelId(TRIKE.species, "anatomical"), 2) is None


def test_duration_limited_joint_envelope(tmp_path, original):
    path = tmp_path / "hardware.toml"
    row = "joint_peak_envelope = [{duration_s=1, max_speed_rad_s=0, positive_nm=2, negative_nm=3}]"
    configured = original.replace('joint = "fr_roll",', 'joint = "fr_roll", ' + row + ",")
    path.write_text(configured, encoding="utf-8")
    drives = hw.load_hardware(path, TRIKE, 2).drives
    drive = drives["fr_roll"]
    assert drive.component == drives["rr_flexion"].component
    assert not drives["rr_flexion"].joint_peak_envelope
    assert drive.joint_peak_envelope == (hw.PeakLimit(1, 0, 2, 3),)
    for invalid in ("[]", "[1]", "[{duration_s=1}]", row.split(" = ")[1].replace("duration_s=1", "duration_s=-1")):
        path.write_text(configured.replace(row, "joint_peak_envelope = " + invalid), encoding="utf-8")
        with pytest.raises(ValueError):
            hw.load_hardware(path, TRIKE, 2)


@pytest.mark.parametrize("model_id", [TRIKE, COMPY])
def test_preflight_reports_gaps_without_inventing_ratings(model_id, capsys):
    assert main(["--species", model_id.species, "--embodiment", "robot"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["hardware_digest"] == hw.resolve_hardware(model_id, 2).digest
    assert len(result["mapped_drives"]) == result["actuators"] == 12
    assert len(result["missing_peak_envelope"]) == 12
    assert len(result["missing_continuous_reference"]) == (0 if model_id == TRIKE else 12)
    assert result["missing_part_allowables"] == result["part_load_paths"]
    assert len(result["part_load_paths"]) == (14 if model_id == TRIKE else 0)
    assert result["bench_calibration"] == "not_checked"


def test_explicit_exclusion_and_bad_bindings(tmp_path, original, capsys):
    args = ["--species", TRIKE.species, "--embodiment", "robot"]
    path = tmp_path / "hardware.toml"
    args.extend(["--profile", str(path)])
    missing = "\n".join(line for line in original.splitlines() if not line.startswith("rr_pitch ="))
    for text, error in (
        (missing, "Unmapped actuators"),
        (original.replace('joint = "rr_pitch"', 'joint = "missing"'), "expected joint"),
        (original.replace('"fl_ankle"', '"fl_pitch"'), "passive hinge spring"),
        (original.replace('"neck_pitch"', '"missing"'), "unactuated joint"),
        (original.replace('limb = "rl"', 'limb = "wrong"'), "Unknown limb labels"),
    ):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(SystemExit) as exc:
            main(args)
        assert exc.value.code == 2
        assert error in capsys.readouterr().err
    path.write_text('excluded_actuators = ["rr_pitch"]\n' + missing, encoding="utf-8")
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert len(report["mapped_drives"]) == 11
    assert report["excluded_actuators"] == ["rr_pitch"]
    with pytest.raises(SystemExit):
        main(["--species", TRIKE.species, "--embodiment", "anatomical"])
