"""Offline calibration writes a finite report outside runs and preserves the source."""

import json

import pytest

from environments.shared import robot_calibration
from environments.shared.model_id import ModelId
from environments.shared.plant_contract import load_plant_versions
from environments.shared.scripts.validate_robot_calibration import REPORT_FILENAME, main
from environments.shared.tests.robot_bench_fixture import bench_bundle

TRIKE = ModelId("triceratops_horridus", "robot")


def _args(source, out_dir):
    return ["--species", TRIKE.species, "--embodiment", "robot", "--bench", str(source), "--out-dir", str(out_dir)]


def test_validate_refuses_output_in_run_or_over_input_before_reading(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(robot_calibration, "load_bench", lambda *a: pytest.fail("guard was too late"))
    source = tmp_path / REPORT_FILENAME
    source.write_text("original")
    with pytest.raises(SystemExit):
        main(_args(source, tmp_path))
    assert "preserves the input" in capsys.readouterr().err
    assert source.read_text() == "original"
    run = tmp_path / "run"
    run.mkdir()
    (run / "provenance.json").write_text("{}")
    with pytest.raises(SystemExit):
        main(_args(source, run / "stage"))
    assert "inside the run directory" in capsys.readouterr().err
    assert not (run / "stage").exists()


def test_validate_rejects_synthetic_data_and_preserves_previous_report(tmp_path):
    path = tmp_path / "bench.json"
    path.write_text(json.dumps(bench_bundle()))
    previous = tmp_path / REPORT_FILENAME
    previous.write_text("previous")
    with pytest.raises(SystemExit):
        main(_args(path, tmp_path))
    assert previous.read_text() == "previous"


def test_validate_writes_profile_for_exact_plant_revision(tmp_path, monkeypatch):
    source = tmp_path / "bench.json"
    revision = load_plant_versions()[1][TRIKE].physics_revision
    profile = robot_calibration.fit_calibration(bench_bundle(), TRIKE, revision)

    def load_fixture(path, model_id, physics_revision):
        assert (path, model_id, physics_revision) == (source, TRIKE, revision)
        return profile

    monkeypatch.setattr(robot_calibration, "load_bench", load_fixture)
    out = tmp_path / "report"
    assert main(_args(source, out)) == 0
    assert json.loads((out / REPORT_FILENAME).read_text()) == json.loads(json.dumps(profile, allow_nan=False))
