"""Exercise saved SB3 results with only local text, metadata and chart files."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from environments.shared.model_id import ModelId
from notebooks.saved_reports import display_report, validate_report

SWIMMER = ModelId("keuppia_levante", "anatomical")
FIN = ModelId("nanaimoteuthis_haggarti", "anatomical")
ROBOT = ModelId("triceratops_horridus", "robot")


@pytest.fixture
def shown(monkeypatch):
    output = []
    display = SimpleNamespace(
        display=lambda value, **kwargs: output.append((value, kwargs)),
        Image=lambda filename, width: Path(filename),
    )
    monkeypatch.setitem(sys.modules, "IPython.display", display)
    return output


@pytest.fixture
def screen(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "summary.md").write_text("# Saved screen")
    (tmp_path / "screen.json").write_text(json.dumps({"species": SWIMMER.species, "behavior": "follow_direction"}))
    return tmp_path


def test_screen_only_shows_saved_figures_and_one_example(screen, shown):
    (screen / "evaluation").mkdir()
    charts = ["reports/report.png", "reports/learning.png", "evaluation/policy-1.png", "evaluation/policy-2.png"]
    for name in charts:
        (screen / name).touch()
    before = {path: path.read_bytes() for path in screen.rglob("*") if path.is_file()}
    validate_report(screen, SWIMMER, "follow_direction")
    assert not shown
    display_report(screen, SWIMMER, "follow_direction")
    assert shown[0] == ({"text/markdown": "# Saved screen"}, {"raw": True})
    assert shown[1:] == [(screen / name, {}) for name in charts[:3]]
    assert before == {path: path.read_bytes() for path in screen.rglob("*") if path.is_file()}


def test_original_untagged_screen_is_only_fin_hold(screen, shown):
    (screen / "screen.json").write_text('{"screen_only": true}')
    display_report(screen, FIN, "hold")
    assert len(shown) == 1
    for model, behavior in [(SWIMMER, "hold"), (FIN, "locomote"), (ModelId(FIN.species, "robot"), "hold")]:
        with pytest.raises(ValueError, match="report is for"):
            validate_report(screen, model, behavior)


def test_screen_rechecks_identity_and_handles_a_copied_report(screen, shown):
    validate_report(screen, SWIMMER, "follow_direction")
    (screen / "reports/summary.json").write_text(json.dumps({"species": SWIMMER.species, "behavior": "hold"}))
    with pytest.raises(ValueError, match="report is for"):
        display_report(screen, SWIMMER, "follow_direction")
    assert not shown
    (screen / "screen.json").unlink()
    validate_report(screen, SWIMMER, "hold")


@pytest.mark.parametrize("record", [None, "{}", "invalid", '{"species":"nanaimoteuthis_haggarti"}'])
def test_bad_metadata_is_not_a_legacy_screen(screen, record):
    path = screen / "screen.json"
    if record is None:
        path.unlink()
    else:
        path.write_text(record)
    with pytest.raises(ValueError):
        validate_report(screen, FIN, "hold")


@pytest.mark.parametrize("text", ["![link](../secret)", "<img src=secret>", "https://example.org/result"])
def test_untrusted_markup_is_plain_text(screen, shown, text, capsys):
    (screen / "reports/summary.md").write_text(text)
    display_report(screen, SWIMMER, "follow_direction")
    assert text in capsys.readouterr().out
    assert not shown


@pytest.mark.parametrize("name", ["reports/report.png", "reports/summary.json", "evaluation"])
def test_links_cannot_redirect_artifact_reads(screen, name, shown):
    (screen / name).symlink_to(screen.parent)
    with pytest.raises(ValueError, match="linked"):
        display_report(screen, SWIMMER, "follow_direction")
    assert not shown


@pytest.mark.parametrize("stage", ["02_locomote", "stage2"])
def test_registered_report_uses_recorded_target_and_only_its_figures(tmp_path, shown, capsys, stage):
    (tmp_path / "training_summary.txt").write_text("Saved run")
    record = {**ROBOT.record(), "target_deliverable": "2", "selected_model_path": "/untrusted/model.zip"}
    (tmp_path / "provenance.json").write_text(json.dumps(record))
    for node in ("01_hold", stage):
        figures = tmp_path / node / "figures"
        figures.mkdir(parents=True)
        (figures / "training_curves.png").touch()
    display_report(tmp_path, ROBOT, "locomote")
    assert "Saved run" in capsys.readouterr().out
    assert shown == [(tmp_path / stage / "figures/training_curves.png", {})]
    with pytest.raises(ValueError, match="target"):
        validate_report(tmp_path, ROBOT, "hold")
    with pytest.raises(ValueError, match="provenance"):
        validate_report(tmp_path, ModelId(ROBOT.species, "anatomical"), "locomote")


def test_view_requires_an_absolute_run_directory_and_saved_summary(tmp_path):
    for directory in (Path("."), tmp_path / "missing"):
        with pytest.raises(ValueError, match="absolute run directory"):
            validate_report(directory, SWIMMER, "hold")
    for model in (ROBOT, SWIMMER):
        with pytest.raises(ValueError, match="completed run"):
            validate_report(tmp_path, model, "hold")
    (tmp_path / "provenance.json").write_text(json.dumps({**ROBOT.record(), "target_deliverable": 1}))
    with pytest.raises(ValueError, match="training_summary.txt"):
        validate_report(tmp_path, ROBOT, "hold")
