"""Exercise saved SB3 results with only local text, metadata and chart files."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from environments.shared.model_id import ModelId
from notebook_support.sb3.saved_reports import (
    display_plots,
    display_replays,
    display_report,
    display_summary,
    plots,
    replays,
    saturation_figures,
    stage_replays,
    validate_report,
)

SWIMMER = ModelId("keuppia_levante", "anatomical")
FIN = ModelId("nanaimoteuthis_haggarti", "anatomical")
ROBOT = ModelId("triceratops_horridus", "robot")


@pytest.fixture
def shown(monkeypatch):
    output = []
    display = SimpleNamespace(
        display=lambda value, **kwargs: output.append((value, kwargs)),
        Image=lambda filename, width: Path(filename),
        Video=lambda filename, **kwargs: (Path(filename), kwargs["embed"]),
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


@pytest.mark.parametrize("behavior", [None, "mixed", "heading_pilot"])
def test_ambiguous_or_pilot_metadata_cannot_open_as_hold(screen, shown, behavior):
    record = {"screen_only": True}
    if behavior:
        record.update(species=FIN.species, behavior=behavior)
    path = screen / "screen.json"
    path.write_text(json.dumps(record))
    for artifact in (path, screen / "reports/summary.json"):
        path.replace(artifact)
        with pytest.raises(ValueError, match="report is for"):
            display_report(screen, FIN, "hold")
    assert not shown


def test_summary_without_an_eligible_checkpoint_does_not_select_the_final_screen(screen, shown):
    identity = dict(species=FIN.species, behavior="hold")
    raw = dict(**identity, checkpoint="policy.zip", policy={"passed_both": 1}, plant={"sha256": "a" * 64})
    summary = dict(**identity, selected=None, plant_sha256="a" * 64)
    (screen / "screen.json").write_text(json.dumps(raw))
    path = screen / "reports/summary.json"
    path.write_text(json.dumps(summary))
    result = display_summary(screen, FIN, "hold")
    assert result["checkpoint"] is None and not result["metrics"]
    path.write_text(json.dumps(dict(summary, plant_sha256="b" * 64)))
    with pytest.raises(ValueError, match="evaluated plant"):
        validate_report(screen, FIN, "hold")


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


@pytest.mark.parametrize("structured", [False, True])
def test_run_reports_read_media_and_metrics_from_the_recorded_layout(tmp_path, shown, capsys, structured):
    record = {**ROBOT.record(), "run_id": "run", "target_deliverable": "2", "report_layout": "run/v1"}
    publication = tmp_path
    stages = tmp_path
    if structured:
        record["artifact_layout"] = "stages/v1"
        publication = tmp_path / "publication"
        stages = tmp_path / "stages"
        publication.mkdir()
        (tmp_path / "summary.json").write_text("stale")
    (tmp_path / "provenance.json").write_text(json.dumps(record))
    (tmp_path / "training_summary.txt").write_text("Original text")
    metrics = {"stage_passed": True, "selected_model_reward": 19}
    (publication / "summary.json").write_text(json.dumps({**record, "stages": {"2": metrics}}))
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "summary.json").write_text("untrusted")
    overview = reports / "summary.md"
    overview.write_text("# Overview\n[Chart](02_locomote/figures/training_curves.png)")
    stage = stages / "02_locomote"
    # Reports may be missing or rebuilt. Never fall back to stale media in a marked run's stage.
    for folder in (stage, reports / stage.name, reports / "01_hold"):
        (folder / "figures/training_history").mkdir(parents=True)
        (folder / "figures/training_curves.png").touch()
        (folder / "figures/training_history/02_saturation.png").touch()
        (folder / "replays").mkdir()
        (folder / "replays/best.mp4").touch()
    selection = (tmp_path, ROBOT, "locomote")
    assert display_summary(*selection)["metrics"] == metrics
    assert overview.read_text() in capsys.readouterr().out
    assert not shown, "relative links in imported Markdown are plain text"
    target = reports / stage.name
    assert [item.path for item in plots(*selection)] == [
        target / "figures/training_curves.png",
        target / "figures/training_history/02_saturation.png",
    ]
    assert [item.path for item in replays(*selection)] == [target / "replays/best.mp4"]
    # A stage reused from another run still resolves its original report tree.
    assert stage_replays(stage, "reused")[0].path == target / "replays/best.mp4"
    assert saturation_figures(stage)[0].path == target / "figures/training_history/02_saturation.png"
    overview.unlink()
    assert display_summary(*selection)["metrics"] == metrics
    assert "Original text" in capsys.readouterr().out
    overview.symlink_to(tmp_path / "training_summary.txt")
    with pytest.raises(ValueError, match="linked"):
        validate_report(*selection)


def test_saved_sections_can_be_repeated_out_of_order_without_training(screen, shown):
    (screen / "evaluation").mkdir()
    plots = [screen / "reports/report.png", screen / "reports/learning.png"]
    trials = [screen / "evaluation/policy-1.png", screen / "evaluation/policy-2.png"]
    for path in plots + trials:
        path.touch()
    selection = (screen, SWIMMER, "follow_direction")
    before = {path: path.read_bytes() for path in screen.rglob("*") if path.is_file()}
    display_replays(*selection)
    assert shown == [(path, {}) for path in trials]
    shown.clear()
    display_summary(*selection)
    assert shown == [({"text/markdown": "# Saved screen"}, {"raw": True})]
    shown.clear()
    display_plots(*selection)
    display_plots(*selection)
    assert shown == [(path, {}) for path in plots] * 2
    assert before == {path: path.read_bytes() for path in screen.rglob("*") if path.is_file()}


@pytest.mark.parametrize("section", [display_summary, display_plots, display_replays])
def test_saved_sections_recheck_identity_and_symlinks_before_showing_anything(screen, shown, section):
    selection = (screen, SWIMMER, "follow_direction")
    validate_report(*selection)
    identity = screen / "screen.json"
    original = identity.read_text()
    identity.write_text(json.dumps({"species": SWIMMER.species, "behavior": "hold"}))
    with pytest.raises(ValueError, match="report is for"):
        section(*selection)
    identity.write_text(original)
    (screen / "evaluation").mkdir()
    (screen / "evaluation/policy-1.png").touch()
    (screen / "evaluation/policy-2.png").symlink_to(screen.parent / "unrelated.png")
    with pytest.raises(ValueError, match="linked"):
        section(*selection)
    assert not shown


def test_saved_sections_tolerate_missing_optional_media(screen, shown, capsys):
    display_plots(screen, SWIMMER, "follow_direction")
    display_replays(screen, SWIMMER, "follow_direction")
    messages = capsys.readouterr().out
    assert "No saved plots" in messages and "No saved replays" in messages
    assert not shown


def test_saved_replay_only_embeds_target_videos_and_prefers_current_layout(tmp_path, shown):
    (tmp_path / "training_summary.txt").write_text("Saved run")
    provenance = tmp_path / "provenance.json"
    provenance.write_text(json.dumps({**ROBOT.record(), "target_deliverable": 2}))
    for name in ("01_hold", "02_locomote"):
        stage = tmp_path / name
        (stage / "replays").mkdir(parents=True)
        for video in ("replays/best.mp4", "best.mp4", "legacy.mp4", "replays/best_stance.csv"):
            (stage / video).touch()
    selection = (tmp_path, ROBOT, "locomote")
    display_replays(*selection)
    stage = tmp_path / "02_locomote"
    assert shown == [((stage / name, True), {}) for name in ("replays/best.mp4", "legacy.mp4")]
    shown.clear()
    (stage / "replays/linked.mp4").symlink_to(tmp_path / "01_hold/legacy.mp4")
    with pytest.raises(ValueError, match="linked"):
        display_replays(*selection)
    assert not shown


def test_media_listing_is_lazy_and_one_item_can_be_shown_repeatedly(screen, shown):
    (screen / "evaluation").mkdir()
    for name in ("reports/report.png", "reports/learning.png", "evaluation/policy-1.png", "evaluation/policy-2.png"):
        (screen / name).touch()
    selection = (screen, SWIMMER, "follow_direction")
    charts = plots(*selection)
    trials = replays(*selection)
    assert [chart.label for chart in charts] == ["report.png", "learning.png"]
    assert [trial.label for trial in trials] == ["policy-1.png", "policy-2.png"]
    assert not shown
    trials[1].show()
    charts[0].show()
    trials[1].show()
    assert shown == [
        (screen / name, {}) for name in ("evaluation/policy-2.png", "reports/report.png", "evaluation/policy-2.png")
    ]


def test_selected_item_rechecks_links_even_after_listing(screen, shown):
    chart = screen / "reports/report.png"
    chart.touch()
    (item,) = plots(screen, SWIMMER, "follow_direction")
    chart.unlink()
    with pytest.raises(ValueError, match="Missing"):
        item.show()
    chart.symlink_to(screen / "screen.json")
    with pytest.raises(ValueError, match="linked"):
        item.show()
    assert not shown


def test_a_saved_report_shows_the_stage_saturation_pages_where_drawn(tmp_path, shown):
    """The training history's saturation and commands pages are shown inline after the stage's own charts."""
    (tmp_path / "training_summary.txt").write_text("Saved run")
    record = {**ROBOT.record(), "target_deliverable": "2"}
    (tmp_path / "provenance.json").write_text(json.dumps(record))
    figures = tmp_path / "02_locomote" / "figures"
    (figures / "training_history").mkdir(parents=True)
    (figures / "training_curves.png").touch()
    (figures / "training_history" / "13_commands.png").touch()  # 02_saturation.png not drawn: skipped
    display_report(tmp_path, ROBOT, "locomote")
    assert shown == [
        (figures / "training_curves.png", {}),
        (figures / "training_history" / "13_commands.png", {}),
    ]


def test_saturation_figures_lists_the_drawn_pages_as_media(tmp_path):
    from notebook_support.sb3.saved_reports import SATURATION_FIGURES

    pages = tmp_path / "figures" / "training_history"
    pages.mkdir(parents=True)
    assert saturation_figures(tmp_path) == ()
    for name in SATURATION_FIGURES:
        (pages / name).touch()
    media = saturation_figures(tmp_path, "hold · ")
    assert [item.label for item in media] == ["hold · 02_saturation.png", "hold · 13_commands.png"]
    assert [item.path for item in media] == [pages / name for name in SATURATION_FIGURES]
