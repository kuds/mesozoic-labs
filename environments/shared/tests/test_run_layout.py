"""A new run opts into structured storage once. Its recorded choice travels with the files."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from environments.shared.reporting.run_index import UNCLASSIFIED, build_run_index
from environments.shared.result_bundle import (
    ResultBundleError,
    audit_result_bundle,
    read_bundle_status,
    verify_artifact_manifest,
)
from environments.shared.result_bundle.reentry import refuse_write_into_complete_run
from environments.shared.run_layout import ARTIFACT_LAYOUT_KEY, ReportLayoutError, RunLayout, StageLayout, stage_file
from environments.shared.scripts.run_report import write_run_report
from environments.shared.stage_manifest import find_stage_dir

from .result_bundle_helpers import VELOCIRAPTOR_MONGOLIENSIS as MODEL
from .test_publish_cell import _initialize_run, _judged_run, _namespace, _publish, _run_dir

pytestmark = pytest.mark.usefixtures("stable_provenance")


def test_structured_stage_uses_its_own_runs_marker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from environments.shared.train_base import _training_directory

    run = _run_dir(tmp_path, MODEL)
    _initialize_run(run, MODEL)
    stage = run / "stages" / "01_hold"
    stage.mkdir(parents=True)
    assert find_stage_dir(run, 1) == stage
    assert RunLayout.for_stage(stage).run_dir == run
    assert RunLayout(run).stage_reports(stage) == run / "reports" / stage.name
    for name, bucket in (
        ("stage_config.json", "config"),
        ("plant_identity.json", "config"),
        ("diagnostics.npz", "training"),
        ("eval_robot_contacts.csv", "training"),
        ("train_episodes.csv", "training"),
        ("gate_verdict.json", "evaluation"),
    ):
        assert stage_file(stage, name) == stage / bucket / name
    for directory, relative in ((stage.parent, stage.name), (stage, ".")):
        monkeypatch.chdir(directory)
        assert RunLayout.for_stage(relative).run_dir == run
        assert StageLayout(Path(relative)).checkpoints == stage / "checkpoints"
        chosen = _training_directory(MODEL, "now", stage=1, output_dir=relative, log_dir=None)
        assert chosen.absolute() == stage


def test_unmarked_stage_and_run_named_stages_keep_their_original_paths(tmp_path: Path) -> None:
    run = tmp_path / "stages"
    stage = run / "stage1"
    stage.mkdir(parents=True)
    assert RunLayout.for_stage(stage).run_dir == run
    assert find_stage_dir(run, 1) == stage
    assert StageLayout(stage).checkpoints == stage / "models"
    assert stage_file(stage, "train_episodes.csv") == stage / "train_episodes.csv"
    assert RunLayout(run).manifest_path == run / "artifact_manifest.json"
    assert RunLayout(run).stage_reports(stage) == stage


@pytest.mark.parametrize("mode", [None, "resume_same_stage", "initialize_next_stage"])
def test_training_refuses_flat_managed_runs_without_changing_their_records(tmp_path: Path, mode: str | None) -> None:
    from environments.shared.config import refuse_occupied_stage_dir

    run = _run_dir(tmp_path, MODEL)
    _initialize_run(run, MODEL, structured=False)
    stage = run / "01_hold"
    stage.mkdir()
    path = stage / "stage_config.json"
    path.write_text("{}")
    before = (run / "provenance.json").read_bytes()
    with pytest.raises(ReportLayoutError, match="older run layout"):
        refuse_occupied_stage_dir(stage, task_load_mode=mode)
    assert stage_file(stage, "stage_config.json") == path
    assert (run / "provenance.json").read_bytes() == before
    assert not (run / "stages").exists()


def test_training_cannot_create_a_second_flat_tree_in_a_current_run(tmp_path: Path) -> None:
    from environments.shared.config import StageDirectoryOccupiedError, refuse_occupied_stage_dir

    run = _run_dir(tmp_path, MODEL)
    _initialize_run(run, MODEL)
    refuse_occupied_stage_dir(run / "stages" / "01_hold", task_load_mode=None)
    with pytest.raises(StageDirectoryOccupiedError, match="run root"):
        refuse_occupied_stage_dir(run, task_load_mode="resume_same_stage")
    with pytest.raises(StageDirectoryOccupiedError, match="under .*stages"):
        refuse_occupied_stage_dir(run / "01_hold", task_load_mode=None)
    assert not (run / "01_hold").exists()


def test_managed_stage_resolution_never_uses_a_flat_alias(tmp_path: Path) -> None:
    from environments.shared.stage_manifest import stage_paths
    from environments.shared.train_base import _training_directory

    run = _run_dir(tmp_path, MODEL)
    _initialize_run(run, MODEL)
    stages = run / "stages"
    old = stages / "stage1"
    old.mkdir(parents=True)
    expected = stages / "01_hold"
    with pytest.raises(ReportLayoutError, match="retired stage name"):
        find_stage_dir(run, 1)
    with pytest.raises(ValueError, match="Expected .*01_hold"):
        _training_directory(MODEL, "now", stage=1, output_dir=str(old), log_dir=None)
    assert not expected.exists()
    expected.mkdir()
    assert stage_paths(RunLayout(run), MODEL, 1) == (expected,)
    assert find_stage_dir(run, 1) == find_stage_dir(run, "hold") == expected
    assert _training_directory(MODEL, "now", stage=1, output_dir=str(expected), log_dir=None) == expected
    stale = old / "evaluation" / "gate_verdict.json"
    stale.parent.mkdir()
    stale.write_text("{}")
    index = build_run_index(run)
    assert [node["dir"] for node in index["summary"]["nodes"]] == ["01_hold"]
    alias = next(row for row in index["files"] if row["path"] == stale.relative_to(run).as_posix())
    assert alias["role"] == UNCLASSIFIED


def test_stage_position_can_move_but_two_positions_are_ambiguous(tmp_path: Path) -> None:
    from environments.shared.stage_manifest import stage_paths

    run = _run_dir(tmp_path, MODEL)
    _initialize_run(run, MODEL)
    recorded = run / "stages" / "03_locomote"
    recorded.mkdir(parents=True)
    assert stage_paths(RunLayout(run), MODEL, 2) == (recorded,)
    assert find_stage_dir(run, "locomote") == recorded
    (recorded.parent / "02_locomote").mkdir()
    with pytest.raises(ReportLayoutError, match="multiple stage directories"):
        stage_paths(RunLayout(run), MODEL, 2)
    with pytest.raises(ReportLayoutError, match="multiple stage directories"):
        find_stage_dir(run, 2)
    with pytest.raises(ReportLayoutError, match="multiple stage directories"):
        build_run_index(run)


def test_refresh_and_reentry_preserve_a_structured_seal(tmp_path: Path) -> None:
    run = _run_dir(tmp_path, MODEL)
    _initialize_run(run, MODEL)
    configs = _judged_run(run, MODEL, (1,))
    _publish(_namespace(run, MODEL, "hold", configs))
    assert read_bundle_status(run) == "complete"
    with pytest.raises(ResultBundleError, match="complete bundle is immutable"):
        refuse_write_into_complete_run(run, what="Resume")
    manifest = verify_artifact_manifest(run)
    declared = {row["path"] for row in manifest["files"]}
    assert {"stages/01_hold/config/stage_config.json", "publication/summary.json"} <= declared
    assert not any(name.startswith("reports/") for name in declared)
    index = build_run_index(run)
    assert not [row["path"] for row in index["files"] if row["role"] == UNCLASSIFIED]
    summary = run / "reports" / "summary.md"
    summary.write_text("stale")
    assert write_run_report(run)["report"] == summary
    assert summary.read_text() != "stale"
    assert verify_artifact_manifest(run) == manifest
    checkpoint = next((find_stage_dir(run, 1) / "checkpoints").glob("*.zip"))
    checkpoint.write_bytes(b"truncated")
    with pytest.raises(ResultBundleError, match="mismatch"):
        verify_artifact_manifest(run)


def test_seal_cannot_be_hidden_by_removing_the_layout_marker(tmp_path: Path) -> None:
    run = _run_dir(tmp_path, MODEL)
    _initialize_run(run, MODEL)
    manifest = RunLayout(run).manifest_path
    manifest.parent.mkdir()
    manifest.write_text('{"status":"complete"}')
    provenance = run / "provenance.json"
    record = json.loads(provenance.read_text())
    del record[ARTIFACT_LAYOUT_KEY]
    provenance.write_text(json.dumps(record))
    with pytest.raises(ResultBundleError, match="Manifest location conflicts"):
        read_bundle_status(run)


def test_sealed_directories_cannot_redirect_to_the_reports(tmp_path: Path) -> None:
    run = _run_dir(tmp_path, MODEL)
    _initialize_run(run, MODEL)
    reports = run / "reports"
    reports.mkdir()
    (run / "publication").symlink_to(reports, target_is_directory=True)
    with pytest.raises(ResultBundleError, match="symbolic link"):
        read_bundle_status(run)
    stage = run / "stages" / "01_hold"
    stage.mkdir(parents=True)
    (stage / "evaluation").symlink_to(reports, target_is_directory=True)
    with pytest.raises(ReportLayoutError, match="symbolic link"):
        stage_file(stage, "gate_verdict.json")
    (run / "provenance.json").rename(run / "original.json")
    (run / "provenance.json").symlink_to(run / "original.json")
    with pytest.raises(ReportLayoutError, match="symbolic link"):
        RunLayout.for_stage(stage)


def test_index_reads_structured_provenance_once_and_releases_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run_dir(tmp_path, MODEL)
    _initialize_run(run, MODEL)
    _judged_run(run, MODEL, (1, 2))
    reads = []
    original = Path.read_text

    def record(path: Path, *args, **kwargs):
        if path.name == "provenance.json":
            reads.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", record)
    build_run_index(run)
    assert reads == [run / "provenance.json"]
    # The next operation must check the marker anew, even in the same process.
    directory = run / "stages" / "01_hold"
    (run / "provenance.json").write_text("{}")
    assert StageLayout(directory).config == directory


@pytest.mark.parametrize("relative", ["stages", "stages/01_hold/config", "stages/01_hold/evaluation"])
def test_audit_reports_redirected_stage_as_a_conflict(tmp_path: Path, relative: str) -> None:
    run = _run_dir(tmp_path, MODEL)
    _initialize_run(run, MODEL)
    configs = _judged_run(run, MODEL, (1,))
    _publish(_namespace(run, MODEL, "hold", configs))
    path = run / relative
    relocated = path.rename(run / "relocated")
    path.symlink_to(relocated, target_is_directory=True)
    audit = audit_result_bundle(run, verify_hashes=False, reject_unlisted=False)
    assert audit["status"] == "canonical-conflict"
    assert any("symbolic link" in error for error in audit["errors"])


@pytest.mark.parametrize("missing", ["file", "gate_sha256", "checkpoint_sha256", "normalization_sha256"])
def test_index_never_substitutes_a_summary_for_missing_judgement_evidence(tmp_path: Path, missing: str) -> None:
    run = _run_dir(tmp_path, MODEL)
    _initialize_run(run, MODEL)
    configs = _judged_run(run, MODEL, (1,))
    _publish(_namespace(run, MODEL, "hold", configs))
    assert build_run_index(run)["certified"] == ["hold"]
    verdict = run / "stages/01_hold/evaluation/gate_verdict.json"
    if missing == "file":
        verdict.unlink()
    else:
        record = json.loads(verdict.read_text())
        del record[missing]
        verdict.write_text(json.dumps(record))
    index = build_run_index(run)
    assert index["certified"] == []
    assert index["deliverables"][0]["panel_passed"] is None
    assert any("no matching stage verdict" in warning for warning in index["warnings"])
