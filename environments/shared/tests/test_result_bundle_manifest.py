"""Tests for environments.shared.result_bundle.manifest."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import pytest

from environments.shared.model_id import ModelId
from environments.shared.result_bundle import (
    ResultBundleError,
    audit_result_bundle,
    build_artifact_manifest,
    initialize_result_bundle,
    manifest_disagreements,
    sha256_file,
    validate_result_bundle,
    verify_artifact_manifest,
    verify_report_layout,
    write_artifact_manifest,
)

from .result_bundle_helpers import (
    _complete_bundle,
    _complete_bundle_inputs,
    _initialize_flat_bundle,
    _plant_identity,
)


def test_artifact_manifest_is_root_and_creation_order_independent(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    manifests: list[bytes] = []
    for index, filenames in enumerate((("b.bin", "a.json"), ("a.json", "b.bin"))):
        run_dir = tmp_path / f"copy{index}"
        initialize_result_bundle(
            run_dir,
            model_id=ModelId("velociraptor_mongoliensis", "anatomical"),
            algorithm="PPO",
            seed=42,
            run_id="fixed-run-id",
            captured_at="2026-07-18T12:00:00+00:00",
        )
        payloads = {"a.json": b'{"value": 1}\n', "b.bin": b"\x00\x01\x02"}
        for filename in filenames:
            (run_dir / filename).write_bytes(payloads[filename])
        manifests.append(write_artifact_manifest(run_dir, status="partial").read_bytes())
        verify_artifact_manifest(run_dir)

    assert manifests[0] == manifests[1]


def test_artifact_manifest_detects_post_write_tampering(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "run"
    initialize_result_bundle(
        run_dir, model_id=ModelId("velociraptor_mongoliensis", "anatomical"), algorithm="PPO", seed=42
    )
    artifact = run_dir / "checkpoint.bin"
    artifact.write_bytes(b"abcd")
    write_artifact_manifest(run_dir, status="partial")
    artifact.write_bytes(b"abce")

    with pytest.raises(ResultBundleError, match="hash mismatch"):
        verify_artifact_manifest(run_dir)


def test_complete_manifest_cannot_omit_required_csv(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "run"
    paths, _, _ = _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    paths["collected_results_csv"].unlink()
    manifest_path = paths["artifact_manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"] = [entry for entry in manifest["files"] if entry["path"] != "collected_results.csv"]
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    with pytest.raises(ResultBundleError):
        validate_result_bundle(run_dir)


@pytest.mark.parametrize("filename", ["stage1_final.zip", "stage1_final_vecnorm.pkl"])
def test_even_a_permissive_manifest_audit_requires_the_final_pair(tmp_path, stable_provenance, filename):
    run = tmp_path / "run"
    paths, _, _ = _complete_bundle(run, algorithm="PPO", backend="stable-baselines3")
    manifest = json.loads(paths["artifact_manifest"].read_text(encoding="utf-8"))
    relative = f"stage1/models/{filename}"
    manifest["files"] = [entry for entry in manifest["files"] if entry["path"] != relative]
    report = audit_result_bundle(run, reject_unlisted=False, prospective_manifest=manifest)
    assert report["status"] == "canonical-conflict"
    assert any(
        "manifest is missing required bundle artifacts" in error and relative in error for error in report["errors"]
    )


def test_canonical_bundle_rejects_unlisted_artifact(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "run"
    _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    extra_checkpoint = run_dir / "stage2" / "models" / "unlisted_checkpoint.pkl"
    extra_checkpoint.write_bytes(b"not declared by the completion manifest")

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    with pytest.raises(ResultBundleError):
        validate_result_bundle(run_dir)


def test_stale_atomic_write_temporary_is_rejected_as_undeclared(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """Stale ``.*.tmp`` temporaries are never hashed, so they must not slip past the unlisted scan.

    A crash in the old ``_write_json`` left ``.summary.json.tmp`` beside the file it
    was replacing; an "immutable" bundle carrying it must not audit clean.
    """
    run_dir = tmp_path / "run"
    _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    (run_dir / ".summary.json.tmp").write_bytes(b'{"partial": "write"}')

    with pytest.raises(ResultBundleError, match=r"undeclared bundle artifacts: \['\.summary\.json\.tmp'\]"):
        verify_artifact_manifest(run_dir)
    assert audit_result_bundle(run_dir)["status"] == "canonical-conflict"


#: One of every litter class the writer and verifier ignore (review ER7 fix).
_LITTER = (
    ".DS_Store",
    "stage1/._stage_config.json",
    "stage2/models/.nfs000000000000abcd00000001",
    "Thumbs.db",
    "stage3/.directory",
    ".ipynb_checkpoints/summary-checkpoint.json",
)


def _drop_files(run_dir: Path, names: tuple[str, ...]) -> None:
    for name in names:
        path = run_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\x00Bud1")


def _initialize_run(run: Path) -> None:
    """Exercise the historical flat stages with report_layout = run/v1."""
    _initialize_flat_bundle(
        run,
        model_id=ModelId("velociraptor_mongoliensis", "anatomical"),
        algorithm="PPO",
        seed=42,
        run_id="velociraptor_mongoliensis-anatomical-stable-baselines3-ppo-test",
        hardware="Google Colab",
        parallel_envs=4,
        evaluation_episodes=3,
        evaluation_seeds=[101, 102, 103],
        plant_identity=_plant_identity(),
    )


def test_refreshing_a_sealed_runs_reports_keeps_its_evidence_immutable(tmp_path, stable_provenance):
    run = tmp_path / "run"
    _initialize_run(run)
    _drop_files(run, ("reports/summary.md", "reports/stage1/.render.tmp", "stage1/reports/evidence.csv"))
    paths, _, _ = _complete_bundle(run, algorithm="PPO", backend="stable-baselines3")
    manifest = verify_artifact_manifest(run)
    declared = {entry["path"] for entry in manifest["files"]}
    assert {"README.md", "provenance.json", "stage1/reports/evidence.csv"} <= declared
    assert not any(path.startswith("reports/") for path in declared)
    assert (run / "reports/stage1/.render.tmp").is_file()

    (run / "reports/summary.md").write_text("# Updated report", encoding="utf-8")
    _drop_files(run, ("reports/stage1/replays/selected.mp4", "reports/index.json"))
    assert manifest_disagreements(run, manifest) == []
    verify_report_layout(run)
    assert manifest == build_artifact_manifest(run, status="complete")
    assert validate_result_bundle(run)["status"] == "canonical-valid"
    assert json.loads(paths["artifact_manifest"].read_text(encoding="utf-8")) == manifest

    (run / "stage1/reports/evidence.csv").write_bytes(b"new!!")
    assert manifest_disagreements(run, manifest) == ["stage1/reports/evidence.csv"]
    with pytest.raises(ResultBundleError, match="artifact hash mismatch"):
        verify_artifact_manifest(run)
    assert audit_result_bundle(run)["status"] == "canonical-conflict"


def test_first_publish_of_existing_stages_does_not_exempt_legacy_reports(tmp_path, stable_provenance):
    run = tmp_path / "run"
    paths, _, _ = _complete_bundle(run, algorithm="PPO", backend="stable-baselines3")
    assert "report_layout" not in json.loads(paths["provenance"].read_text(encoding="utf-8"))
    assert not (run / "README.md").exists()
    manifest = verify_artifact_manifest(run)
    _drop_files(run, ("reports/summary.md",))
    with pytest.raises(ResultBundleError, match="undeclared bundle artifacts"):
        verify_artifact_manifest(run)
    assert manifest_disagreements(run, manifest) == ["reports/summary.md"]
    assert "reports/summary.md" in {entry["path"] for entry in build_artifact_manifest(run, status="complete")["files"]}
    with pytest.raises(ResultBundleError, match="no in-run report layout"):
        verify_report_layout(run)
    path = paths["provenance"]
    record = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**record, "report_layout": "run/v1"}), encoding="utf-8")
    with pytest.raises(ResultBundleError, match="mismatch: provenance.json"):
        verify_report_layout(run)


@pytest.mark.parametrize("relative", ["reports/summary.md", "alias.md", "alias/summary.md", "./reports/summary.md"])
def test_report_files_cannot_be_declared_as_evidence(tmp_path, stable_provenance, relative):
    run = tmp_path / "run"
    _initialize_run(run)
    _drop_files(run, ("reports/summary.md",))
    report = run / "reports/summary.md"
    manifest = build_artifact_manifest(run, status="partial")
    if relative == "alias.md":
        (run / relative).symlink_to(report)
        with pytest.raises(ResultBundleError, match="derived reports"):
            build_artifact_manifest(run, status="partial")
    elif relative.startswith("alias/"):
        (run / "alias").symlink_to(report.parent, target_is_directory=True)
    manifest["files"].append({"path": relative, "size_bytes": report.stat().st_size, "sha256": sha256_file(report)})
    assert relative in manifest_disagreements(run, manifest)
    with pytest.raises(ResultBundleError, match="derived reports|normalized relative POSIX path"):
        verify_artifact_manifest(run, reject_unlisted=False, prospective_manifest=manifest)
    audit = audit_result_bundle(run, verify_hashes=False, prospective_manifest=manifest)
    assert any("derived reports" in error or "normalized relative POSIX path" in error for error in audit["errors"])


def test_a_report_tree_cannot_redirect_to_a_stage(tmp_path, stable_provenance):
    run = tmp_path / "run"
    _initialize_run(run)
    _drop_files(run, ("stage1/stage_config.json",))
    write_artifact_manifest(run, status="partial")
    (run / "reports").symlink_to(run / "stage1", target_is_directory=True)
    with pytest.raises(ResultBundleError, match="symbolic link"):
        build_artifact_manifest(run, status="partial")
    with pytest.raises(ResultBundleError, match="symbolic link"):
        verify_artifact_manifest(run)


def test_failed_stage_cannot_claim_a_checkpoint_under_reports(tmp_path, stable_provenance):
    run = tmp_path / "run"
    _initialize_run(run)
    paths, _, _ = _complete_bundle(run, algorithm="PPO", backend="stable-baselines3")
    paths["summary"].unlink()
    provenance = json.loads(paths["provenance"].read_text(encoding="utf-8"))
    for record in provenance["deliverables"].values():
        record["certified"] = False
    provenance.update(primary_deliverable=None, selected_model_path=None, model_hash=None)
    checkpoint = provenance["selected_checkpoints"]["1"]
    (run / "reports").mkdir()
    (run / checkpoint["model_path"]).rename(run / "reports/elsewhere.pkl")
    checkpoint["model_path"] = "reports/elsewhere.pkl"
    paths["provenance"].write_text(json.dumps(provenance), encoding="utf-8")
    write_artifact_manifest(run, status="failed")
    report = audit_result_bundle(run)
    assert report["status"] == "canonical-conflict"
    assert "manifest does not declare selected artifact: reports/elsewhere.pkl" in report["errors"]


@pytest.mark.parametrize("path", ["reports/parent", "alias/parent"])
def test_a_parent_checkpoint_cannot_come_from_reports(tmp_path, stable_provenance, path):
    from environments.shared.result_bundle.audit import _audit_load_lineage

    run = tmp_path / "run"
    _initialize_run(run)
    _drop_files(run, ("reports/parent.zip",))
    (run / "alias").symlink_to(run / "reports", target_is_directory=True)
    block = {"load_path": path, "parent_checkpoint_sha256": sha256_file(run / "reports/parent.zip")}
    _, problems = _audit_load_lineage(block, stage=2, run_path=run, declared_hashes={})
    assert any("parent checkpoint from derived reports" in issue for issue in problems)


def test_exempting_reports_requires_the_provenance_hash(tmp_path, stable_provenance):
    run = tmp_path / "run"
    _initialize_run(run)
    manifest = build_artifact_manifest(run, status="partial")
    without_provenance = {**manifest, "files": [e for e in manifest["files"] if e["path"] != "provenance.json"]}
    with pytest.raises(ResultBundleError, match="must declare provenance.json"):
        verify_artifact_manifest(run, reject_unlisted=False, prospective_manifest=without_provenance)
    path = run / "provenance.json"
    path.write_bytes(path.read_bytes().replace(b"run/v1", b"run/v2"))
    with pytest.raises(ResultBundleError, match="artifact hash mismatch: provenance.json"):
        verify_artifact_manifest(run, prospective_manifest=manifest)


@pytest.mark.parametrize("value", [b"{", b"[]", b"\xff"])
def test_unreadable_provenance_cannot_authorize_reports(tmp_path, stable_provenance, value):
    run = tmp_path / "run"
    _initialize_run(run)
    _complete_bundle(run, algorithm="PPO", backend="stable-baselines3")
    (run / "provenance.json").write_bytes(value)
    with pytest.raises(ResultBundleError, match="provenance.json"):
        verify_report_layout(run)
    with pytest.raises(ResultBundleError, match="provenance.json"):
        verify_artifact_manifest(run)
    assert audit_result_bundle(run)["status"] == "canonical-conflict"


def test_os_and_tooling_litter_is_ignored_by_writer_and_verifier(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """Opening a bundle in Finder / Explorer / Jupyter must not break it.

    Every dot-file used to be rejected as undeclared while the writer refused
    to list any, so ``.DS_Store`` or an AppleDouble fork made every save fail
    its final validation and turned every complete bundle carrying one into
    canonical-conflict.  Litter carries no bundle content: neither hashed nor
    rejected, before or after the manifest is written.
    """
    run_dir = tmp_path / "run"
    paths, _, _ = _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    _drop_files(run_dir, _LITTER)

    verify_artifact_manifest(run_dir)
    assert audit_result_bundle(run_dir)["status"] == "canonical-valid"
    assert validate_result_bundle(run_dir)["status"] == "canonical-valid"

    manifest = json.loads(write_artifact_manifest(run_dir, status="complete").read_text(encoding="utf-8"))
    declared = {entry["path"] for entry in manifest["files"]}
    assert not declared & set(_LITTER)
    assert all((run_dir / name).exists() for name in _LITTER), "litter is ignored, never deleted"
    assert audit_result_bundle(run_dir)["status"] == "canonical-valid"


def test_a_bundle_saves_with_litter_already_present(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _drop_files(run_dir, _LITTER)

    from environments.shared.reporting import save_result_bundle

    paths = save_result_bundle(
        stage_results,
        stage_configs,
        ModelId("velociraptor_mongoliensis", "anatomical"),
        "PPO",
        42,
        run_dir,
        backend="stable-baselines3",
        backend_version="test-backend-1.0",
        parallel_envs=4,
        evaluation_episodes=3,
        evaluation_seeds=[101, 102, 103],
        plant_identity=_plant_identity(),
        run_id="velociraptor_mongoliensis-anatomical-stable-baselines3-ppo-test",
    )

    assert json.loads(paths["artifact_manifest"].read_text(encoding="utf-8"))["status"] == "complete"
    assert validate_result_bundle(run_dir)["status"] == "canonical-valid"


def test_other_dot_files_are_content_declared_at_build_and_undeclared_after(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """A dot-file that is not litter and not a stale temporary is bundle content."""
    run_dir = tmp_path / "run"
    _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    content = {".gitkeep": b"", "stage1/.hidden_notes.json": b'{"note": "kept"}\n'}
    for name, payload in content.items():
        (run_dir / name).write_bytes(payload)

    manifest = json.loads(write_artifact_manifest(run_dir, status="complete").read_text(encoding="utf-8"))
    declared = {entry["path"] for entry in manifest["files"]}
    assert set(content) <= declared
    assert audit_result_bundle(run_dir)["status"] == "canonical-valid"

    (run_dir / "stage1" / ".hidden_notes.json").write_bytes(b'{"note": "edited"}\n')
    with pytest.raises(ResultBundleError, match=r"artifact size mismatch: stage1/\.hidden_notes\.json"):
        verify_artifact_manifest(run_dir)

    (run_dir / "stage1" / ".hidden_notes.json").write_bytes(content["stage1/.hidden_notes.json"])
    (run_dir / ".late_dotfile").write_bytes(b"appeared after the manifest")
    with pytest.raises(ResultBundleError, match=r"undeclared bundle artifacts: \['\.late_dotfile'\]"):
        verify_artifact_manifest(run_dir)
    assert audit_result_bundle(run_dir)["status"] == "canonical-conflict"


def test_write_artifact_manifest_discards_stale_temporaries(
    tmp_path: Path,
    stable_provenance: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The writer self-heals a crashed write instead of failing every later audit."""
    run_dir = tmp_path / "run"
    _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    stale = [run_dir / ".summary.json.tmp", run_dir / "stage1" / ".stage_config.json.tmp"]
    for path in stale:
        path.write_bytes(b"interrupted")

    with caplog.at_level(logging.WARNING, logger="environments.shared.result_bundle.manifest"):
        manifest_path = write_artifact_manifest(run_dir, status="complete")

    assert not any(path.exists() for path in stale)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert not any(Path(entry["path"]).name.endswith(".tmp") for entry in manifest["files"])
    assert sum("stale temporary" in record.getMessage() for record in caplog.records) == 2
    assert audit_result_bundle(run_dir)["status"] == "canonical-valid"


def test_overlapping_writes_have_independent_temporaries_and_block_publication(
    tmp_path, stable_provenance, monkeypatch
):
    from environments.shared.result_bundle import hashing

    run = tmp_path / "run"
    _complete_bundle(run, algorithm="PPO", backend="stable-baselines3")
    destination = run / "record.json"
    original_replace = os.replace
    first = {"z": "first", "a": "é"}
    second = {"z": "second"}

    def interleave(source, target):
        # Finish another write to this destination before the first rename.
        monkeypatch.setattr(os, "replace", original_replace)
        hashing._write_json(destination, second)
        assert json.loads(destination.read_text()) == second
        with pytest.raises(ResultBundleError, match="cannot finalize"):
            write_artifact_manifest(run, status="complete")
        assert Path(source).is_file()
        original_replace(source, target)

    monkeypatch.setattr(os, "replace", interleave)
    assert hashing._write_json(destination, first) == destination
    assert destination.read_text() == json.dumps(first, sort_keys=True, indent=2) + "\n"
    assert not list(run.glob(".*.tmp"))
    write_artifact_manifest(run, status="complete")
    verify_artifact_manifest(run)


def test_manifest_and_provenance_run_ids_must_match(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "run"
    paths, _, _ = _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    manifest = json.loads(paths["artifact_manifest"].read_text(encoding="utf-8"))
    manifest["run_id"] = "different-manifest-run"
    paths["artifact_manifest"].write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    with pytest.raises(ResultBundleError):
        validate_result_bundle(run_dir)


@pytest.mark.parametrize(
    ("artifact_path", "replacement"),
    [
        ("stage2/models/best_model.pkl", b"replacement checkpoint"),
        ("stage1/stage_config.json", b'{"changed": true}\n'),
    ],
)
def test_manifest_refresh_cannot_hide_stale_provenance_hash(
    tmp_path: Path,
    stable_provenance: None,
    artifact_path: str,
    replacement: bytes,
) -> None:
    run_dir = tmp_path / "run"
    _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    (run_dir / artifact_path).write_bytes(replacement)
    write_artifact_manifest(run_dir, status="complete")

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    with pytest.raises(ResultBundleError):
        validate_result_bundle(run_dir)


def test_summary_is_rejected_under_a_failed_manifest(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "run"
    _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    write_artifact_manifest(run_dir, status="failed")

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    assert any("only valid with a complete or partial" in error for error in report["errors"])


def test_summary_status_must_agree_with_a_partial_manifest(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """A partial manifest may carry a summary (schema v4), but only one that says partial."""
    run_dir = tmp_path / "run"
    _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    write_artifact_manifest(run_dir, status="partial")

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    assert any("does not match the artifact manifest status" in error for error in report["errors"])
