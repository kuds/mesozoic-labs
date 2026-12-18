"""Integration tests for environments.shared.result_bundle.audit.

These drive a whole run directory through save_result_bundle and then
audit_result_bundle, so they span the package by design."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

import pytest

from environments.shared import result_bundle
from environments.shared.model_id import ModelId
from environments.shared.reporting import save_result_bundle
from environments.shared.result_bundle import (
    ResultBundleError,
    audit_result_bundle,
    compare_summary_to_csv,
    sha256_file,
    validate_result_bundle,
    verify_artifact_manifest,
    write_artifact_manifest,
)
from environments.shared.result_schema import validate_result_summary

from .result_bundle_helpers import (
    _TRUNK_RUN_ID,
    _complete_bundle,
    _complete_bundle_inputs,
    _plant_identity,
    _reused_trunk_bundle_inputs,
    _rewrite_csv_column,
    _snapshot_files,
    _stage_config,
    _stage_result,
    _write_stage_configs,
)

VELOCIRAPTOR_MONGOLIENSIS = ModelId("velociraptor_mongoliensis", "anatomical")


def _save(run_dir: Path, stage_results, stage_configs, *, model_id: ModelId = VELOCIRAPTOR_MONGOLIENSIS, **overrides):
    kwargs: dict[str, Any] = dict(
        backend="stable-baselines3",
        backend_version="test-backend-1.0",
        parallel_envs=4,
        evaluation_episodes=3,
        evaluation_seeds=[101, 102, 103],
        plant_identity=_plant_identity(model_id),
        run_id=f"{model_id.species}-{model_id.embodiment}-{run_dir.name}",
    )
    kwargs.update(overrides)
    return save_result_bundle(stage_results, stage_configs, model_id, "PPO", 42, run_dir, **kwargs)


def test_a_stance_only_certified_run_is_partial_and_publishes_its_stance(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """Hold is a deliverable in its own right (schema v4, BEHAVIOR_RECIPES_PLAN §4.3).

    A run that certified only the hold stage publishes it — summary.json, primary
    deliverable ``1`` — as ``partial``: the target (locomote, ``2``, the last
    advancing stage since decision D-D59 removed the hunt) is absent, so the
    bundle is never ``complete`` and stays writable for the chain's next
    node.  Before Phase A the same run was partial WITHOUT a summary.
    """
    run_dir = tmp_path / "logs" / "velociraptor_mongoliensis" / "anatomical" / "ppo" / "20260718_120000"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO", stage_refs=(1,))

    paths = _save(run_dir, stage_results, stage_configs, run_id="partial-test")

    assert paths["summary"] == run_dir / "summary.json"
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    assert summary["schema_version"] == 5  # re-pinned from 4: the summary names its embodiment (decision D-D33)
    assert summary["bundle_status"] == "partial"
    assert summary["provenance"]["primary_deliverable"] == "1"
    assert summary["provenance"]["target_deliverable"] == "2"
    assert list(summary["provenance"]["deliverables"]) == ["1"]
    assert summary["provenance"]["deliverables"]["1"]["certified"] is True
    assert (
        summary["provenance"]["selected_model_path"] == summary["provenance"]["selected_checkpoints"]["1"]["model_path"]
    )
    assert json.loads(paths["artifact_manifest"].read_text(encoding="utf-8"))["status"] == "partial"
    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-partial"
    assert report["evaluation_evidence"] == "consistent"
    assert report["errors"] == []
    assert report["primary_deliverable"] == "1"
    with pytest.raises(ResultBundleError, match="result bundle is canonical-partial"):
        validate_result_bundle(run_dir)
    with pytest.raises(ResultBundleError, match="result bundle is canonical-partial"):
        validate_result_bundle(run_dir, require_complete=True, require_publishable=True)
    assert validate_result_bundle(run_dir, require_publishable=True)["status"] == "canonical-partial"
    assert validate_result_bundle(run_dir, require_complete=False)["status"] == "canonical-partial"
    assert validate_result_bundle(run_dir, require_complete=False, require_publishable=True)["status"] == (
        "canonical-partial"
    )
    with pytest.raises(ResultBundleError, match="result bundle is canonical-partial"):
        validate_result_bundle(run_dir, require_complete=True)


def test_a_failed_trunk_publishes_nothing(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """A failed hold stage certifies nothing downstream: the locomote stage passed its own gate, but its
    chain runs through the failed root (plan invariant 5)."""
    run_dir = tmp_path / "failed-trunk"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    stage_results[0]["gate_passed"] = False
    stage_results[0]["publication_gate_passed"] = False

    paths = _save(run_dir, stage_results, stage_configs)

    assert "summary" not in paths
    assert not (run_dir / "summary.json").exists()
    assert json.loads(paths["artifact_manifest"].read_text(encoding="utf-8"))["status"] == "failed"
    provenance = json.loads(paths["provenance"].read_text(encoding="utf-8"))
    assert provenance["primary_deliverable"] is None
    assert provenance["selected_model_path"] is None
    assert {key: record["certified"] for key, record in provenance["deliverables"].items()} == {
        "1": False,
        "2": False,
    }
    report = audit_result_bundle(run_dir)
    assert report["status"] == "failed"
    assert report["evaluation_evidence"] == "not_assessed"
    assert validate_result_bundle(run_dir, require_complete=False)["status"] == "failed"
    with pytest.raises(ResultBundleError):
        validate_result_bundle(run_dir, require_complete=False, require_publishable=True)


def test_a_walk_only_run_is_complete_when_targeted(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """A locomote-only run writes a valid, COMPLETE bundle when the locomote stage was its target (invariant 5)."""
    run_dir = tmp_path / "locomote-only"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO", stage_refs=(1, 2))

    paths = _save(run_dir, stage_results, stage_configs, target_deliverable=2)

    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    assert summary["bundle_status"] == "complete"
    assert set(summary["stages"]) == {"1", "2"}
    assert summary["provenance"]["target_deliverable"] == "2"
    assert summary["provenance"]["primary_deliverable"] == "2"
    assert (
        summary["provenance"]["selected_model_path"] == summary["provenance"]["selected_checkpoints"]["2"]["model_path"]
    )
    assert summary["final_avg_reward"] == summary["stages"]["2"]["final_eval_reward"]
    assert json.loads(paths["artifact_manifest"].read_text(encoding="utf-8"))["status"] == "complete"
    assert audit_result_bundle(run_dir)["status"] == "canonical-valid"
    assert validate_result_bundle(run_dir, require_complete=True)["status"] == "canonical-valid"


def test_a_walk_run_with_no_named_target_aims_at_walk(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """With no target named, the target is the last advancing stage, locomote since decision D-D59 (it was the
    hunt, so a run without one was partial): the hold-and-locomote run is complete."""
    run_dir = tmp_path / "locomote-default-target"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO", stage_refs=(1, 2))

    paths = _save(run_dir, stage_results, stage_configs)

    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    assert summary["bundle_status"] == "complete"
    assert summary["provenance"]["target_deliverable"] == "2"
    assert summary["provenance"]["primary_deliverable"] == "2"
    assert audit_result_bundle(run_dir)["status"] == "canonical-valid"
    assert validate_result_bundle(run_dir, require_complete=True)["status"] == "canonical-valid"


def test_follow_target_stays_partial_until_follow_is_certified(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "follow"
    results, configs = _complete_bundle_inputs(run_dir, algorithm="PPO", stage_refs=(1, 2))
    paths = _save(run_dir, results, configs, target_deliverable="follow_direction")
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    assert summary["bundle_status"] == "partial"
    assert summary["provenance"]["target_deliverable"] == "follow_direction"
    assert summary["provenance"]["primary_deliverable"] == "2"
    assert audit_result_bundle(run_dir)["status"] == "canonical-partial"

    results, configs = _complete_bundle_inputs(run_dir, algorithm="PPO", stage_refs=(1, 2, "follow_direction"))
    paths = _save(run_dir, results, configs, target_deliverable="follow_direction")
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    assert summary["bundle_status"] == "complete"
    assert summary["provenance"]["primary_deliverable"] == "follow_direction"
    assert summary["provenance"]["deliverables"]["follow_direction"]["certified"] is True
    assert summary["final_avg_reward"] == summary["stages"]["follow_direction"]["final_eval_reward"]
    assert compare_summary_to_csv(summary, paths["collected_results_csv"]) == []
    assert validate_result_bundle(run_dir, require_complete=True)["status"] == "canonical-valid"


def test_a_growing_run_saves_partial_then_complete_without_tripping_immutability(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """The notebook's per-node saves: a partial marker is rebuilt over, a complete one is not."""
    run_dir = tmp_path / "growing"
    stance_only, stance_configs = _complete_bundle_inputs(run_dir, algorithm="PPO", stage_refs=(1,))
    first = _save(run_dir, stance_only, stance_configs)
    assert json.loads(first["artifact_manifest"].read_text(encoding="utf-8"))["status"] == "partial"

    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    second = _save(run_dir, stage_results, stage_configs)
    assert json.loads(second["artifact_manifest"].read_text(encoding="utf-8"))["status"] == "complete"
    assert validate_result_bundle(run_dir, require_complete=True)["status"] == "canonical-valid"

    # A different result over a complete marker is still refused (a training
    # count the evaluation evidence does not bind, so the immutability rule
    # is what refuses it).
    stage_results[1]["timesteps"] += 1
    with pytest.raises(ResultBundleError, match="immutable"):
        _save(run_dir, stage_results, stage_configs)


def test_bundle_requires_the_declared_deliverable_to_publish(
    tmp_path: Path,
    stable_provenance: None,
    locomote_only_manifest: None,
) -> None:
    # A passing hold-only run: partial WITHOUT a summary.
    stance_dir = tmp_path / "hold-only"
    stance_only, stance_configs = _complete_bundle_inputs(stance_dir, algorithm="PPO", stage_refs=(1,))
    paths = _save(stance_dir, stance_only, stance_configs)
    assert "summary" not in paths
    assert json.loads(paths["artifact_manifest"].read_text(encoding="utf-8"))["status"] == "partial"
    assert audit_result_bundle(stance_dir)["status"] == "partial"

    # Both stages with the leaf failed: failed, no summary.
    failed_dir = tmp_path / "leaf-failed"
    stage_results, stage_configs = _complete_bundle_inputs(failed_dir, algorithm="PPO")
    stage_results[1]["gate_passed"] = False
    stage_results[1]["publication_gate_passed"] = False
    paths = _save(failed_dir, stage_results, stage_configs)
    assert "summary" not in paths
    assert json.loads(paths["artifact_manifest"].read_text(encoding="utf-8"))["status"] == "failed"

    # Both stages passing: complete, and the published model is stage 2's.
    complete_dir = tmp_path / "complete"
    stage_results, stage_configs = _complete_bundle_inputs(complete_dir, algorithm="PPO")
    paths = _save(complete_dir, stage_results, stage_configs)
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    assert summary["bundle_status"] == "complete"
    assert (
        summary["provenance"]["selected_model_path"] == summary["provenance"]["selected_checkpoints"]["2"]["model_path"]
    )
    assert list(summary["provenance"]["deliverables"]) == ["2"]
    assert audit_result_bundle(complete_dir)["status"] == "canonical-valid"


def test_a_reused_trunk_audits_through_the_ancestor_record(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """A run that reused a certified hold stage from another run (--trunk-from) publishes
    the locomote stage: the ancestors/ record stands in for the stage it did not train,
    the lineage's parent_run_id binds to that record, and the audit verifies it."""
    run_dir = tmp_path / "child-run"
    stage_results, stage_configs = _reused_trunk_bundle_inputs(run_dir)

    paths = _save(run_dir, stage_results, stage_configs, run_id="child-run")

    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    assert summary["bundle_status"] == "complete"
    assert set(summary["stages"]) == {"2"}
    assert summary["provenance"]["primary_deliverable"] == "2"
    assert {key: record["certified"] for key, record in summary["provenance"]["deliverables"].items()} == {
        "2": True,
    }
    ancestors = summary["provenance"]["ancestors"]
    assert list(ancestors) == ["1"]
    assert ancestors["1"]["passed"] is True
    assert ancestors["1"]["run_id"] == _TRUNK_RUN_ID
    manifest = json.loads(paths["artifact_manifest"].read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    listed = {entry["path"] for entry in manifest["files"]}
    assert {"ancestors/hold/ancestor.json", "ancestors/hold/gate_verdict.json"} <= listed
    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-valid", report["errors"]
    assert report["lineage"]["2"]["parent_run_id"] == _TRUNK_RUN_ID
    assert validate_result_bundle(run_dir, require_complete=True)["status"] == "canonical-valid"


def test_a_reused_ancestor_that_did_not_pass_certifies_nothing(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "child-of-failed-trunk"
    stage_results, stage_configs = _reused_trunk_bundle_inputs(run_dir, reused_passed=False)

    paths = _save(run_dir, stage_results, stage_configs, run_id="child-of-failed-trunk")

    assert "summary" not in paths
    assert json.loads(paths["artifact_manifest"].read_text(encoding="utf-8"))["status"] == "failed"
    provenance = json.loads(paths["provenance"].read_text(encoding="utf-8"))
    assert {key: record["certified"] for key, record in provenance["deliverables"].items()} == {
        "2": False,
    }
    assert provenance["ancestors"]["1"]["passed"] is False


def test_a_stage_without_its_declared_parent_is_refused(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """Locomote recorded without hold — neither trained here nor an ancestors/ record."""
    run_dir = tmp_path / "orphan-locomote"
    stage_results, stage_configs = _reused_trunk_bundle_inputs(run_dir)
    import shutil

    shutil.rmtree(run_dir / "ancestors")

    with pytest.raises(ResultBundleError, match="contiguous curriculum prefix.*declared parent"):
        _save(run_dir, stage_results, stage_configs, run_id="orphan-locomote")
    assert not (run_dir / "summary.json").exists()


def test_provenance_ancestors_must_match_the_on_disk_records(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "child-run"
    stage_results, stage_configs = _reused_trunk_bundle_inputs(run_dir)
    _save(run_dir, stage_results, stage_configs, run_id="child-run")
    assert audit_result_bundle(run_dir)["status"] == "canonical-valid"

    # The on-disk record now names another run; the manifest is re-hashed
    # over it (as a rewrite would), so the disagreement with the provenance
    # is what the audit has to catch — not a stale hash.
    record_path = run_dir / "ancestors" / "hold" / "ancestor.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["parent_run_id"] = "some-other-run"
    record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_artifact_manifest(run_dir, status="complete")

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    assert any("provenance.ancestors" in error for error in report["errors"]), report["errors"]
    # And the lineage that named the recorded run no longer finds it.
    assert any("parent_run_id" in error for error in report["errors"]), report["errors"]


@pytest.mark.parametrize(
    ("algorithm", "backend"),
    [
        ("PPO", "stable-baselines3"),
        ("SAC", "stable-baselines3"),
    ],
)
def test_complete_bundle_round_trips_exporter_schema_csv_and_manifest(
    tmp_path: Path,
    stable_provenance: None,
    algorithm: str,
    backend: str,
) -> None:
    run_dir = tmp_path / backend / algorithm.lower()
    paths, stage_results, stage_configs = _complete_bundle(run_dir, algorithm=algorithm, backend=backend)

    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    validate_result_summary(
        summary,
        expected_model_id=VELOCIRAPTOR_MONGOLIENSIS,
        require_complete=True,
        canonical_provenance=True,
    )
    assert summary["algorithm"] in {"PPO", "SAC"}
    assert summary["backend"] == backend
    assert summary["backend_version"] == "test-backend-1.0"
    assert compare_summary_to_csv(summary, paths["collected_results_csv"]) == []
    assert validate_result_bundle(run_dir)["status"] == "canonical-valid"
    verify_artifact_manifest(run_dir)

    first_bytes = {name: path.read_bytes() for name, path in paths.items()}
    second_paths = save_result_bundle(
        stage_results,
        stage_configs,
        VELOCIRAPTOR_MONGOLIENSIS,
        algorithm,
        42,
        run_dir,
        backend=backend,
        backend_version="test-backend-1.0",
        parallel_envs=4,
        evaluation_episodes=3,
        evaluation_seeds=[101, 102, 103],
        plant_identity=_plant_identity(),
        run_id=f"velociraptor_mongoliensis-anatomical-{backend}-{algorithm.lower()}-test",
    )
    assert {name: path.read_bytes() for name, path in second_paths.items()} == first_bytes


@pytest.mark.parametrize("record", [{"algorithm": "JAX_PPO"}, {"backend": "jax-mjx"}])
def test_retired_stage_config_is_not_republished_as_sb3(tmp_path, stable_provenance, record):
    results, configs = _complete_bundle_inputs(tmp_path, algorithm="PPO", stage_refs=(1,))
    path = tmp_path / "stage1" / "stage_config.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved.pop("algorithm")
    path.write_text(json.dumps({**saved, **record}), encoding="utf-8")
    before = _snapshot_files(tmp_path)
    with pytest.raises(ResultBundleError, match="Stable-Baselines3"):
        _save(tmp_path, results, configs)
    assert _snapshot_files(tmp_path) == before


def test_interrupted_republication_keeps_previous_summary_and_manifest(tmp_path, stable_provenance, monkeypatch):
    """A lost mount during the summary swap must preserve the prior file and completion marker."""
    import os

    run = tmp_path / "run"
    results, configs = _complete_bundle_inputs(run, algorithm="PPO", stage_refs=(1,))
    paths = _save(run, results, configs)
    summary, manifest = paths["summary"], paths["artifact_manifest"]
    before = summary.read_bytes(), manifest.read_bytes()
    replace = os.replace

    def lost_mount(src, dst):
        if Path(dst) == summary:
            raise OSError("mount went away")
        replace(src, dst)

    monkeypatch.setattr(os, "replace", lost_mount)
    with pytest.raises(OSError, match="mount went away"):
        _save(run, results, configs, replicates={"1": [{"run_id": "another-run", "training_seed": 43}]})
    assert (summary.read_bytes(), manifest.read_bytes()) == before
    assert not list(summary.parent.glob(".summary.json.*.tmp"))


def test_failed_save_preserves_existing_complete_bundle_byte_for_byte(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "run"
    _, stage_results, stage_configs = _complete_bundle(
        run_dir,
        algorithm="PPO",
        backend="stable-baselines3",
    )
    before = _snapshot_files(run_dir)

    with pytest.raises(ResultBundleError):
        save_result_bundle(
            stage_results[:1],
            {1: stage_configs[1]},
            VELOCIRAPTOR_MONGOLIENSIS,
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

    assert _snapshot_files(run_dir) == before
    assert verify_artifact_manifest(run_dir)["status"] == "complete"
    assert validate_result_bundle(run_dir)["status"] == "canonical-valid"


@pytest.mark.parametrize(
    ("failed_stage", "expected_status", "expected_primary"),
    [
        # A failed root certifies nothing: failed, no summary.
        (1, "failed", None),
        # A failed locomote leaf publishes the certified trunk (plan invariant 5):
        # the published model is the hold stage's, never the failed leaf's.
        (2, "partial", "1"),
    ],
)
def test_any_failed_curriculum_gate_is_not_a_complete_bundle(
    tmp_path: Path,
    stable_provenance: None,
    failed_stage: int,
    expected_status: str,
    expected_primary: str | None,
) -> None:
    run_dir = tmp_path / f"failed-stage-{failed_stage}"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    stage_results[failed_stage - 1]["gate_passed"] = False
    stage_results[failed_stage - 1]["publication_gate_passed"] = False

    paths = save_result_bundle(
        stage_results,
        stage_configs,
        VELOCIRAPTOR_MONGOLIENSIS,
        "PPO",
        42,
        run_dir,
        backend="stable-baselines3",
        backend_version="test-backend-1.0",
        parallel_envs=4,
        evaluation_episodes=3,
        evaluation_seeds=[101, 102, 103],
        plant_identity=_plant_identity(),
        run_id=f"failed-stage-{failed_stage}",
    )

    assert json.loads(paths["artifact_manifest"].read_text(encoding="utf-8"))["status"] == expected_status
    provenance = json.loads(paths["provenance"].read_text(encoding="utf-8"))
    assert provenance["target_deliverable"] == "2"
    assert provenance["primary_deliverable"] == expected_primary
    assert {key: record["certified"] for key, record in provenance["deliverables"].items()} == {
        str(stage): stage < failed_stage for stage in (1, 2)
    }
    if expected_primary is None:
        assert "summary" not in paths
        assert not (run_dir / "summary.json").exists()
        assert provenance["selected_model_path"] is None
        assert audit_result_bundle(run_dir)["status"] == "failed"
    else:
        summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
        assert summary["bundle_status"] == "partial"
        assert summary["provenance"]["primary_deliverable"] == expected_primary
        expected_model = provenance["selected_checkpoints"][expected_primary]["model_path"]
        assert summary["provenance"]["selected_model_path"] == expected_model
        assert summary["final_avg_reward"] == summary["stages"][expected_primary]["final_eval_reward"]
        # The failed stage's honest verdict is recorded, never laundered.
        assert summary["stages"][str(failed_stage)]["stage_passed"] is False
        assert audit_result_bundle(run_dir)["status"] == "canonical-partial"
        assert validate_result_bundle(run_dir, require_complete=False, require_publishable=True)["status"] == (
            "canonical-partial"
        )
    with pytest.raises(ResultBundleError):
        validate_result_bundle(run_dir, require_complete=True)


def test_summary_and_provenance_run_ids_must_match(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "run"
    paths, _, _ = _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    provenance = json.loads(paths["provenance"].read_text(encoding="utf-8"))
    provenance["run_id"] = "different-provenance-run"
    paths["provenance"].write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_artifact_manifest(run_dir, status="complete")

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    with pytest.raises(ResultBundleError):
        validate_result_bundle(run_dir)


@pytest.mark.parametrize("hash_field", ["model_hash", "config_hash"])
def test_summary_and_provenance_hashes_must_match(
    tmp_path: Path,
    stable_provenance: None,
    hash_field: str,
) -> None:
    run_dir = tmp_path / hash_field
    paths, _, _ = _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    provenance = json.loads(paths["provenance"].read_text(encoding="utf-8"))
    provenance[hash_field] = "sha256:" + "f" * 64
    paths["provenance"].write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_artifact_manifest(run_dir, status="complete")

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    with pytest.raises(ResultBundleError):
        validate_result_bundle(run_dir)


def test_mixed_stage_plant_identities_are_rejected(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    stage_results[1]["plant_identity"] = _plant_identity() | {"physics_revision": 2}

    with pytest.raises(ResultBundleError, match="plant"):
        save_result_bundle(
            stage_results,
            stage_configs,
            VELOCIRAPTOR_MONGOLIENSIS,
            "PPO",
            42,
            run_dir,
            backend="stable-baselines3",
            backend_version="test-backend-1.0",
            parallel_envs=4,
            evaluation_episodes=3,
            evaluation_seeds=[101, 102, 103],
            plant_identity=_plant_identity(),
            run_id="mixed-plant-test",
        )


def test_malformed_plant_identity_is_rejected(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    malformed_plant = _plant_identity()
    malformed_plant["physics_sha256"] = "not-a-sha256"
    for result in stage_results:
        result["plant_identity"] = malformed_plant

    with pytest.raises(ResultBundleError, match="plant"):
        save_result_bundle(
            stage_results,
            stage_configs,
            VELOCIRAPTOR_MONGOLIENSIS,
            "PPO",
            42,
            run_dir,
            backend="stable-baselines3",
            backend_version="test-backend-1.0",
            parallel_envs=4,
            evaluation_episodes=3,
            evaluation_seeds=[101, 102, 103],
            plant_identity=malformed_plant,
            run_id="malformed-plant-test",
        )


def test_summary_and_provenance_plant_identities_must_match(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "run"
    paths, _, _ = _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    summary["plant_identity"]["physics_revision"] = 2
    paths["summary"].write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_artifact_manifest(run_dir, status="complete")

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    with pytest.raises(ResultBundleError):
        validate_result_bundle(run_dir)


def test_backend_version_must_match_between_summary_and_provenance(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "run"
    paths, _, _ = _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    provenance = json.loads(paths["provenance"].read_text(encoding="utf-8"))
    provenance["backend_version"] = "different-backend"
    paths["provenance"].write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    summary["provenance"] = provenance
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_artifact_manifest(run_dir, status="complete")

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    assert any("backend_version" in error for error in report["errors"])


def test_identical_completed_export_is_a_write_free_noop(
    tmp_path: Path,
    stable_provenance: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "run"
    _, stage_results, stage_configs = _complete_bundle(
        run_dir,
        algorithm="PPO",
        backend="stable-baselines3",
    )
    before = _snapshot_files(run_dir)

    def fail_write(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("simulated Drive write failure")

    # Patch the hashing module, not the package re-export: every internal
    # writer calls it through that module, so this one point covers
    # initialize_result_bundle, update_provenance, write_artifact_manifest
    # and save_result_bundle's own writes.
    monkeypatch.setattr(result_bundle.hashing, "_write_json", fail_write)
    paths = save_result_bundle(
        stage_results,
        stage_configs,
        VELOCIRAPTOR_MONGOLIENSIS,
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

    assert paths["artifact_manifest"].is_file()
    assert _snapshot_files(run_dir) == before


def test_save_rejects_skipped_curriculum_stages_before_writing(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "run"
    config = _stage_config(2, "PPO")
    _write_stage_configs(run_dir, {2: config})

    with pytest.raises(ResultBundleError, match="contiguous curriculum prefix"):
        save_result_bundle(
            [_stage_result(2)],
            {2: config},
            VELOCIRAPTOR_MONGOLIENSIS,
            "PPO",
            42,
            run_dir,
            backend="stable-baselines3",
            backend_version="2.7.0",
            parallel_envs=4,
            evaluation_seeds=[101],
            plant_identity=_plant_identity(),
        )
    assert not (run_dir / "provenance.json").exists()


def test_complete_save_requires_plant_identity_in_every_hashed_stage_config(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    config_path = run_dir / "stage2" / "stage_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    del config["plant_identity"]
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ResultBundleError, match="stage config is missing plant identity"):
        save_result_bundle(
            stage_results,
            stage_configs,
            VELOCIRAPTOR_MONGOLIENSIS,
            "PPO",
            42,
            run_dir,
            backend="stable-baselines3",
            backend_version="2.7.0",
            parallel_envs=4,
            evaluation_episodes=3,
            evaluation_seeds=[101, 102, 103],
            plant_identity=_plant_identity(),
        )


def test_csv_hyperparameters_are_derived_from_hashed_stage_configs(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    stage_configs[1]["env_kwargs"]["forward_vel_weight"] = 999.0
    paths = save_result_bundle(
        stage_results,
        stage_configs,
        VELOCIRAPTOR_MONGOLIENSIS,
        "PPO",
        42,
        run_dir,
        backend="stable-baselines3",
        backend_version="2.7.0",
        parallel_envs=4,
        evaluation_episodes=3,
        evaluation_seeds=[101, 102, 103],
        plant_identity=_plant_identity(),
    )
    with paths["collected_results_csv"].open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    assert rows[0]["env_forward_vel_weight"] == "1.0"


def _save_bundle(run_dir: Path, stage_results: Any, stage_configs: Any) -> dict[str, Path]:
    return save_result_bundle(
        stage_results,
        stage_configs,
        VELOCIRAPTOR_MONGOLIENSIS,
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


def _write_run_block(run_dir: Path, stage: int, run_block: dict[str, Any]) -> None:
    config_path = run_dir / f"stage{stage}" / "stage_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["run"] = run_block
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def test_load_lineage_in_stage_config_is_validated_and_surfaced(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """Lineage the trainer persists into the run block is checked and reported.

    A run block without lineage keys (stage 1) is skipped; a parent inside
    the bundle (stage 2 of the first run) must hash as the manifest says; a
    parent elsewhere (stage 2 of the second run) is surfaced but not
    checkable.
    """
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _write_run_block(run_dir, 1, {"seed": 42, "n_envs": 4, "timesteps": 100_000})
    in_bundle = {
        "load_path": "stage1/models/best_model.pkl",
        "load_mode": "initialize_next_stage",
        "parent_task_sha256": "sha256:" + "1" * 64,
        "parent_checkpoint_sha256": sha256_file(run_dir / "stage1" / "models" / "best_model.pkl"),
    }
    _write_run_block(run_dir, 2, {"seed": 42, "n_envs": 4, **in_bundle})
    _save_bundle(run_dir, stage_results, stage_configs)

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-valid"
    assert report["errors"] == []
    assert report["lineage"] == {"2": in_bundle}

    other_dir = tmp_path / "other-run"
    stage_results, stage_configs = _complete_bundle_inputs(other_dir, algorithm="PPO")
    elsewhere = {
        "load_path": "/content/drive/MyDrive/runs/earlier/stage1/models/best_model.zip",
        "load_mode": "resume_same_stage",
        "parent_checkpoint_sha256": "sha256:" + "2" * 64,
    }
    _write_run_block(other_dir, 2, {"seed": 42, "n_envs": 4, **elsewhere})
    _save_bundle(other_dir, stage_results, stage_configs)

    report = audit_result_bundle(other_dir)
    assert report["status"] == "canonical-valid"
    assert report["errors"] == []
    assert report["lineage"] == {"2": elsewhere}


def test_provenance_deliverables_carry_the_stage_configs_recipe_digest_and_label(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """Decision D-A21: the deliverable record copies ``hyperparameters_sha256`` and ``label`` from
    its stage's run block when they are there (a stage recorded without them gets neither), the
    summary mirrors the provenance, the audit accepts them — and a digest tampered in the
    provenance is reported against the run block it was copied from."""
    from environments.shared.config import hyperparameters_sha256

    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    digest = hyperparameters_sha256(stage_configs[2], "PPO")
    _write_run_block(run_dir, 2, {"seed": 42, "n_envs": 4, "hyperparameters_sha256": digest, "label": "lr-sweep-a"})
    _save_bundle(run_dir, stage_results, stage_configs)

    provenance = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["deliverables"]["2"]["hyperparameters_sha256"] == digest
    assert provenance["deliverables"]["2"]["label"] == "lr-sweep-a"
    assert not {"hyperparameters_sha256", "label"} & set(provenance["deliverables"]["1"])
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["provenance"]["deliverables"] == provenance["deliverables"]
    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-valid" and report["errors"] == []

    # Tamper with the claim (consistently, in both files, manifest re-hashed
    # as a rewrite would): the digest no longer reads the same in the stage's
    # own run block, which is what the audit has to catch.
    for name in ("provenance.json", "summary.json"):
        path = run_dir / name
        data = json.loads(path.read_text(encoding="utf-8"))
        block = data["provenance"] if name == "summary.json" else data
        block["deliverables"]["2"]["hyperparameters_sha256"] = "sha256:" + "0" * 64
        path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_artifact_manifest(run_dir, status="complete")

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    assert any("deliverable 2 hyperparameters_sha256" in error and digest in error for error in report["errors"]), (
        report["errors"]
    )


def _declare_certification_seeds(run_dir: Path, stage_configs: Any, stage: int, seeds: int) -> None:
    """Declare ``certification_seeds`` on one stage, in memory AND in the resolved config on disk."""
    stage_configs[stage]["curriculum_kwargs"]["certification_seeds"] = seeds
    _write_stage_configs(run_dir, {stage: stage_configs[stage]})


def _tamper_deliverable(run_dir: Path, stage_key: str, **fields: Any) -> None:
    """Rewrite one deliverable record consistently in provenance.json and summary.json, re-hashing the manifest."""
    for name in ("provenance.json", "summary.json"):
        path = run_dir / name
        data = json.loads(path.read_text(encoding="utf-8"))
        block = data["provenance"] if name == "summary.json" else data
        block["deliverables"][stage_key].update(fields)
        path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_artifact_manifest(run_dir, status="complete")


def test_save_result_bundle_records_replicates_and_the_provisional_label(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """Seed replication (plan §4.5, decisions D-B10/D-B11/D-B16): the replicates the caller discovered are
    recorded after this run, ``certification_seeds`` is the stage's declaration and ``provisional`` is
    the count read against it — stage 1 at n = 2 of 2 is not provisional, stage 2 at n = 1 of 2 is — and
    the whole bundle audits clean (the default bar of 1 is
    ``test_a_stage_config_without_a_curriculum_block_declares_the_default_bar_to_the_audit``'s)."""
    run_dir = tmp_path / "logs" / "velociraptor_mongoliensis" / "anatomical" / "ppo" / "20260901_120000"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _declare_certification_seeds(run_dir, stage_configs, 1, 2)
    _declare_certification_seeds(run_dir, stage_configs, 2, 2)
    replicate = {"run_id": "velociraptor_mongoliensis-anatomical-stable-baselines3-ppo-seed43", "training_seed": 43}

    _save(
        run_dir,
        stage_results,
        stage_configs,
        run_id="velociraptor_mongoliensis-anatomical-this-run",
        replicates={"1": [replicate]},
    )

    provenance = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
    records = provenance["deliverables"]
    assert records["1"]["replication"] == {
        "count": 2,
        "runs": [{"run_id": "velociraptor_mongoliensis-anatomical-this-run", "training_seed": 42}, replicate],
    }
    assert (records["1"]["certification_seeds"], records["1"]["provisional"]) == (2, False)
    assert records["2"]["replication"]["count"] == 1
    assert (records["2"]["certification_seeds"], records["2"]["provisional"]) == (2, True)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["provenance"]["deliverables"] == records
    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-valid" and report["errors"] == []


@pytest.mark.parametrize(
    ("replicates", "expected_error"),
    [
        (
            {"1": [{"run_id": "other", "training_seed": 42}]},
            "repeats training seed 42: a replicate is a different seed",
        ),
        (
            {"1": [{"run_id": "velociraptor_mongoliensis-anatomical-this-run", "training_seed": 43}]},
            "is this run or is listed twice",
        ),
        (
            {"1": [{"run_id": "a", "training_seed": 43}, {"run_id": "a", "training_seed": 44}]},
            "replicate a for 1 is this run or is listed twice",
        ),
        (
            {"1": [{"run_id": "a", "training_seed": 43}, {"run_id": "b", "training_seed": 43}]},
            "replicate b for 1 repeats training seed 43",
        ),
        ({"1": [{"run_id": "a"}]}, "must carry exactly \\['run_id', 'training_seed'\\]"),
        ({"1": [{"run_id": "a", "training_seed": True}]}, "must record a non-negative integer training_seed"),
        (
            {"9": [{"run_id": "a", "training_seed": 43}]},
            "replicates name stage key\\(s\\) \\['9'\\] that are not deliverables of this model",
        ),
    ],
    ids=[
        "this-runs-seed",
        "this-runs-id",
        "duplicate-run-id",
        "duplicate-seed",
        "missing-field",
        "bool-seed",
        "foreign-key",
    ],
)
def test_a_malformed_replicate_is_refused_before_anything_is_written(
    tmp_path: Path,
    stable_provenance: None,
    replicates: dict[str, Any],
    expected_error: str,
) -> None:
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    before = _snapshot_files(run_dir)

    with pytest.raises(ResultBundleError, match=expected_error):
        _save(
            run_dir,
            stage_results,
            stage_configs,
            run_id="velociraptor_mongoliensis-anatomical-this-run",
            replicates=replicates,
        )

    assert _snapshot_files(run_dir) == before


def test_replicates_of_a_deliverable_outside_the_published_chain_are_dropped(
    tmp_path: Path,
    stable_provenance: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """``discover_replicates_for_run`` scans every node the run directory holds a certifiable verdict for, and a
    later session may publish a chain that leaves one of them out (hold + recover over a run that also
    certified locomote): its key names a real deliverable with no record in this bundle, so it is dropped with a
    logged reason — empty or not — while a key naming no deliverable of the species is still refused."""
    run_dir = tmp_path / "logs" / "velociraptor_mongoliensis" / "anatomical" / "ppo" / "20260901_120000"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO", stage_refs=(1,))
    replicates = {
        "1": [],
        "2": [{"run_id": "velociraptor_mongoliensis-anatomical-other-run", "training_seed": 43}],
    }

    with caplog.at_level(logging.INFO, logger="environments.shared.reporting.bundles"):
        _save(
            run_dir,
            stage_results,
            stage_configs,
            run_id="velociraptor_mongoliensis-anatomical-this-run",
            replicates=replicates,
        )

    provenance = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
    assert set(provenance["deliverables"]) == {"1"}
    assert provenance["deliverables"]["1"]["replication"]["count"] == 1
    assert any("replicates for deliverable 2 are not recorded" in r.getMessage() for r in caplog.records)
    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-partial" and report["errors"] == []


@pytest.mark.parametrize("add_file", [False, True])
def test_reexport_cannot_switch_a_sealed_legacy_run_to_derived_reports(tmp_path, stable_provenance, add_file):
    run = tmp_path / "run"
    results, configs = _complete_bundle_inputs(run, algorithm="PPO")
    paths = _save(run, results, configs)
    record = json.loads(paths["provenance"].read_text(encoding="utf-8"))
    assert "report_layout" not in record
    record["report_layout"] = "run/v1"
    paths["provenance"].write_text(json.dumps(record), encoding="utf-8")
    if add_file:
        (run / "reports").mkdir()
        (run / "reports/unlisted.txt").write_text("unlisted", encoding="utf-8")
    before = _snapshot_files(run)
    with pytest.raises(ResultBundleError, match="cannot exempt reports"):
        _save(run, results, configs)
    assert _snapshot_files(run) == before
    assert audit_result_bundle(run)["status"] == "canonical-conflict"


def test_a_complete_bundle_is_regenerated_when_only_its_replication_record_changed(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """A replicate that certifies after publication is counted by re-running the publication (D-B10/D-B16).

    The replication record is a property of the set of sibling runs, not of
    this run's results, so a complete bundle whose prospective summary
    differs from the published one in nothing but that record is
    regenerated rather than refused; an identical re-run stays a read-only
    no-op, and a re-run that would change any other result is still
    refused as immutable.
    """
    run_dir = tmp_path / "logs" / "velociraptor_mongoliensis" / "anatomical" / "ppo" / "20260901_120000"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _declare_certification_seeds(run_dir, stage_configs, 2, 2)
    _save(run_dir, stage_results, stage_configs, run_id="velociraptor_mongoliensis-anatomical-this-run")
    assert verify_artifact_manifest(run_dir)["status"] == "complete"
    published = _snapshot_files(run_dir)
    records = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))["deliverables"]
    assert (records["2"]["replication"]["count"], records["2"]["provisional"]) == (1, True)

    # No sibling yet: the re-export is the read-only no-op it always was.
    paths = _save(run_dir, stage_results, stage_configs, run_id="velociraptor_mongoliensis-anatomical-this-run")
    assert paths["artifact_manifest"] == run_dir / "artifact_manifest.json"
    assert _snapshot_files(run_dir) == published

    replicate = {"run_id": "velociraptor_mongoliensis-anatomical-other-run", "training_seed": 43}
    _save(
        run_dir,
        stage_results,
        stage_configs,
        run_id="velociraptor_mongoliensis-anatomical-this-run",
        replicates={"2": [replicate]},
    )

    records = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))["deliverables"]
    assert records["2"]["replication"] == {
        "count": 2,
        "runs": [{"run_id": "velociraptor_mongoliensis-anatomical-this-run", "training_seed": 42}, replicate],
    }
    assert records["2"]["provisional"] is False
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["provenance"]["deliverables"] == records
    assert verify_artifact_manifest(run_dir)["status"] == "complete"
    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-valid" and report["errors"] == []
    # Every certified artifact is byte-identical; only the derived files that
    # carry the record (and the manifest hashing them) moved — the CSV has
    # no replication column, so it is rewritten byte-identical.
    changed = {path for path, content in _snapshot_files(run_dir).items() if published.get(path) != content}
    assert changed == {Path("provenance.json"), Path("summary.json"), Path("artifact_manifest.json")}

    # Any other difference is still a different result, replicate or not.
    counted = _snapshot_files(run_dir)
    different = [dict(result) for result in stage_results]
    different[1]["best_eval_timestep"] = different[1]["best_eval_timestep"] + 1
    with pytest.raises(ResultBundleError, match="completed result bundle is immutable"):
        _save(
            run_dir,
            different,
            stage_configs,
            run_id="velociraptor_mongoliensis-anatomical-this-run",
            replicates={"2": [replicate]},
        )
    assert _snapshot_files(run_dir) == counted


def test_a_stage_config_without_a_curriculum_block_declares_the_default_bar_to_the_audit(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """The audit reads ``certification_seeds`` the way the writer does — an absent block declares 1 — so
    the cross-checks run for such a stage too and a tampered record is flagged."""
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    del stage_configs[2]["curriculum_kwargs"]
    _write_stage_configs(run_dir, {2: stage_configs[2]})
    _save(run_dir, stage_results, stage_configs)
    records = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))["deliverables"]
    assert (records["2"]["certification_seeds"], records["2"]["provisional"]) == (1, False)
    assert audit_result_bundle(run_dir)["status"] == "canonical-valid"

    _tamper_deliverable(run_dir, "2", certification_seeds=5, provisional=True)

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    assert any(
        "deliverable 2 certification_seeds 5 does not match the stage config's declared 1" in error
        for error in report["errors"]
    ), report["errors"]


def test_a_malformed_certification_seeds_declaration_is_refused_at_publication(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _declare_certification_seeds(run_dir, stage_configs, 2, 0)

    with pytest.raises(ResultBundleError, match="stage 2: certification_seeds must be a positive integer"):
        _save(run_dir, stage_results, stage_configs)


def test_recorded_certification_seeds_and_provisional_must_match_the_stage_config(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """The audit reads the pair back against the stage's own ``[curriculum]`` declaration (D-B11): a
    record claiming a bar of 2 (and, consistently, a provisional label) over a config declaring 1 is a
    conflict, as is a label that disagrees with the count."""
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _save(run_dir, stage_results, stage_configs)
    assert audit_result_bundle(run_dir)["status"] == "canonical-valid"

    _tamper_deliverable(run_dir, "2", certification_seeds=2, provisional=True)

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    assert any(
        "deliverable 2 certification_seeds 2 does not match the stage config's declared 1" in error
        for error in report["errors"]
    ), report["errors"]
    assert any(
        "deliverable 2 provisional True does not equal replication.count 1 < certification_seeds 1" in error
        for error in report["errors"]
    ), report["errors"]


def test_a_replication_record_not_listing_this_run_first_is_refused_by_the_audit(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _save(run_dir, stage_results, stage_configs, run_id="velociraptor_mongoliensis-anatomical-this-run")

    _tamper_deliverable(
        run_dir,
        "2",
        replication={
            "count": 2,
            "runs": [
                {"run_id": "velociraptor_mongoliensis-anatomical-other-run", "training_seed": 43},
                {"run_id": "velociraptor_mongoliensis-anatomical-this-run", "training_seed": 42},
            ],
        },
    )

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    assert any("deliverable 2 replication does not list this run first" in error for error in report["errors"]), report[
        "errors"
    ]


@pytest.mark.parametrize(
    ("override", "expected_error"),
    [
        ({"load_mode": "warp"}, "run.load_mode 'warp' is not one of"),
        ({"parent_checkpoint_sha256": "sha256:" + "f" * 64}, "but the manifest hashes that artifact as"),
        ({"parent_task_sha256": "not-a-digest"}, "run.parent_task_sha256 must be sha256:<64 lowercase hex>"),
        ({"load_path": ""}, "run.load_path must be a non-empty string"),
        # A parent from another run must be carried by an ancestors/ record.
        ({"parent_run_id": "other-run"}, "no ancestors/ record carries a node reused from that run"),
    ],
)
def test_inconsistent_load_lineage_fails_before_a_complete_manifest_is_written(
    tmp_path: Path,
    stable_provenance: None,
    override: dict[str, Any],
    expected_error: str,
) -> None:
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    lineage = {
        "load_path": "stage1/models/best_model.pkl",
        "load_mode": "initialize_next_stage",
        "parent_task_sha256": "sha256:" + "1" * 64,
        "parent_checkpoint_sha256": sha256_file(run_dir / "stage1" / "models" / "best_model.pkl"),
        **override,
    }
    _write_run_block(run_dir, 2, {"seed": 42, "n_envs": 4, **lineage})

    with pytest.raises(ResultBundleError) as excinfo:
        _save_bundle(run_dir, stage_results, stage_configs)
    assert expected_error in str(excinfo.value)
    assert not (run_dir / "artifact_manifest.json").exists()


@pytest.mark.parametrize(
    "recorded_as", ["stage1/models/best_model", "stage1/models/best_model.zip"], ids=["stem", "zip"]
)
def test_a_stem_recorded_parent_is_bound_to_the_zip_the_manifest_hashes(
    tmp_path: Path,
    stable_provenance: None,
    recorded_as: str,
) -> None:
    """train_curriculum and the notebook hand SB3 a stem; SB3 loads ``<stem>.zip``.

    The manifest only ever hashes the ``.zip``, so a stem-recorded parent used
    to resolve to no manifest key and the parent-hash cross-check never fired
    for any real SB3 producer.  Both spellings must bind to the ``.zip``, and
    a disagreeing hash must fail the save.
    """
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    parent = run_dir / "stage1" / "models" / "best_model.zip"
    parent.write_bytes(b"the checkpoint SB3 actually loaded")
    lineage = {"load_path": recorded_as, "load_mode": "initialize_next_stage"}
    _write_run_block(run_dir, 2, {"seed": 42, "n_envs": 4, **lineage, "parent_checkpoint_sha256": "sha256:" + "f" * 64})

    with pytest.raises(
        ResultBundleError,
        match=r"stage 2 records parent_checkpoint_sha256 sha256:f{64} for stage1/models/best_model\.zip, "
        r"but the manifest hashes that artifact as",
    ):
        _save_bundle(run_dir, stage_results, stage_configs)
    assert not (run_dir / "artifact_manifest.json").exists()

    _write_run_block(run_dir, 2, {"seed": 42, "n_envs": 4, **lineage, "parent_checkpoint_sha256": sha256_file(parent)})
    _save_bundle(run_dir, stage_results, stage_configs)

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-valid"
    assert report["errors"] == []
    assert report["lineage"]["2"]["load_path"] == recorded_as


def test_failed_final_validation_writes_no_complete_manifest(
    tmp_path: Path,
    stable_provenance: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The completion marker is written only after the bundle has passed.

    A file landing between the manifest walk and the final validation — a
    zombie session's late write, injected here by wrapping the walk — fails
    the save's final validation the way any post-hash surprise would.  The
    marker used to be on disk by then, wedging every retry at the re-entry
    gate; now nothing is marked complete and the retry publishes.
    """
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    stray = run_dir / "stage2" / "models" / "late_write.pkl"
    real_build = result_bundle.build_artifact_manifest

    def build_then_land_a_late_write(*args: Any, **kwargs: Any) -> dict[str, Any]:
        manifest = real_build(*args, **kwargs)
        stray.write_bytes(b"landed after the manifest walk")
        return manifest

    monkeypatch.setattr(result_bundle, "build_artifact_manifest", build_then_land_a_late_write)
    with pytest.raises(ResultBundleError, match=r"undeclared bundle artifacts: \['stage2/models/late_write\.pkl'\]"):
        _save_bundle(run_dir, stage_results, stage_configs)
    assert not (run_dir / "artifact_manifest.json").exists()

    monkeypatch.setattr(result_bundle, "build_artifact_manifest", real_build)
    stray.unlink()
    paths = _save_bundle(run_dir, stage_results, stage_configs)
    assert json.loads(paths["artifact_manifest"].read_text(encoding="utf-8"))["status"] == "complete"
    assert validate_result_bundle(run_dir)["status"] == "canonical-valid"


def test_a_wedged_complete_bundle_is_rebuilt_over_its_stale_marker(
    tmp_path: Path,
    stable_provenance: None,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A complete marker that no longer verifies on a REGENERATED artifact is healed.

    Older saves wrote the marker before their final validation; a derived
    file damaged afterwards left the run permanently unpromotable except by
    manual deletion of artifact_manifest.json.  Re-entry rebuilds with a
    logged reason.  The stale marker is neither downgraded nor unlinked on
    the way: it is still the untouched original when the rewrite begins, and
    only the validated replacement overwrites it.
    """
    run_dir = tmp_path / "run"
    paths, stage_results, stage_configs = _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    pristine = _snapshot_files(run_dir)
    stale_marker = paths["artifact_manifest"].read_bytes()
    paths["collected_results_csv"].write_bytes(b"corrupted after completion\n")
    assert audit_result_bundle(run_dir)["status"] == "canonical-conflict"

    markers_at_first_write: list[bytes] = []
    real_update_provenance = result_bundle.update_provenance

    def update_provenance_recording_the_marker(*args: Any, **kwargs: Any) -> Path:
        markers_at_first_write.append(paths["artifact_manifest"].read_bytes())
        return real_update_provenance(*args, **kwargs)

    monkeypatch.setattr(result_bundle, "update_provenance", update_provenance_recording_the_marker)
    with caplog.at_level(logging.WARNING, logger="environments.shared.reporting.bundles"):
        rebuilt = _save_bundle(run_dir, stage_results, stage_configs)

    assert any(
        "only regenerated artifacts disagree with it (['collected_results.csv'])" in record.getMessage()
        for record in caplog.records
    )
    assert markers_at_first_write == [stale_marker]
    assert json.loads(rebuilt["artifact_manifest"].read_text(encoding="utf-8"))["status"] == "complete"
    assert validate_result_bundle(run_dir)["status"] == "canonical-valid"
    assert _snapshot_files(run_dir) == pristine


def _edited(run_dir: Path, artifact: str) -> bytes:
    """Replacement bytes for *artifact* that keep the save's own parsing happy."""
    path = run_dir / artifact
    if artifact.endswith(".json") and path.exists():
        value = json.loads(path.read_text(encoding="utf-8"))
        value["description"] = "edited after publication"
        return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return b"rewritten after publication"


@pytest.mark.parametrize(
    ("artifact", "pre_column_evidence"),
    [
        pytest.param("stage2/models/best_model_vecnorm.pkl", False, id="zombie-sidecar"),
        pytest.param("stage2/models/best_model.pkl", True, id="zombie-model-pre-column-evidence"),
        pytest.param("stage1/models/stage1_200000_steps.zip", False, id="checkpoint-added-after-publication"),
        pytest.param("stage2/evaluation_selected.csv", False, id="evidence"),
        pytest.param("stage2/stage_config.json", False, id="stage-config"),
    ],
)
def test_a_certified_artifact_changed_after_publication_is_never_recertified(
    tmp_path: Path,
    stable_provenance: None,
    artifact: str,
    pre_column_evidence: bool,
) -> None:
    """Re-entry rebuilds over a stale marker only when nothing certified changed.

    A zombie session rewriting the selected VecNormalize sidecar — or, for a
    bundle whose evidence predates the checkpoint_sha256 column, the model
    itself — used to be downgraded, rebuilt from the bytes now on disk and
    silently re-certified complete under new hashes.  The original
    verification error is raised instead, naming the changed file, and the
    bundle (its complete marker included) is left exactly as found.
    """
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _save_bundle(run_dir, stage_results, stage_configs)
    if pre_column_evidence:
        # Reconstruct the historical seal without asking the current writer
        # to publish episodes that cannot identify their checkpoint.
        for stage in (1, 2):
            for label in ("selected", "final"):
                for column in ("checkpoint_sha256", "normalization_sha256"):
                    _rewrite_csv_column(run_dir / f"stage{stage}" / f"evaluation_{label}.csv", field=column, value=None)
        write_artifact_manifest(run_dir, status="complete")
    pristine = _snapshot_files(run_dir)
    replacement = _edited(run_dir, artifact)
    (run_dir / artifact).write_bytes(replacement)

    with pytest.raises(ResultBundleError) as excinfo:
        _save_bundle(run_dir, stage_results, stage_configs)

    assert f"certified artifact(s) changed after publication: ['{artifact}']" in str(excinfo.value)
    assert "mismatch" in str(excinfo.value) or "undeclared" in str(excinfo.value)
    assert _snapshot_files(run_dir) == {**pristine, Path(artifact): replacement}
    assert json.loads((run_dir / "artifact_manifest.json").read_text(encoding="utf-8"))["status"] == "complete"


def _write_stage_curriculum_budget(run_dir: Path, stage: int, timesteps: int) -> None:
    config_path = run_dir / f"stage{stage}" / "stage_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["curriculum_kwargs"]["timesteps"] = timesteps
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _certify_a_stale_checkpoint(run_dir: Path) -> str:
    (run_dir / "stage1" / "models" / "stage1_500000_steps.zip").write_bytes(b"from a longer prior session")
    return "beyond its curriculum budget of 100,000"


def _certify_an_inconsistent_lineage(run_dir: Path) -> str:
    _write_run_block(
        run_dir,
        2,
        {
            "seed": 42,
            "n_envs": 4,
            "load_path": "stage1/models/best_model.pkl",
            "load_mode": "initialize_next_stage",
            "parent_checkpoint_sha256": "sha256:" + "f" * 64,
        },
    )
    return "but the manifest hashes that artifact as"


@pytest.mark.parametrize(
    "certify_under_the_old_rules",
    [_certify_a_stale_checkpoint, _certify_an_inconsistent_lineage],
    ids=["over-budget-checkpoint", "inconsistent-lineage"],
)
def test_a_complete_bundle_the_new_audit_rejects_is_left_byte_identical(
    tmp_path: Path,
    stable_provenance: None,
    certify_under_the_old_rules: Any,
) -> None:
    """Preflight everything before touching a bundle that was complete under an older auditor.

    The old marker verified its files; only a rule the auditor has since
    grown rejects the bundle.  Re-entry used to write status=partial to disk
    and append a session to provenance BEFORE the preflight found the new
    rule violated, leaving the bundle permanently worse than it found it —
    partial, and drifting from its own manifest and summary.  Now the failed
    re-entry raises the rule's error and leaves every byte as it was.
    """
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _write_stage_curriculum_budget(run_dir, 1, 100_000)
    _save_bundle(run_dir, stage_results, stage_configs)
    expected_error = certify_under_the_old_rules(run_dir)
    write_artifact_manifest(run_dir, status="complete")
    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    assert any(expected_error in error for error in report["errors"])
    pristine = _snapshot_files(run_dir)

    with pytest.raises(ResultBundleError, match=expected_error):
        _save_bundle(run_dir, stage_results, stage_configs)

    assert _snapshot_files(run_dir) == pristine


def test_legacy_drive_directory_is_audited_without_mutation(tmp_path: Path) -> None:
    run_dir = tmp_path / "logs" / "velociraptor_mongoliensis" / "anatomical" / "ppo" / "20260315_120000"
    run_dir.mkdir(parents=True)
    csv_path = run_dir / "collected_results.csv"
    csv_path.write_text(
        "species,embodiment,algorithm,stage\nvelociraptor_mongoliensis,anatomical,ppo,1\n", encoding="utf-8"
    )
    before = {path.relative_to(run_dir): path.read_bytes() for path in run_dir.rglob("*") if path.is_file()}

    report = audit_result_bundle(run_dir)

    assert report["status"] == "legacy-unverified"
    assert report["canonical"] is False
    assert any("legacy run has no captured provenance" in warning for warning in report["warnings"])
    after = {path.relative_to(run_dir): path.read_bytes() for path in run_dir.rglob("*") if path.is_file()}
    assert after == before


def test_complete_bundle_in_position_prefixed_layout_audits_clean(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """Runs from 2026-08-20 name stage dirs NN_id, not stage{N}.

    Regression: the complete-manifest required-path set hardcoded
    stage{N}/... nine ways, so a new-layout bundle passed every save-side
    check, wrote a status="complete" manifest, then failed its own final
    validate as canonical-conflict — permanently wedged, since retries
    die in preflight against the "complete" status. The required paths
    must resolve to whatever the run actually named its directories.
    """
    layout = {1: "01_hold", 2: "02_locomote"}
    run_dir = tmp_path / "sb3" / "ppo"
    paths, _, _ = _complete_bundle(run_dir, algorithm="PPO", backend="sb3", dirname=lambda stage: layout[stage])
    # The save's own final validate already passed, or paths would not
    # exist; auditing again must also be clean, and re-validation must not
    # report canonical-conflict.
    assert paths["summary"].is_file()
    result_bundle.validate_result_bundle(run_dir, require_complete=True)


class TestAuditLoadLineageAcrossRuns:
    """A parent_run_id lineage binds to the ancestors/ record carrying that run's checkpoint."""

    PARENT_HASH = "sha256:" + "a" * 64

    def _run_block(self, **overrides: Any) -> dict[str, Any]:
        block = {
            "seed": 42,
            "n_envs": 4,
            "load_path": "/elsewhere/trunk-run/01_hold/models/best_model",
            "load_mode": "initialize_next_stage",
            "parent_task_sha256": "sha256:" + "1" * 64,
            "parent_checkpoint_sha256": self.PARENT_HASH,
            "parent_run_id": "trunk-run",
        }
        block.update(overrides)
        return block

    def _audit(self, tmp_path: Path, records: dict[str, dict[str, Any]] | None) -> tuple[Any, list[str]]:
        from environments.shared.result_bundle.audit import _audit_load_lineage

        return _audit_load_lineage(
            self._run_block(), stage=2, run_path=tmp_path, declared_hashes={}, ancestor_records=records
        )

    def test_a_record_from_that_run_with_the_recorded_hash_binds(self, tmp_path: Path) -> None:
        lineage, problems = self._audit(tmp_path, {"1": {"run_id": "trunk-run", "model_hash": self.PARENT_HASH}})
        assert problems == []
        assert lineage["parent_run_id"] == "trunk-run"
        assert lineage["parent_checkpoint_sha256"] == self.PARENT_HASH

    def test_no_record_from_that_run_is_a_problem(self, tmp_path: Path) -> None:
        _, problems = self._audit(tmp_path, {})
        assert len(problems) == 1 and "no ancestors/ record carries a node reused from that run" in problems[0]
        # A record from a DIFFERENT run does not satisfy it either.
        _, problems = self._audit(tmp_path, {"1": {"run_id": "another-run", "model_hash": self.PARENT_HASH}})
        assert len(problems) == 1 and "no ancestors/ record carries" in problems[0]

    def test_a_record_whose_hash_disagrees_is_a_problem(self, tmp_path: Path) -> None:
        _, problems = self._audit(tmp_path, {"1": {"run_id": "trunk-run", "model_hash": "sha256:" + "b" * 64}})
        assert len(problems) == 1 and "hash the reused checkpoint as" in problems[0]

    def test_a_parent_elsewhere_without_a_run_id_stays_uncheckable(self, tmp_path: Path) -> None:
        from environments.shared.result_bundle.audit import _audit_load_lineage

        block = self._run_block()
        del block["parent_run_id"]
        lineage, problems = _audit_load_lineage(
            block, stage=2, run_path=tmp_path, declared_hashes={}, ancestor_records={}
        )
        assert problems == []
        assert lineage is not None and "parent_run_id" not in lineage


def test_a_bundle_whose_stage_loaded_a_screen_checkpoint_is_never_a_result(
    tmp_path: Path, stable_provenance: None
) -> None:
    """The stance-landing decision of 2026-11-06, rule (d), through the audit's own stage-config loop: a stage whose run
    block records that it resumed from an r10 T. rex hold screen run's checkpoint (stance7_r10LTSBpc_s42's
    stage1_final.zip) is never a result, so the bundle writer, which audits before it writes the manifest, refuses it;
    the same bundle without that key is written and audits clean."""
    screen_final = "sha256:1c9d87c3d0f817b048de429bb80cdc89fcd2c83d5fbafd7f444af0b5474b9ff6"
    for name, digest in (("20260718_120000", None), ("20260718_130000", screen_final)):
        run_dir = tmp_path / "logs" / "velociraptor_mongoliensis" / "anatomical" / "ppo" / name
        stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO", stage_refs=(1,))
        if digest is None:
            _save(run_dir, stage_results, stage_configs, run_id="loaded-control")
            assert audit_result_bundle(run_dir)["errors"] == []
            continue
        config_path = run_dir / "stage1" / "stage_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config.setdefault("run", {})["resume_checkpoint_sha256"] = digest
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        with pytest.raises(
            ResultBundleError, match="stage 1 config: this run is never a result: run.resume_checkpoint"
        ):
            _save(run_dir, stage_results, stage_configs, run_id="loaded-test")


def test_a_bundle_of_a_run_that_never_counts_is_never_a_result(
    tmp_path: Path, stable_provenance: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stance-landing decision of 2026-11-06: audit_result_bundle refuses a bundle whose provenance names an
    excluded commit (environments/shared/run_exclusions.py), through its own call site, not only the helper."""
    from environments.shared import run_exclusions

    run_dir = tmp_path / "logs" / "velociraptor_mongoliensis" / "anatomical" / "ppo" / "20260718_120000"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO", stage_refs=(1,))
    _save(run_dir, stage_results, stage_configs, run_id="excluded-test")
    assert audit_result_bundle(run_dir)["errors"] == []
    commit = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))["repository_commit"]
    monkeypatch.setattr(run_exclusions, "EXCLUDED_COMMITS", {commit: "a stand-in screen run"})
    errors = audit_result_bundle(run_dir)["errors"]
    assert any("this run is never a result" in error for error in errors), errors


def test_a_stage_folder_named_with_a_retired_id_is_explained(tmp_path: Path, stable_provenance: None) -> None:
    """Decision D-D82 (5): the audit of a bundle whose only folder for a stage is named with that stage's retired
    id says why the folder does not resolve, once: through the evidence check for a publishable bundle, through
    its own lookup of the stage's paths for one that is not.  Beside the live folder an old one is never named.
    On the real D-D82 entry (``stance`` renamed ``hold``): stage 1's old folder is ``01_stance``."""
    from environments.shared import stage_manifest

    note = (
        "stage 1: folder '01_stance' predates the rename of its stage id, so it does not resolve: 'stance' "
        "was renamed to 'hold' (decision D-D82); results saved under a retired stage id are not migrated"
    )
    assert stage_manifest.RETIRED_STAGE_IDS["stance"] == ("hold", "D-D82")
    run_dir = tmp_path / "run"
    _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    # The retired id in the real table leaves a bundle written under the live folder names clean.
    assert audit_result_bundle(run_dir)["errors"] == []
    # The bundle as it was written while the id was in use: its manifest lists the folder under the old name.  (A
    # manifest that does not verify is refused before any stage's paths are read, as today.)
    (run_dir / "stage1").rename(run_dir / "01_stance")
    write_artifact_manifest(run_dir, status="complete")
    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    assert report["errors"].count(note) == 1
    # Not publishable: a complete manifest without summary.json, which the evidence check never reads.
    (run_dir / "summary.json").unlink()
    write_artifact_manifest(run_dir, status="complete")
    errors = audit_result_bundle(run_dir)["errors"]
    assert "complete bundle is missing summary.json" in errors
    assert errors.count(note) == 1
    # The live folder back beside an empty old one: the stage resolves, and the old folder is not named.
    (run_dir / "01_stance").rename(run_dir / "stage1")
    (run_dir / "01_stance").mkdir()
    write_artifact_manifest(run_dir, status="complete")
    errors = audit_result_bundle(run_dir)["errors"]
    assert "complete bundle is missing summary.json" in errors
    assert not [error for error in errors if "predates the rename" in error]


def test_insufficient_evidence_is_distinct_from_a_policy_failure(tmp_path: Path, stable_provenance: None) -> None:
    run_dir = tmp_path / "incomplete-evidence"
    _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    (run_dir / "stage1" / "evaluation_selected.csv").unlink()
    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    assert report["evaluation_evidence"] == "insufficient_evidence"
    assert any("evaluation_selected.csv" in error for error in report["errors"])
