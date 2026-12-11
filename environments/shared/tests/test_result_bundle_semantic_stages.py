"""Semantic stages (recover) as first-class citizens of the result bundle.

The stage-manifest migration's final part (2026-08-23; review doc §4 item
13): a trex run that trained the recover pilot must join the run bundle —
CSV row, summary stage, checkpoint hashes, evaluation evidence — pass audit,
and stay fail-closed everywhere a bad reference could slip in.  Built on the
same helpers as ``test_result_bundle_audit.py``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from environments.shared.model_id import ModelId
from environments.shared.reporting import save_result_bundle
from environments.shared.reporting.csv_output import build_results_csv_rows, write_results_csv
from environments.shared.result_bundle import (
    ResultBundleError,
    audit_result_bundle,
    compare_summary_to_csv,
    validate_result_bundle,
)
from environments.shared.result_schema import ResultSchemaError, validate_result_summary

from .result_bundle_helpers import (
    _complete_bundle,
    _complete_bundle_inputs,
    _plant_identity,
    _snapshot_files,
)

#: The T-Rex's stages in manifest order (its bite hunt, legacy 3, left with decision D-D59).
_TYRANNOSAURUS_REX_STAGES: "tuple[int | str, ...]" = (1, "recover", 2)


def test_tyrannosaurus_rex_bundle_with_recovery_stage_is_canonical_valid(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """A recover-bearing bundle publishes its certified nodes, audits clean, and re-validates.

    The recover node is a deliverable in the v2 manifest whose none/v1 pilot verdict is
    False, so the bundle is PARTIAL (schema v4): hold and locomote are
    certified and published, recover is recorded honestly as uncertified, and
    the bundle is not ``complete`` (plan decision D4).
    """
    run_dir = tmp_path / "tyrannosaurus_rex-anatomical-run"
    paths, _, _ = _complete_bundle(
        run_dir,
        algorithm="PPO",
        backend="stable-baselines3",
        model_id=ModelId("tyrannosaurus_rex", "anatomical"),
        stage_refs=_TYRANNOSAURUS_REX_STAGES,
    )

    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    assert set(summary["stages"]) == {"1", "recover", "2"}
    assert summary["schema_version"] == 5  # re-pinned from 4: the summary names its embodiment (decision D-D33)
    assert summary["bundle_status"] == "partial"
    # The pilot's honest verdict is recorded, not laundered.
    assert summary["stages"]["recover"]["stage_passed"] is False
    assert {key: record["certified"] for key, record in summary["provenance"]["deliverables"].items()} == {
        "1": True,
        "recover": False,
        "2": True,
    }
    # The headline reward is the primary deliverable's — the locomote target.
    assert summary["provenance"]["primary_deliverable"] == "2"
    assert summary["final_avg_reward"] == summary["stages"]["2"]["final_eval_reward"]
    validate_result_summary(
        summary,
        expected_model_id=ModelId("tyrannosaurus_rex", "anatomical"),
        require_complete=False,
        require_publishable=True,
        canonical_provenance=True,
    )
    with pytest.raises(ResultSchemaError, match="complete"):
        validate_result_summary(
            summary, expected_model_id=ModelId("tyrannosaurus_rex", "anatomical"), require_complete=True
        )
    assert set(summary["provenance"]["selected_checkpoints"]) == {"1", "recover", "2"}

    with paths["collected_results_csv"].open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    # CSV rows in manifest order, the recover row keyed by its id.
    assert [row["stage"] for row in rows] == ["1", "recover", "2"]
    recovery_row = rows[1]
    assert recovery_row["stage_passed"] == "False"
    assert recovery_row["curriculum_gate_kind"] == "none/v1"
    assert compare_summary_to_csv(summary, paths["collected_results_csv"]) == []

    assert audit_result_bundle(run_dir)["status"] == "canonical-partial"
    assert validate_result_bundle(run_dir, require_complete=False, require_publishable=True)["status"] == (
        "canonical-partial"
    )
    with pytest.raises(ResultBundleError, match="result bundle is canonical-partial"):
        validate_result_bundle(run_dir, require_complete=True)


def test_tyrannosaurus_rex_bundle_with_recovery_stage_resaves_byte_identically(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "tyrannosaurus_rex-anatomical-run"
    paths, stage_results, stage_configs = _complete_bundle(
        run_dir,
        algorithm="PPO",
        backend="stable-baselines3",
        model_id=ModelId("tyrannosaurus_rex", "anatomical"),
        stage_refs=_TYRANNOSAURUS_REX_STAGES,
    )
    before = _snapshot_files(run_dir)

    second = save_result_bundle(
        stage_results,
        stage_configs,
        ModelId("tyrannosaurus_rex", "anatomical"),
        "PPO",
        42,
        run_dir,
        backend="stable-baselines3",
        backend_version="test-backend-1.0",
        parallel_envs=4,
        evaluation_episodes=3,
        evaluation_seeds=[101, 102, 103],
        plant_identity=_plant_identity(ModelId("tyrannosaurus_rex", "anatomical")),
        run_id="tyrannosaurus_rex-anatomical-stable-baselines3-ppo-test",
    )

    assert second["summary"].is_file()
    assert _snapshot_files(run_dir) == before


def test_recovery_verdict_cannot_be_laundered_into_a_pass(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """gate_kind none/v1 never passes, so stage_passed=True is a
    contradiction the bundle must refuse to publish."""
    run_dir = tmp_path / "tyrannosaurus_rex-anatomical-run"
    stage_results, stage_configs = _complete_bundle_inputs(
        run_dir,
        algorithm="PPO",
        model_id=ModelId("tyrannosaurus_rex", "anatomical"),
        stage_refs=_TYRANNOSAURUS_REX_STAGES,
    )
    recovery_result = next(result for result in stage_results if result["stage"] == "recover")
    recovery_result["gate_passed"] = True
    recovery_result["publication_gate_passed"] = True

    with pytest.raises(ResultBundleError, match="none/v1.*stage_passed=true"):
        save_result_bundle(
            stage_results,
            stage_configs,
            ModelId("tyrannosaurus_rex", "anatomical"),
            "PPO",
            42,
            run_dir,
            backend="stable-baselines3",
            backend_version="test-backend-1.0",
            parallel_envs=4,
            evaluation_episodes=3,
            evaluation_seeds=[101, 102, 103],
            plant_identity=_plant_identity(ModelId("tyrannosaurus_rex", "anatomical")),
            run_id="tyrannosaurus_rex-anatomical-laundered-recover",
        )


def test_recovery_without_its_stance_parent_is_rejected(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """Recover warm-starts from hold; a bundle recording it without the
    earlier advancing stage is incoherent (the historical contiguous-prefix
    rule, restated over the manifest)."""
    run_dir = tmp_path / "tyrannosaurus_rex-anatomical-run"
    stage_results, stage_configs = _complete_bundle_inputs(
        run_dir,
        algorithm="PPO",
        model_id=ModelId("tyrannosaurus_rex", "anatomical"),
        stage_refs=(1, "recover"),
    )
    orphaned = [result for result in stage_results if result["stage"] == "recover"]

    with pytest.raises(ResultBundleError, match="contiguous curriculum prefix"):
        save_result_bundle(
            orphaned,
            {"recover": stage_configs["recover"]},
            ModelId("tyrannosaurus_rex", "anatomical"),
            "PPO",
            42,
            run_dir,
            backend="stable-baselines3",
            backend_version="test-backend-1.0",
            parallel_envs=4,
            evaluation_seeds=[101],
            plant_identity=_plant_identity(ModelId("tyrannosaurus_rex", "anatomical")),
        )


def test_partial_stance_plus_recovery_bundle_publishes_the_certified_stance(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """The pilot's recorded False verdict must not read as a FAILED
    curriculum: the certified hold publishes and the bundle is partial."""
    run_dir = tmp_path / "tyrannosaurus_rex-anatomical-run"
    stage_results, stage_configs = _complete_bundle_inputs(
        run_dir,
        algorithm="PPO",
        model_id=ModelId("tyrannosaurus_rex", "anatomical"),
        stage_refs=(1, "recover"),
    )

    paths = save_result_bundle(
        stage_results,
        stage_configs,
        ModelId("tyrannosaurus_rex", "anatomical"),
        "PPO",
        42,
        run_dir,
        backend="stable-baselines3",
        backend_version="test-backend-1.0",
        parallel_envs=4,
        evaluation_episodes=3,
        evaluation_seeds=[101, 102, 103],
        plant_identity=_plant_identity(ModelId("tyrannosaurus_rex", "anatomical")),
        run_id="tyrannosaurus_rex-anatomical-partial-with-recover",
    )

    assert paths["summary"].is_file()
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    assert summary["bundle_status"] == "partial"
    assert summary["provenance"]["primary_deliverable"] == "1"
    assert {key: record["certified"] for key, record in summary["provenance"]["deliverables"].items()} == {
        "1": True,
        "recover": False,
    }
    assert json.loads(paths["artifact_manifest"].read_text(encoding="utf-8"))["status"] == "partial"
    with paths["collected_results_csv"].open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    assert [row["stage"] for row in rows] == ["1", "recover"]
    assert audit_result_bundle(run_dir)["status"] == "canonical-partial"


def test_a_stage_reference_outside_the_manifest_fails_closed(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "tyrannosaurus_rex-anatomical-run"
    stage_results, stage_configs = _complete_bundle_inputs(
        run_dir,
        algorithm="PPO",
        model_id=ModelId("tyrannosaurus_rex", "anatomical"),
        stage_refs=(1,),
    )
    stage_results[0]["stage"] = "warp"

    with pytest.raises(ResultBundleError, match="manifest declares"):
        save_result_bundle(
            stage_results,
            stage_configs,
            ModelId("tyrannosaurus_rex", "anatomical"),
            "PPO",
            42,
            run_dir,
            backend="stable-baselines3",
            backend_version="test-backend-1.0",
            parallel_envs=4,
            evaluation_seeds=[101],
            plant_identity=_plant_identity(ModelId("tyrannosaurus_rex", "anatomical")),
        )


def test_recovery_collected_results_row_round_trips(tmp_path: Path) -> None:
    """A semantic-stage CSV row is writable and re-readable as itself."""
    stage_results, stage_configs = _complete_bundle_inputs(
        tmp_path / "inputs",
        algorithm="PPO",
        model_id=ModelId("tyrannosaurus_rex", "anatomical"),
        stage_refs=(1, "recover"),
    )
    rows = build_results_csv_rows(
        stage_results,
        stage_configs,
        ModelId("tyrannosaurus_rex", "anatomical"),
        "PPO",
        42,
        backend="stable-baselines3",
        run_id="round-trip",
    )
    assert [row["stage"] for row in rows] == [1, "recover"]
    assert rows[1]["curriculum_gate_kind"] == "none/v1"

    csv_path = write_results_csv(rows, tmp_path / "collected_results.csv")
    with csv_path.open(newline="", encoding="utf-8") as source:
        reread = list(csv.DictReader(source))
    assert [row["stage"] for row in reread] == ["1", "recover"]
    assert ModelId.from_record(reread[1]) == ModelId("tyrannosaurus_rex", "anatomical")
    assert reread[1]["schema_version"] == "5"  # re-pinned from 4 (decision D-D33)


def test_audit_cross_checks_enforce_mixed_semantic_and_numeric_stage_keys(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """Regression (B6): renaming deliverables['1'] to 'hold' must not bypass hyperparameters/seeds/provisional checks."""
    from environments.shared.result_bundle import audit_result_bundle, write_artifact_manifest

    run_dir = tmp_path / "mixed-keys-run"
    stage_results, stage_configs = _complete_bundle_inputs(
        run_dir,
        algorithm="PPO",
        model_id=ModelId("tyrannosaurus_rex", "anatomical"),
        stage_refs=(1,),
    )
    # Record a run.hyperparameters_sha256 in stage1/stage_config.json before saving the bundle.
    cfg_path = run_dir / "stage1" / "stage_config.json"
    cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_data.setdefault("run", {})["hyperparameters_sha256"] = "sha256:" + "a" * 64
    cfg_path.write_text(json.dumps(cfg_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    paths = save_result_bundle(
        stage_results,
        stage_configs,
        ModelId("tyrannosaurus_rex", "anatomical"),
        "PPO",
        42,
        run_dir,
        backend="stable-baselines3",
        backend_version="test-backend-1.0",
        parallel_envs=4,
        evaluation_episodes=3,
        evaluation_seeds=[101, 102, 103],
        plant_identity=_plant_identity(ModelId("tyrannosaurus_rex", "anatomical")),
        run_id="mixed-keys",
    )
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    provenance = json.loads(paths["provenance"].read_text(encoding="utf-8"))
    # Rewrite deliverables under semantic key "hold" while summary/selected_checkpoints keep "1", and tamper hyperparams.
    entry = provenance["deliverables"].pop("1")
    entry["hyperparameters_sha256"] = "sha256:" + "0" * 64
    provenance["deliverables"]["hold"] = entry
    provenance["primary_deliverable"] = "hold"
    paths["provenance"].write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_artifact_manifest(run_dir, status=summary["bundle_status"])

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    assert any("hyperparameters_sha256" in err for err in report["errors"]), report["errors"]
