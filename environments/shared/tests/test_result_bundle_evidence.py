"""Tests for environments.shared.result_bundle.evidence."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from environments.shared.model_id import ModelId
from environments.shared.reporting import save_evaluation_episodes, save_result_bundle
from environments.shared.reporting.stance_report import STANCE_PANEL_FIELDNAMES
from environments.shared.result_bundle import (
    ResultBundleError,
    audit_result_bundle,
    compare_summary_to_csv,
    initialize_result_bundle,
    sha256_file,
    validate_evaluation_evidence,
    validate_result_bundle,
    write_artifact_manifest,
    write_gate_verdict,
)
from environments.shared.result_bundle.evidence import _evaluation_evidence_aggregates

from .result_bundle_helpers import (
    _ANCESTOR_TASK_SHA256,
    _complete_bundle,
    _complete_bundle_inputs,
    _plant_identity,
    _rewrite_csv_cell,
    _rewrite_csv_column,
    _set_evaluation_task,
)

VELOCIRAPTOR_MONGOLIENSIS = ModelId("velociraptor_mongoliensis", "anatomical")


def test_save_evaluation_episodes_preserves_per_episode_evidence(tmp_path: Path) -> None:
    path = save_evaluation_episodes(
        tmp_path / "stage1",
        rewards=[10.5, 20.5],
        lengths=[100, 200],
        forward_velocities=[0.1, 0.2],
        distances=[1.0, 2.0],
        successes=[False, True],
        evaluation_seed=123,
        checkpoint_label="selected",
        task_sha256=_ANCESTOR_TASK_SHA256,
    )

    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    assert rows == [
        {
            "episode": "1",
            "evaluation_seed": "123",
            "checkpoint": "selected",
            "task_sha256": _ANCESTOR_TASK_SHA256,
            "reward": "10.5",
            "length": "100",
            "mean_forward_velocity": "0.1",
            "distance_traveled": "1.0",
            "task_success": "False",
        },
        {
            "episode": "2",
            "evaluation_seed": "123",
            "checkpoint": "selected",
            "task_sha256": _ANCESTOR_TASK_SHA256,
            "reward": "20.5",
            "length": "200",
            "mean_forward_velocity": "0.2",
            "distance_traveled": "2.0",
            "task_success": "True",
        },
    ]


def test_evaluation_evidence_allows_signed_velocity_but_rejects_negative_path_lengths(tmp_path: Path) -> None:
    def save(distance: float) -> Path:
        return save_evaluation_episodes(
            tmp_path,
            rewards=[-1.0, 0.0],
            lengths=[100, 100],
            forward_velocities=[-0.5, 0.0],
            distances=[distance, 0.0],
            successes=[],
            evaluation_seed=123,
            checkpoint_label="selected",
            task_sha256=_ANCESTOR_TASK_SHA256,
        )

    with pytest.raises(ValueError, match="non-negative XY path length"):
        save(-0.5)

    path = save(0.5)

    def read() -> dict[str, Any]:
        return _evaluation_evidence_aggregates(
            path, checkpoint_label="selected", expected_episodes=2, evaluation_seeds=[123], stage=1
        )

    metrics = read()
    assert metrics["forward_vel"] == -0.25 and metrics["distance"] == 0.25
    _rewrite_csv_cell(path, field="distance_traveled", value="-0.5")
    with pytest.raises(ResultBundleError, match="non-negative XY path length"):
        read()


def test_save_evaluation_episodes_records_the_evaluated_checkpoint_hash(tmp_path: Path) -> None:
    checkpoint = tmp_path / "best_model.zip"
    checkpoint.write_bytes(b"policy weights")
    path = save_evaluation_episodes(
        tmp_path / "stage1",
        rewards=[1.0, 2.0],
        lengths=[10, 20],
        forward_velocities=[0.1, 0.2],
        distances=[1.0, 2.0],
        successes=[True, False],
        evaluation_seed=1,
        checkpoint_label="selected",
        task_sha256=_ANCESTOR_TASK_SHA256,
        checkpoint_path=checkpoint,
    )

    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    assert [row["checkpoint_sha256"] for row in rows] == [sha256_file(checkpoint)] * 2

    with pytest.raises(ValueError, match="does not exist"):
        save_evaluation_episodes(
            tmp_path / "stage1",
            rewards=[1.0],
            lengths=[10],
            forward_velocities=[0.1],
            distances=[1.0],
            successes=[True],
            evaluation_seed=1,
            checkpoint_label="selected",
            task_sha256=_ANCESTOR_TASK_SHA256,
            checkpoint_path=tmp_path / "missing.zip",
        )


def test_legacy_success_header_is_refused(tmp_path: Path, stable_provenance: None) -> None:
    run_dir = tmp_path / "run"
    _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    evidence_path = run_dir / "stage1" / "evaluation_selected.csv"
    header, rest = evidence_path.read_text(encoding="utf-8").split("\n", 1)
    assert "task_success" in header
    evidence_path.write_text(header.replace("task_success", "success") + "\n" + rest, encoding="utf-8")
    write_artifact_manifest(run_dir, status="complete")

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    assert any("retired success column" in error for error in report["errors"])


def test_save_evaluation_episodes_writes_no_success_column_without_success_flags(tmp_path: Path) -> None:
    """A model with no success keys records no flag (decision D-D59's amendment): no column of False."""
    path = save_evaluation_episodes(
        tmp_path / "stage1",
        rewards=[10.5, 20.5],
        lengths=[100, 200],
        forward_velocities=[0.1, 0.2],
        distances=[1.0, 2.0],
        successes=[],
        evaluation_seed=123,
        checkpoint_label="selected",
        task_sha256=_ANCESTOR_TASK_SHA256,
    )

    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        rows = list(reader)
    assert reader.fieldnames == [
        "episode",
        "evaluation_seed",
        "checkpoint",
        "reward",
        "length",
        "mean_forward_velocity",
        "distance_traveled",
        "task_sha256",
    ]
    assert [row["reward"] for row in rows] == ["10.5", "20.5"]
    with pytest.raises(ValueError, match="equal lengths"):
        save_evaluation_episodes(
            tmp_path / "stage1",
            rewards=[10.5, 20.5],
            lengths=[100, 200],
            forward_velocities=[0.1, 0.2],
            distances=[1.0, 2.0],
            successes=[True],
            evaluation_seed=123,
            checkpoint_label="selected",
            task_sha256=_ANCESTOR_TASK_SHA256,
        )


def _bundle_without_success_keys(run_dir: Path) -> None:
    """A complete bundle as a model with no success keys writes it: no rate recorded, no task_success column."""
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    for result in stage_results:
        del result["mean_success_rate"]
        result["best_model_success_rate"] = ""
    for evidence in sorted(run_dir.glob("*/evaluation_*.csv")):
        _rewrite_csv_column(evidence, field="task_success", value=None)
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
        run_id="velociraptor_mongoliensis-anatomical-stable-baselines3-ppo-test",
    )


def test_a_model_without_success_keys_publishes_null_success_rates(tmp_path: Path, stable_provenance: None) -> None:
    run_dir = tmp_path / "run"
    _bundle_without_success_keys(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    for stage in summary["stages"].values():
        assert stage["mean_success_rate"] is None and stage["selected_model_success_rate"] is None
    with (run_dir / "collected_results.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    assert rows and all(row["mean_success_rate"] == row["selected_model_success_rate"] == "" for row in rows)
    assert not {"success_count", "n_success_episodes"} & set(rows[0])

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-valid", report["errors"]
    assert not report["errors"]


def test_a_success_rate_without_its_evidence_column_is_refused(tmp_path: Path, stable_provenance: None) -> None:
    """The summary's rate and the evidence's task_success column come together or not at all."""
    run_dir = tmp_path / "run"
    _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    _rewrite_csv_column(run_dir / "stage1" / "evaluation_selected.csv", field="task_success", value=None)
    write_artifact_manifest(run_dir, status="complete")

    report = audit_result_bundle(run_dir)
    assert any("has no task_success column to derive it from" in error for error in report["errors"]), report


def test_a_task_success_column_without_a_summary_rate_is_refused(tmp_path: Path, stable_provenance: None) -> None:
    run_dir = tmp_path / "run"
    _bundle_without_success_keys(run_dir)
    for evidence in sorted(run_dir.glob("*/evaluation_selected.csv")):
        with evidence.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            rows, fieldnames = list(reader), [*(reader.fieldnames or []), "task_success"]
        for row in rows:
            row["task_success"] = "False"
        with evidence.open("w", newline="", encoding="utf-8") as destination:
            writer = csv.DictWriter(destination, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    write_artifact_manifest(run_dir, status="complete")

    report = audit_result_bundle(run_dir)
    assert any(
        "summary is missing selected evaluation aggregate selected_model_success_rate" in error
        for error in report["errors"]
    ), report


def test_save_evaluation_episodes_rejects_incomplete_rows(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="equal lengths"):
        save_evaluation_episodes(
            tmp_path,
            rewards=[1.0, 2.0],
            lengths=[100],
            forward_velocities=[0.1, 0.2],
            distances=[1.0, 2.0],
            successes=[True, False],
            evaluation_seed=1,
            checkpoint_label="selected",
            task_sha256=_ANCESTOR_TASK_SHA256,
        )


def test_save_evaluation_episodes_rejects_boolean_seed(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="non-negative integer"):
        save_evaluation_episodes(
            tmp_path,
            rewards=[1.0],
            lengths=[100],
            forward_velocities=[0.1],
            distances=[1.0],
            successes=[True],
            evaluation_seed=True,
            checkpoint_label="selected",
            task_sha256=_ANCESTOR_TASK_SHA256,
        )


@pytest.mark.parametrize("invalid_number", ["nan", "inf", "-inf"])
def test_nonfinite_csv_metric_is_classified_as_canonical_conflict(
    tmp_path: Path,
    stable_provenance: None,
    invalid_number: str,
) -> None:
    run_dir = tmp_path / invalid_number.replace("-", "negative-")
    paths, _, _ = _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    _rewrite_csv_cell(
        paths["collected_results_csv"],
        field="last_mean_reward",
        value=invalid_number,
    )
    write_artifact_manifest(run_dir, status="complete")

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    assert report["errors"]
    with pytest.raises(ResultBundleError):
        validate_result_bundle(run_dir)


def test_malformed_csv_seed_is_reported_instead_of_escaping_audit(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "run"
    paths, _, _ = _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    _rewrite_csv_cell(
        paths["collected_results_csv"],
        field="seed",
        value="not-an-integer",
    )
    write_artifact_manifest(run_dir, status="complete")

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    assert report["errors"]
    with pytest.raises(ResultBundleError):
        validate_result_bundle(run_dir)


def test_summary_csv_contradiction_is_detected(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "run"
    paths, _, _ = _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    csv_path = paths["collected_results_csv"]
    with csv_path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        rows = list(reader)
        csv_fields = list(reader.fieldnames or [])
    rows[0]["last_mean_reward"] = "9999"
    with csv_path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(rows)

    problems = compare_summary_to_csv(summary, csv_path)
    assert any("final_eval_reward/last_mean_reward differs" in problem for problem in problems)


def test_complete_bundle_requires_selected_evaluation_evidence(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "run"
    paths, _, _ = _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    evidence_path = run_dir / "stage2" / "evaluation_selected.csv"
    evidence_path.unlink()
    manifest = json.loads(paths["artifact_manifest"].read_text(encoding="utf-8"))
    manifest["files"] = [entry for entry in manifest["files"] if entry["path"] != "stage2/evaluation_selected.csv"]
    paths["artifact_manifest"].write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    assert audit_result_bundle(run_dir)["status"] == "canonical-conflict"


@pytest.mark.parametrize(("field", "value"), [("evaluation_seed", "999"), ("episode", "2")])
def test_selected_evaluation_evidence_identity_is_validated(
    tmp_path: Path,
    stable_provenance: None,
    field: str,
    value: str,
) -> None:
    run_dir = tmp_path / field
    _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    evidence_path = run_dir / "stage1" / "evaluation_selected.csv"
    _rewrite_csv_cell(evidence_path, field=field, value=value)
    write_artifact_manifest(run_dir, status="complete")

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    assert report["errors"]


def test_selected_evaluation_aggregate_must_match_summary_and_csv(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "run"
    paths, _, _ = _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    summary["stages"]["1"]["selected_model_reward"] = 999.0
    paths["summary"].write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _rewrite_csv_cell(
        paths["collected_results_csv"],
        field="selected_model_mean_reward",
        value="999.0",
    )
    write_artifact_manifest(run_dir, status="complete")

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    assert any("evaluation aggregate" in error for error in report["errors"])


def test_publication_gate_is_recomputed_from_frozen_thresholds(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    config_path = run_dir / "stage1" / "stage_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["curriculum_kwargs"]["min_avg_reward"] = 100.0
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(ResultBundleError, match=r"publication gate fails min_avg_reward"):
        save_result_bundle(
            stage_results,
            stage_configs,
            ModelId("velociraptor_mongoliensis", "anatomical"),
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


_STANCE_HORIZON = 1000


def _make_stance_gated(run_dir: Path, stage: int = 1) -> None:
    """Declare hold_quality/v1 on a stage of an otherwise complete bundle."""
    config_path = run_dir / f"stage{stage}" / "stage_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["curriculum_kwargs"] = {
        "gate_kind": "hold_quality/v1",
        "gate_schema_version": 1,
        "min_full_horizon_fraction": 0.95,
        "max_unsupported_duty": 0.02,
        "max_unsupported_duty_ucb": 0.02,
        "min_eval_episodes": 40,
        "settle_steps": 200,
    }
    config["env_kwargs"] = {**config.get("env_kwargs", {}), "max_episode_steps": _STANCE_HORIZON}
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_stance_panel(run_dir: Path, rows: list[dict[str, Any]], stage: int = 1) -> Path:
    path = run_dir / f"stage{stage}" / "hold_panel_selected.csv"
    models = path.parent / "models"
    stamps = {
        "checkpoint_sha256": sha256_file(models / "best_model.pkl"),
        "normalization_sha256": sha256_file(models / "best_model_vecnorm.pkl"),
        "task_sha256": _ANCESTOR_TASK_SHA256,
    }
    rows = [{**stamps, **row} for row in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(STANCE_PANEL_FIELDNAMES))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _stance_panel_rows(
    *,
    episodes: int = 40,
    duty: float = 0.0,
    full_horizon: int | None = None,
    reward: float = 2400.0,
) -> list[dict[str, Any]]:
    reached = episodes if full_horizon is None else full_horizon
    rows = []
    for index in range(episodes):
        is_full = index < reached
        rows.append(
            {
                "episode": index,
                "panel_seed": 3042 + index,
                "length": _STANCE_HORIZON if is_full else 300,
                "reward": reward if is_full else 600.0,
                "terminated": not is_full,
                "reached_horizon": is_full,
                "unsupported_duty": duty,
                "bilateral_support_duty": 1.0 - duty,
                "single_support_duty": 0.0,
            }
        )
    return rows


def _save_bundle(
    run_dir: Path, stage_results: Any, stage_configs: Any, model_id: ModelId = VELOCIRAPTOR_MONGOLIENSIS
) -> Any:
    return save_result_bundle(
        stage_results,
        stage_configs,
        model_id,
        "PPO",
        42,
        run_dir,
        backend="stable-baselines3",
        backend_version="2.7.0",
        parallel_envs=4,
        evaluation_episodes=3,
        evaluation_seeds=[101, 102, 103],
        plant_identity=_plant_identity(model_id),
    )


def test_stance_gated_stage_refuses_publication_without_duty_evidence(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """A gate whose criteria nothing measured must not be half-checked.

    hold_quality/v1 carries min_avg_reward only as a RAIL, set below the
    zero-action statue. `evaluation_selected.csv` records reward and length
    but no unsupported duty, so evaluating the legacy thresholds would certify
    the stage on the rail alone -- reintroducing exactly the "a statue clears
    this gate" failure the hold gate was built to remove.
    """
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_gated(run_dir)

    with pytest.raises(ResultBundleError, match=r"hold_panel_selected\.csv is missing"):
        _save_bundle(run_dir, stage_results, stage_configs)


def test_stance_gated_stage_publishes_when_the_panel_evidence_clears_the_gate(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """The milestone must actually be reachable.

    Before the panel evidence existed this refused unconditionally, so a run
    that genuinely cleared the hold gate trained all three stages and then
    failed at bundle finalisation -- observed on run 20260803_012355, whose
    collected_results.csv and artifact_manifest.json stop at stage 2 while
    stage 3's own artifacts were written in full.
    """
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_gated(run_dir)
    _write_stance_panel(run_dir, _stance_panel_rows(duty=0.0))

    paths = _save_bundle(run_dir, stage_results, stage_configs)
    assert paths["summary"].is_file()
    assert (run_dir / "collected_results.csv").is_file()


def test_stance_panel_rows_are_bound_to_the_certification_panel_role(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """Decision D-B17: row i of the panel must have run on ``seed_roles.certification_panel + i``.

    The panel that certifies is the registered 3042-3081 block; a row rolled
    on any other seed is a different draw, and a lucky one is exactly what
    the binding exists to keep out of the published pass.
    """
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_gated(run_dir)
    rows = _stance_panel_rows(duty=0.0)
    rows[0]["panel_seed"] = 3043
    _write_stance_panel(run_dir, rows)

    with pytest.raises(
        ResultBundleError,
        match=r"hold panel row 0 for stage 1 ran on panel_seed 3043, not the certification_panel seed 3042",
    ):
        _save_bundle(run_dir, stage_results, stage_configs)


def test_the_certification_panel_role_must_name_the_registered_block(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """The per-row binding checks the panel against the ROLE, so the role itself is pinned to the registered
    block (``PUBLICATION_SEED_START``): a self-consistent panel rolled on 5000..5039 under a role of 5000 is
    the lucky re-draw the binding exists to keep out, and is refused."""
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_gated(run_dir)
    rows = _stance_panel_rows(duty=0.0)
    for index, row in enumerate(rows):
        row["panel_seed"] = 5000 + index
    _write_stance_panel(run_dir, rows)

    with pytest.raises(
        ResultBundleError,
        match=r"certification_panel seed role must be the registered panel block start 3042, not 5000",
    ):
        save_result_bundle(
            stage_results,
            stage_configs,
            ModelId("velociraptor_mongoliensis", "anatomical"),
            "PPO",
            42,
            run_dir,
            backend="stable-baselines3",
            backend_version="2.7.0",
            parallel_envs=4,
            evaluation_episodes=3,
            evaluation_seeds=[101, 102],
            plant_identity=_plant_identity(),
            seed_roles={
                "training": 42,
                "checkpoint_selection_evaluation": 101,
                "publication_evaluation": 102,
                "certification_panel": 5000,
            },
        )
    assert not (run_dir / "summary.json").exists()


def test_a_stance_pass_without_the_certification_panel_role_is_refused(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """A recorded hold PASS binds its panel to the role, so a provenance without the role cannot publish
    it (D-B17, fail closed): pre-Phase-B stance bundles are republished with the role, never re-read."""
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_gated(run_dir)
    _write_stance_panel(run_dir, _stance_panel_rows(duty=0.0))
    paths = _save_bundle(run_dir, stage_results, stage_configs)
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    provenance = json.loads(paths["provenance"].read_text(encoding="utf-8"))
    assert provenance["seed_roles"]["certification_panel"] == 3042
    validate_evaluation_evidence(run_dir, summary, provenance)

    del provenance["seed_roles"]["certification_panel"]
    with pytest.raises(
        ResultBundleError, match=r"provenance seed_roles must declare certification_panel for a hold_quality/v1 pass"
    ):
        validate_evaluation_evidence(run_dir, summary, provenance)


def test_stance_gated_stage_fails_on_the_real_duty_breach(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """Run 20260802_203215's actual panel: full horizon 1.0000, duty 0.2120.

    That run recorded publication_gate_passed = True beside a stance report
    reading GATE: FAIL at 10.6x the duty ceiling. Re-derived from per-episode
    evidence, the bundle must refuse it.
    """
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_gated(run_dir)
    _write_stance_panel(run_dir, _stance_panel_rows(duty=0.2120, reward=2295.5))

    with pytest.raises(ResultBundleError, match=r"publication gate fails hold_quality/v1"):
        _save_bundle(run_dir, stage_results, stage_configs)


def test_stance_gated_stage_fails_on_the_real_survival_breach(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """Run 20260803_012355's actual panel: duty 0.0000 but only 26 of 40 full.

    The two runs failed on opposite criteria, so both directions need pinning:
    a perfect duty score must not rescue a panel that mostly fell over.
    """
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_gated(run_dir)
    _write_stance_panel(run_dir, _stance_panel_rows(duty=0.0, full_horizon=26, reward=2319.7))

    with pytest.raises(ResultBundleError, match=r"publication gate fails hold_quality/v1"):
        _save_bundle(run_dir, stage_results, stage_configs)


def test_an_unmeasured_duty_cell_is_not_read_as_a_perfect_score(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """Empty must mean "unmeasured", never 0.0.

    Zero duty is the statue's score and the best attainable one, so coercing a
    blank cell to 0.0 would turn missing evidence into a perfect result — the
    fail-open shape this whole gate exists to refuse.
    """
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_gated(run_dir)
    rows = _stance_panel_rows(duty=0.0)
    for row in rows:
        row["unsupported_duty"] = ""
    _write_stance_panel(run_dir, rows)

    with pytest.raises(ResultBundleError, match=r"publication gate fails hold_quality/v1"):
        _save_bundle(run_dir, stage_results, stage_configs)


def test_a_missing_horizon_refuses_rather_than_assuming_one(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """Guessing the horizon is a fail-open with a very quiet failure mode.

    The horizon decides which episodes count as survivals. Defaulting it to
    1000 against a stage whose real horizon is 2000 certifies every episode
    that fell at step 1500 as having reached the horizon. Measured on this
    function while the default was in place: 40 such episodes passed the gate.
    """
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_gated(run_dir)
    config_path = run_dir / "stage1" / "stage_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["env_kwargs"].pop("max_episode_steps")
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_stance_panel(run_dir, _stance_panel_rows(duty=0.0))

    with pytest.raises(ResultBundleError, match=r"records no max_episode_steps"):
        _save_bundle(run_dir, stage_results, stage_configs)


def test_a_reached_horizon_column_that_contradicts_its_length_is_rejected(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """The auditor scores from `length`; the column must not say otherwise.

    A disagreeing column would mislead a human reading the evidence file
    while the verdict came from a different column of the same row.
    """
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_gated(run_dir)
    rows = _stance_panel_rows(duty=0.0)
    rows[3]["length"] = 300
    _write_stance_panel(run_dir, rows)

    with pytest.raises(ResultBundleError, match=r"claims reached_horizon=True but its length 300"):
        _save_bundle(run_dir, stage_results, stage_configs)


@pytest.mark.parametrize("claimed", [True, False])
def test_terminal_step_falls_do_not_certify_a_hold(tmp_path: Path, stable_provenance: None, claimed: bool) -> None:
    run_dir = tmp_path / "run"
    results, configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_gated(run_dir)
    rows = _stance_panel_rows()
    for row in rows:
        row.update(terminated=True, reached_horizon=claimed)
    _write_stance_panel(run_dir, rows)
    error = "claims reached_horizon=True" if claimed else "publication gate fails hold_quality/v1"
    with pytest.raises(ResultBundleError, match=error):
        _save_bundle(run_dir, results, configs)


def test_a_partial_termination_column_cannot_be_ignored(tmp_path: Path, stable_provenance: None) -> None:
    run_dir = tmp_path / "run"
    results, configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_gated(run_dir)
    path = _write_stance_panel(run_dir, _stance_panel_rows())
    _rewrite_csv_cell(path, field="terminated", value="")
    with pytest.raises(ResultBundleError, match="hold panel episode 1 is missing terminated"):
        _save_bundle(run_dir, results, configs)
    _rewrite_csv_column(path, field="terminated", value=None)
    with pytest.raises(ResultBundleError, match="hold panel episode 1 is missing terminated"):
        _save_bundle(run_dir, results, configs)


@pytest.mark.parametrize("field", ["checkpoint_sha256", "normalization_sha256", "task_sha256"])
@pytest.mark.parametrize("absent", [False, True])
def test_v1_hold_panel_must_identify_selected_pair_and_task(
    tmp_path: Path, stable_provenance: None, field: str, absent: bool
) -> None:
    run_dir = tmp_path / "run"
    results, configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_gated(run_dir)
    path = _write_stance_panel(run_dir, _stance_panel_rows())
    if absent:
        _rewrite_csv_column(path, field=field, value=None)
    else:
        _rewrite_csv_cell(path, field=field, value="sha256:" + "0" * 64)
    with pytest.raises(ResultBundleError, match="hold_quality/v1 panel evidence episode 1"):
        _save_bundle(run_dir, results, configs)


def test_v1_hold_panel_cannot_claim_an_overlong_episode(tmp_path: Path, stable_provenance: None) -> None:
    run_dir = tmp_path / "run"
    results, configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_gated(run_dir)
    rows = _stance_panel_rows()
    rows[-1].update(length=_STANCE_HORIZON + 1, reached_horizon=False)
    _write_stance_panel(run_dir, rows)
    with pytest.raises(ResultBundleError, match="hold panel episode 40 has invalid length"):
        _save_bundle(run_dir, results, configs)


def test_the_recorded_verdict_is_re_derived_not_trusted(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """A stored `passed: true` must not be able to certify a failing panel.

    The point of an evidence file is that the published claim is reproducible
    from the episodes behind it. Run 20260802_203215 is the counterexample:
    a recorded pass beside measurements that refute it.
    """
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_gated(run_dir)
    _write_stance_panel(run_dir, _stance_panel_rows(duty=0.2120))
    (run_dir / "stage1" / "hold_gate_report.json").write_text(
        json.dumps({"gate_kind": "hold_quality/v1", "passed": True, "failures": []}),
        encoding="utf-8",
    )

    with pytest.raises(ResultBundleError, match=r"publication gate fails hold_quality/v1"):
        _save_bundle(run_dir, stage_results, stage_configs)


def test_a_checkpoint_rewritten_after_evaluation_cannot_be_published(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """The certified hash must be the checkpoint that produced the certified numbers.

    The bundle hashes the selected checkpoint at save time, hours after the
    evidence was generated; a write landing in between used to yield a
    canonical-valid bundle whose hash-certified checkpoint never produced its
    metrics (arbitrary bytes in best_model passed audit).
    """
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    (run_dir / "stage2" / "models" / "best_model.pkl").write_bytes(b"arbitrary bytes written after evaluation")

    with pytest.raises(
        ResultBundleError,
        match=r"stage 2 selected evaluation evidence was produced by checkpoint sha256:[0-9a-f]{64}, "
        r"not the certified selected checkpoint",
    ):
        _save_bundle(run_dir, stage_results, stage_configs)
    assert not (run_dir / "artifact_manifest.json").exists()


@pytest.mark.parametrize(
    ("recorded_hash", "expected_error"),
    [
        ("sha256:" + "f" * 64, "not the certified selected checkpoint"),
        ("not-a-digest", "records a malformed checkpoint_sha256"),
    ],
)
def test_selected_evidence_checkpoint_hash_is_bound_at_audit(
    tmp_path: Path,
    stable_provenance: None,
    recorded_hash: str,
    expected_error: str,
) -> None:
    run_dir = tmp_path / "run"
    _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    _rewrite_csv_column(run_dir / "stage1" / "evaluation_selected.csv", field="checkpoint_sha256", value=recorded_hash)
    write_artifact_manifest(run_dir, status="complete")

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    assert any(expected_error in error for error in report["errors"])


@pytest.mark.parametrize("label", ["selected", "final"])
@pytest.mark.parametrize("field", ["checkpoint_sha256", "normalization_sha256", "task_sha256"])
def test_unbound_sb3_evidence_is_refused(tmp_path, stable_provenance, label, field):
    run_dir = tmp_path / "run"
    _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    _rewrite_csv_column(run_dir / "stage1" / f"evaluation_{label}.csv", field=field, value=None)
    write_artifact_manifest(run_dir, status="complete")

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    message = f"stage 1 {label} evaluation evidence records no {field}"
    assert any(message in error for error in report["errors"])
    with pytest.raises(ResultBundleError, match=message):
        validate_result_bundle(run_dir)


@pytest.mark.parametrize("structured", [False, True], ids=["standalone", "structured"])
@pytest.mark.parametrize("field", ["checkpoint_sha256", "normalization_sha256"])
def test_wrong_final_pair_is_refused_before_publication_and_after_resealing(
    tmp_path: Path, stable_provenance: None, structured: bool, field: str
) -> None:
    from environments.shared.run_layout import StageLayout

    run_dir = tmp_path / "run"
    if structured:
        results, configs, gate = _structured_hold_inputs(run_dir)
        _record_judgement(run_dir, results[0], gate)
    else:
        results, configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    panel = StageLayout(Path(results[0]["model_path"]).parent.parent).evaluation / "evaluation_final.csv"
    actual = panel.read_bytes()
    # The selected pair exists and is correctly sealed. It cannot stand in for the terminal pair.
    substituted = sha256_file(results[0]["model_path" if field == "checkpoint_sha256" else "vecnorm_path"])
    error = (
        "not the certified final checkpoint" if field == "checkpoint_sha256" else "not the certified final statistics"
    )
    _rewrite_csv_column(panel, field=field, value=substituted)
    with pytest.raises(ResultBundleError, match=error):
        _save_bundle(run_dir, results, configs)
    assert not list(run_dir.rglob("artifact_manifest.json"))

    panel.write_bytes(actual)
    _save_bundle(run_dir, results, configs)
    _rewrite_csv_column(panel, field=field, value=substituted)
    write_artifact_manifest(run_dir, status="complete")
    report = audit_result_bundle(run_dir, verify_hashes=True)
    assert report["status"] == "canonical-conflict"
    assert any(error in message for message in report["errors"])


@pytest.mark.parametrize("filename", ["stage1_final.zip", "stage1_final_vecnorm.pkl"])
def test_a_missing_terminal_artifact_cannot_be_published(
    tmp_path: Path, stable_provenance: None, filename: str
) -> None:
    run_dir = tmp_path / "run"
    results, configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    (run_dir / "stage1" / "models" / filename).unlink()
    with pytest.raises(ResultBundleError, match=filename):
        _save_bundle(run_dir, results, configs)


def test_final_evidence_is_checked_even_when_final_wins_the_handoff(tmp_path: Path, stable_provenance: None) -> None:
    run_dir = tmp_path / "run"
    results, configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    stage = run_dir / "stage1"
    for key, field, filename in (
        ("model_path", "checkpoint_sha256", "stage1_final.zip"),
        ("vecnorm_path", "normalization_sha256", "stage1_final_vecnorm.pkl"),
    ):
        path = stage / "models" / filename
        results[0][key] = str(path)
        _rewrite_csv_column(stage / "evaluation_selected.csv", field=field, value=sha256_file(path))
    _rewrite_csv_column(stage / "evaluation_final.csv", field="checkpoint_sha256", value="sha256:" + "f" * 64)
    with pytest.raises(ResultBundleError, match="not the certified final checkpoint"):
        _save_bundle(run_dir, results, configs)


@pytest.mark.parametrize("missing", ["record", "model_hash", "normalization_hash"])
def test_missing_selected_identity_never_disables_binding(
    tmp_path: Path, stable_provenance: None, missing: str
) -> None:
    run_dir = tmp_path / "run"
    paths, _, _ = _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    selected = summary["provenance"]["selected_checkpoints"]
    if missing == "record":
        del selected["1"]
    else:
        del selected["1"][missing]
    with pytest.raises(ResultBundleError, match="stage 1 provenance has no valid selected"):
        validate_evaluation_evidence(run_dir, summary, summary["provenance"])


@pytest.mark.parametrize("label", ["selected", "final"])
def test_evaluation_requires_every_row_to_identify_the_stage_task(
    tmp_path: Path, stable_provenance: None, label: str
) -> None:
    run_dir = tmp_path / "run"
    results, configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    panel = run_dir / "stage1" / f"evaluation_{label}.csv"
    actual = panel.read_bytes()
    wrong = "sha256:" + "e" * 64
    _rewrite_csv_cell(panel, field="task_sha256", value=wrong)
    with pytest.raises(ResultBundleError, match="mixes task hashes"):
        _save_bundle(run_dir, results, configs)
    _rewrite_csv_column(panel, field="task_sha256", value=wrong)
    with pytest.raises(ResultBundleError, match="not the task the stage ran"):
        _save_bundle(run_dir, results, configs)

    panel.write_bytes(actual)
    _save_bundle(run_dir, results, configs)
    _rewrite_csv_column(panel, field="task_sha256", value=wrong)
    write_artifact_manifest(run_dir, status="complete")
    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    assert any("not the task the stage ran" in error for error in report["errors"])


def test_a_sidecar_rewritten_after_evaluation_cannot_be_published(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """The certified checkpoint is the model AND the VecNormalize statistics.

    The binding used to cover the model file only; a sidecar write landing
    between evaluation and bundle save was hashed into
    ``provenance.selected_checkpoints[stage].normalization_hash`` and audited
    canonical-valid.
    """
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    (run_dir / "stage2" / "models" / "best_model_vecnorm.pkl").write_bytes(b"statistics written after evaluation")

    with pytest.raises(
        ResultBundleError,
        match=r"stage 2 selected evaluation evidence ran under VecNormalize statistics sha256:[0-9a-f]{64}, "
        r"not the certified selected statistics sha256:[0-9a-f]{64}",
    ):
        _save_bundle(run_dir, stage_results, stage_configs)
    assert not (run_dir / "artifact_manifest.json").exists()


@pytest.mark.parametrize(
    ("recorded_hash", "expected_error"),
    [
        ("sha256:" + "f" * 64, "not the certified selected statistics"),
        ("not-a-digest", "records a malformed normalization_sha256"),
    ],
)
def test_selected_evidence_normalization_hash_is_bound_at_audit(
    tmp_path: Path,
    stable_provenance: None,
    recorded_hash: str,
    expected_error: str,
) -> None:
    run_dir = tmp_path / "run"
    _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    _rewrite_csv_column(
        run_dir / "stage1" / "evaluation_selected.csv", field="normalization_sha256", value=recorded_hash
    )
    write_artifact_manifest(run_dir, status="complete")

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    assert any(expected_error in error for error in report["errors"])


def test_jax_evidence_has_no_sidecar_to_bind_and_no_warning(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """Read a historical JAX result, whose checkpoints have no VecNormalize sidecars."""
    from environments.shared.result_bundle import aggregate_file_hash

    run_dir = tmp_path / "run"
    paths, _, _ = _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    # Reconstruct the old on-disk format without enabling a retired writer.
    provenance = json.loads(paths["provenance"].read_text(encoding="utf-8"))
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    configs = []
    for stage in (1, 2):
        config_path = run_dir / f"stage{stage}" / "stage_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["algorithm"] = "JAX_PPO"
        config["jax_kwargs"] = config.pop("ppo_kwargs")
        config_path.write_text(json.dumps(config), encoding="utf-8")
        configs.append(config_path)
        provenance["selected_checkpoints"][str(stage)].update(normalization_hash=None, normalization_path=None)
        provenance["deliverables"][str(stage)]["normalization_hash"] = None
        models = run_dir / f"stage{stage}" / "models"
        (models / f"stage{stage}_final.zip").rename(models / f"stage{stage}_final.pkl")
        for sidecar in models.glob("*_vecnorm.pkl"):
            sidecar.unlink()
        for label in ("selected", "final"):
            _rewrite_csv_column(
                run_dir / f"stage{stage}" / f"evaluation_{label}.csv", field="normalization_sha256", value=None
            )
    provenance.update(backend="jax-mjx", config_hash=aggregate_file_hash(configs, root=run_dir))
    summary.update(backend="jax-mjx", provenance=provenance)
    paths["provenance"].write_text(json.dumps(provenance), encoding="utf-8")
    paths["summary"].write_text(json.dumps(summary), encoding="utf-8")
    _rewrite_csv_column(paths["collected_results_csv"], field="backend", value=provenance["backend"])
    _rewrite_csv_column(paths["collected_results_csv"], field="config_hash", value=provenance["config_hash"])
    write_artifact_manifest(run_dir, status="complete")

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-valid"
    assert not any("normalization_sha256" in warning for warning in report["warnings"])


def _write_stage_budget(run_dir: Path, stage: int, *, curriculum: int | None, run: int | None) -> None:
    config_path = run_dir / f"stage{stage}" / "stage_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if curriculum is not None:
        config["curriculum_kwargs"]["timesteps"] = curriculum
    if run is not None:
        config["run"] = {"seed": 42, "n_envs": 4, "timesteps": run}
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def test_short_budget_run_with_a_stale_checkpoint_no_longer_audits_clean(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """The probe: a resumed short-budget run over a longer run's leftovers.

    stage_config.json records the 8M curriculum budget beside the 2.5M
    invocation budget; the summary claims what stage 2 actually trained
    (200k here); and a 5M-step periodic checkpoint from the longer run sits in
    the manifest.  The shortfall is legitimate and must warn.  The checkpoint
    beyond the claimed timesteps but within the 8M budget is indistinguishable
    from a rollback-resume's leftover, so it must warn too — visibly — while a
    checkpoint beyond the budget itself cannot be this stage's and must fail.
    """
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _write_stage_budget(run_dir, 2, curriculum=8_000_000, run=2_500_000)
    _save_bundle(run_dir, stage_results, stage_configs)

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-valid"
    assert any(
        "stage 2 trained 200,000 timesteps, short of its curriculum budget of 8,000,000 "
        "and run budget of 2,500,000" in warning
        for warning in report["warnings"]
    )

    model_dir = run_dir / "stage2" / "models"
    (model_dir / "stage2_5000000_steps.zip").write_bytes(b"checkpoint from the longer run")
    (model_dir / "stage2_vecnormalize_5000000_steps.pkl").write_bytes(b"its statistics")
    write_artifact_manifest(run_dir, status="complete")

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-valid"
    assert report["errors"] == []
    assert any(
        "stage 2 periodic checkpoint models/stage2_5000000_steps.zip records 5,000,000 steps, "
        "beyond the 200,000 timesteps the summary claims for the stage but within its curriculum budget "
        "of 8,000,000: this may be a rollback-resume" in warning
        for warning in report["warnings"]
    )

    (model_dir / "stage2_9000000_steps.zip").write_bytes(b"checkpoint no 8M-budget stage could have written")
    write_artifact_manifest(run_dir, status="complete")

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    assert any(
        "stage 2 periodic checkpoint models/stage2_9000000_steps.zip records 9,000,000 steps, "
        "beyond the 200,000 timesteps the summary claims for the stage and beyond its curriculum budget "
        "of 8,000,000" in error
        for error in report["errors"]
    )
    with pytest.raises(ResultBundleError):
        validate_result_bundle(run_dir)


def test_save_refuses_a_periodic_checkpoint_beyond_the_curriculum_budget(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _write_stage_budget(run_dir, 1, curriculum=100_000, run=100_000)
    (run_dir / "stage1" / "models" / "stage1_500000_steps.zip").write_bytes(b"stale")

    with pytest.raises(
        ResultBundleError,
        match=r"stage1_500000_steps\.zip records 500,000 steps, beyond the 100,000 .* and beyond its curriculum "
        r"budget of 100,000",
    ):
        _save_bundle(run_dir, stage_results, stage_configs)
    assert not (run_dir / "artifact_manifest.json").exists()


@pytest.mark.parametrize("curriculum_budget", [None, 200_000], ids=["no-budget-recorded", "within-budget"])
def test_a_rollback_resume_publishes_with_a_warning(
    tmp_path: Path,
    stable_provenance: None,
    curriculum_budget: int | None,
) -> None:
    """A legitimate rollback layout: the stage collapsed at 120k, was resumed
    from the 80k checkpoint and finished at 100k; retention kept the
    highest-numbered pre-rollback checkpoint.  The hard error used to make
    such a run unpublishable; it now publishes, with the leftover named.
    """
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    if curriculum_budget is not None:
        _write_stage_budget(run_dir, 1, curriculum=curriculum_budget, run=None)
    model_dir = run_dir / "stage1" / "models"
    for steps in (60_000, 80_000, 100_000, 120_000):
        (model_dir / f"stage1_{steps}_steps.zip").write_bytes(b"checkpoint")
        (model_dir / f"stage1_vecnormalize_{steps}_steps.pkl").write_bytes(b"statistics")

    paths = _save_bundle(run_dir, stage_results, stage_configs)

    assert json.loads(paths["artifact_manifest"].read_text(encoding="utf-8"))["status"] == "complete"
    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-valid"
    leftover_warnings = [warning for warning in report["warnings"] if "may be a rollback-resume" in warning]
    assert len(leftover_warnings) == 2  # the .zip and its vecnormalize sidecar
    assert "models/stage1_120000_steps.zip records 120,000 steps, beyond the 100,000 timesteps" in leftover_warnings[0]
    bound = (
        f"within its curriculum budget of {curriculum_budget:,}"
        if curriculum_budget is not None
        else "with no curriculum budget recorded to bound it"
    )
    assert all(bound in warning for warning in leftover_warnings)


def test_a_full_budget_run_with_in_budget_checkpoints_warns_about_nothing(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _write_stage_budget(run_dir, 1, curriculum=100_000, run=100_000)
    (run_dir / "stage1" / "models" / "stage1_100000_steps.zip").write_bytes(b"final periodic checkpoint")
    _save_bundle(run_dir, stage_results, stage_configs)

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-valid"
    assert report["warnings"] == []


def test_final_evaluation_claims_are_bound_to_terminal_episode_evidence(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    run_dir = tmp_path / "run"
    paths, _, _ = _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    summary["stages"]["1"]["final_eval_reward"] = 999.0
    paths["summary"].write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _rewrite_csv_cell(paths["collected_results_csv"], field="last_mean_reward", value="999.0")
    write_artifact_manifest(run_dir, status="complete")

    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    assert any("final evaluation aggregate" in error for error in report["errors"])


# ── Verdict-aware enforcement (result schema v4) ─────────────────────────


def _bundle_summary_and_provenance(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    paths, _, _ = _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    provenance = json.loads(paths["provenance"].read_text(encoding="utf-8"))
    return summary, provenance


def _raise_leaf_stage_bar(run_dir: Path) -> None:
    """Rewrite the resolved leaf (stage-2) config so its reward rail sits above the evidence."""
    config_path = run_dir / "stage2" / "stage_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    block = config["curriculum"] if "curriculum" in config else config["curriculum_kwargs"]
    block["min_avg_reward"] = 1e9
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def test_a_recorded_pass_must_reproduce_from_the_evidence(tmp_path: Path, stable_provenance: None) -> None:
    run_dir = tmp_path / "run"
    summary, provenance = _bundle_summary_and_provenance(run_dir)
    validate_evaluation_evidence(run_dir, summary, provenance)

    _raise_leaf_stage_bar(run_dir)
    with pytest.raises(ResultBundleError, match="stage 2 publication gate fails min_avg_reward"):
        validate_evaluation_evidence(run_dir, summary, provenance)


def test_a_recorded_failure_is_bound_to_its_evidence_but_never_re_gated(
    tmp_path: Path, stable_provenance: None
) -> None:
    """A failed node's aggregates still bind, but the gate is not re-derived from them."""
    run_dir = tmp_path / "run"
    summary, provenance = _bundle_summary_and_provenance(run_dir)
    _raise_leaf_stage_bar(run_dir)
    summary["stages"]["2"]["stage_passed"] = False
    summary["stages"]["2"]["publication_gate_passed"] = False
    provenance["deliverables"]["2"]["certified"] = False

    validate_evaluation_evidence(run_dir, summary, provenance)

    tampered = json.loads(json.dumps(summary))
    tampered["stages"]["2"]["final_eval_reward"] += 1.0
    with pytest.raises(ResultBundleError, match="final evaluation aggregate for stage 2 final_eval_reward differs"):
        validate_evaluation_evidence(run_dir, tampered, provenance)


def test_a_certified_flag_beside_a_failed_verdict_is_refused(tmp_path: Path, stable_provenance: None) -> None:
    """Defence in depth beside the schema rule: certified implies a recorded pass."""
    run_dir = tmp_path / "run"
    summary, provenance = _bundle_summary_and_provenance(run_dir)
    summary["stages"]["2"]["stage_passed"] = False
    assert provenance["deliverables"]["2"]["certified"] is True

    with pytest.raises(
        ResultBundleError, match="recorded as a certified deliverable, but the summary records stage_passed=False"
    ):
        validate_evaluation_evidence(run_dir, summary, provenance)


def test_a_recovery_resolution_must_start_at_the_certification_panel_seed(
    tmp_path: Path, stable_provenance: None
) -> None:
    """A frozen ``gate_resolution.json`` registers its panel; that panel must be the declared one (D-B17)."""
    run_dir = tmp_path / "run"
    summary, provenance = _bundle_summary_and_provenance(run_dir)
    resolution_path = run_dir / "stage2" / "gate_resolution.json"

    def _freeze(panel_seed_start: Any) -> None:
        resolution = {
            "schema": "mesozoic.gate-resolution/v2",
            "decision_procedure": {"panel_seed_start": panel_seed_start},
        }
        resolution_path.write_text(json.dumps(resolution) + "\n", encoding="utf-8")

    _freeze(3042)
    validate_evaluation_evidence(run_dir, summary, provenance)

    _freeze(3050)
    with pytest.raises(
        ResultBundleError,
        match=r"stage 2 gate_resolution.json registers panel_seed_start 3050, not the certification_panel seed 3042",
    ):
        validate_evaluation_evidence(run_dir, summary, provenance)

    _freeze(3042)
    without_role = json.loads(json.dumps(provenance))
    del without_role["seed_roles"]["certification_panel"]
    with pytest.raises(ResultBundleError, match=r"must declare certification_panel: stage 2 holds a frozen"):
        validate_evaluation_evidence(run_dir, summary, without_role)


def _declare_on_leaf_stage(run_dir: Path, curriculum: dict[str, Any]) -> None:
    """Replace the resolved leaf (stage-2) config's curriculum block with *curriculum*."""
    config_path = run_dir / "stage2" / "stage_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    key = "curriculum" if "curriculum" in config else "curriculum_kwargs"
    config[key] = curriculum
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# ── task_success/v1 and min_success_rate: retired (decision D-D59) ────────────


@pytest.mark.parametrize(
    ("curriculum", "message"),
    [
        (
            {
                "gate_kind": "task_success/v1",
                "gate_schema_version": 1,
                "min_success_lcb": 0.1,
                "min_eval_episodes": 3,
                "min_avg_reward": 1.0,
            },
            r"stage 2 publication gate config: gate_kind 'task_success/v1' was removed with the hunt nodes "
            r"\(decision D-D59\)",
        ),
        (
            {
                "gate_kind": "reward_and_length/v1",
                "gate_schema_version": 1,
                "min_avg_reward": 1.0,
                "min_success_rate": 0.1,
            },
            r"stage 2 publication gate config: \[curriculum\] key 'min_success_rate' was removed with the hunt nodes "
            r"\(decision D-D59\)",
        ),
    ],
    ids=["task_success-v1", "min_success_rate"],
)
def test_publication_refuses_a_retired_gate_naming_the_decision(
    tmp_path: Path, stable_provenance: None, curriculum: dict[str, Any], message: str
) -> None:
    """A stage whose frozen config names a retired kind or key is never published, pass or not.

    The fixture's evidence (2 of 3 successes, rewards above 1.0) clears both
    blocks as they were judged before the hunt's removal; neither is now
    re-derivable, and the legacy loop would certify the stage on its reward
    floor alone.
    """
    run_dir = tmp_path / "run"
    summary, provenance = _bundle_summary_and_provenance(run_dir)
    _declare_on_leaf_stage(run_dir, curriculum)

    with pytest.raises(ResultBundleError, match=message):
        validate_evaluation_evidence(run_dir, summary, provenance)
    summary["stages"]["2"]["stage_passed"] = False
    with pytest.raises(ResultBundleError, match=message):
        validate_evaluation_evidence(run_dir, summary, provenance)


def test_the_retired_task_success_stage_row_keys_are_not_re_derived(tmp_path: Path, stable_provenance: None) -> None:
    """selected_model_success_{lcb,count} / _n_episodes have no reader since D-D59, like any unnamed row key."""
    run_dir = tmp_path / "run"
    summary, provenance = _bundle_summary_and_provenance(run_dir)
    summary["stages"]["2"].update(
        {"selected_model_success_lcb": 0.9, "selected_model_success_count": 3, "selected_model_n_episodes": 30}
    )
    validate_evaluation_evidence(run_dir, summary, provenance)


# ── hold_quality/v2 (decision D-D23) ─────────────────────────────────────────


def _make_stance_v2_gated(run_dir: Path, stage: int = 1) -> dict[str, Any]:
    """Declare hold_quality/v2 on a stage of an otherwise complete bundle; returns the block.

    The stage records the synthetic task the helper's panel rolled under, as
    ``save_stage_config`` records a trained stage's fingerprint.
    """
    from .stance_v2_helpers import TASK_SHA256, V2_CURRICULUM

    config_path = run_dir / f"stage{stage}" / "stage_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    block: dict[str, Any] = dict(V2_CURRICULUM)
    config["curriculum_kwargs"] = block
    config["env_kwargs"] = {**config.get("env_kwargs", {}), "max_episode_steps": _STANCE_HORIZON}
    config["task_fingerprint"] = {"schema": "mesozoic.task-fingerprint/v2", "task_sha256": TASK_SHA256}
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return block


def _write_stance_v2_panel(run_dir: Path, tmp_path: Path, stage: int = 1, **report_kwargs: Any) -> Path:
    """The v2 panel CSV a report of synthetic statue episodes writes, stamped with the certified pair's digests."""
    from environments.shared.reporting.stance_report import write_stance_panel_evidence

    from .stance_v2_helpers import v2_report

    report = v2_report(
        tmp_path / "scratch_stage", model_id=ModelId("velociraptor_mongoliensis", "anatomical"), **report_kwargs
    )
    models = run_dir / f"stage{stage}" / "models"
    report["handoff"] = {
        "checkpoint": "best_model.pkl",
        "checkpoint_sha256": sha256_file(models / "best_model.pkl"),
        "normalization_sha256": sha256_file(models / "best_model_vecnorm.pkl"),
    }
    path = write_stance_panel_evidence(run_dir / f"stage{stage}", report)
    assert path is not None
    return path


def test_a_stance_v2_pass_publishes_when_its_panel_re_derives_it(tmp_path: Path, stable_provenance: None) -> None:
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_v2_gated(run_dir)
    _write_stance_v2_panel(run_dir, tmp_path)

    paths = _save_bundle(run_dir, stage_results, stage_configs)
    assert paths["summary"].is_file()


def test_a_stance_v2_pass_without_its_panel_is_refused_not_published_on_the_rail(
    tmp_path: Path, stable_provenance: None
) -> None:
    """The fail-open the arm closes: a recorded v2 PASS would otherwise take the legacy reward loop."""
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    block = _make_stance_v2_gated(run_dir)
    block["min_avg_reward"] = 0.0  # a rail the evidence clears by construction
    config_path = run_dir / "stage1" / "stage_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["curriculum_kwargs"] = block
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(ResultBundleError, match=r"hold_quality/v2.*hold_panel_selected\.csv is missing"):
        _save_bundle(run_dir, stage_results, stage_configs)


def test_a_stance_v2_pass_on_a_v1_panel_file_is_refused(tmp_path: Path, stable_provenance: None) -> None:
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_v2_gated(run_dir)
    _write_stance_panel(run_dir, _stance_panel_rows(duty=0.0))

    with pytest.raises(ResultBundleError, match="is not a hold_quality/v2 panel"):
        _save_bundle(run_dir, stage_results, stage_configs)


def test_a_stance_v2_panel_that_fails_its_gate_is_refused(tmp_path: Path, stable_provenance: None) -> None:
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_v2_gated(run_dir)
    _write_stance_v2_panel(run_dir, tmp_path, n_clean=36, defect={"settle_airborne_substeps": 4.0})

    with pytest.raises(ResultBundleError, match=r"publication gate fails hold_quality/v2.*36/40 episodes clean"):
        _save_bundle(run_dir, stage_results, stage_configs)


def test_a_stance_v2_panel_rolled_on_another_checkpoint_is_refused(tmp_path: Path, stable_provenance: None) -> None:
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_v2_gated(run_dir)
    path = _write_stance_v2_panel(run_dir, tmp_path)
    certified = sha256_file(run_dir / "stage1" / "models" / "best_model.pkl")
    path.write_text(path.read_text(encoding="utf-8").replace(certified, "sha256:" + "0" * 64), encoding="utf-8")

    with pytest.raises(ResultBundleError, match="not the certified selected checkpoint"):
        _save_bundle(run_dir, stage_results, stage_configs)


def test_a_stance_v2_panel_on_a_stage_with_no_or_another_task_is_refused(
    tmp_path: Path, stable_provenance: None
) -> None:
    """The rows re-derive, but nothing shows they were rolled under the task the stage ran."""
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_v2_gated(run_dir)
    path = _write_stance_v2_panel(run_dir, tmp_path)
    config_path = run_dir / "stage1" / "stage_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    del config["task_fingerprint"]
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(ResultBundleError, match="stage 1 records no task fingerprint"):
        _save_bundle(run_dir, stage_results, stage_configs)

    from .stance_v2_helpers import TASK_SHA256

    _make_stance_v2_gated(run_dir)
    path.write_text(path.read_text(encoding="utf-8").replace(TASK_SHA256, "sha256:" + "0" * 64), encoding="utf-8")
    with pytest.raises(ResultBundleError, match="not the task the stage ran"):
        _save_bundle(run_dir, stage_results, stage_configs)


def test_a_v1_stance_pass_on_a_v2_panel_file_is_refused(tmp_path: Path, stable_provenance: None) -> None:
    """The reverse of the file-shape refusal: v1's columns are a subset of v2's, so only the stamp tells them apart."""
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_gated(run_dir)
    _write_stance_v2_panel(run_dir, tmp_path)

    with pytest.raises(ResultBundleError, match=r"is a hold_quality/v2 floor-truth panel"):
        _save_bundle(run_dir, stage_results, stage_configs)


def test_a_stance_v2_panel_off_the_certification_panel_is_refused(tmp_path: Path, stable_provenance: None) -> None:
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_v2_gated(run_dir)
    path = _write_stance_v2_panel(run_dir, tmp_path)
    _rewrite_csv_cell(path, field="panel_seed", value="3043")

    with pytest.raises(ResultBundleError, match="ran on panel_seed 3043, not the certification_panel seed 3042"):
        _save_bundle(run_dir, stage_results, stage_configs)


# ── hold_quality_heading/v1 (decision D-D32) ─────────────────────────────────


def _make_stance_heading_gated(run_dir: Path, stage: int = 1) -> dict[str, Any]:
    """Declare the six-heading certificate on a stage of an otherwise complete bundle; returns the block."""
    from .stance_heading_helpers import HEADING_CURRICULUM
    from .stance_v2_helpers import TASK_SHA256

    config_path = run_dir / f"stage{stage}" / "stage_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    block: dict[str, Any] = dict(HEADING_CURRICULUM)
    config["curriculum_kwargs"] = block
    config["env_kwargs"] = {**config.get("env_kwargs", {}), "max_episode_steps": _STANCE_HORIZON}
    config["task_fingerprint"] = {"schema": "mesozoic.task-fingerprint/v2", "task_sha256": TASK_SHA256}
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return block


def _write_stance_heading_grid(run_dir: Path, tmp_path: Path, stage: int = 1, **report_kwargs: Any) -> Path:
    """The grid CSV a synthetic certificate writes, stamped with the certified pair's digests."""
    from environments.shared.reporting.stance_report import write_stance_heading_report

    from .stance_heading_helpers import heading_report

    report = heading_report(
        tmp_path / "scratch_stage", model_id=ModelId("velociraptor_mongoliensis", "anatomical"), **report_kwargs
    )
    models = run_dir / f"stage{stage}" / "models"
    report["handoff"] = {
        "checkpoint": "best_model.pkl",
        "checkpoint_sha256": sha256_file(models / "best_model.pkl"),
        "normalization_sha256": sha256_file(models / "best_model_vecnorm.pkl"),
    }
    scratch = tmp_path / "scratch_written"
    written = write_stance_heading_report(scratch, report)
    target = run_dir / f"stage{stage}" / "hold_heading_panel_selected.csv"
    target.write_bytes(written["stance_heading_panel_csv"].read_bytes())
    return target


def _rewrite_grid(path: Path, keep: Any = None, edit: Any = None) -> None:
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        columns = list(reader.fieldnames or [])
        rows = [row for row in reader if keep is None or keep(row)]
    for row in rows:
        if edit is not None:
            edit(row)
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def test_a_stance_heading_pass_publishes_when_its_grid_re_derives_it(tmp_path: Path, stable_provenance: None) -> None:
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_heading_gated(run_dir)
    _write_stance_heading_grid(run_dir, tmp_path)

    paths = _save_bundle(run_dir, stage_results, stage_configs)
    assert paths["summary"].is_file()


def test_passing_grid_must_reproduce_the_published_seed_count(tmp_path: Path, stable_provenance: None) -> None:
    from environments.shared.reporting.stage_artifacts import stance_heading_stage_result

    from .stance_heading_helpers import heading_report

    run_dir = tmp_path / "run"
    results, configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    gate = _make_stance_heading_gated(run_dir)
    _write_stance_heading_grid(run_dir, tmp_path)
    # The reported panel itself is internally consistent and passes, but
    # the evidence file contains 40 unique seeds and no 41st seed.
    results[0].update(gate_kind=gate["gate_kind"], **stance_heading_stage_result(heading_report(tmp_path, n=41)))
    with pytest.raises(ResultBundleError, match="stance_observed_seeds differs"):
        _save_bundle(run_dir, results, configs)


def test_a_stance_heading_pass_without_its_grid_is_refused_even_beside_a_v2_panel(
    tmp_path: Path, stable_provenance: None
) -> None:
    """Neither the reward rail nor the yaw-zero panel stands in for the certificate's grid."""
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_heading_gated(run_dir)
    _write_stance_v2_panel(run_dir, tmp_path)

    with pytest.raises(
        ResultBundleError, match=r"hold_quality_heading/v1.*hold_heading_panel_selected\.csv is missing"
    ):
        _save_bundle(run_dir, stage_results, stage_configs)


def _record_judgement(run_dir: Path, result: dict[str, Any], curriculum: dict[str, Any]) -> Path:
    """Judge the selected hold pair under a new curriculum, leaving its training config intact."""
    from environments.shared.curriculum.gate_schema import gate_config_view
    from environments.shared.stage_manifest import find_stage_dir

    from .stance_v2_helpers import TASK_SHA256

    return write_gate_verdict(
        find_stage_dir(run_dir, 1),
        model_id=VELOCIRAPTOR_MONGOLIENSIS,
        stage=1,
        stage_id="hold",
        gate_kind=curriculum["gate_kind"],
        gate_schema_version=curriculum["gate_schema_version"],
        passed=True,
        failures=[],
        task_sha256=TASK_SHA256,
        judged_by="test",
        checkpoint=Path(result["model_path"]),
        normalization=Path(result["vecnorm_path"]),
        gate_config=gate_config_view(curriculum),
        stage_result=result,
    )


def _structured_hold_inputs(
    run_dir: Path,
) -> tuple[list[dict[str, Any]], dict[int | str, dict[str, Any]], dict[str, Any]]:
    from .stance_v2_helpers import TASK_SHA256

    initialize_result_bundle(
        run_dir,
        model_id=VELOCIRAPTOR_MONGOLIENSIS,
        algorithm="PPO",
        seed=42,
        backend="stable-baselines3",
        hardware="CPU",
        parallel_envs=4,
        evaluation_episodes=3,
        evaluation_seeds=[101, 102, 103],
        plant_identity=_plant_identity(),
    )
    results, configs = _complete_bundle_inputs(run_dir, algorithm="PPO", stage_refs=(1,), dirname=lambda _: "01_hold")
    stage = run_dir / "stages" / "01_hold"
    config_path = stage / "config" / "stage_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["task_fingerprint"] = {"schema": "mesozoic.task-fingerprint/v2", "task_sha256": TASK_SHA256}
    gate = {"gate_kind": "reward_and_length/v1", "gate_schema_version": 1, "min_avg_reward": 1.0}
    config["curriculum_kwargs"] = gate
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return results, configs, gate


def test_structured_publication_requires_a_verdict_and_keeps_its_evidence_separate(
    tmp_path: Path, stable_provenance: None
) -> None:
    run_dir = tmp_path / "run"
    results, configs, gate = _structured_hold_inputs(run_dir)
    stage = run_dir / "stages" / "01_hold"
    with pytest.raises(ResultBundleError, match="a structured publication requires a recorded gate"):
        _save_bundle(run_dir, results, configs)
    assert not (run_dir / "publication" / "artifact_manifest.json").exists()

    verdict = _record_judgement(run_dir, results[0], gate)
    assert verdict == stage / "evaluation" / "gate_verdict.json"
    assert json.loads(verdict.read_text(encoding="utf-8"))["checkpoint"] == "checkpoints/best_model.pkl"
    paths = _save_bundle(run_dir, results, configs)
    for artifact in ("summary", "collected_results_csv", "artifact_manifest"):
        assert paths[artifact].parent == run_dir / "publication"
        assert paths[artifact].is_file()
    assert not audit_result_bundle(run_dir)["errors"]

    # A new summary must bind the judgement even when all new identity fields are omitted.
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    for key in ("gate_sha256", "training_gate_kind", "training_gate_sha256"):
        del summary["stages"]["1"][key]
    with pytest.raises(ResultBundleError, match="summary is missing the recorded gate identity"):
        validate_evaluation_evidence(run_dir, summary, summary["provenance"])

    # An old seal at the root must not supersede the publication's own manifest.
    (run_dir / "artifact_manifest.json").write_bytes(paths["artifact_manifest"].read_bytes())
    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    assert any("Manifest location conflicts" in message for message in report["errors"])


def test_heading_rejudgement_requires_heading_evidence_and_exports_both_gates(
    tmp_path: Path, stable_provenance: None
) -> None:
    from .stance_heading_helpers import HEADING_CURRICULUM

    run_dir = tmp_path / "run"
    results, configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    training = _make_stance_v2_gated(run_dir)
    _write_stance_v2_panel(run_dir, tmp_path)
    results[0].update(gate_kind=HEADING_CURRICULUM["gate_kind"], gate_schema_version=1)
    verdict = _record_judgement(run_dir, results[0], HEADING_CURRICULUM)
    with pytest.raises(
        ResultBundleError, match=r"hold_quality_heading/v1.*hold_heading_panel_selected\.csv is missing"
    ):
        _save_bundle(run_dir, results, configs)
    assert not (run_dir / "summary.json").exists()

    _write_stance_heading_grid(run_dir, tmp_path)
    paths = _save_bundle(run_dir, results, configs)
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    with paths["collected_results_csv"].open(newline="", encoding="utf-8") as source:
        row = next(csv.DictReader(source))
    stage = summary["stages"]["1"]
    assert summary["provenance"]["deliverables"]["1"]["gate_kind"] == HEADING_CURRICULUM["gate_kind"]
    assert row["gate_kind"] == stage["gate_kind"] == HEADING_CURRICULUM["gate_kind"]
    assert row["training_gate_kind"] == stage["training_gate_kind"] == training["gate_kind"]
    assert row["gate_sha256"] == stage["gate_sha256"] == json.loads(verdict.read_text())["gate_sha256"]
    assert row["training_gate_sha256"] == stage["training_gate_sha256"] != stage["gate_sha256"]
    assert validate_result_bundle(run_dir)["status"] == "canonical-valid"


@pytest.mark.parametrize("threshold", [1.5, 3.0])
def test_same_gate_rejudgement_uses_its_own_thresholds(
    tmp_path: Path, stable_provenance: None, threshold: float
) -> None:
    run_dir = tmp_path / "run"
    results, configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_v2_gated(run_dir)
    config_path = run_dir / "stage1" / "stage_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    gate = {"gate_kind": "reward_and_length/v1", "gate_schema_version": 1}
    config["curriculum_kwargs"] = {**gate, "min_avg_reward": 4.0 if threshold < 2 else 1.0}
    config_path.write_text(json.dumps(config), encoding="utf-8")
    _record_judgement(run_dir, results[0], {**gate, "min_avg_reward": threshold})

    # The selected pair averages 2.0. In both cases, the original gate would give the opposite answer.
    if threshold > 2:
        with pytest.raises(ResultBundleError, match="publication gate fails min_avg_reward"):
            _save_bundle(run_dir, results, configs)
        return
    paths = _save_bundle(run_dir, results, configs)
    with paths["collected_results_csv"].open(newline="", encoding="utf-8") as source:
        row = next(csv.DictReader(source))
    assert float(row["reward_threshold"]) == threshold
    assert float(row["curriculum_min_avg_reward"]) == 4.0
    assert row["gate_sha256"] != row["training_gate_sha256"]
    assert _save_bundle(run_dir, results, configs)["summary"] == paths["summary"]


@pytest.mark.parametrize(
    ("field", "replacement", "error"),
    [
        ("gate_kind", "reward_and_length/v1", "gate_kind"),
        ("gate_schema_version", 2, "gate_schema_version"),
        ("gate", None, "requires both gate and gate_sha256"),
        ("gate_sha256", "sha256:" + "00" * 32, "not the digest"),
        ("stage_id", "walk", "does not name"),
        ("task_sha256", "sha256:" + "00" * 32, "task_sha256"),
        ("passed", False, "passed disagrees"),
        ("checkpoint", "models/other.pkl", "checkpoint path"),
        ("normalization_sha256", "sha256:" + "00" * 32, "normalization_sha256"),
    ],
)
def test_resealing_a_contradictory_verdict_cannot_certify_it(
    tmp_path: Path, stable_provenance: None, field: str, replacement: Any, error: str
) -> None:
    run_dir = tmp_path / "run"
    results, configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    gate = _make_stance_v2_gated(run_dir)
    _write_stance_v2_panel(run_dir, tmp_path)
    path = _record_judgement(run_dir, results[0], gate)
    _save_bundle(run_dir, results, configs)

    verdict = json.loads(path.read_text(encoding="utf-8"))
    verdict[field] = replacement
    path.write_text(json.dumps(verdict), encoding="utf-8")
    write_artifact_manifest(run_dir, status="complete")
    report = audit_result_bundle(run_dir)
    assert report["status"] == "canonical-conflict"
    assert any(error in message for message in report["errors"])


def test_a_stance_heading_pass_on_a_v2_panel_file_is_refused(tmp_path: Path, stable_provenance: None) -> None:
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_heading_gated(run_dir)
    v2_path = _write_stance_v2_panel(run_dir, tmp_path)
    (run_dir / "stage1" / "hold_heading_panel_selected.csv").write_bytes(v2_path.read_bytes())

    with pytest.raises(ResultBundleError, match="is not a hold_quality_heading/v1 panel"):
        _save_bundle(run_dir, stage_results, stage_configs)


def test_a_stance_heading_grid_that_fails_its_certificate_is_refused(tmp_path: Path, stable_provenance: None) -> None:
    from .stance_heading_helpers import SEED_52_FALLS

    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_heading_gated(run_dir)
    _write_stance_heading_grid(run_dir, tmp_path, defects=SEED_52_FALLS)

    with pytest.raises(
        ResultBundleError, match=r"publication gate fails hold_quality_heading/v1.*0/40 seeds clean at every heading"
    ):
        _save_bundle(run_dir, stage_results, stage_configs)


def test_a_stance_heading_grid_rolled_on_another_checkpoint_or_gate_is_refused(
    tmp_path: Path, stable_provenance: None
) -> None:
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_heading_gated(run_dir)
    path = _write_stance_heading_grid(run_dir, tmp_path)
    original = path.read_text(encoding="utf-8")
    certified = sha256_file(run_dir / "stage1" / "models" / "best_model.pkl")
    path.write_text(original.replace(certified, "sha256:" + "0" * 64), encoding="utf-8")
    with pytest.raises(ResultBundleError, match="not the certified selected checkpoint"):
        _save_bundle(run_dir, stage_results, stage_configs)

    path.write_text(original, encoding="utf-8")
    _rewrite_grid(path, edit=lambda row: row.update(gate_sha256="sha256:" + "0" * 64))
    with pytest.raises(ResultBundleError, match="was scored under gate sha256:0000"):
        _save_bundle(run_dir, stage_results, stage_configs)


def test_a_stance_heading_grid_with_an_incomplete_grid_is_refused(tmp_path: Path, stable_provenance: None) -> None:
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_heading_gated(run_dir)
    path = _write_stance_heading_grid(run_dir, tmp_path)
    original = path.read_text(encoding="utf-8")
    # A heading missing from the policy rows ...
    _rewrite_grid(path, keep=lambda row: not (row["role"] == "policy" and row["yaw_deg"] == "180.0"))
    with pytest.raises(ResultBundleError, match=r"policy rows: 40 of 240 \(seed, heading\) cells are missing"):
        _save_bundle(run_dir, stage_results, stage_configs)
    # ... a duplicated pair (one seed's row repeated in place of another's) ...
    path.write_text(original, encoding="utf-8")
    _rewrite_grid(
        path,
        edit=lambda row: (
            row.update(panel_seed="3042")
            if row["role"] == "policy" and row["yaw_deg"] == "45.0" and row["panel_seed"] == "3043"
            else None
        ),
    )
    with pytest.raises(ResultBundleError, match=r"appear more than once \(seed 3042 at \+45 deg\)"):
        _save_bundle(run_dir, stage_results, stage_configs)
    # ... and another grid stamped.
    path.write_text(original, encoding="utf-8")
    _rewrite_grid(path, edit=lambda row: row.update(heading_grid_deg="[-90.0, 0.0, 90.0, 180.0]"))
    with pytest.raises(ResultBundleError, match=r"heading grid is refused.*missing -45, \+45"):
        _save_bundle(run_dir, stage_results, stage_configs)


def test_a_stance_heading_grid_whose_statue_rows_do_not_reduce_to_the_stamped_reference_is_refused(
    tmp_path: Path, stable_provenance: None
) -> None:
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_heading_gated(run_dir)
    path = _write_stance_heading_grid(run_dir, tmp_path)
    _rewrite_grid(path, edit=lambda row: row.update(statue_mean_reward="1.0") if row["yaw_deg"] == "-45.0" else None)
    with pytest.raises(ResultBundleError, match=r"stamps the -45 deg statue reference"):
        _save_bundle(run_dir, stage_results, stage_configs)
    # Missing statue rows, with a statue-relative criterion declared, are an incomplete statue grid.
    _rewrite_grid(path, keep=lambda row: not (row["role"] == "statue" and row["yaw_deg"] == "90.0"))
    with pytest.raises(ResultBundleError, match=r"statue rows: 40 of 240 \(seed, heading\) cells are missing"):
        _save_bundle(run_dir, stage_results, stage_configs)


def test_a_stance_heading_grid_off_the_certification_panel_or_contradicting_a_flag_is_refused(
    tmp_path: Path, stable_provenance: None
) -> None:
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_heading_gated(run_dir)
    path = _write_stance_heading_grid(run_dir, tmp_path)
    original = path.read_text(encoding="utf-8")
    _rewrite_grid(path, edit=lambda row: row.update(seed_start="7042"))
    with pytest.raises(ResultBundleError, match="starts its seed block at 7042"):
        _save_bundle(run_dir, stage_results, stage_configs)
    # A grid stamped as rolled stochastically: its rows do not pair by seed across headings.
    path.write_text(original, encoding="utf-8")
    _rewrite_grid(path, edit=lambda row: row.update(policy_deterministic="False"))
    with pytest.raises(ResultBundleError, match="not rolled deterministically"):
        _save_bundle(run_dir, stage_results, stage_configs)
    path.write_text(original, encoding="utf-8")
    _rewrite_grid(
        path,
        edit=lambda row: (
            row.update(clean="False")
            if row["role"] == "policy" and row["yaw_deg"] == "90.0" and row["panel_seed"] == "3050"
            else None
        ),
    )
    with pytest.raises(
        ResultBundleError, match=r"\(seed 3050, \+90 deg\) records clean=False but re-derives clean=True"
    ):
        _save_bundle(run_dir, stage_results, stage_configs)


# ── command_tracking/v1 through a complete bundle (decision D-D61) ────────────


def _make_command_tracking_gated(run_dir: Path, stage: int = 1) -> dict[str, Any]:
    """Declare command_tracking/v1 (walk) on a stage of an otherwise complete bundle; returns the block.

    The stage records its environment as ``save_stage_config`` does, under
    ``reward_weights`` (the design's live walk command, the panel's horizon
    and control step), while its ``env_kwargs`` keep the helper's command-free
    block: a publication that read ``env_kwargs`` would find no command.
    """
    from environments.shared.config import env_kwargs_record

    from .test_command_tracking_wiring import FRAME_SKIP, HORIZON, TASK_SHA256, WALK_CONFIG, WALK_CURRICULUM

    config_path = run_dir / f"stage{stage}" / "stage_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    block: dict[str, Any] = dict(WALK_CURRICULUM)
    config["curriculum_kwargs"] = block
    config["reward_weights"] = {
        "max_episode_steps": HORIZON,
        "frame_skip": FRAME_SKIP,
        "command_mode": "heading_and_speed",
        "command_config": env_kwargs_record({"command_config": WALK_CONFIG})["command_config"],
    }
    assert "command_config" not in config["env_kwargs"]
    _set_evaluation_task(config_path.parent, TASK_SHA256)
    config["task_fingerprint"] = {"schema": "mesozoic.task-fingerprint/v2", "task_sha256": TASK_SHA256}
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return block


def _write_command_tracking_panel(
    run_dir: Path, tmp_path: Path, stage: int = 1, overrides_by_seed: dict[str, Any] | None = None
) -> Path:
    """The panel CSV a synthetic walk report writes, rolled on the stage's certified pair; only the CSV is copied in."""
    from environments.shared.curriculum.command_tracking_evidence import COMMAND_TRACKING_PANEL_CSV
    from environments.shared.reporting.command_tracking_report import (
        assemble_command_tracking_report,
        write_command_tracking_report,
    )

    from .test_command_tracking_wiring import (
        HORIZON,
        MEASUREMENT,
        PLAN,
        TASK_SHA256,
        WALK_CONFIG,
        WALK_CURRICULUM,
        _panel,
    )

    models = run_dir / f"stage{stage}" / "models"
    report = assemble_command_tracking_report(
        VELOCIRAPTOR_MONGOLIENSIS,
        stage,
        curriculum=WALK_CURRICULUM,
        command_config=WALK_CONFIG,
        plan=PLAN,
        episodes=_panel(**(overrides_by_seed or {})),
        measurement=MEASUREMENT,
        horizon=HORIZON,
        control_dt=0.01,
        policy="best_model.pkl — VecNormalize stats applied (clip 10)",
        normalization={"mode": "vecnormalize-frozen", "clip_obs": 10.0, "epsilon": 1e-8},
        handoff={
            "checkpoint": "best_model.pkl",
            "checkpoint_sha256": sha256_file(models / "best_model.pkl"),
            "normalization_sha256": sha256_file(models / "best_model_vecnorm.pkl"),
        },
        task_sha256=TASK_SHA256,
        plant_identity={"plant": "test"},
        checkpoint_plant_validated=True,
    )
    scratch = tmp_path / "scratch_command"
    scratch.mkdir(parents=True, exist_ok=True)
    written = write_command_tracking_report(scratch, report)
    target = run_dir / f"stage{stage}" / COMMAND_TRACKING_PANEL_CSV
    target.write_bytes(written["command_tracking_panel_csv"].read_bytes())
    return target


def test_a_command_tracking_pass_publishes_when_its_panel_re_derives_it(
    tmp_path: Path, stable_provenance: None
) -> None:
    """The publication arm is reached through validate_evaluation_evidence and re-derives the pass from the CSV, with
    the stage's command read from ``reward_weights``; without the certification_panel role it is refused."""
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_command_tracking_gated(run_dir)
    _write_command_tracking_panel(run_dir, tmp_path)

    paths = _save_bundle(run_dir, stage_results, stage_configs)
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    provenance = json.loads(paths["provenance"].read_text(encoding="utf-8"))
    assert provenance["seed_roles"]["certification_panel"] == 3042
    validate_evaluation_evidence(run_dir, summary, provenance)

    del provenance["seed_roles"]["certification_panel"]
    with pytest.raises(
        ResultBundleError,
        match=r"provenance seed_roles must declare certification_panel for a command_tracking/v1 pass",
    ):
        validate_evaluation_evidence(run_dir, summary, provenance)


def test_a_command_tracking_pass_without_its_panel_is_refused(tmp_path: Path, stable_provenance: None) -> None:
    """The reward rail never stands in for the panel: the helper's block-free reward stage would otherwise pass."""
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_command_tracking_gated(run_dir)

    with pytest.raises(
        ResultBundleError, match=r"command_tracking/v1.*command_tracking_panel_selected\.csv is missing"
    ):
        _save_bundle(run_dir, stage_results, stage_configs)


def test_a_command_tracking_panel_with_an_edited_success_flag_or_a_failing_panel_is_refused(
    tmp_path: Path, stable_provenance: None
) -> None:
    from .test_command_tracking_wiring import PLAN

    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_command_tracking_gated(run_dir)
    path = _write_command_tracking_panel(run_dir, tmp_path)
    _rewrite_grid(path, edit=lambda row: row.update(success="false") if row["seed"] == str(PLAN.seeds[0]) else None)
    with pytest.raises(ResultBundleError, match=r"records success=False but re-derives success=True"):
        _save_bundle(run_dir, stage_results, stage_configs)

    _write_command_tracking_panel(
        run_dir, tmp_path, overrides_by_seed={f"seed_{PLAN.seeds[0]}": {"first_event_settled": False}}
    )
    with pytest.raises(ResultBundleError, match=r"publication gate fails command_tracking/v1"):
        _save_bundle(run_dir, stage_results, stage_configs)


def test_a_command_tracking_panel_is_read_against_the_recorded_command(tmp_path: Path, stable_provenance: None) -> None:
    """A stage whose recorded environment carries no live command has nothing its panel could have tracked."""
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_command_tracking_gated(run_dir)
    _write_command_tracking_panel(run_dir, tmp_path)
    config_path = run_dir / "stage1" / "stage_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    del config["reward_weights"]["command_config"]
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(ResultBundleError, match=r"records no live command_config"):
        _save_bundle(run_dir, stage_results, stage_configs)


def test_a_stage_folder_named_with_a_retired_id_is_explained(tmp_path: Path, stable_provenance: None) -> None:
    """Decision D-D82 (5): a run whose only folder for a stage is named with that stage's retired id is refused
    naming the rename, at publication and when the bundle is written; beside the stage's live folder, an old one
    is neither read nor named.  The real D-D82 entry is used: ``stance``, renamed ``hold``."""
    from .result_bundle_helpers import _legacy_stage_dirname

    run_dir = tmp_path / "run"
    paths, _, _ = _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    provenance = json.loads(paths["provenance"].read_text(encoding="utf-8"))
    validate_evaluation_evidence(run_dir, summary, provenance)
    note = (
        "stage 1: folder '01_stance' predates the rename of its stage id, so it does not resolve: 'stance' "
        "was renamed to 'hold' (decision D-D82); results saved under a retired stage id are not migrated"
    )
    (run_dir / "01_stance").mkdir()
    validate_evaluation_evidence(run_dir, summary, provenance)
    (run_dir / "01_stance").rmdir()
    (run_dir / "stage1").rename(run_dir / "01_stance")
    with pytest.raises(ResultBundleError) as refused:
        validate_evaluation_evidence(run_dir, summary, provenance)
    assert str(refused.value) == note

    other = tmp_path / "other"
    stage_results, stage_configs = _complete_bundle_inputs(
        other,
        algorithm="PPO",
        dirname=lambda stage: "01_stance" if stage == 1 else _legacy_stage_dirname(stage),
    )
    with pytest.raises(ResultBundleError, match="result bundle is missing resolved stage configs") as refused:
        save_result_bundle(
            stage_results,
            stage_configs,
            VELOCIRAPTOR_MONGOLIENSIS,
            "PPO",
            42,
            other,
            backend="stable-baselines3",
            backend_version="test-backend-1.0",
            parallel_envs=4,
            evaluation_episodes=3,
            evaluation_seeds=[101, 102, 103],
            plant_identity=_plant_identity(VELOCIRAPTOR_MONGOLIENSIS),
            run_id="velociraptor_mongoliensis-anatomical-stable-baselines3-ppo-test",
        )
    assert str(refused.value).endswith(f"; {note}")

    live = tmp_path / "live"
    stage_results, stage_configs = _complete_bundle_inputs(live, algorithm="PPO")
    (live / "01_stance").mkdir()
    (live / "stage2" / "stage_config.json").unlink()
    with pytest.raises(ResultBundleError, match="result bundle is missing resolved stage configs") as refused:
        _save_bundle(live, stage_results, stage_configs)
    assert "predates the rename" not in str(refused.value)
    # The same stage's live folder, missing only its config: the old folder beside it is not blamed.
    (live / "stage2" / "stage_config.json").write_text("{}\n", encoding="utf-8")
    (live / "stage1" / "stage_config.json").unlink()
    with pytest.raises(ResultBundleError, match="result bundle is missing resolved stage configs") as refused:
        _save_bundle(live, stage_results, stage_configs)
    assert "predates the rename" not in str(refused.value)
    stage_results, stage_configs = _complete_bundle_inputs(tmp_path / "written", algorithm="PPO")
    (tmp_path / "written" / "01_stance").mkdir()
    assert _save_bundle(tmp_path / "written", stage_results, stage_configs)["summary"].is_file()


def _make_recovery_gated(
    run_dir: Path, stage: int = 1, *, task_sha256: str = _ANCESTOR_TASK_SHA256, episodes: int = 40
) -> dict[str, Any]:
    from environments.shared.curriculum.gate_resolver import build_gate_resolution, write_gate_resolution
    from environments.shared.curriculum.recovery_gate import RECOVERY_GATE_KIND, RecoveryGateThresholds

    from .recovery_panel_helpers import HORIZON, recovery_panel, synthetic_judge

    config_path = run_dir / f"stage{stage}" / "stage_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    curriculum: dict[str, Any] = {
        "gate_schema_version": 1,
        "gate_kind": RECOVERY_GATE_KIND,
        "min_recovery_success_lcb": 0.30,
        "recovery_t_recover_steps": 100,
        "recovery_dwell_steps": 50,
        "min_paired_success_delta_lcb": 0.20,
        "min_eval_episodes": 40,
    }
    config["curriculum_kwargs"] = curriculum
    config["env_kwargs"]["max_episode_steps"] = HORIZON
    config["task_fingerprint"] = {"schema": "mesozoic.task-fingerprint/v2", "task_sha256": task_sha256}
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    thresholds = RecoveryGateThresholds(
        min_recovery_success_lcb=0.30,
        t_recover_steps=100,
        dwell_steps=50,
        min_eval_episodes=40,
        min_paired_success_delta_lcb=0.20,
    )
    resolution = build_gate_resolution(
        task_fingerprint={
            "task_sha256": task_sha256,
            "species": "tyrannosaurus_rex",
            "embodiment": "anatomical",
        },
        thresholds=thresholds,
        null_evidence={
            name: recovery_panel([False] * episodes, controller_id=name) for name in ("zero_action", "brace")
        },
        panel_seed_start=3042,
        evaluation_spec=synthetic_judge(task_sha256).evaluation_spec(),
    )
    write_gate_resolution(run_dir / f"stage{stage}", resolution)
    return curriculum


def _write_recovery_panel_csv(run_dir: Path, *, successes: list[bool], stage: int = 1) -> Path:
    from environments.shared.recovery_evaluation import RecoveryBinding, write_recovery_evidence

    from .recovery_panel_helpers import recovery_panel

    stage_dir = run_dir / f"stage{stage}"
    with (stage_dir / "evaluation_selected.csv").open(newline="", encoding="utf-8") as source:
        selected = next(csv.DictReader(source))
    binding = RecoveryBinding.from_resolution(
        json.loads((stage_dir / "gate_resolution.json").read_text(encoding="utf-8")),
        checkpoint_sha256=selected["checkpoint_sha256"],
        normalization_sha256=selected["normalization_sha256"],
    )
    return write_recovery_evidence(stage_dir, recovery_panel(successes, binding=binding))["episodes"]


def test_extended_recovery_panel_is_checked_before_training_and_at_audit(tmp_path, stable_provenance, monkeypatch):
    from environments.shared.harnesses import freeze_recovery_gate as freeze

    from .handoff_choice_helpers import handoff_pair, record_choice
    from .recovery_panel_helpers import MODEL, synthetic_judge

    judge = synthetic_judge(_ANCESTOR_TASK_SHA256)
    monkeypatch.setattr("environments.shared.recovery_calibration.load_recovery_calibration", lambda model_id: judge)
    monkeypatch.setattr(freeze, "stage_task_fingerprint", lambda *_: {"task_sha256": _ANCESTOR_TASK_SHA256})
    run = tmp_path / "run"
    results, configs = _complete_bundle_inputs(run, algorithm="PPO", model_id=MODEL)
    curriculum = _make_recovery_gated(run, episodes=41)
    _write_recovery_panel_csv(run, successes=[True] * 41)
    paths = _save_bundle(run, results, configs, MODEL)
    summary = json.loads(paths["summary"].read_text())
    provenance = summary["provenance"]
    provenance["seed_roles"]["training"] = provenance["training_seed"] = 3082
    paths["provenance"].write_text(json.dumps(provenance))
    with pytest.raises(freeze.GateResolutionError, match="training seed 3082"):
        freeze.validate_recovery_resolution(run / "stage1", model_id=MODEL)
    with pytest.raises(ResultBundleError, match="training seed 3082"):
        validate_evaluation_evidence(run, summary, provenance)
    provenance["seed_roles"]["training"] = provenance["training_seed"] = 3083
    validate_evaluation_evidence(run, summary, provenance)
    paths["provenance"].write_text(json.dumps(provenance))
    stage = run / "stage1"
    with pytest.raises(freeze.GateResolutionError, match="handoff_selection reuses the training seed 3083"):
        freeze.roll_recovery_selection(stage, [], model_id=MODEL, seed_start=3083)
    handoff_pair(stage)
    record_choice(
        stage, curriculum, model_id=MODEL, stage=1, task_sha256=_ANCESTOR_TASK_SHA256, episodes=41, seed_start=3083
    )
    with pytest.raises(ResultBundleError, match="handoff_selection reuses the training seed 3083"):
        validate_evaluation_evidence(run, summary, provenance)


def test_recovery_gate_pass_requires_frozen_resolution_and_passing_panel(
    tmp_path: Path,
    stable_provenance: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression (B2): recover_quality/v1 must validate gate_resolution.json + recovery_episodes_policy.csv."""
    from .recovery_panel_helpers import synthetic_judge

    monkeypatch.setattr(
        "environments.shared.recovery_calibration.load_recovery_calibration",
        lambda model_id: synthetic_judge(_ANCESTOR_TASK_SHA256),
    )
    tyrannosaurus = ModelId("tyrannosaurus_rex", "anatomical")
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO", model_id=tyrannosaurus)
    _make_recovery_gated(run_dir)

    def _save() -> Any:
        return _save_bundle(run_dir, stage_results, stage_configs, tyrannosaurus)

    # Without recovery_episodes_policy.csv, publication must fail closed (never fall back to reward-and-length).
    with pytest.raises(ResultBundleError, match=r"recovery_episodes_policy\.csv is missing"):
        _save()

    # A claimed panel with only seed and success columns carries no measurements.
    panel_path = run_dir / "stage1" / "recovery_episodes_policy.csv"
    panel_path.write_text("panel_seed,success\n" + "".join(f"{seed},True\n" for seed in range(3042, 3082)))
    with pytest.raises(ResultBundleError, match="missing required columns"):
        _save()

    _write_recovery_panel_csv(run_dir, successes=[True] * 40)
    _rewrite_csv_column(panel_path, field="n_pushes", value="0")
    _rewrite_csv_column(panel_path, field="n_recovered", value="0")
    with pytest.raises(ResultBundleError, match="n_pushes"):
        _save()

    # With a failing recovery panel (only 2/40 recovered), publication must fail closed.
    _write_recovery_panel_csv(run_dir, successes=[True] * 2 + [False] * 38)
    with pytest.raises(ResultBundleError, match=r"publication gate fails recover_quality/v1"):
        _save()

    # With a passing panel (25/40 recovered vs 0/40 null), publication succeeds and requires certification_panel role.
    _write_recovery_panel_csv(run_dir, successes=[True] * 25 + [False] * 15)
    paths = _save()
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    provenance = json.loads(paths["provenance"].read_text(encoding="utf-8"))
    validate_evaluation_evidence(run_dir, summary, provenance)

    summary["stages"]["1"]["recovery_success_lcb"] = 1.0
    with pytest.raises(ResultBundleError, match="disagrees with the verified recovery panel"):
        validate_evaluation_evidence(run_dir, summary, provenance)
    del summary["stages"]["1"]["recovery_success_lcb"]

    # Recompute after each edit, even with the inventory re-sealed.
    shoves = panel_path.with_name("recovery_shoves_policy.csv")
    shoves.unlink()
    with pytest.raises(ResultBundleError, match=r"recovery_shoves_policy\.csv is missing"):
        validate_evaluation_evidence(run_dir, summary, provenance)
    for table, field, value in (
        (panel_path, "checkpoint_sha256", "sha256:" + "f" * 64),
        (shoves, "normalization_sha256", "sha256:" + "f" * 64),
        (panel_path, "resolution_sha256", "sha256:" + "f" * 64),
        (shoves, "task_sha256", "sha256:" + "f" * 64),
        (panel_path, "length", "1"),
        (panel_path, "terminated", "True"),
        (panel_path, "n_recovered", "0"),
        (panel_path, "safe_mask", "0" * 1000),
        (shoves, "panel_seed", "3043"),
        (shoves, "push_index", "1"),
        (shoves, "start_step", "110"),
        (shoves, "direction_x", "-1.0"),
        (shoves, "force_n", "0.0"),
        (shoves, "recovery_step", "111"),
    ):
        _write_recovery_panel_csv(run_dir, successes=[True] * 25 + [False] * 15)
        _rewrite_csv_cell(table, field=field, value=value)
        with pytest.raises(ResultBundleError, match="recover_quality/v1"):
            validate_evaluation_evidence(run_dir, summary, provenance)
    write_artifact_manifest(run_dir, status="complete")
    audit = audit_result_bundle(run_dir)
    assert any("recovery_step" in error for error in audit["errors"]), audit["errors"]

    _write_recovery_panel_csv(run_dir, successes=[True] * 25 + [False] * 15)
    del provenance["seed_roles"]["certification_panel"]
    with pytest.raises(ResultBundleError, match=r"certification_panel"):
        validate_evaluation_evidence(run_dir, summary, provenance)


def test_unknown_gate_kind_with_recorded_pass_fails_closed(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """Regression (B2): an unknown gate_kind must not fall back to the legacy reward-and-length loop."""
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    config_path = run_dir / "stage1" / "stage_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["curriculum_kwargs"] = {"gate_kind": "future_gate/v99", "min_avg_reward": 1.0}
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    with pytest.raises(ResultBundleError, match=r"unrecognized gate_kind 'future_gate/v99'"):
        _save_bundle(run_dir, stage_results, stage_configs)


@pytest.mark.parametrize("bad_horizon", [True, 0, -5, 100.5, "1000"])
def test_malformed_max_episode_steps_refuses_stance_panel(
    tmp_path: Path,
    stable_provenance: None,
    bad_horizon: Any,
) -> None:
    run_dir = tmp_path / "run"
    stage_results, stage_configs = _complete_bundle_inputs(run_dir, algorithm="PPO")
    _make_stance_gated(run_dir)
    config_path = run_dir / "stage1" / "stage_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["env_kwargs"]["max_episode_steps"] = bad_horizon
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_stance_panel(run_dir, _stance_panel_rows(duty=0.0))

    with pytest.raises(ResultBundleError, match=r"max_episode_steps"):
        _save_bundle(run_dir, stage_results, stage_configs)


def test_validate_evaluation_evidence_resolves_semantic_and_numeric_stage_key_aliases(
    tmp_path: Path,
    stable_provenance: None,
) -> None:
    """Regression (B6): mixed 'hold' vs '1' keys in selected_checkpoints/deliverables must still enforce hash checks."""
    run_dir = tmp_path / "run"
    paths, _, _ = _complete_bundle(run_dir, algorithm="PPO", backend="stable-baselines3")
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    provenance = json.loads(paths["provenance"].read_text(encoding="utf-8"))

    # Rename stage "1" to its semantic alias "hold" in selected_checkpoints and deliverables.
    provenance["selected_checkpoints"]["hold"] = provenance["selected_checkpoints"].pop("1")
    provenance["deliverables"]["hold"] = provenance["deliverables"].pop("1")
    validate_evaluation_evidence(run_dir, summary, provenance)

    # Tampering the aliased deliverable hash must still be caught.
    provenance["selected_checkpoints"]["hold"]["model_hash"] = "sha256:" + "0" * 64
    with pytest.raises(ResultBundleError, match=r"not the certified selected checkpoint"):
        validate_evaluation_evidence(run_dir, summary, provenance)
