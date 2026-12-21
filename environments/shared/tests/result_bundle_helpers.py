"""Shared builders for the result-bundle test modules.

``test_result_bundle_*.py`` each cover one submodule of
``environments.shared.result_bundle``; these builders assemble the on-disk
run directories they all operate on.  ``_canonical_summary`` is the complete
canonical summary ``test_result_summaries.py`` and ``test_result_schema_v4.py``
validate, built on :data:`HISTORICAL_SUMMARY`, a complete schema-5 historical
summary kept here since ``results/`` holds none (decision D-D59).
"""

from __future__ import annotations

import csv
import json
from copy import deepcopy
from pathlib import Path
from typing import Any, TypedDict, cast

from environments.shared.config import env_kwargs_record, load_stage_config
from environments.shared.curriculum.gate_schema import gate_config_view
from environments.shared.episode_outcome import course_panel
from environments.shared.model_id import ModelId
from environments.shared.reporting import save_evaluation_episodes, save_result_bundle
from environments.shared.result_bundle import (
    ANCESTOR_RECORD_NAME,
    ANCESTOR_RECORD_SCHEMA,
    ANCESTORS_DIRNAME,
    initialize_result_bundle,
    sha256_file,
    write_gate_verdict,
)
from environments.shared.result_metrics import COURSE_COUNTS
from environments.shared.run_layout import (
    ARTIFACT_LAYOUT,
    ARTIFACT_LAYOUT_KEY,
    REPORT_LAYOUT,
    REPORT_LAYOUT_KEY,
    RunLayout,
    StageLayout,
)
from environments.shared.stage_manifest import load_stage_manifest, stage_label

from .reporting_helpers import make_plant_identity

_COMMIT = "a" * 40
#: The task fingerprint a reused ancestor carries in every record of it.
_ANCESTOR_TASK_SHA256 = "sha256:" + "7" * 64
#: The run the reused trunk came from (its provenance run_id).
_TRUNK_RUN_ID = "velociraptor_mongoliensis-anatomical-stable-baselines3-ppo-trunk"
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
#: The model every synthetic bundle names unless a test passes another.
VELOCIRAPTOR_MONGOLIENSIS = ModelId("velociraptor_mongoliensis", "anatomical")
#: The advancing stages of every committed manifest: hold and locomote (decision D-D59 removed legacy 3).
ADVANCING_STAGES: "tuple[int, ...]" = (1, 2)

#: The run id the historical fixture's deliverable records replicate, and the canonical fixture's ``run_id``.
_HISTORICAL_RUN_ID = "velociraptor_mongoliensis-anatomical-stable-baselines3-ppo-test"


def _historical_deliverable(stage: int) -> dict[str, Any]:
    """The deliverable record of one stage of :data:`HISTORICAL_SUMMARY`: certified under the reward gate its row
    passed, on the checkpoint ``_canonical_summary`` selects for that stage."""
    return {
        "model_path": f"stage{stage}/models/best_model.zip",
        "model_hash": "sha256:" + ("b" if stage == ADVANCING_STAGES[-1] else "e") * 64,
        "normalization_hash": "sha256:" + "f" * 64,
        "gate_kind": "reward_and_length/v1",
        "certified": True,
        "replication": {"count": 1, "runs": [{"run_id": _HISTORICAL_RUN_ID, "training_seed": 42}]},
    }


#: A complete schema-5 historical summary for the velociraptor (decision D-D63 retired schema 2, the integer-stage
#: form the curated summaries had).  Its two stage rows are the hold and locomote rows of the 2026-03 PPO summary that
#: ``results/`` held until decision D-D59 deleted it with the hunt nodes (``git show
#: 6c9982d81c8a:results/velociraptor_mongoliensis/anatomical/ppo/summary.json``, a schema-2 summary); that summary's
#: stage-3 hunt row is left out and the run totals are re-summed over the two stages, so the validators' totals
#: checks hold.  Its provenance is historical and unverified with null identifiers, as curated, plus what schema 5
#: publishes by: the model, the backend and a deliverable record per stage (both certified under the reward gate
#: their rows passed; the rows record no gate kind, as curated), the locomote stage the target and the primary.  A
#: test fixture only: nothing publishes it.
HISTORICAL_SUMMARY: dict[str, Any] = {
    "schema_version": 5,
    "bundle_status": "complete",
    "provenance": {
        "model_revision_status": "historical",
        "verification_status": "unverified",
        "evaluation_episodes": None,
        "repository_commit": None,
        "model_hash": None,
        "config_hash": None,
        **VELOCIRAPTOR_MONGOLIENSIS.record(),
        "backend": "stable-baselines3",
        "deliverables": {str(stage): _historical_deliverable(stage) for stage in ADVANCING_STAGES},
        "primary_deliverable": str(ADVANCING_STAGES[-1]),
        "target_deliverable": str(ADVANCING_STAGES[-1]),
    },
    "species": "velociraptor_mongoliensis",
    "embodiment": "anatomical",
    "algorithm": "PPO",
    "backend": "stable-baselines3",
    "backend_version": None,
    "hardware": "Google Colab",
    "seed": 42,
    "parallel_envs": 4,
    "date": "2026-03-15",
    "stages": {
        "1": {
            "name": "balance",
            "description": "Learn to stand and balance without falling",
            "timesteps": 6000000,
            "best_eval_reward": 1964.43,
            "best_eval_std": 27.39,
            "best_eval_step": 5750000,
            "final_eval_reward": 1839.99,
            "final_eval_std": 252.17,
            "avg_episode_length": 969.5,
            "avg_episode_length_std": 126.7,
            "avg_forward_vel": 0.11,
            "avg_forward_vel_std": 0.07,
            "training_time_seconds": 10645,
            "training_time": "2:57:25",
            "stage_passed": True,
        },
        "2": {
            "name": "locomotion",
            "description": "Learn forward walking/running",
            "timesteps": 8000000,
            "best_eval_reward": 2678.68,
            "best_eval_std": 4.07,
            "best_eval_step": 7750000,
            "final_eval_reward": 2677.51,
            "final_eval_std": 5.86,
            "avg_episode_length": 1000.0,
            "avg_episode_length_std": 0.0,
            "avg_forward_vel": 3.47,
            "avg_forward_vel_std": 0.02,
            "training_time_seconds": 16555,
            "training_time": "4:35:55",
            "stage_passed": True,
        },
    },
    "total_timesteps": 14000000,
    "total_training_time_seconds": 27200,
    "total_training_time": "7:33:20",
    "final_avg_reward": 2677.51,
}


class _InitializeResultBundleKwargs(TypedDict):
    model_id: ModelId
    algorithm: str
    backend: str
    seed: int
    evaluation_seeds: list[int]
    evaluation_episodes: int
    parallel_envs: int
    plant_identity: dict[str, Any]
    run_id: str
    captured_at: str


def _managed_hold_stage(run_dir: Path, run_id: str) -> Path:
    """Set the current layout for live training tests that only need a run ID and a stage path."""
    run_dir.mkdir(parents=True)
    provenance = {"run_id": run_id, ARTIFACT_LAYOUT_KEY: ARTIFACT_LAYOUT, REPORT_LAYOUT_KEY: REPORT_LAYOUT}
    (run_dir / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
    return RunLayout(run_dir).stages_dir / "01_hold"


def _initialize_flat_bundle(run_dir: Path, **kwargs: Any) -> Path:
    """Reconstruct a historical run with local reports and flat stages before sealing it."""
    path = initialize_result_bundle(run_dir, **kwargs)
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.pop("artifact_layout", None):
        path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _plant_identity(model_id: ModelId = VELOCIRAPTOR_MONGOLIENSIS) -> dict[str, Any]:
    model_path = model_id.asset_path(Path("environments")).as_posix()
    return make_plant_identity(**model_id.record(), model_path=model_path).to_dict()


def _stage_result(
    stage: "int | str",
    *,
    model_path: Path | None = None,
    magnitude: int | None = None,
    model_id: ModelId = VELOCIRAPTOR_MONGOLIENSIS,
) -> dict[str, Any]:
    # ``magnitude`` decouples the synthetic metric values from the stage
    # REFERENCE, which since the manifest migration may be a semantic id
    # (recover) rather than a legacy number.  Integer stages keep their
    # historical stage-derived values so every existing assertion holds.
    if magnitude is None:
        if not isinstance(stage, int):
            raise ValueError(f"semantic stage {stage!r} needs an explicit magnitude")
        magnitude = stage
    result: dict[str, Any] = {
        "stage": stage,
        "name": f"Stage {stage}",
        "description": f"Description for stage {stage}",
        "timesteps": magnitude * 100_000,
        "duration_seconds": magnitude * 10.0,
        "mean_reward": 50.0 + magnitude,
        "std_reward": 2.0,
        "mean_episode_length": 200.0 + magnitude,
        "std_episode_length": 4.9,
        "mean_forward_vel": 0.25 * magnitude,
        "std_forward_vel": 0.05,
        "mean_distance_traveled": 1.5 * magnitude,
        "mean_success_rate": magnitude / 3,
        "best_eval_reward": 75.0 + magnitude,
        "best_eval_std": 1.5,
        "best_eval_length": 210.0 + magnitude,
        "best_eval_timestep": magnitude * 90_000,
        "best_model_reward": float(magnitude + 1),
        "best_model_std_reward": 0.82,
        "best_model_length": 110.0,
        "best_model_std_length": 8.2,
        "best_model_fwd_vel": 0.2,
        "best_model_std_fwd_vel": 0.082,
        "best_model_distance": 2.0,
        "best_model_success_rate": 0.6667,
        "gate_passed": True,
        "publication_gate_passed": True,
        "plant_identity": _plant_identity(model_id),
    }
    if model_path is not None:
        result["model_path"] = str(model_path)
    return result


def _stage_config(
    stage: "int | str",
    algorithm: str,
    *,
    curriculum: dict[str, Any] | None = None,
    magnitude: int | None = None,
) -> dict[str, Any]:
    if magnitude is None:
        magnitude = stage if isinstance(stage, int) else 1
    return {
        "name": f"Stage {stage}",
        "description": f"Description for stage {stage}",
        "env_kwargs": {"forward_vel_weight": float(magnitude)},
        f"{algorithm.lower()}_kwargs": {"learning_rate": 3e-4},
        "curriculum_kwargs": dict(curriculum) if curriculum is not None else {"min_avg_reward": 1.0},
    }


def _legacy_stage_dirname(stage: "int | str") -> str:
    # stage{N} for legacy numbers; the bare id for semantic stages
    # (stage_manifest.stage_label semantics — "recover", never a minted
    # "stagerecover").
    return f"stage{stage}" if isinstance(stage, int) else str(stage)


def _write_stage_configs(
    run_dir: Path,
    stage_configs: "dict[int | str, dict[str, Any]]",
    dirname=_legacy_stage_dirname,
    model_id: ModelId = VELOCIRAPTOR_MONGOLIENSIS,
) -> None:
    stages = RunLayout(run_dir).stages_dir
    for stage, config in stage_configs.items():
        config_dir = StageLayout(stages / dirname(stage)).config
        config_dir.mkdir(parents=True, exist_ok=True)
        algorithm = "SAC" if "sac_kwargs" in config else "PPO"
        saved_config = {
            **config,
            **model_id.record(),
            "stage": stage,
            "algorithm": algorithm,
            "plant_identity": _plant_identity(model_id),
            "task_fingerprint": {"schema": "mesozoic.task-fingerprint/v2", "task_sha256": _ANCESTOR_TASK_SHA256},
        }
        if model_id.species == "allosaurus_fragilis":
            # The audit replays the reset requests from the recorded environment.
            saved_config["reward_weights"] = env_kwargs_record(saved_config.pop("env_kwargs"))
        (config_dir / "stage_config.json").write_text(
            json.dumps(saved_config, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


def _snapshot_files(root: Path) -> dict[Path, bytes]:
    return {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}


def _rewrite_csv_cell(path: Path, *, field: str, value: str) -> None:
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])
    assert rows
    assert field in fieldnames
    rows[0][field] = value
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _rewrite_csv_column(path: Path, *, field: str, value: str | None) -> None:
    """Set *field* on every row, or drop the column entirely when *value* is None."""
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])
    assert field in fieldnames
    if value is None:
        fieldnames.remove(field)
        for row in rows:
            del row[field]
    else:
        for row in rows:
            row[field] = value
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _set_evaluation_task(stage_dir: Path, task_sha256: str) -> None:
    """Keep both synthetic panels aligned when a fixture substitutes a different task."""
    for label in ("selected", "final"):
        panel = StageLayout(stage_dir).evaluation / f"evaluation_{label}.csv"
        _rewrite_csv_column(panel, field="task_sha256", value=task_sha256)


def _complete_bundle_inputs(
    run_dir: Path,
    *,
    algorithm: str,
    dirname=_legacy_stage_dirname,
    model_id: ModelId = VELOCIRAPTOR_MONGOLIENSIS,
    stage_refs: "tuple[int | str, ...]" = ADVANCING_STAGES,
) -> "tuple[list[dict[str, Any]], dict[int | str, dict[str, Any]]]":
    # Metric magnitudes stay keyed to the legacy stages' historical values;
    # a semantic stage (recover) reuses magnitude 1 so its evaluation
    # evidence below reproduces the same aggregates its stage result claims.
    def _magnitude(stage: "int | str") -> int:
        return stage if isinstance(stage, int) else 1

    is_course = model_id.species == "allosaurus_fragilis"
    stage_configs: "dict[int | str, dict[str, Any]]" = {}
    for stage in stage_refs:
        if stage == "recover":
            # The pilot's real declaration: a recorded non-advancing gate.
            curriculum = {"gate_kind": "none/v1", "gate_schema_version": 1}
        else:
            curriculum = None
        stage_configs[stage] = _stage_config(stage, algorithm, curriculum=curriculum, magnitude=_magnitude(stage))
        if is_course:
            stage_configs[stage]["env_kwargs"] = load_stage_config(model_id, stage)["env_kwargs"]
    _write_stage_configs(run_dir, stage_configs, dirname=dirname, model_id=model_id)
    stages = RunLayout(run_dir).stages_dir
    stage_results = []
    for stage in stage_refs:
        magnitude = _magnitude(stage)
        selected_model = StageLayout(stages / dirname(stage)).checkpoints / "best_model.pkl"
        selected_model.parent.mkdir(parents=True, exist_ok=True)
        selected_model.write_bytes(f"selected model stage {stage}".encode())
        selected_vecnorm = selected_model.parent / "best_model_vecnorm.pkl"
        selected_vecnorm.write_bytes(f"selected normalization stage {stage}".encode())
        stage_result = _stage_result(stage, model_path=selected_model, magnitude=magnitude, model_id=model_id)
        stage_result["vecnorm_path"] = str(selected_vecnorm)
        if stage == "recover":
            # none/v1 refuses to pass; the pilot's honest verdict is False.
            stage_result["gate_passed"] = False
            stage_result["publication_gate_passed"] = False
        stage_results.append(stage_result)
    for stage_result in stage_results:
        stage = stage_result["stage"]
        magnitude = _magnitude(stage)
        final_reward = 50.0 + magnitude
        final_forward_velocity = 0.25 * magnitude
        final_distance = 1.5 * magnitude
        if is_course:
            # Seed 101 requests cruise, stand, cruise on the walk and no course on Hold or Recover.
            # Neither checkpoint's synthetic path is long enough to finish the 8 m course.
            final_successes: list[bool | None] = [None] * 3 if stage in (1, "hold", "recover") else [False, None, False]
            selected_successes = final_successes
            panel = course_panel(final_successes)
            stage_result.pop("mean_success_rate")
            stage_result.update(panel)
            stage_result["best_model_success_rate"] = panel.get("mean_success_rate", "")
            stage_result.update({f"best_model_{key}": panel[key] for key in COURSE_COUNTS})
        else:
            final_successes = [episode < magnitude for episode in range(3)]
            selected_successes = [False, True, True]
        model_dir = StageLayout(stages / dirname(stage)).checkpoints
        final_model = model_dir / f"{stage_label(stage)}_final.zip"
        final_model.write_bytes(f"final model stage {stage}".encode())
        final_vecnorm = model_dir / f"{stage_label(stage)}_final_vecnorm.pkl"
        final_vecnorm.write_bytes(f"final normalization stage {stage}".encode())
        save_evaluation_episodes(
            stages / dirname(stage),
            rewards=[
                final_reward - 2.449489743,
                final_reward,
                final_reward + 2.449489743,
            ],
            lengths=[194 + magnitude, 200 + magnitude, 206 + magnitude],
            forward_velocities=[
                final_forward_velocity - 0.061237244,
                final_forward_velocity,
                final_forward_velocity + 0.061237244,
            ],
            distances=[final_distance - 1.0, final_distance, final_distance + 1.0],
            successes=final_successes,
            course_panel=is_course,
            evaluation_seed=101,
            checkpoint_label="final",
            task_sha256=_ANCESTOR_TASK_SHA256,
            checkpoint_path=final_model,
            normalization_path=final_vecnorm,
        )
        save_evaluation_episodes(
            stages / dirname(stage),
            rewards=[float(magnitude), float(magnitude + 1), float(magnitude + 2)],
            lengths=[100, 110, 120],
            forward_velocities=[0.1, 0.2, 0.3],
            distances=[1.0, 2.0, 3.0],
            successes=selected_successes,
            course_panel=is_course,
            evaluation_seed=101,
            checkpoint_label="selected",
            task_sha256=_ANCESTOR_TASK_SHA256,
            checkpoint_path=model_dir / "best_model.pkl",
            normalization_path=model_dir / "best_model_vecnorm.pkl",
        )
    return stage_results, stage_configs


def _write_ancestor_record(
    run_dir: Path,
    stage: "int | str",
    *,
    model_id: ModelId = VELOCIRAPTOR_MONGOLIENSIS,
    passed: bool = True,
    parent_run_id: str = _TRUNK_RUN_ID,
    task_sha256: str = _ANCESTOR_TASK_SHA256,
    source_run_dir: Path | None = None,
) -> "tuple[Path, str]":
    """Write ``ancestors/<stage_id>/`` for a node reused from another run.

    Reproduces the ANCESTORS LAYOUT contract by hand — ``ancestor.json`` plus
    verbatim copies of the ancestor stage's ``gate_verdict.json``,
    ``stage_config.json``, ``task_fingerprint.json`` and
    ``plant_identity.json`` — so this helper pins the layout independently
    of the writer in ``environments.shared.ancestors``.  The ancestor's
    handoff pair lives OUTSIDE the bundle (the trunk run's directory); only
    its hashes travel.  Returns the record directory and the handoff
    checkpoint's sha256.
    """
    entry = load_stage_manifest(model_id).resolve(stage)
    source_root = source_run_dir if source_run_dir is not None else run_dir.parent / "trunk-run"
    source_stage_dir = source_root / _legacy_stage_dirname(stage)
    source_models = source_stage_dir / "models"
    source_models.mkdir(parents=True, exist_ok=True)
    checkpoint = source_models / "best_model.zip"
    if not checkpoint.exists():
        checkpoint.write_bytes(f"trunk checkpoint for {entry.id}".encode())
    normalization = source_models / "best_model_vecnorm.pkl"
    if not normalization.exists():
        normalization.write_bytes(f"trunk normalization for {entry.id}".encode())
    stage_config = {
        **_stage_config(stage, "PPO", magnitude=1),
        **model_id.record(),
        "stage": entry.reference,
        "algorithm": "PPO",
        "plant_identity": _plant_identity(model_id),
        "task_fingerprint": {"schema": "mesozoic.task-fingerprint/v2", "task_sha256": task_sha256},
    }
    (source_stage_dir / "stage_config.json").write_text(
        json.dumps(stage_config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_gate_verdict(
        source_stage_dir,
        model_id=model_id,
        stage=entry.reference,
        stage_id=entry.id,
        gate_kind="reward_and_length/v1",
        gate_schema_version=1,
        passed=passed,
        failures=[] if passed else ["min_avg_reward: evidence=0.5 threshold=1.0"],
        task_sha256=task_sha256,
        judged_by="reporting.stage_artifacts.generate_stage_artifacts",
        checkpoint=checkpoint,
        normalization=normalization,
        # D-A22: judged under the block the ancestor's config records.
        gate_config=gate_config_view(stage_config["curriculum_kwargs"]),
    )

    record_dir = run_dir / ANCESTORS_DIRNAME / entry.id
    record_dir.mkdir(parents=True, exist_ok=True)
    for name in ("gate_verdict.json", "stage_config.json"):
        (record_dir / name).write_bytes((source_stage_dir / name).read_bytes())
    (record_dir / "task_fingerprint.json").write_text(
        json.dumps(stage_config["task_fingerprint"], indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (record_dir / "plant_identity.json").write_text(
        json.dumps(_plant_identity(model_id), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    record = {
        "schema": ANCESTOR_RECORD_SCHEMA,
        "stage_id": entry.id,
        "stage_key": entry.key,
        "parent_run_id": parent_run_id,
        "source_run_dir": str(source_root),
        "source_stage_dir": str(source_stage_dir),
        "handoff": {
            "name": "best_model",
            "model_path": str(checkpoint),
            "model_sha256": sha256_file(checkpoint),
            "normalization_path": str(normalization),
            "normalization_sha256": sha256_file(normalization),
        },
        "task_sha256": task_sha256,
        "judged_by": "reporting.stage_artifacts.generate_stage_artifacts",
        "reused_at": "2026-09-06T12:00:00+00:00",
    }
    (record_dir / ANCESTOR_RECORD_NAME).write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return record_dir, sha256_file(checkpoint)


def _reused_trunk_bundle_inputs(
    run_dir: Path,
    *,
    reused: "tuple[int | str, ...]" = (1,),
    trained: "tuple[int | str, ...]" = (2,),
    model_id: ModelId = VELOCIRAPTOR_MONGOLIENSIS,
    reused_passed: bool = True,
) -> "tuple[list[dict[str, Any]], dict[int | str, dict[str, Any]]]":
    """A run that reused *reused* from another run and trained *trained* here.

    Writes an ``ancestors/<id>/`` record per reused node and, on the FIRST
    trained stage, the run-block lineage a reuse leaves behind:
    ``load_path`` outside the bundle, ``load_mode`` initialize_next_stage,
    ``parent_run_id`` and ``parent_checkpoint_sha256`` bound to the record.
    """
    stage_results, stage_configs = _complete_bundle_inputs(
        run_dir, algorithm="PPO", model_id=model_id, stage_refs=trained
    )
    hashes: dict[Any, str] = {}
    for stage in reused:
        record_dir, checkpoint_hash = _write_ancestor_record(run_dir, stage, model_id=model_id, passed=reused_passed)
        hashes[stage] = checkpoint_hash
    first_trained = trained[0]
    parent = load_stage_manifest(model_id).parent_of(first_trained)
    if parent is not None and parent.reference in hashes:
        config_path = run_dir / _legacy_stage_dirname(first_trained) / "stage_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["run"] = {
            "seed": 42,
            "n_envs": 4,
            "load_path": str(run_dir.parent / "trunk-run" / _legacy_stage_dirname(parent.reference) / "models"),
            "load_mode": "initialize_next_stage",
            "parent_task_sha256": _ANCESTOR_TASK_SHA256,
            "parent_checkpoint_sha256": hashes[parent.reference],
            "parent_run_id": _TRUNK_RUN_ID,
        }
        config["run"]["load_path"] += "/best_model"
        config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return stage_results, stage_configs


def _complete_bundle(
    run_dir: Path,
    *,
    algorithm: str,
    backend: str,
    dirname=_legacy_stage_dirname,
    model_id: ModelId = VELOCIRAPTOR_MONGOLIENSIS,
    stage_refs: "tuple[int | str, ...]" = ADVANCING_STAGES,
) -> "tuple[dict[str, Path], list[dict[str, Any]], dict[int | str, dict[str, Any]]]":
    stage_results, stage_configs = _complete_bundle_inputs(
        run_dir,
        algorithm=algorithm,
        dirname=dirname,
        model_id=model_id,
        stage_refs=stage_refs,
    )
    paths = save_result_bundle(
        stage_results,
        stage_configs,
        model_id,
        algorithm,
        42,
        run_dir,
        backend=backend,
        backend_version="test-backend-1.0",
        parallel_envs=4,
        evaluation_episodes=3,
        evaluation_seeds=[101, 102, 103],
        plant_identity=_plant_identity(model_id),
        run_id=f"{model_id.species}-{model_id.embodiment}-{backend}-{algorithm.lower()}-test",
    )
    return paths, stage_results, stage_configs


def _load_summary(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as summary_file:
        return cast(dict[str, Any], json.load(summary_file))


def _published_summary() -> dict[str, Any]:
    """A fresh copy of :data:`HISTORICAL_SUMMARY`, the complete schema-5 historical summary."""
    return deepcopy(HISTORICAL_SUMMARY)


def _canonical_plant_identity() -> dict[str, Any]:
    return make_plant_identity().to_dict()


def _canonical_summary() -> dict[str, Any]:
    summary = deepcopy(_published_summary())
    plant_identity = _canonical_plant_identity()
    summary.update(
        {
            "bundle_status": "complete",
            "run_id": _HISTORICAL_RUN_ID,
            "backend_version": "2.7.0",
            "plant_identity": plant_identity,
        }
    )
    summary["provenance"].update(
        {
            "evaluation_episodes": 30,
            "repository_commit": "a" * 40,
            "model_hash": "sha256:" + "b" * 64,
            "config_hash": "sha256:" + "c" * 64,
            "run_id": summary["run_id"],
            "species": summary["species"],
            "embodiment": summary["embodiment"],
            "algorithm": summary["algorithm"],
            "backend": summary["backend"],
            "backend_version": summary["backend_version"],
            "captured_at": f"{summary['date']}T12:00:00+00:00",
            "repository_dirty": False,
            "repository_patch_sha256": None,
            "training_seed": summary["seed"],
            "seed_roles": {
                "training": summary["seed"],
                "publication_evaluation": 3042,
            },
            "evaluation_protocols": {
                "publication_evaluation": {
                    "seed": 3042,
                    "episodes": 30,
                    "deterministic": True,
                }
            },
            "evaluation_seeds": [3042],
            "parallel_envs": summary["parallel_envs"],
            "hardware": summary["hardware"],
            "python_version": "3.12.11",
            "platform": "Linux-6.8.0-x86_64",
            "dependency_versions": {
                "mujoco": "3.10.0",
                "stable_baselines3": "2.7.0",
            },
            "plant_identity": plant_identity,
            "selected_checkpoints": {
                str(stage): {
                    "model_path": f"stage{stage}/models/best_model.zip",
                    "model_hash": "sha256:" + ("b" if stage == ADVANCING_STAGES[-1] else "e") * 64,
                    "normalization_path": f"stage{stage}/models/best_model_vecnorm.pkl",
                    "normalization_hash": "sha256:" + "f" * 64,
                }
                for stage in ADVANCING_STAGES
            },
            "selected_model_path": f"stage{ADVANCING_STAGES[-1]}/models/best_model.zip",
        }
    )
    for stage in summary["stages"].values():
        stage.setdefault("mean_distance_traveled", 0.0)
        stage.setdefault("mean_success_rate", 0.0)
        stage["publication_gate_passed"] = stage["stage_passed"]
        stage.update(
            {
                "selected_model_reward": stage["final_eval_reward"],
                "selected_model_reward_std": stage.get("final_eval_std", 0.0),
                "selected_model_episode_length": stage["avg_episode_length"],
                "selected_model_episode_length_std": stage.get("avg_episode_length_std", 0.0),
                "selected_model_forward_vel": stage["avg_forward_vel"],
                "selected_model_forward_vel_std": stage.get("avg_forward_vel_std", 0.0),
                "selected_model_distance": stage.get("mean_distance_traveled", 0.0),
                "selected_model_success_rate": stage.get("mean_success_rate", 0.0),
            }
        )
    return summary
