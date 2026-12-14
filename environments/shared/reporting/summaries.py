"""``summary.json`` construction (result schema v4).

Turns in-memory stage results into the backend-independent public result
summary, including its provenance block.  When the provenance carries the
schema-v4 ``deliverables`` map (``save_result_bundle``'s finalization), the
bundle status and the headline reward follow the certified deliverables and
the run's target; without it (the ``save_results_json`` compatibility
wrapper) the historical advancing-stage fallback holds verbatim."""

from __future__ import annotations

import json as _json
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..curriculum.command_tracking_evidence import COMMAND_TRACKING_SUMMARY_KEYS
from ..curriculum.command_tracking_gate import COMMAND_TRACKING_GATE_KIND
from ..file_io import atomic_write_text
from ..model_id import ModelId
from .formatting import _optional_metric, format_duration_hms, parse_optional_bool


def _backend_version(algorithm: str) -> "str | None":
    """Installed version of the training backend, or ``None`` if undetectable."""
    package = "jax" if algorithm.upper().startswith("JAX") else "stable_baselines3"
    try:
        from importlib.metadata import version

        return version(package)
    except Exception:  # noqa: BLE001
        return None


def _run_provenance(overrides: "Mapping[str, Any] | None" = None) -> dict[str, Any]:
    """Build a summary ``provenance`` block, recording the repository commit.

    Defaults are conservative: a freshly generated summary is ``historical`` /
    ``unverified``. Per the results contract, ``current`` or ``verified`` may
    only be claimed once the model hash, config hash, backend version, and
    evaluation-episode count are all recorded. The repository commit is filled
    automatically so a generated summary ties back to the exact code revision;
    callers with full identity can pass ``overrides`` to complete and certify it.
    """
    from ..config import get_git_commit

    provenance: dict[str, Any] = {
        "model_revision_status": "historical",
        "verification_status": "unverified",
        "evaluation_episodes": None,
        "repository_commit": get_git_commit(),
        "model_hash": None,
        "config_hash": None,
    }
    if overrides:
        provenance.update(overrides)
    return provenance


def _stage_reference(value: Any) -> "int | str":
    """Normalize a stage-result ``stage`` value to its canonical reference.

    Integers and their decimal spellings are legacy stage numbers; any
    other non-empty string is a semantic stage id (recover).  Booleans and
    everything else fail closed — a stage result whose stage cannot be
    named must not be exported under a guessed one.
    """
    if isinstance(value, bool):
        raise ValueError(f"invalid stage reference {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    if isinstance(value, str) and value.strip():
        return value
    raise ValueError(f"invalid stage reference {value!r}")


def _canonical_stage_summary(result: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize one in-memory stage result to the public summary shape."""
    stage = _stage_reference(result["stage"])
    duration = float(result.get("duration_seconds", 0.0))
    passed = parse_optional_bool(result.get("publication_gate_passed"))
    if passed is None:
        raise ValueError(f"stage {stage} is missing an explicit boolean publication_gate_passed value")

    stage_summary: dict[str, Any] = {
        "name": str(result.get("name") or f"Stage {stage}"),
        "description": str(result.get("description") or f"Curriculum stage {stage}"),
        "timesteps": int(result["timesteps"]),
        "best_eval_reward": _optional_metric(result.get("best_eval_reward"), digits=2),
        "best_eval_std": _optional_metric(result.get("best_eval_std"), digits=2),
        "best_eval_step": _optional_metric(
            result.get("best_eval_timestep", result.get("best_eval_step")),
        ),
        "final_eval_reward": _optional_metric(result.get("mean_reward"), digits=2),
        "final_eval_std": _optional_metric(result.get("std_reward"), digits=2),
        "avg_episode_length": _optional_metric(result.get("mean_episode_length"), digits=1),
        "avg_episode_length_std": _optional_metric(result.get("std_episode_length"), digits=1),
        "avg_forward_vel": _optional_metric(result.get("mean_forward_vel"), digits=3),
        "avg_forward_vel_std": _optional_metric(result.get("std_forward_vel"), digits=3),
        "mean_distance_traveled": _optional_metric(result.get("mean_distance_traveled"), digits=3),
        "mean_success_rate": _optional_metric(result.get("mean_success_rate"), digits=4),
        "training_time_seconds": round(duration, 1),
        "training_time": format_duration_hms(duration),
        "stage_passed": passed,
        "publication_gate_passed": passed,
    }
    # Provenance for the verdict above: which gate it was earned under
    # (review SS5), as recorded by _apply_stage_gate (and, in older records,
    # by the JAX stage writer D-D17 retired) from the stage's curriculum
    # config.  Omitted — not nulled — for a producer that predates the key,
    # so a reader can tell "unrecorded" from "declared none".
    for key in ("gate_kind", "gate_schema_version"):
        if key in result:
            stage_summary[key] = result[key]
    selected_metrics = {
        "selected_model_reward": ("best_model_reward", 2),
        "selected_model_reward_std": ("best_model_std_reward", 2),
        "selected_model_episode_length": ("best_model_length", 1),
        "selected_model_episode_length_std": ("best_model_std_length", 1),
        "selected_model_forward_vel": ("best_model_fwd_vel", 3),
        "selected_model_forward_vel_std": ("best_model_std_fwd_vel", 3),
        "selected_model_distance": ("best_model_distance", 3),
        "selected_model_success_rate": ("best_model_success_rate", 4),
    }
    for output_key, (result_key, digits) in selected_metrics.items():
        if result_key in result:
            stage_summary[output_key] = _optional_metric(result.get(result_key), digits=digits)
    # command_tracking/v1 (decision D-D61): the profile and each family's
    # counts and bounds the post-stage judgement re-derived, under their
    # stage-result names, which the catalog headline reads (the walk profile's
    # command_cruise_success_lcb and command_stand_success_fraction, the
    # follow profile's command_follow_success_lcb).  Only for a result that carries
    # them -- a stage of any other kind keeps its row exactly -- and only
    # from an admitted report (_apply_stage_gate copies nothing from a
    # refused one), so a summary never states a number the judge refused.
    if result.get("gate_kind") == COMMAND_TRACKING_GATE_KIND:
        for key in COMMAND_TRACKING_SUMMARY_KEYS:
            if key not in result:
                continue
            value = result.get(key)
            if key == "command_profile":
                stage_summary[key] = value if isinstance(value, str) else None
            else:
                stage_summary[key] = _optional_metric(value, digits=None if key.endswith(_COUNT_SUFFIXES) else 4)
    return stage_summary


#: The command-tracking summary keys that are counts, written as whole numbers (the rest are bounds, at 4 digits).
_COUNT_SUFFIXES = ("_episodes", "_successes", "_falls")


def build_result_summary(
    stage_results_list: Sequence[Mapping[str, Any]],
    model_id: ModelId,
    algorithm: str,
    seed: int,
    *,
    hardware: str = "Google Colab",
    provenance: Mapping[str, Any] | None = None,
    backend: str | None = None,
    backend_version: str | None = None,
    parallel_envs: int | None = None,
    run_id: str | None = None,
    result_date: str | None = None,
    plant_identity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one backend-independent result summary from normalized stage data.

    With a *provenance* override carrying ``deliverables`` (the bundle
    writer's finalization) ``bundle_status`` is
    :func:`~environments.shared.result_schema.bundle_status_for` of that map
    and the recorded ``target_deliverable``, and ``final_avg_reward`` is the
    PRIMARY deliverable's ``final_eval_reward`` — the same checkpoint
    ``selected_model_path`` names, never a failed leaf's.  The writer only
    builds a summary when at least one deliverable is certified, so the
    primary is never null there.  Without the map, the historical fallback:
    complete iff every advancing stage is present, headline = the last
    advancing stage present (else the last stage).
    """
    from ..result_bundle import canonical_algorithm, canonical_backend
    from ..result_schema import RESULT_SCHEMA_VERSION, bundle_status_for, primary_deliverable_key
    from ..stage_manifest import load_stage_manifest

    if not stage_results_list:
        raise ValueError("at least one stage result is required")
    # Stage keys and their order come from the model's stage manifest: legacy
    # stages keep their historical decimal keys, semantic stages (recover)
    # their ids, and the dict is built in manifest position order — never by
    # int() on the key, which the manifest migration retired.
    manifest = load_stage_manifest(model_id)
    keyed_results: list[tuple[Any, Mapping[str, Any]]] = []
    for result in stage_results_list:
        entry = manifest.resolve(_stage_reference(result["stage"]))
        keyed_results.append((entry, result))
    keyed_results.sort(key=lambda pair: pair[0].position)
    stages: dict[str, dict[str, Any]] = {}
    for entry, result in keyed_results:
        if entry.key in stages:
            raise ValueError(f"duplicate stage result: {entry.key}")
        stages[entry.key] = _canonical_stage_summary(result)

    total_duration = sum(float(stage["training_time_seconds"] or 0.0) for stage in stages.values())
    total_timesteps = sum(int(result["timesteps"]) for result in stage_results_list)
    deliverables = provenance.get("deliverables") if provenance is not None else None
    if isinstance(deliverables, Mapping):
        # Schema v4: status and headline follow the certified deliverables
        # and the target the run aimed at (bundles.py's finalization).
        target = provenance.get("target_deliverable") if provenance is not None else None
        verdicts = {key: stage["stage_passed"] for key, stage in stages.items()}
        bundle_status = bundle_status_for(deliverables, model_id=model_id, target=target, stages=verdicts)
        primary_key = primary_deliverable_key(deliverables, model_id=model_id, target=target)
        if primary_key is None:
            raise ValueError("a summary with a deliverables map needs at least one certified deliverable")
        final_stage_key = manifest.resolve(_stage_reference(primary_key)).key
    else:
        # The headline reward is the terminal ADVANCING stage's; a trailing
        # non-advancing pilot must not redefine it.  Falls back to the last
        # stage present so a recover-only partial summary stays writable.
        advancing_keys = [entry.key for entry, _ in keyed_results if entry.legacy_number is not None]
        final_stage_key = advancing_keys[-1] if advancing_keys else keyed_results[-1][0].key
        complete = {entry.id for entry, _ in keyed_results} >= {entry.id for entry in manifest.advancing_stages}
        bundle_status = "complete" if complete else "partial"
    public_algorithm = canonical_algorithm(algorithm)
    public_backend = canonical_backend(algorithm, backend)
    summary: dict[str, Any] = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "bundle_status": bundle_status,
        **model_id.record(),
        "algorithm": public_algorithm,
        "backend": public_backend,
        "backend_version": backend_version
        if backend_version is not None
        else _backend_version("JAX_PPO" if public_backend == "jax-mjx" else public_algorithm),
        "hardware": hardware,
        "seed": seed,
        "date": result_date or datetime.now().strftime("%Y-%m-%d"),
        "stages": stages,
        "total_timesteps": total_timesteps,
        "total_training_time_seconds": round(total_duration, 1),
        "total_training_time": format_duration_hms(total_duration),
        "final_avg_reward": stages[final_stage_key]["final_eval_reward"],
        "provenance": _run_provenance(provenance),
    }
    if parallel_envs is not None:
        summary["parallel_envs"] = parallel_envs
    if run_id is not None:
        summary["run_id"] = run_id
    effective_plant_identity = plant_identity
    if effective_plant_identity is None:
        candidate = stage_results_list[-1].get("plant_identity")
        if isinstance(candidate, Mapping):
            effective_plant_identity = candidate
    if effective_plant_identity is not None:
        summary["plant_identity"] = dict(effective_plant_identity)
    return summary


def save_results_json(
    stage_results_list: list[dict[str, Any]],
    model_id: ModelId,
    algorithm: str,
    seed: int,
    results_dir: "str | Path",
    hardware: str = "Google Colab",
    provenance: "Mapping[str, Any] | None" = None,
    *,
    backend: str | None = None,
    backend_version: str | None = None,
    parallel_envs: int | None = None,
    run_id: str | None = None,
    result_date: str | None = None,
    plant_identity: Mapping[str, Any] | None = None,
) -> Path:
    """Save a schema-v4 ``summary.json`` to *results_dir*.

    This compatibility wrapper can write partial summaries.  The canonical
    :func:`save_result_bundle` workflow publishes ``summary.json`` whenever
    at least one deliverable is certified.
    """
    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)
    summary = build_result_summary(
        stage_results_list,
        model_id,
        algorithm,
        seed,
        hardware=hardware,
        provenance=provenance,
        backend=backend,
        backend_version=backend_version,
        parallel_envs=parallel_envs,
        run_id=run_id,
        result_date=result_date,
        plant_identity=plant_identity,
    )
    summary_path = results_path / "summary.json"
    # Atomic on Drive/GCS mounts, like the bundle writers (review ER5).
    atomic_write_text(summary_path, _json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary_path
