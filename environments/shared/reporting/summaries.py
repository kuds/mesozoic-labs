"""Build the public summary of the certified deliverables in a training run."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..curriculum.command_tracking_evidence import COMMAND_TRACKING_SUMMARY_KEYS
from ..curriculum.command_tracking_gate import COMMAND_TRACKING_GATE_KIND
from ..model_id import ModelId
from ..result_schema import GATE_IDENTITY_FIELDS
from .formatting import (
    _optional_metric,
    format_duration_hms,
    hold_panel_columns,
    parse_optional_bool,
    stage_metric_values,
)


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
        **stage_metric_values(result, target="summary"),
        "training_time": format_duration_hms(duration),
        "stage_passed": passed,
        "publication_gate_passed": passed,
    }
    # A stage may be judged under new thresholds after training. Carry both
    # identities where available, preserving absent keys on older records.
    for key in GATE_IDENTITY_FIELDS:
        if key in result:
            stage_summary[key] = result[key]
    hold = hold_panel_columns(result.get("gate_kind"), result, result.get("judged_curriculum", {}))
    stage_summary.update({key: value for key, value in hold.items() if value is not None})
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
    *,
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Project finalized provenance and stage data into a summary for a publishable bundle.

    The headline reward belongs to the primary certified deliverable, even when a later stage failed.
    """
    from ..result_bundle.naming import sb3_output_identity
    from ..result_schema import RESULT_SCHEMA_VERSION, bundle_status_for, primary_deliverable_key
    from ..stage_manifest import load_stage_manifest

    public_algorithm, public_backend = sb3_output_identity(provenance["algorithm"], provenance["backend"])
    model_id = ModelId.from_record(provenance)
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
    deliverables = provenance.get("deliverables")
    if not isinstance(deliverables, Mapping):
        raise ValueError("a summary requires finalized provenance with a deliverables map")
    target = provenance["target_deliverable"]
    verdicts = {key: stage["stage_passed"] for key, stage in stages.items()}
    bundle_status = bundle_status_for(deliverables, model_id=model_id, target=target, stages=verdicts)
    primary_key = primary_deliverable_key(deliverables, model_id=model_id, target=target)
    if primary_key is None:
        raise ValueError("a summary needs at least one certified deliverable")
    final_stage_key = manifest.resolve(_stage_reference(primary_key)).key
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "bundle_status": bundle_status,
        **model_id.record(),
        "algorithm": public_algorithm,
        "backend": public_backend,
        "backend_version": provenance["backend_version"],
        "hardware": provenance["hardware"],
        "seed": provenance["training_seed"],
        "date": provenance["captured_at"].split("T", maxsplit=1)[0],
        "parallel_envs": provenance["parallel_envs"],
        "run_id": provenance["run_id"],
        "plant_identity": dict(provenance["plant_identity"]),
        "stages": stages,
        "total_timesteps": total_timesteps,
        "total_training_time_seconds": round(total_duration, 1),
        "total_training_time": format_duration_hms(total_duration),
        "final_avg_reward": stages[final_stage_key]["final_eval_reward"],
        "provenance": dict(provenance),
    }
