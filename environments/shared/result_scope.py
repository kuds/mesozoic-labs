"""Certification scope for the catalog, Drive table and read-only run index.

A panel can pass on any checkpoint. Publication also needs a certified
deliverable (including its ancestors) from an eligible training run.
Replication counts distinct training seeds recorded by the bundle writer,
never evaluation resets, offline rows or occurrences in a directory scan.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .model_id import ModelId
from .result_schema import ResultSchemaError, ordered_stage_entries, validate_replication
from .run_tree import CERTIFY, QUICK_TEST, RUN_TREES, SCREEN, run_kind_of

PILOT_GATE_KIND = "none/v1"


def panel_label(gate_kind: str | None, passed: bool | None) -> str:
    """A pilot declines advancement without judging a panel."""
    if gate_kind == PILOT_GATE_KIND:
        return "Pilot"
    return {True: "PASS", False: "FAIL", None: "unjudged"}[passed]


def reported_run_kind(run: Path, provenance: Mapping[str, Any]) -> str | None:
    """A detached copy without recorded provenance has no known run kind."""
    if "run_kind" not in provenance and run.parent.name not in RUN_TREES:
        return None
    return run_kind_of(run, provenance=provenance)


def canonical_stage_records(model: ModelId, records: Mapping[str, Any], *, field: str) -> dict[str, Any]:
    """Join bundle records by manifest key even when their serialized references differ."""
    return {entry.key: records[key] for key, entry in ordered_stage_entries(records, model_id=model, field=field)}


def certification_fields(
    *,
    source: str,
    run_kind: str | None,
    panel_passed: bool | None,
    gate_kind: str | None = None,
    deliverable: Mapping[str, Any] | None = None,
    publishable: bool = False,
    excluded: str | None = None,
    required_seeds: int | None = None,
) -> dict[str, Any]:
    """Project one stage without converting a panel pass into a certification.

    Pass the bundle's deliverable record for this stage, if any. By default,
    read the seed requirement in effect when the run was published. The
    catalog supplies the current requirement instead (decision D-B10).
    A single seed may satisfy that requirement but is never replication.
    """
    record = deliverable or {}
    gate = gate_kind or record.get("gate_kind")
    pilot = gate == PILOT_GATE_KIND or (source == "offline" and "pilot" in str(gate).lower())
    if gate == PILOT_GATE_KIND:
        panel_passed = None
    required = required_seeds if required_seeds is not None else record.get("certification_seeds")
    if type(required) is not int or required < 1:
        required = None
    count = None
    if "replication" in record:
        try:
            count = validate_replication(record["replication"])["count"]
        except ResultSchemaError:
            # The lightweight index can encounter a damaged record before audit.
            pass
    recorded = record.get("certified")
    eligible = source == "training" and run_kind == CERTIFY and not pilot and not excluded and bool(record)
    certified = eligible and publishable and recorded is True and panel_passed is True and count is not None
    provisional = count < required if certified and count is not None and required is not None else None
    replicated = provisional is False and count is not None and count > 1
    if pilot:
        status = "pilot"
    elif source == "offline":
        status = "offline"
    elif excluded:
        status = "excluded"
    elif run_kind in (SCREEN, QUICK_TEST):
        status = run_kind
    elif not eligible:
        status = "ineligible"
    elif not publishable:
        status = "unpublished"
    elif not certified:
        status = "uncertified"
    elif provisional is None:
        status = "seed requirement unknown"
    elif provisional:
        status = "provisional"
    else:
        status = "replicated" if replicated else "certified"
    return {
        "source": source,
        "run_kind": run_kind,
        "panel_passed": panel_passed,
        "pilot": pilot,
        "certification_eligible": eligible,
        "recorded_certified": recorded if isinstance(recorded, bool) else None,
        "certified": certified,
        "provisional": provisional,
        "replicated": replicated,
        "replication_count": count,
        "certification_seeds": required,
        "certification_status": status,
    }


def verified_delivery_labels(run_dir: str | Path, report: Mapping[str, Any]) -> dict[str, str]:
    """Describe the scope of a validated bundle in the training and publication cells.

    Validation can succeed for a complete screen or quick test. Its historical
    deliverable flags alone cannot establish eligibility for certification.
    """
    from .file_io import read_json_object
    from .run_exclusions import excluded_run_reason
    from .run_layout import DEFAULT_PROVENANCE_NAME, RunLayout
    from .run_tree import run_placement_error

    run = Path(run_dir)
    provenance = read_json_object(run / DEFAULT_PROVENANCE_NAME) or {}
    kind = reported_run_kind(run, provenance)
    excluded = run_placement_error(run, provenance=provenance) or excluded_run_reason(run)
    summary = read_json_object(RunLayout(run, provenance=provenance).summary_json) or {}
    model = ModelId.from_record(provenance)
    stages = canonical_stage_records(model, summary.get("stages", {}), field="stages")
    deliverables = canonical_stage_records(model, report["deliverables"], field="deliverables")
    labels = {}
    for key, record in deliverables.items():
        stage = stages.get(key, {})
        scope = certification_fields(
            source="training",
            run_kind=kind,
            panel_passed=stage.get("stage_passed"),
            gate_kind=record.get("gate_kind"),
            deliverable=record,
            publishable=bool(stage),
            excluded=excluded,
        )
        label = scope["certification_status"]
        if scope["certified"]:
            count, required = scope["replication_count"], scope["certification_seeds"]
            label += f", {count} training seed{'' if count == 1 else 's'}"
            if required is not None:
                label += f" ({required} required)"
        elif scope["panel_passed"] is not None:
            label += ", gate " + panel_label(record.get("gate_kind"), scope["panel_passed"])
        labels[key] = label
    return labels
