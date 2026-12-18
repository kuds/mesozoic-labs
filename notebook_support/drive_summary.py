"""Read the training runs under one logs directory.

The Drive table and model index share run discovery. The table quarantines
bundles whose evidence or recorded identity conflicts with their location.
The scanner never writes to the logs directory.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from environments.shared.config import read_recorded_stage_config
from environments.shared.model_id import ModelId
from environments.shared.reporting import parse_optional_bool
from environments.shared.reporting.run_index import discover_runs
from environments.shared.reporting.runs_summary import published_stage_columns
from environments.shared.result_bundle import (
    PUBLISHABLE_BUNDLE_STATUSES,
    VERIFIED_BUNDLE_STATUSES,
    audit_result_bundle,
    load_provenance,
    renamed_stage_notes,
)
from environments.shared.result_scope import canonical_stage_records, certification_fields, reported_run_kind
from environments.shared.run_exclusions import excluded_run_reason
from environments.shared.run_layout import ReportLayoutError, RunLayout
from environments.shared.run_tree import CERTIFY, SCREEN, run_placement_error
from environments.shared.species_names import model_ids
from environments.shared.stage_manifest import (
    StageManifestError,
    find_stage_dir,
    load_stage_manifest,
    retired_stage_dir_message,
    stage_ref_from_dirname,
)

Row = dict[str, Any]


@dataclass
class DriveScan:
    """A fresh set of rows, audit records and migration notices for one scan."""

    rows: list[Row] = field(default_factory=list)
    audits: dict[str, Row] = field(default_factory=dict)
    quarantined: list[Row] = field(default_factory=list)
    skipped_dirs: list[str] = field(default_factory=list)
    retired_stage_dirs: list[tuple[Path, str]] = field(default_factory=list)
    renamed_records: list[tuple[Path, str]] = field(default_factory=list)


def _stage_notes(scan: DriveScan, layout: RunLayout) -> None:
    """Name retired folders and records without interpreting them as current stages."""
    run = layout.run_dir
    if not layout.stages_dir.is_dir():
        return
    for child in sorted(layout.stages_dir.iterdir()):
        if not child.is_dir():
            continue
        retired = retired_stage_dir_message(child.name)
        if retired:
            scan.retired_stage_dirs.append((run, retired))
        elif stage_ref_from_dirname(child.name) is not None:
            scan.renamed_records.extend((run, note) for note in renamed_stage_notes(child))


def scan_logs(logs_dir: Path) -> DriveScan:
    """Scan only registered models. A bad bundle does not hide the rest of the table."""
    scan = DriveScan()
    if not logs_dir.is_dir():
        return scan
    models = model_ids()
    species = {model.species for model in models}
    scan.skipped_dirs = sorted(path.name for path in logs_dir.iterdir() if path.is_dir() and path.name not in species)
    for model in models:
        model_dir = model.path(logs_dir)
        for run in discover_runs(model_dir, max_depth=6, strict=True):
            _scan_run(scan, model, run, run.relative_to(model_dir).as_posix())
    return scan


def _scan_run(scan: DriveScan, model: ModelId, run: Path, relative: str) -> None:
    """Only a validated canonical source may populate a canonical row."""
    record = {**model.record(), "run_path": relative, "absolute_path": str(run), **audit_result_bundle(run)}
    scan.audits[str(run)] = record
    try:
        if record["status"] not in VERIFIED_BUNDLE_STATUSES:
            _stage_notes(scan, RunLayout(run))
            # Unversioned directories stay visible in the audit. An evaluation
            # history or loose CSV cannot establish a stage verdict.
            if record["status"] != "legacy-unverified":
                scan.quarantined.append(record)
            return

        provenance = load_provenance(run)
        if mismatch := run_placement_error(run, model, provenance=provenance):
            raise ReportLayoutError(mismatch)
        layout = RunLayout(run, provenance)
        with layout.reading_stages():
            _stage_notes(scan, layout)
            scan.rows.extend(_training_rows(model, layout, relative, record, provenance))
    except (OSError, ValueError, StageManifestError) as exc:
        # An unreadable CSV or redirected folder must not interrupt the scan.
        record["status"] = "canonical-conflict" if record["canonical"] else "legacy-conflict"
        if str(exc) not in record["errors"]:
            record["errors"].append(str(exc))
        scan.quarantined.append(record)


def _csv_rows(path: Path) -> list[Row]:
    """Preserve the notebook's numeric CSV inference and normalize missing cells."""
    if not path.is_file() or not path.stat().st_size:
        return []
    import pandas as pd

    frame = pd.read_csv(path, float_precision="round_trip")
    if "stage" not in frame or frame["stage"].isna().any():
        raise ValueError(f"{path.name} requires a stage for every result")
    return [
        {str(key): None if pd.isna(value) else value for key, value in record.items()}
        for record in frame.to_dict(orient="records")
    ]


def _stage_key(value: Any) -> int | str:
    """Keep the integer references of numbered stages and all semantic IDs."""
    text = str(value).strip()
    return int(text) if text.isdigit() else text


def _training_rows(model: ModelId, layout: RunLayout, relative: str, report: Row, provenance: Row) -> list[Row]:
    run = layout.run_dir
    kind = reported_run_kind(run, provenance)
    excluded = excluded_run_reason(run) if kind == CERTIFY else None
    if excluded:
        kind = SCREEN
    common = {
        **model.record(),
        "source": "training",
        "run_path": relative,
        "run_dir": relative,
        "run_kind": kind,
        "bundle_status": report["status"],
        "bundle_manifest_status": report.get("manifest_status"),
        "bundle_errors": "; ".join(report["errors"]),
        "bundle_warnings": "; ".join(report["warnings"]),
        "exclusion_reason": excluded,
        "bundle_recorded_primary_deliverable": report.get("primary_deliverable") or "",
    }
    csv_rows = _csv_rows(layout.results_csv)
    # A failed or unfinished bundle reports only its recorded CSV fields.
    summary: Row = {}
    if report["status"] in PUBLISHABLE_BUNDLE_STATUSES:
        summary = json.loads(layout.summary_json.read_text(encoding="utf-8"))
    versions = provenance.get("dependency_versions") or {}
    common.update(
        algorithm=summary.get("algorithm") or provenance.get("algorithm") or "",
        backend=summary.get("backend") or provenance.get("backend") or "",
        library_version=versions.get("mesozoic_labs") or "",
        backend_version=summary.get("backend_version") or provenance.get("backend_version") or "",
        run_id=summary.get("run_id") or provenance.get("run_id") or "",
        run_date=summary.get("date") or str(provenance.get("captured_at") or "")[:10],
        seed=summary.get("seed", provenance.get("training_seed", "")),
        n_envs=summary.get("parallel_envs", provenance.get("parallel_envs", "")),
    )
    rows = []
    if summary:
        by_stage = {_stage_key(row["stage"]): row for row in csv_rows}
        for ref, stage in summary["stages"].items():
            key = _stage_key(ref)
            rows.append(
                {
                    **by_stage.get(key, {}),
                    **common,
                    "stage": key,
                    "stage_name": stage["name"],
                    "timesteps": stage["timesteps"],
                    **published_stage_columns(stage),
                    "stage_passed": stage["stage_passed"],
                }
            )
    else:
        for row in csv_rows:
            key = _stage_key(row["stage"])
            config = read_recorded_stage_config(find_stage_dir(run, key)) or {}
            rows.append(
                {
                    **row,
                    **common,
                    "stage": key,
                    "stage_name": config.get("name", ""),
                    "stage_passed": parse_optional_bool(row.get("stage_passed")),
                }
            )
    # Read the claim for this stage only. A published partial result can
    # contain a failed pilot and successful but uncertified stages.
    claims = report["deliverables"] if summary else provenance.get("deliverables") or {}
    deliverables = canonical_stage_records(model, claims, field="deliverables")
    checkpoints = canonical_stage_records(
        model, provenance.get("selected_checkpoints") or {}, field="selected_checkpoints"
    )
    manifest = load_stage_manifest(model)
    certified = {}
    for row in rows:
        stage_key = manifest.resolve(row["stage"]).key
        selected = checkpoints.get(stage_key) or {}
        row.update(
            certification_fields(
                source="training",
                run_kind=kind,
                panel_passed=row["stage_passed"],
                gate_kind=row.get("gate_kind"),
                deliverable=deliverables.get(stage_key),
                publishable=bool(summary),
                excluded=excluded,
            ),
            selected_model_hash=selected.get("model_hash"),
            selected_normalization_hash=selected.get("normalization_hash"),
        )
        if row["certified"]:
            certified[stage_key] = str(row["stage"])
    # Display the primary under the same reference as its row. The recorded
    # primary column keeps the original spelling from the bundle.
    primary = common["bundle_recorded_primary_deliverable"]
    primary_key = manifest.resolve(_stage_key(primary)).key if primary else ""
    for row in rows:
        row["bundle_certified_deliverables"] = ", ".join(certified.values())
        row["bundle_primary_deliverable"] = certified.get(primary_key, "")
    return rows
