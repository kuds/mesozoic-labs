"""Whole-bundle audit: the gate a run passes before repository promotion.

:func:`audit_result_bundle` reports every problem it finds;
:func:`validate_result_bundle` raises on the first one."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from ..curriculum.gate_schema import GateSchemaError, declared_certification_seeds
from ..model_id import ModelId
from ..record_fields import is_sha256_digest
from ..run_layout import REPORTS_DIRNAME, STAGE_CONFIG_FILENAME, ReportLayoutError, RunLayout, StageLayout
from ..stage_manifest import StageManifestError, find_stage_dir, resolve_stage_key, retired_stage_dir_note
from . import evidence, hashing
from .ancestors import load_ancestor_records, project_ancestor_records
from .constants import (
    ANCESTOR_RECORD_NAME,
    ANCESTORS_DIRNAME,
    DEFAULT_MANIFEST_NAME,
    DEFAULT_PROVENANCE_NAME,
)
from .errors import ResultBundleError
from .gate_verdict import GATE_VERDICT_FILENAME
from .inventory import certification_files, final_evaluation_pair

# Imported by name, not through the module: `manifest` is also used as a local
# variable here, so `manifest.x()` would shadow it. Patch these at this module.
from .manifest import _audit_manifest, _reports_dir
from .naming import _normalize_plant_identity, _portable_relative_path
from .provenance import load_provenance

#: Bundles with certified deliverables have an audited summary. Other
#: verified bundles can still report training outcomes from their CSV.
PUBLISHABLE_BUNDLE_STATUSES = frozenset({"canonical-valid", "canonical-partial"})
VERIFIED_BUNDLE_STATUSES = PUBLISHABLE_BUNDLE_STATUSES | {"partial", "failed"}

#: Load lineage a stage config's ``run`` block may carry once the trainer
#: persists it (``--load`` today validates the lineage and then forgets it).
#: Audited when present, skipped when absent, so bundles from either side of
#: that change keep auditing.
_LOAD_LINEAGE_KEYS = ("load_path", "load_mode", "parent_task_sha256", "parent_checkpoint_sha256", "parent_run_id")


def _named_model(record: Mapping[str, Any] | None) -> ModelId | None:
    """The model a summary or provenance record names, or ``None`` when it does not name one whole.

    Read leniently so the audit keeps going: a record missing either identity
    field names no model here (decision D-D33: never the species alone), and
    that record's own validation reports the gap as an error.
    """
    if record is None:
        return None
    try:
        return ModelId.from_record(record)
    except ValueError:
        return None


def _lineage_parent_keys(load_path: str, run_path: Path) -> list[str]:
    """Manifest keys a recorded parent may live under, in lookup order.

    The path as recorded first, then the ``.zip`` SB3 appends to a stem: the
    manifest only ever hashes the ``.zip``, so a producer that recorded the
    stem it handed SB3 (rather than the file it hashed) must still bind to it.
    Empty for a parent outside the bundle — a Drive path from a previous run
    is not checkable here.
    """
    run_root = run_path.resolve()
    candidates = [load_path] if load_path.endswith(".zip") else [load_path, load_path + ".zip"]
    keys: list[str] = []
    for candidate in candidates:
        path = Path(candidate)
        if not path.is_absolute():
            path = run_root / path
        try:
            keys.append(path.resolve().relative_to(run_root).as_posix())
        except ValueError:
            continue
    return keys


def _audit_load_lineage(
    run_block: Mapping[str, Any],
    *,
    stage: "int | str",
    run_path: Path,
    declared_hashes: Mapping[str, Any],
    ancestor_records: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Return a stage's recorded load lineage and the problems it has, if any.

    A parent inside this bundle must hash as the manifest says.  A parent
    reused from ANOTHER run (``parent_run_id`` present, BEHAVIOR_RECIPES_PLAN
    §4.2) must be carried by an ``ancestors/`` record — one of
    *ancestor_records* — whose ``run_id`` is that run and whose checkpoint
    hash is the recorded ``parent_checkpoint_sha256``; a parent run without
    a record, or a record that hashes the checkpoint differently, is a
    problem.  A parent elsewhere with no ``parent_run_id`` (a plain
    ``--load`` from a Drive path) stays uncheckable, as before.
    """
    from ..task_fingerprint import LOAD_MODES

    lineage = {key: run_block[key] for key in _LOAD_LINEAGE_KEYS if key in run_block}
    if not lineage:
        return None, []
    problems: list[str] = []
    load_path = lineage.get("load_path")
    if "load_path" in lineage and (not isinstance(load_path, str) or not load_path.strip()):
        problems.append(f"stage {stage} config run.load_path must be a non-empty string")
    if "load_mode" in lineage and lineage["load_mode"] not in LOAD_MODES:
        problems.append(f"stage {stage} config run.load_mode {lineage['load_mode']!r} is not one of {LOAD_MODES}")
    for key in ("parent_task_sha256", "parent_checkpoint_sha256"):
        digest = lineage.get(key)
        if key in lineage and not is_sha256_digest(digest):
            problems.append(f"stage {stage} config run.{key} must be sha256:<64 lowercase hex>")
    parent_run_id = lineage.get("parent_run_id")
    if "parent_run_id" in lineage and (not isinstance(parent_run_id, str) or not parent_run_id.strip()):
        problems.append(f"stage {stage} config run.parent_run_id must be a non-empty string")
    parent_hash = lineage.get("parent_checkpoint_sha256")
    if isinstance(load_path, str) and load_path.strip():
        # A parent that lives in this bundle is hashed by the manifest; the
        # recorded lineage must agree with it.  A parent elsewhere (a Drive
        # path from a previous run) is not checkable here.
        keys = _lineage_parent_keys(load_path, run_path)
        under_reports = (run_path / REPORTS_DIRNAME) in (run_path / load_path).parents or any(
            key.startswith(f"{REPORTS_DIRNAME}/") for key in keys
        )
        if under_reports and _reports_dir(RunLayout(run_path)) is not None:
            problems.append(f"stage {stage} cannot claim a parent checkpoint from derived reports: {load_path}")
        parent_key = next((key for key in keys if key in declared_hashes), None)
        if isinstance(parent_hash, str) and parent_key is not None and declared_hashes[parent_key] != parent_hash:
            problems.append(
                f"stage {stage} records parent_checkpoint_sha256 {parent_hash} for {parent_key}, "
                f"but the manifest hashes that artifact as {declared_hashes[parent_key]}"
            )
    if isinstance(parent_run_id, str) and parent_run_id.strip() and isinstance(parent_hash, str):
        records = ancestor_records or {}
        from_that_run = [
            (key, record)
            for key, record in records.items()
            if isinstance(record, Mapping) and record.get("run_id") == parent_run_id
        ]
        if not from_that_run:
            problems.append(
                f"stage {stage} records parent_run_id {parent_run_id!r}, but no ancestors/ record carries a "
                "node reused from that run"
            )
        elif not any(record.get("model_hash") == parent_hash for _, record in from_that_run):
            recorded = {key: record.get("model_hash") for key, record in from_that_run}
            problems.append(
                f"stage {stage} records parent_checkpoint_sha256 {parent_hash} from run {parent_run_id!r}, "
                f"but the ancestors/ record(s) from that run hash the reused checkpoint as {recorded}"
            )
    return lineage, problems


def _excluded_run_errors(provenance: Mapping[str, Any], *, where: str) -> list[str]:
    """A run that never counts (the stance-landing decision of 2026-11-06) is never promoted: its commit, its
    checkpoints, its ancestors."""
    from ..run_exclusions import excluded_provenance_reasons

    return [f"{where}: this run is never a result: {reason}" for reason in excluded_provenance_reasons(provenance)]


def audit_result_bundle(
    run_dir: str | Path,
    *,
    verify_hashes: bool = True,
    reject_unlisted: bool = True,
    prospective_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify a canonical or legacy Drive result directory without mutating it.

    *prospective_manifest* is audited in place of the on-disk
    ``artifact_manifest.json``: the bundle writer validates the manifest it is
    about to write, so a failed validation never leaves a completion marker
    behind.
    """
    layout = RunLayout(Path(run_dir).resolve())
    try:
        with layout.reading_stages():
            return _audit_result_bundle(
                layout,
                verify_hashes=verify_hashes,
                reject_unlisted=reject_unlisted,
                prospective_manifest=prospective_manifest,
            )
    except ReportLayoutError as exc:
        # An ambiguous seal or redirected stage cannot be trusted, even during a lightweight scan.
        return {
            "status": "canonical-conflict",
            "evaluation_evidence": "not_assessed",
            "canonical": True,
            "summary_path": None,
            "manifest_status": None,
            "errors": [str(exc)],
            "warnings": [],
            "lineage": {},
            "deliverables": {},
            "primary_deliverable": None,
        }


def _audit_result_bundle(
    layout: RunLayout,
    *,
    verify_hashes: bool,
    reject_unlisted: bool,
    prospective_manifest: Mapping[str, Any] | None,
) -> dict[str, Any]:
    from ..result_schema import (
        ResultSchemaError,
        ordered_stage_entries,
        validate_captured_provenance,
        validate_result_summary,
    )
    from ..run_exclusions import excluded_stage_config_reason

    run_path = layout.run_dir
    manifest_path = layout.manifest_path
    summary_path = layout.summary_json
    csv_path = layout.results_csv
    provenance_path = run_path / DEFAULT_PROVENANCE_NAME
    plant_path = run_path / "plant_identity.json"
    canonical = provenance_path.exists() or manifest_path.exists() or prospective_manifest is not None
    warnings: list[str] = []
    errors: list[str] = []
    # A canonical summary claims a published result. A missing or invalid seal
    # can prevent the panel check itself, leaving that claim unsupported.
    evaluation_evidence = "insufficient_evidence" if canonical and summary_path.exists() else "not_assessed"
    lineage: dict[str, dict[str, Any]] = {}
    # Each hashed stage config's recorded recipe digest (D-A21), keyed by
    # stage key, for the cross-check against provenance.deliverables.
    recorded_hyperparameters: dict[str, Any] = {}
    # Each hashed stage config's declared certification_seeds (D-B9/D-B11),
    # keyed the same way — the reading a deliverable record must repeat.
    declared_seeds: dict[str, Any] = {}
    summary: dict[str, Any] | None = None
    provenance: dict[str, Any] | None = None
    manifest: dict[str, Any] | None = None
    ancestor_records: dict[str, dict[str, Any]] = {}

    if summary_path.exists():
        try:
            loaded = json.loads(summary_path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ResultBundleError("summary.json must contain an object")
            summary = loaded
            # Publishable, not complete: a summary exists whenever at least
            # one deliverable is certified (schema v4 onward), and whether
            # the bundle is COMPLETE is the manifest's status, cross-checked
            # against the summary below.
            validate_result_summary(
                summary,
                require_complete=False,
                require_publishable=True,
                require_canonical_provenance=canonical,
                result_path=str(summary_path),
            )
        except (OSError, json.JSONDecodeError, ResultBundleError, ResultSchemaError) as exc:
            errors.append(str(exc))

    if canonical:
        if provenance_path.exists():
            try:
                provenance = load_provenance(run_path)
                validate_captured_provenance(
                    provenance,
                    result_path=str(provenance_path),
                )
            except (ResultBundleError, ResultSchemaError) as exc:
                errors.append(str(exc))
            if provenance is not None:
                errors.extend(_excluded_run_errors(provenance, where=str(provenance_path)))
        else:
            errors.append(f"canonical bundle is missing {DEFAULT_PROVENANCE_NAME}")

    if prospective_manifest is not None or manifest_path.exists():
        try:
            manifest = _audit_manifest(
                run_path,
                verify_hashes=verify_hashes,
                reject_unlisted=reject_unlisted,
                prospective_manifest=prospective_manifest,
            )
        except (OSError, json.JSONDecodeError, ResultBundleError) as exc:
            errors.append(str(exc))
    elif canonical:
        errors.append(f"canonical bundle is missing {DEFAULT_MANIFEST_NAME}")

    if summary is not None and csv_path.exists():
        try:
            errors.extend(evidence.compare_summary_to_csv(summary, csv_path))
        except (OSError, ResultBundleError, ValueError) as exc:
            errors.append(str(exc))
    elif summary is None and csv_path.exists():
        warnings.append("CSV-only run cannot be promoted without a canonical summary")

    # The stages a publishable bundle must prove are the stages its summary
    # RECORDS — historically the hardcoded trio (1, 2, 3), now resolved
    # through the model's stage manifest so a recorded recover stage is audited
    # too (configs, evidence, hashes) rather than treated as foreign.  When
    # the summary is absent or its stage keys do not resolve, the audit
    # falls back to the model's advancing stages (the literal pair 1, 2
    # only when no model is readable: stage 3, the hunt, resolves to no
    # stage since decision D-D59); the summary validation above has
    # already recorded that failure as an error of its own.
    ordered_stage_refs: "list[int | str]" = [1, 2]
    summary_model_id = _named_model(summary)
    provenance_model_id = _named_model(provenance)
    fallback_model_id = summary_model_id or provenance_model_id
    if fallback_model_id is not None:
        try:
            from ..stage_manifest import load_stage_manifest

            ordered_stage_refs = [entry.reference for entry in load_stage_manifest(fallback_model_id).advancing_stages]
        except Exception:  # noqa: BLE001
            # An unreadable manifest is reported by the summary / provenance
            # validation; the literal pair keeps the audit going.
            pass
    if summary is not None and summary_model_id is not None and isinstance(summary.get("stages"), Mapping):
        try:
            summary_stage_entries = ordered_stage_entries(
                summary["stages"],
                model_id=summary_model_id,
                field="summary stages",
            )
        except ResultSchemaError:
            summary_stage_entries = []
        if summary_stage_entries:
            ordered_stage_refs = [entry.reference for _, entry in summary_stage_entries]

    manifest_status = manifest.get("status") if manifest else None
    declared_hashes: dict[str, Any] = (
        {
            entry["path"]: entry.get("sha256")
            for entry in manifest.get("files", [])
            if isinstance(entry, Mapping) and isinstance(entry.get("path"), str)
        }
        if manifest
        else {}
    )
    declared_paths = set(declared_hashes)

    if canonical and provenance is not None:
        provenance_run_id = provenance.get("run_id")
        if manifest is not None and manifest.get("run_id") != provenance_run_id:
            errors.append(f"manifest/provenance run_id mismatch: {manifest.get('run_id')!r} != {provenance_run_id!r}")

        provenance_plant: dict[str, Any] | None = None
        if provenance.get("plant_identity") is not None:
            try:
                provenance_plant = _normalize_plant_identity(
                    provenance["plant_identity"],
                    model_id=provenance_model_id,
                )
            except ResultBundleError as exc:
                errors.append(str(exc))

        if summary is not None:
            if summary.get("provenance") != provenance:
                errors.append("summary provenance does not match provenance.json")
            for summary_key, provenance_key in (
                ("run_id", "run_id"),
                ("species", "species"),
                ("embodiment", "embodiment"),
                ("algorithm", "algorithm"),
                ("backend", "backend"),
                ("seed", "training_seed"),
                ("hardware", "hardware"),
                ("parallel_envs", "parallel_envs"),
            ):
                if summary.get(summary_key) != provenance.get(provenance_key):
                    errors.append(
                        f"summary/provenance {summary_key} mismatch: "
                        f"{summary.get(summary_key)!r} != {provenance.get(provenance_key)!r}"
                    )
            try:
                summary_plant = _normalize_plant_identity(
                    summary.get("plant_identity"),
                    model_id=summary_model_id,
                )
                if summary_plant != provenance_plant:
                    errors.append("summary plant_identity does not match provenance.json")
            except ResultBundleError as exc:
                errors.append(str(exc))

        if plant_path.exists():
            try:
                loaded_plant = json.loads(plant_path.read_text(encoding="utf-8"))
                if not isinstance(loaded_plant, Mapping):
                    raise ResultBundleError("plant_identity.json must contain an object")
                root_plant = _normalize_plant_identity(
                    loaded_plant,
                    model_id=provenance_model_id,
                )
                if root_plant != provenance_plant:
                    errors.append("plant_identity.json does not match provenance.json")
            except (OSError, json.JSONDecodeError, ResultBundleError) as exc:
                errors.append(str(exc))

        # The records of nodes reused from another run.  Loaded whenever the
        # model is known — a failed or partial bundle's lineage binds to
        # them too — and every malformation is an error, never a pass.
        if provenance_model_id is not None:
            try:
                ancestor_records = load_ancestor_records(run_path, model_id=provenance_model_id)
            except ResultBundleError as exc:
                errors.append(str(exc))

        # A summary is the mark of a PUBLISHABLE bundle: at least one
        # deliverable certified.  It coexists with a complete manifest
        # (every present deliverable and the target certified) or a partial
        # one; under a failed manifest it is stale, and its own bundle_status
        # must agree with the manifest's.
        publishable = summary is not None and manifest_status in {"complete", "partial"}
        if summary is not None and manifest is not None and manifest_status not in {"complete", "partial"}:
            errors.append(
                "summary.json is only valid with a complete or partial artifact manifest, "
                f"not a {manifest_status!r} one"
            )
        if summary is not None and manifest_status in {"complete", "partial"}:
            summary_status = summary.get("bundle_status")
            if summary_status != manifest_status:
                errors.append(
                    f"summary bundle_status {summary_status!r} does not match the artifact manifest status "
                    f"{manifest_status!r}"
                )

        stage_layouts = {}
        if publishable or manifest_status == "complete":
            stage_layouts = {stage: StageLayout(find_stage_dir(run_path, stage)) for stage in ordered_stage_refs}

        if manifest is not None:
            required_paths = {DEFAULT_PROVENANCE_NAME, csv_path.relative_to(run_path).as_posix()}
            if not publishable and layout.uses_run_reports:
                # Even a failed run may name a checkpoint. A claimed file
                # must belong to the hashed inventory, never to reports/.
                # Publishable runs check both the paths and the hashes below.
                claimed_paths = [provenance.get("selected_model_path")]
                for field in ("selected_checkpoints", "deliverables"):
                    records = provenance.get(field)
                    if isinstance(records, Mapping):
                        for record in records.values():
                            if isinstance(record, Mapping):
                                claimed_paths.extend((record.get("model_path"), record.get("normalization_path")))
                for claim in sorted({p for p in claimed_paths if isinstance(p, str)} - declared_paths):
                    errors.append(f"manifest does not declare selected artifact: {claim}")
            if publishable or manifest_status == "complete":
                required_paths.update({summary_path.relative_to(run_path).as_posix(), "plant_identity.json"})
                # Per-stage requirements resolve to whatever the run actually
                # named its stage directories (stage{N} historically, NN_id
                # from 2026-08-20 on, the bare id in between for semantic
                # stages) — a publishable bundle in any layout must audit,
                # never wedge as canonical-conflict. Structured runs require a
                # verdict. Older runs must list one if they have it.
                for stage, stage_layout in stage_layouts.items():
                    # A folder named with the stage's retired id is explained beside the missing paths (decision
                    # D-D82 (5)); a publishable bundle's evidence check below gives the same note.
                    if (
                        not publishable
                        and not stage_layout.stage_dir.is_dir()
                        and (note := retired_stage_dir_note(run_path, stage)) is not None
                    ):
                        errors.append(f"stage {stage}: {note}")
                    final_pair = final_evaluation_pair(stage_layout, stage, jax=provenance.get("backend") == "jax-mjx")
                    required_paths.update(
                        path.relative_to(run_path).as_posix()
                        for path in (*certification_files(stage_layout), *final_pair)
                        if path is not None
                    )
                # Every ancestor the provenance claims must be on disk as a
                # record: ancestor.json, the verdict it copied, the config.
                claimed_ancestors = provenance.get("ancestors")
                if isinstance(claimed_ancestors, Mapping) and provenance_model_id is not None:
                    for ancestor_key in claimed_ancestors:
                        try:
                            ancestor_id = resolve_stage_key(provenance_model_id, str(ancestor_key)).id
                        except StageManifestError as exc:
                            errors.append(f"provenance.ancestors names an unknown stage {ancestor_key!r}: {exc}")
                            continue
                        required_paths.update(
                            {
                                f"{ANCESTORS_DIRNAME}/{ancestor_id}/{ANCESTOR_RECORD_NAME}",
                                f"{ANCESTORS_DIRNAME}/{ancestor_id}/{GATE_VERDICT_FILENAME}",
                                f"{ANCESTORS_DIRNAME}/{ancestor_id}/stage_config.json",
                            }
                        )
            missing_declared = sorted(required_paths - declared_paths)
            if missing_declared:
                errors.append(f"manifest is missing required bundle artifacts: {missing_declared}")
            missing_files = sorted(path for path in required_paths if not (run_path / path).is_file())
            if missing_files:
                errors.append(f"bundle is missing required artifacts: {missing_files}")

        if manifest_status == "complete" and summary is None:
            errors.append("complete bundle is missing summary.json")

        if publishable:
            assert summary is not None
            try:
                evidence.validate_evaluation_evidence(run_path, summary, provenance, warnings=warnings)
            except (OSError, ResultBundleError) as exc:
                errors.append(str(exc))
            else:
                evaluation_evidence = "consistent"
            if not plant_path.is_file():
                errors.append(f"{manifest_status} bundle is missing plant_identity.json")

            # Manifest position order — the same order save_result_bundle
            # hashed the configs in (identical to sorted-by-number for
            # integer-only runs, so historical hashes still verify).
            config_paths = [stage_layouts[stage].file(STAGE_CONFIG_FILENAME) for stage in ordered_stage_refs]
            if all(path.is_file() for path in config_paths):
                actual_config_hash = hashing.aggregate_file_hash(config_paths, root=run_path)
                if actual_config_hash != provenance.get("config_hash"):
                    errors.append(
                        "resolved stage config hash does not match provenance: "
                        f"{actual_config_hash!r} != {provenance.get('config_hash')!r}"
                    )
                for stage, config_path in zip(ordered_stage_refs, config_paths, strict=True):
                    try:
                        config_value = json.loads(config_path.read_text(encoding="utf-8"))
                        if not isinstance(config_value, Mapping):
                            raise ResultBundleError(f"{config_path} must contain an object")
                        config_plant = config_value.get("plant_identity")
                        if config_plant is None:
                            errors.append(f"stage {stage} config is missing plant_identity")
                        else:
                            normalized_config_plant = _normalize_plant_identity(
                                config_plant,
                                model_id=provenance_model_id,
                            )
                            if normalized_config_plant != provenance_plant:
                                errors.append(f"stage {stage} config plant_identity does not match provenance.json")
                        # Read the way the writer reads it: an absent block
                        # declares the default bar, so the cross-checks
                        # below always run.
                        canonical_stage_key = str(stage)
                        if fallback_model_id is not None:
                            try:
                                canonical_stage_key = resolve_stage_key(fallback_model_id, canonical_stage_key).id
                            except StageManifestError:
                                pass
                        curriculum_block = config_value.get("curriculum", config_value.get("curriculum_kwargs", {}))
                        if isinstance(curriculum_block, Mapping):
                            try:
                                declared_seeds[canonical_stage_key] = declared_certification_seeds(
                                    curriculum_block, stage=stage
                                )
                            except GateSchemaError as exc:
                                errors.append(str(exc))
                        # A stage recorded at a screen's commit, or that loaded, resumed or widened a
                        # screen's checkpoint, is never a result (the stance-landing decision of
                        # 2026-11-06, rules (b) and (d)).
                        exclusion = excluded_stage_config_reason(config_value)
                        if exclusion is not None:
                            errors.append(f"stage {stage} config: this run is never a result: {exclusion}")
                        run_block = config_value.get("run")
                        if isinstance(run_block, Mapping):
                            recorded_hyperparameters[canonical_stage_key] = run_block.get("hyperparameters_sha256")
                            stage_lineage, lineage_problems = _audit_load_lineage(
                                run_block,
                                stage=stage,
                                run_path=run_path,
                                declared_hashes=declared_hashes,
                                ancestor_records=ancestor_records,
                            )
                            errors.extend(lineage_problems)
                            if stage_lineage is not None:
                                lineage[str(stage)] = stage_lineage
                    except (OSError, ValueError, ResultBundleError) as exc:
                        errors.append(str(exc))

            try:
                selected_relative = _portable_relative_path(
                    provenance.get("selected_model_path"),
                    field="provenance.selected_model_path",
                )
                selected_model = (run_path / Path(*selected_relative.parts)).resolve()
                selected_model.relative_to(run_path)
                selected_model_key = selected_relative.as_posix()
                if selected_model_key not in declared_paths:
                    errors.append(f"manifest does not declare selected checkpoint: {selected_model_key}")
                if not selected_model.is_file():
                    errors.append(f"selected checkpoint is missing: {selected_model_key}")
                else:
                    actual_model_hash = hashing.sha256_file(selected_model)
                    if actual_model_hash != provenance.get("model_hash"):
                        errors.append(
                            "selected checkpoint hash does not match provenance: "
                            f"{actual_model_hash!r} != {provenance.get('model_hash')!r}"
                        )
            except (OSError, ValueError, ResultBundleError) as exc:
                errors.append(str(exc))

            selected_checkpoints = provenance.get("selected_checkpoints")
            if isinstance(selected_checkpoints, Mapping):
                for stage_key, checkpoint_value in selected_checkpoints.items():
                    if not isinstance(checkpoint_value, Mapping):
                        errors.append(f"selected checkpoint record for stage {stage_key} must be an object")
                        continue
                    for artifact_kind, path_key, hash_key in (
                        ("model", "model_path", "model_hash"),
                        ("normalization", "normalization_path", "normalization_hash"),
                    ):
                        relative_value = checkpoint_value.get(path_key)
                        expected_hash = checkpoint_value.get(hash_key)
                        if relative_value is None and expected_hash is None:
                            continue
                        try:
                            relative = _portable_relative_path(
                                relative_value,
                                field=f"stage {stage_key} selected {artifact_kind} path",
                            )
                            artifact = (run_path / Path(*relative.parts)).resolve()
                            artifact.relative_to(run_path)
                            artifact_key = relative.as_posix()
                            if artifact_key not in declared_paths:
                                errors.append(
                                    f"manifest does not declare stage {stage_key} selected "
                                    f"{artifact_kind}: {artifact_key}"
                                )
                            if not artifact.is_file():
                                errors.append(f"stage {stage_key} selected {artifact_kind} is missing: {artifact_key}")
                            else:
                                actual_hash = hashing.sha256_file(artifact)
                                if actual_hash != expected_hash:
                                    errors.append(
                                        f"stage {stage_key} selected {artifact_kind} hash does not match "
                                        f"provenance: {actual_hash!r} != {expected_hash!r}"
                                    )
                        except (OSError, ValueError, ResultBundleError) as exc:
                            errors.append(str(exc))

            # Schema v4 cross-checks, cheap and defensive: the deliverables
            # map names the checkpoints the provenance selected, and the
            # ancestors map is exactly the projection of the on-disk records.
            claimed_deliverables = provenance.get("deliverables")
            if isinstance(claimed_deliverables, Mapping) and isinstance(selected_checkpoints, Mapping):
                selected_by_canonical: dict[str, Any] = {}
                for raw_key, value in selected_checkpoints.items():
                    key_str = str(raw_key)
                    if fallback_model_id is not None:
                        try:
                            key_str = resolve_stage_key(fallback_model_id, key_str).id
                        except StageManifestError:
                            pass
                    selected_by_canonical[key_str] = value
                for stage_key, record in claimed_deliverables.items():
                    canonical_key = str(stage_key)
                    if fallback_model_id is not None:
                        try:
                            canonical_key = resolve_stage_key(fallback_model_id, canonical_key).id
                        except StageManifestError:
                            pass
                    checkpoint_value = selected_checkpoints.get(stage_key)
                    if checkpoint_value is None:
                        checkpoint_value = selected_by_canonical.get(canonical_key)
                    if not isinstance(record, Mapping) or not isinstance(checkpoint_value, Mapping):
                        errors.append(f"deliverable {stage_key} has no selected checkpoint record")
                        continue
                    for hash_key in ("model_path", "model_hash", "normalization_hash"):
                        if record.get(hash_key) != checkpoint_value.get(hash_key):
                            errors.append(
                                f"deliverable {stage_key} {hash_key} {record.get(hash_key)!r} does not match the "
                                f"selected checkpoint's {checkpoint_value.get(hash_key)!r}"
                            )
                    # D-A21: the optional recipe digest is the stage's own
                    # record, copied — it must still read the same there.
                    if "hyperparameters_sha256" in record and canonical_key in recorded_hyperparameters:
                        recorded_digest = recorded_hyperparameters[canonical_key]
                        if record["hyperparameters_sha256"] != recorded_digest:
                            errors.append(
                                f"deliverable {stage_key} hyperparameters_sha256 "
                                f"{record['hyperparameters_sha256']!r} does not match the stage config run "
                                f"block's {recorded_digest!r}"
                            )
                    # Seed replication (plan §4.5, D-B11/D-B16): the record
                    # lists THIS run first, its certification_seeds is the
                    # stage config's own declaration, and the provisional
                    # label is the count read against it.  The schema has
                    # already enforced the record's internal shape.
                    replication = record.get("replication")
                    runs = replication.get("runs") if isinstance(replication, Mapping) else None
                    first = runs[0] if isinstance(runs, list) and runs and isinstance(runs[0], Mapping) else None
                    this_run = {"run_id": provenance.get("run_id"), "training_seed": provenance.get("training_seed")}
                    if first is None or dict(first) != this_run:
                        errors.append(f"deliverable {stage_key} replication does not list this run first")
                    if "certification_seeds" in record and canonical_key in declared_seeds:
                        declared = declared_seeds[canonical_key]
                        if record["certification_seeds"] != declared:
                            errors.append(
                                f"deliverable {stage_key} certification_seeds {record['certification_seeds']!r} "
                                f"does not match the stage config's declared {declared!r}"
                            )
                    if "provisional" in record and canonical_key in declared_seeds:
                        count = replication.get("count") if isinstance(replication, Mapping) else None
                        expected = isinstance(count, int) and count < declared_seeds[canonical_key]
                        if record["provisional"] is not expected:
                            errors.append(
                                f"deliverable {stage_key} provisional {record['provisional']!r} does not equal "
                                f"replication.count {count!r} < certification_seeds {declared_seeds[canonical_key]!r}"
                            )
            if "ancestors" in provenance or ancestor_records:
                claimed_ancestors = provenance.get("ancestors")
                on_disk = project_ancestor_records(ancestor_records)
                if (claimed_ancestors or {}) != on_disk:
                    errors.append(
                        f"provenance.ancestors {claimed_ancestors!r} does not match the on-disk ancestors/ "
                        f"records {on_disk!r}"
                    )

    if canonical:
        if errors:
            status = "canonical-conflict"
        elif manifest_status in {"partial", "failed"} and summary is None:
            status = manifest_status
        elif summary is not None and manifest_status == "complete":
            status = "canonical-valid"
        elif summary is not None and manifest_status == "partial":
            # Publishable but not complete: at least one deliverable is
            # certified and summarised, the target (or another present
            # deliverable) is not.
            status = "canonical-partial"
        else:
            status = "partial"
    elif errors:
        status = "legacy-conflict"
    else:
        status = "legacy-unverified"
        warnings.append("legacy run has no captured provenance or artifact manifest")

    summary_provenance = summary.get("provenance") if summary is not None else None
    summary_provenance = summary_provenance if isinstance(summary_provenance, Mapping) else {}
    deliverables = summary_provenance.get("deliverables")
    return {
        "status": status,
        "evaluation_evidence": evaluation_evidence,
        "canonical": canonical,
        "summary_path": str(summary_path) if summary_path.exists() else None,
        "manifest_status": manifest_status,
        "errors": errors,
        "warnings": warnings,
        "lineage": lineage,
        "deliverables": dict(deliverables) if isinstance(deliverables, Mapping) else {},
        "primary_deliverable": summary_provenance.get("primary_deliverable"),
    }


def validate_result_bundle(
    run_dir: str | Path,
    *,
    require_complete: bool | None = None,
    require_publishable: bool = False,
    reject_unlisted: bool = True,
    prospective_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate a canonical Drive bundle and raise on conflicts.

    By default, or with explicit ``require_complete=True``, accept only
    ``canonical-valid`` (the target
    deliverable and every present deliverable certified);
    ``require_publishable`` (decision D-A2) also accepts
    ``canonical-partial`` (at least one certified deliverable, with its
    summary); neither accepts every non-conflicting canonical status.
    """
    report = audit_result_bundle(
        run_dir,
        reject_unlisted=reject_unlisted,
        prospective_manifest=prospective_manifest,
    )
    if require_complete is None:
        require_complete = not require_publishable
    if require_complete:
        allowed = frozenset({"canonical-valid"})
    elif require_publishable:
        allowed = PUBLISHABLE_BUNDLE_STATUSES
    else:
        allowed = VERIFIED_BUNDLE_STATUSES
    if report["status"] not in allowed:
        details = "; ".join([*report["errors"], *report["warnings"]])
        raise ResultBundleError(f"result bundle is {report['status']}: {details}")
    return report
