"""Bind publication claims to the gate and checkpoint actually judged.

A saved training configuration describes the original training session. A
subsequent judgement can legitimately use a different gate. Both publication
and the independent evidence audit resolve the same gate from disk here.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from ..curriculum.gate_schema import GateSchemaError, gate_config_view, retired_gate_declarations, validate_gate_config
from ..file_io import read_json_object
from ..model_id import ModelId
from ..run_layout import stage_file
from ..stage_manifest import StageEntry
from .gate_verdict import GATE_VERDICT_FILENAME, GateVerdictError, read_gate_verdict
from .hashing import gate_config_sha256


@dataclass(frozen=True)
class Judgement:
    """The gate to replay and the fields to export for a recorded judgement."""

    curriculum: Mapping[str, Any]
    fields: dict[str, Any]

    def export(self, result: Mapping[str, Any]) -> dict[str, Any]:
        row = dict(result)
        if self.fields:
            row.update(self.fields, judged_curriculum=dict(self.curriculum))
        return row


def _match(claim: Mapping[str, Any], expected: Mapping[str, Any], *, source: str) -> None:
    """Unrecorded fields in historical rows are allowed. Contradictions never are."""
    for key, value in expected.items():
        if key in claim and (claim[key] != value or type(claim[key]) is not type(value)):
            raise GateVerdictError(f"{source} {key}={claim[key]!r} disagrees with the recorded judgement {value!r}")


def _check_handoff(
    verdict: Mapping[str, Any],
    selected: Mapping[str, Any],
    *,
    run_dir: Path,
    stage_dir: Path,
) -> None:
    """Compare stage-relative verdict paths with run-relative certified paths, plus both hashes."""
    for key, field in (("checkpoint", "model"), ("normalization", "normalization")):
        relative, digest = verdict.get(key), verdict.get(f"{key}_sha256")
        path, selected_hash = selected.get(f"{field}_path"), selected.get(f"{field}_hash")
        if not verdict["passed"] and relative is None and digest is None and path is None and selected_hash is None:
            continue
        if (
            not isinstance(relative, str)
            or not isinstance(path, str)
            or not relative
            or Path(relative).is_absolute()
            or ".." in Path(relative).parts
            or (stage_dir.relative_to(run_dir) / relative).as_posix() != path
            or not digest
            or digest != selected_hash
        ):
            raise GateVerdictError(
                f"{stage_file(stage_dir, GATE_VERDICT_FILENAME)}: {key} path or {key}_sha256 disagrees with the selected pair"
            )


def resolve_judgement(
    stage_dir: Path,
    *,
    run_dir: Path,
    model_id: ModelId,
    entry: StageEntry,
    config: Mapping[str, Any],
    claim: Mapping[str, Any],
    passed: bool,
    selected: Mapping[str, Any] | None,
    deliverable: Mapping[str, Any] | None = None,
    require_snapshot: bool = False,
    read_verdict: Callable[[Path], Mapping[str, Any] | None] = read_gate_verdict,
) -> Judgement:
    """Resolve and check a stage's judgement before exporting or validating its evidence.

    Historical stages without a verdict or with a verdict predating gate
    snapshots keep their training thresholds. A structured publication
    requires the snapshot. A recorded gate requires both
    the complete projection and its matching digest. Never borrow a missing
    threshold from the training config.
    """
    label = f"stage {entry.reference}"
    training = config.get("curriculum", config.get("curriculum_kwargs", {}))
    if not isinstance(training, Mapping):
        raise GateVerdictError(f"publication gate config for {label} must contain a curriculum object")
    verdict = read_verdict(stage_dir)
    path = stage_file(stage_dir, GATE_VERDICT_FILENAME)
    if verdict is None and (path.exists() or path.is_symlink()):
        raise GateVerdictError(f"{path} is not a readable verdict file")
    tagged = verdict is not None and ("gate" in verdict or "gate_sha256" in verdict)
    if tagged:
        assert verdict is not None
        gate = verdict.get("gate")
        if (
            not isinstance(gate, Mapping)
            or not verdict.get("gate_sha256")
            or not isinstance(gate.get("thresholds"), Mapping)
        ):
            raise GateVerdictError(f"{path} requires both gate and gate_sha256")
        kind, version = gate.get("gate_kind"), gate.get("gate_schema_version")
        if not (kind is None and version is None and not passed) and (
            not isinstance(kind, str) or type(version) is not int
        ):
            raise GateVerdictError(f"{path} requires a gate_kind and integer gate_schema_version")
        curriculum = {**gate["thresholds"], "gate_kind": kind, "gate_schema_version": version}
        if gate_config_view(curriculum) != gate or any(value is None for value in gate["thresholds"].values()):
            raise GateVerdictError(f"{path} does not contain the canonical gate projection")
        try:
            validate_gate_config(entry.reference, curriculum, advancement_enabled=passed)
        except GateSchemaError as exc:
            raise GateVerdictError(f"{path}: {exc}") from exc
        fields = {
            "gate_kind": kind,
            "gate_schema_version": version,
            "gate_sha256": verdict["gate_sha256"],
            "training_gate_kind": training.get("gate_kind"),
            "training_gate_sha256": gate_config_sha256(gate_config_view(training)),
        }
    else:
        if require_snapshot:
            raise GateVerdictError(f"{path}: a structured publication requires a recorded gate and gate_sha256")
        if "gate_sha256" in claim or "judged_curriculum" in claim:
            raise GateVerdictError(f"{label} claims a gate snapshot without a recorded judgement in {path}")
        curriculum = dict(training)
        retired = retired_gate_declarations(curriculum)
        if retired:
            raise GateVerdictError(f"{label} publication gate config: " + "; ".join(retired))
        fields = {}

    identity = {key: curriculum.get(key) for key in ("gate_kind", "gate_schema_version")}
    _match(claim, {**identity, **fields}, source=f"{label} results")
    if deliverable is not None:
        _match(deliverable, identity, source=f"{label} deliverable")
    if verdict is None:
        return Judgement(curriculum, fields)

    if (
        not model_id.matches(verdict)
        or verdict.get("stage_id") != entry.id
        or verdict.get("stage") != entry.reference
        or type(verdict.get("stage")) is not type(entry.reference)
    ):
        raise GateVerdictError(f"{path}: verdict does not name {model_id} {label} ({entry.id})")
    _match(claim, {"gate_passed": passed, "stage_passed": passed}, source=f"{label} results")
    if verdict["passed"] is not passed:
        raise GateVerdictError(f"{path}: passed disagrees with the publication_gate_passed claim for {label}")
    if any(key not in verdict for key in identity):
        raise GateVerdictError(f"{path} is missing gate_kind or gate_schema_version")
    _match(verdict, identity, source=str(path))
    saved = verdict.get("stage_result")
    if saved is not None:
        if not isinstance(saved, Mapping):
            raise GateVerdictError(f"{path}: stage_result must be an object")
        _match(
            saved,
            {**identity, "publication_gate_passed": passed, "gate_passed": passed, "stage": entry.reference},
            source=f"{path} stage_result",
        )

    # Training writes the fingerprint both in the config and as a separate
    # file. Neither can contradict the task on which the gate ran.
    fingerprint_path = stage_file(stage_dir, "task_fingerprint.json")
    fingerprints = [config["task_fingerprint"]] if "task_fingerprint" in config else []
    if fingerprint_path.exists():
        fingerprints.append(read_json_object(fingerprint_path))
    task = verdict.get("task_sha256")
    if (tagged and passed and not fingerprints) or any(
        not isinstance(fp, Mapping) or not task or fp.get("task_sha256") != task for fp in fingerprints
    ):
        raise GateVerdictError(f"{path}: task_sha256 does not match the stage's task fingerprint")
    _check_handoff(verdict, selected or {}, run_dir=run_dir, stage_dir=stage_dir)
    return Judgement(curriculum, fields)
