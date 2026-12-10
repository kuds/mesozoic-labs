"""A handoff choice record (``models/handoff_choice.json``) as a chooser writes it, for tests that roll nothing.

:func:`record_choice` writes the record ``reporting.handoff_choice`` writes
for a ``hold_quality_heading/v1`` or ``recover_quality/v1`` stage
(decision D-D80): every complete ``robust_best_model``, ``best_model`` and
``*_final`` pair under ``models/`` a candidate (so the record is not stale),
the selected pair's digests, the gate and task it was chosen under and its
selection plan.  The rolled choices are exercised in
``test_handoff_choice.py`` and ``test_stance_heading_report.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from environments.shared.constants import HANDOFF_SELECTION_SEED_START
from environments.shared.curriculum.checkpoints import HANDOFF_CHOICE_SCHEMA, write_handoff_choice
from environments.shared.curriculum.gate_schema import gate_config_sha256, gate_config_view
from environments.shared.model_id import ModelId
from environments.shared.result_bundle import sha256_file


def handoff_pair(stage_dir: Path, *, name: str = "robust_best_model") -> tuple[Path, Path]:
    """A complete handoff pair (byte files) under ``<stage_dir>/models``, written only where none exists."""
    models = Path(stage_dir) / "models"
    models.mkdir(parents=True, exist_ok=True)
    model, vecnorm = models / f"{name}.zip", models / f"{name}_vecnorm.pkl"
    if not model.exists():
        model.write_bytes(f"{name} weights".encode())
    if not vecnorm.exists():
        vecnorm.write_bytes(f"{name} statistics".encode())
    return model, vecnorm


def refresh_choice(models_dir: Path) -> None:
    """Re-record the digests of a hold or recover stage's choice after a test edited one of its pairs in place.

    Editing an archive or a sidecar makes ``models/handoff_choice.json`` stale, which the readers that require a
    current choice refuse before anything else; a test of another refusal keeps the choice current with this.  A
    no-op without a record, for a locomote stage's record (its tests write their own), or when the chosen pair is no
    longer complete.
    """
    import json

    from environments.shared.curriculum.command_tracking_gate import COMMAND_TRACKING_GATE_KIND

    path = Path(models_dir) / "handoff_choice.json"
    if not path.is_file():
        return
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("gate_kind") == COMMAND_TRACKING_GATE_KIND:
        return
    for entry in record.get("candidates", []):
        model, vecnorm = Path(models_dir) / f"{entry['name']}.zip", Path(models_dir) / f"{entry['name']}_vecnorm.pkl"
        if model.is_file() and vecnorm.is_file():
            entry["checkpoint_sha256"], entry["normalization_sha256"] = sha256_file(model), sha256_file(vecnorm)
    selected = next((entry for entry in record.get("candidates", []) if entry["name"] == record.get("selected")), None)
    if selected is None:
        return
    record["checkpoint_sha256"] = selected["checkpoint_sha256"]
    record["normalization_sha256"] = selected["normalization_sha256"]
    try:
        write_handoff_choice(models_dir, record)
    except ValueError:
        return  # the chosen pair is incomplete: the edit under test removed it


def record_choice(
    stage_dir: Path,
    curriculum: Mapping[str, Any],
    *,
    model_id: ModelId,
    stage: "int | str",
    task_sha256: str,
    episodes: int,
    selected: str = "robust_best_model",
    seed_start: int = HANDOFF_SELECTION_SEED_START,
    plan: "Mapping[str, Any] | None" = None,
    extra: "Mapping[str, Any] | None" = None,
) -> dict[str, Any]:
    """Record *selected* as ``<stage_dir>/models``' handoff choice under *curriculum*'s gate and *task_sha256*.

    The plan is *episodes* seeds from *seed_start* (with *plan*'s other keys);
    *extra* adds top-level keys (the ``resolution_sha256`` of a recover stage's choice).
    No panel is rolled: every candidate is recorded as passing.
    """
    models = Path(stage_dir) / "models"
    names = ["robust_best_model", "best_model"]
    names += sorted(path.name[: -len(".zip")] for path in models.glob("*_final.zip"))
    candidates = [
        {
            "name": name,
            "checkpoint": f"{name}.zip",
            "checkpoint_sha256": sha256_file(models / f"{name}.zip"),
            "normalization_sha256": sha256_file(models / f"{name}_vecnorm.pkl"),
            "passed": True,
            "key": [1.0],
        }
        for name in names
        if (models / f"{name}.zip").is_file() and (models / f"{name}_vecnorm.pkl").is_file()
    ]
    chosen = next(entry for entry in candidates if entry["name"] == selected)
    record = {
        "schema": HANDOFF_CHOICE_SCHEMA,
        **model_id.record(),
        "stage": stage,
        "gate_kind": curriculum.get("gate_kind"),
        "gate_sha256": gate_config_sha256(gate_config_view(dict(curriculum))),
        "rule": "synthetic",
        "selection_seed_start": seed_start,
        "plan": {**dict(plan or {}), "seeds": [seed_start + index for index in range(episodes)], "episodes": episodes},
        **dict(extra or {}),
        "task_sha256": task_sha256,
        "selected": selected,
        "checkpoint_sha256": chosen["checkpoint_sha256"],
        "normalization_sha256": chosen["normalization_sha256"],
        "candidates": candidates,
    }
    write_handoff_choice(models, record)
    return record
