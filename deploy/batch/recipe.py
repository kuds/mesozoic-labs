"""Batch inputs shared by the lightweight launcher and the training worker."""

import re
from pathlib import Path

from environments.shared.run_tree import run_tree_name
from environments.shared.species_names import require_model_id
from environments.shared.stage_manifest import StageManifestError, load_stage_manifest
from notebook_support.sb3.session import TrainingConfig

MAX_ARCHIVE_BYTES = 8 * 1024**3  # Bound each ZIP transfer and its uncompressed copy on the worker.


def validate_bucket(name: str) -> None:
    if (
        not re.fullmatch("[a-z0-9][a-z0-9-]{1,61}[a-z0-9]", name)
        or name.startswith("goog")
        or "google" in name
        or "g00gle" in name
    ):
        raise ValueError("Use a bare GCS_BUCKET name of 3–63 lowercase letters, digits or hyphens")


def destination(species: str, kind: str) -> str:
    model = require_model_id(species, "anatomical")
    return (model.path(Path()) / run_tree_name("ppo", run_kind=kind)).as_posix()


def valid_run_name(name):
    return name != "auto" and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,254}", name) is not None


def normalize(species, behavior=None, trunk_from=None):
    manifest = load_stage_manifest(require_model_id(species, "anatomical"))
    try:
        target = manifest.resolve_behavior(TrainingConfig.behavior if behavior is None else behavior)
    except StageManifestError as exc:
        raise ValueError(str(exc)) from exc
    if target.id not in {"hold", "locomote", "follow_direction"}:
        raise ValueError("Batch supports hold, locomote and follow_direction")
    if not target.warm_start_from:
        if trunk_from not in (None, "", "auto"):
            raise ValueError("Hold starts from scratch and takes no parent run")
        return target.id, ""
    if trunk_from is None:
        trunk_from = TrainingConfig.trunk_from
    if trunk_from not in ("", "auto") and not valid_run_name(trunk_from):
        raise ValueError("Use a parent run ID or auto for --trunk-from, without a path")
    return target.id, trunk_from
