"""Identity of the task and files actually used by a local diagnostic."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..file_io import sha256_file
from ..model_id import ModelId
from ..task_fingerprint import (
    MODEL_TASK_ATTRIBUTE,
    TaskFingerprintError,
    require_checkpoint_task,
    stage_task_fingerprint,
)


def _artifact(path: str | Path) -> str:
    file = Path(path)
    return f"{file.name}  {sha256_file(file) if file.is_file() else 'digest unavailable'}"


def diagnostic_identity(
    model_id: ModelId,
    stage: str,
    model: Any,
    checkpoint: str | Path,
    normalization: str | Path | None,
) -> str:
    """Label an offline replay, including a task mismatch even when shapes agree.

    An explicit sidecar is allowed for diagnosis. Print its identity without
    implying that the pair was selected together or used for a publication.
    """
    task = stage_task_fingerprint(model_id, stage)["task_sha256"]
    path = Path(checkpoint)
    if not path.is_file() and path.suffix != ".zip":
        path = Path(f"{path}.zip")
    lines = [
        f"Offline diagnostic on the current checkout · {model_id} · {stage}",
        f"Evaluated task  {task}",
        f"Checkpoint  {_artifact(path)}",
        f"VecNormalize  {_artifact(normalization) if normalization else 'disabled'}",
    ]
    try:
        recorded = require_checkpoint_task(getattr(model, MODEL_TASK_ATTRIBUTE, None), artifact=path.name)
    except TaskFingerprintError as exc:
        lines.append(f"Training task unverified. {exc}")
    else:
        trained = recorded["task_sha256"]
        lines.append("Training task matches" if trained == task else f"Different training task  {trained}")
    return "\n".join(lines)
