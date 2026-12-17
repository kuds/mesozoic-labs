"""Read policy checkpoint metadata, standard deviations and numerical probe arrays."""

from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .schema import (
    DIAGNOSTICS_SHARES,
    POLICY_STD_BUDGET_S,
    POLICY_STD_MAX_PERIODIC,
    ROLLOUT_ARRAYS,
)


def checkpoint_kind(path: Path) -> tuple[str, int | None] | None:
    """``(kind, step from the name)`` of a checkpoint zip, or ``None`` for any other file.

    ``robust_best_model.zip`` and ``best_model.zip`` are ``robust_best`` and
    ``best``; ``<label>_final.zip`` is ``final``; a periodic checkpoint
    ``<label>_<steps>_steps.zip`` is ``periodic`` with its step.
    """
    from ...policy_loading import _PERIODIC_CHECKPOINT_RE

    if path.suffix != ".zip":
        return None
    stem = path.stem
    if stem == "robust_best_model":
        return "robust_best", None
    if stem == "best_model":
        return "best", None
    if stem.endswith("_final"):
        return "final", None
    match = _PERIODIC_CHECKPOINT_RE.fullmatch(stem)
    if match is not None:
        return "periodic", int(match.group(2))
    return None


def read_log_std(path: Path) -> np.ndarray | None:
    """``exp(log_std)`` of a checkpoint zip's ``policy.pth``, or ``None`` when its state dict has no ``log_std``.

    Only ``policy.pth`` is read, with ``torch.load(..., weights_only=True)``,
    which refuses any pickled object but tensors and plain containers.
    """
    import torch

    with zipfile.ZipFile(path) as archive:
        payload = archive.read("policy.pth")
    state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    log_std = state.get("log_std") if isinstance(state, Mapping) else None
    if log_std is None:
        return None
    std: np.ndarray = np.exp(np.asarray(log_std.detach().cpu().numpy(), dtype=float).reshape(-1))
    return std


def _spaced(items: Sequence[Any], count: int) -> list[Any]:
    """At most *count* of *items*, evenly spaced, the first and last included."""
    if len(items) <= count:
        return list(items)
    picks = sorted({int(round(i)) for i in np.linspace(0, len(items) - 1, count)})
    return [items[i] for i in picks]


def list_checkpoints(models_dir: Path, *, progress: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Every checkpoint zip kept in *models_dir*: ``{"name", "kind", "timesteps", "step_source"}``, by step.

    A periodic checkpoint's step is its name's; a named one's is
    ``num_timesteps`` from the zip's JSON ``data`` member, else
    ``progress.json``'s ``checkpoints`` record, else ``None``.
    """
    from ...task_fingerprint import read_checkpoint_attribute

    if not models_dir.is_dir():
        return []
    recorded = (progress or {}).get("checkpoints") if isinstance(progress, Mapping) else None
    recorded = recorded if isinstance(recorded, Mapping) else {}
    found: list[dict[str, Any]] = []
    for path in sorted(models_dir.iterdir()):
        kind = checkpoint_kind(path) if path.is_file() else None
        if kind is None:
            continue
        step, source = kind[1], "file name"
        if kind[0] != "periodic":
            step = read_checkpoint_attribute(path, "num_timesteps")
            source = "zip data (JSON num_timesteps)"
            if isinstance(step, bool) or not isinstance(step, int):
                fallback = recorded.get(f"{kind[0]}_model_timesteps") if kind[0] != "final" else None
                step = fallback if isinstance(fallback, int) and not isinstance(fallback, bool) else None
                source = "progress.json checkpoints" if step is not None else "unknown"
        found.append({"name": path.name, "kind": kind[0], "timesteps": step, "step_source": source, "path": path})
    found.sort(key=lambda c: (c["timesteps"] is None, c["timesteps"] or 0, c["name"]))
    return found


def read_policy_std(
    models_dir: Path,
    *,
    progress: Mapping[str, Any] | None = None,
    max_periodic: int = POLICY_STD_MAX_PERIODIC,
    budget_s: float = POLICY_STD_BUDGET_S,
) -> dict[str, Any]:
    """The per-actuator policy std at the checkpoints in *models_dir* (design section 3.6).

    The named checkpoints are read first (``robust_best``, ``best``, ``final``),
    then at most *max_periodic* periodic ones evenly spaced by step.  The reads
    stop after *budget_s* seconds of wall clock.  Steps as
    :func:`list_checkpoints` gives them.  ``available`` counts the checkpoints
    chosen, ``read`` those read.
    """
    result: dict[str, Any] = {"available": 0, "read": 0, "checkpoints": [], "skipped": None, "errors": []}
    if not models_dir.is_dir():
        result["skipped"] = f"no {models_dir.name}/ directory"
        return result
    kept = list_checkpoints(models_dir, progress=progress)
    order = {"robust_best": 0, "best": 1, "final": 2}
    named = sorted((c for c in kept if c["kind"] != "periodic"), key=lambda c: (order[c["kind"]], c["name"]))
    periodic = [c for c in kept if c["kind"] == "periodic"]
    chosen = named + _spaced(periodic, max_periodic)
    result["available"] = len(chosen)
    if not chosen:
        result["skipped"] = f"no checkpoint zip in {models_dir.name}/"
        return result
    try:
        import torch  # noqa: F401
    except ImportError:
        result["skipped"] = "torch is not importable"
        return result
    started = time.monotonic()
    for entry in chosen:
        if time.monotonic() - started > budget_s:
            result["skipped"] = f"stopped after {budget_s:g} s of reads"
            break
        try:
            std = read_log_std(entry["path"])
        except Exception as exc:  # noqa: BLE001 - a bad zip costs its own point only
            result["errors"].append(f"{entry['name']}: {type(exc).__name__}: {exc}")
            continue
        if std is None:
            result["errors"].append(f"{entry['name']}: policy.pth has no log_std (not a Gaussian PPO policy)")
            continue
        point = {key: value for key, value in entry.items() if key != "path"}
        point["std"] = std
        result["checkpoints"].append(point)
        result["read"] += 1
    result["checkpoints"].sort(key=lambda c: (c["timesteps"] is None, c["timesteps"] or 0, c["name"]))
    return result


def read_rollout_shares(path: Path) -> dict[str, np.ndarray] | None:
    """``policy_probe.npz``'s per-rollout arrays (``timesteps``, ``rollout_rows`` and :data:`ROLLOUT_ARRAYS`).

    ``None`` when the file holds no ``rollout_*`` arrays (written before
    them).  A rollout read over no buffer row (a resumed session's rows from
    before the arrays) is NaN.  Only those keys are read; nothing is
    unpickled.
    """
    with np.load(path, allow_pickle=False) as data:
        if not all(key in data.files for key in ("update_timesteps", "rollout_rows", *ROLLOUT_ARRAYS)):
            return None
        shares = {key: np.asarray(data[key], dtype=float) for key in ROLLOUT_ARRAYS}
        shares["timesteps"] = np.asarray(data["update_timesteps"], dtype=np.int64)
        shares["rollout_rows"] = np.asarray(data["rollout_rows"], dtype=np.int64)
    return shares


def read_training_saturation(path: Path) -> dict[str, np.ndarray] | None:
    """``diagnostics.npz``'s per-rollout, per-actuator saturated shares (:data:`DIAGNOSTICS_SHARES`).

    ``timesteps``, the two (rollouts, actuators) arrays, and ``rollout_rows``
    (1 where the rollout's row is measured, 0 for a NaN row: a resumed file's
    rows from before the arrays).  ``None`` when the file holds neither (a run
    from before them) or they do not align with ``timesteps``.  Nothing is
    unpickled.
    """
    keys = DIAGNOSTICS_SHARES["training_saturated"]
    with np.load(path, allow_pickle=False) as data:
        if not all(key in data.files for key in ("timesteps", *keys)):
            return None
        shares = {key: np.asarray(data[key], dtype=float) for key in keys}
        steps = np.asarray(data["timesteps"], dtype=np.int64)
    if any(values.ndim != 2 or len(values) != len(steps) for values in shares.values()):
        return None
    shares["timesteps"] = steps
    shares["rollout_rows"] = np.isfinite(shares[keys[0]]).all(axis=1).astype(np.int64)
    return shares


def read_probe_series(path: Path) -> dict[str, np.ndarray]:
    """``policy_probe.npz``'s per-update std and normalizer statistics, and its state bank, as far as the file holds
    them: ``timesteps`` and ``std`` (U, nu), ``obs_mean`` and ``obs_var`` (U, obs; float32 casts), ``bank_raw_obs``,
    ``bank_labels``, ``bank_seeds``.  Nothing is unpickled; an absent key is left out."""
    out: dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as data:
        if "update_timesteps" in data.files:
            out["timesteps"] = np.asarray(data["update_timesteps"], dtype=np.int64)
        for key, name in (
            ("std_per_actuator", "std"),
            ("obs_rms_mean", "obs_mean"),
            ("obs_rms_var", "obs_var"),
            ("bank_raw_obs", "bank_raw_obs"),
        ):
            if key in data.files:
                out[name] = np.asarray(data[key], dtype=np.float64)
        for key in ("bank_labels", "bank_seeds"):
            if key in data.files:
                out[key] = np.asarray(data[key])
    return out
