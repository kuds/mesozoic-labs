"""Common reductions for saved training diagnostics, charts and run comparisons."""

from __future__ import annotations

import math
import zipfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .command_frame import COMMAND_MODE_NONE, COMMAND_MODES
from .config import read_recorded_stage_config
from .curriculum.gate_schema import positive_gate_count
from .file_io import read_json_object
from .model_id import ModelId
from .run_layout import stage_file
from .task_fingerprint import TASK_FINGERPRINT_SCHEMA

DRIFT_ANCHOR = {True: "command event start", False: "spawn", None: "unknown"}


def root_height_label(model_id: ModelId) -> str:
    """Name the root whose local clearance is stored under the legacy pelvis_height key."""
    try:
        from .species_registry import env_class

        return str(getattr(env_class(model_id), "HEIGHT_LABEL"))
    except (ImportError, AttributeError, KeyError, ValueError):
        # A reporting-only install can lack the simulation dependencies.
        return "Root height"


def command_reference(record: Mapping[str, Any], diag: Mapping[str, Any]) -> bool | None:
    """Whether a managed rollout uses the active command for heading and drift, if recorded."""
    fingerprint = record.get("task_fingerprint")
    if isinstance(fingerprint, Mapping):
        if "command" in fingerprint:
            command = fingerprint["command"]
            if command is None:
                return False
            return True if isinstance(command, Mapping) else None
        # The current fingerprint omits both keys when commands are disabled.
        env = fingerprint.get("env")
        if (
            fingerprint.get("schema") == TASK_FINGERPRINT_SCHEMA
            and isinstance(env, Mapping)
            and "command_mode" not in env
        ):
            return False
    weights = record.get("reward_weights")
    mode = weights.get("command_mode") if isinstance(weights, Mapping) else None
    if isinstance(mode, str) and mode in COMMAND_MODES:
        return mode != COMMAND_MODE_NONE
    tracking = np.asarray(diag.get("tracking_in_tolerance", []))
    if tracking.dtype.kind in "bfiu" and np.isfinite(tracking).any():
        return True
    return None


def _positive_seconds(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        return None
    return float(value)


def _report_interval(stage_dir: str | Path, config: Mapping[str, Any], horizon: int) -> float | None:
    """Older stages saved frame_skip but sometimes only the panel recorded the simulation clock."""
    from .curriculum.command_tracking_evidence import COMMAND_TRACKING_REPORT_JSON
    from .curriculum.stance_heading_gate import STANCE_HEADING_REPORT_JSON

    for name in (STANCE_HEADING_REPORT_JSON, COMMAND_TRACKING_REPORT_JSON):
        report = read_json_object(stage_file(stage_dir, name))
        if not report or report.get("horizon") != horizon:
            continue
        try:
            matches = ModelId.from_record(config).matches(report)
        except ValueError:
            continue
        if not matches or "stage" not in config or report.get("stage") != config["stage"]:
            continue
        if config.get("plant_identity") != report.get("plant_identity"):
            continue
        return _positive_seconds(report.get("control_dt"))
    return None


def _timing_fields(stage_dir: str | Path, name: str) -> dict[str, np.ndarray]:
    """Read only timing fields from a companion archive the caller has not already opened."""
    path = stage_file(stage_dir, name)
    if not path.is_file():
        return {}
    try:
        with np.load(path, allow_pickle=False) as data:
            return {key: data[key] for key in ("max_episode_steps", "control_dt_s") if key in data}
    except (OSError, ValueError, EOFError, zipfile.BadZipFile):
        return {}


def recorded_timing(
    stage_dir: str | Path,
    diag: Mapping[str, Any] | None = None,
    evals: Mapping[str, Any] | None = None,
) -> tuple[int | None, float | None]:
    """Read the scheduled length and seconds per control step, without assuming a model or a default clock.

    The saved configuration uses reward_weights for the effective environment arguments.
    Check both archives when available. A resumed series can have leading NaNs for
    unmeasured intervals. Withhold a conflicting number instead of picking one.
    """
    config = read_recorded_stage_config(stage_dir) or {}
    weights = config.get("reward_weights")
    if not isinstance(weights, dict):
        weights = {}
    horizons = []
    if "max_episode_steps" in weights:
        horizons.append(positive_gate_count(weights["max_episode_steps"]))
    dt = _positive_seconds(weights.get("timestep"))
    skip = positive_gate_count(weights.get("frame_skip"))
    interval = dt * skip if dt and skip else None
    if diag is None:
        diag = _timing_fields(stage_dir, "diagnostics.npz")
    if evals is None:
        evals = _timing_fields(stage_dir, "evaluations.npz")
    conflict = False
    for data in (diag, evals):
        if "max_episode_steps" in data:
            value = np.asarray(data["max_episode_steps"])
            horizons.append(positive_gate_count(value.item()) if value.ndim == 0 else None)
        if "control_dt_s" not in data:
            continue
        periods = np.asarray(data["control_dt_s"])
        if periods.ndim > 1 or periods.dtype.kind not in "fiu":
            conflict = True
            continue
        periods = periods[~np.isnan(periods)]
        if periods.size:
            interval = interval or _positive_seconds(periods[0].item())
            if interval is None or not np.allclose(periods, interval, rtol=1e-7, atol=0):
                conflict = True
    horizon = horizons[0] if len(set(horizons)) == 1 else None
    if conflict:
        interval = None
    elif interval is None and horizon:
        interval = _report_interval(stage_dir, config, horizon)
    return horizon, interval


def termination_fraction_keys(files: Iterable[str]) -> list[str]:
    """Sparse rollout fraction keys. Their counts use the separate rollout_term_count_ prefix."""
    return [key for key in files if key.startswith("term_") and key != "term_timesteps"]


def _clock(values: Any) -> np.ndarray | None:
    steps = np.asarray(values)
    if steps.ndim != 1 or steps.dtype.kind not in "fiu" or not np.isfinite(steps).all():
        return None
    if (steps < 0).any() or (steps[1:] <= steps[:-1]).any():
        return None
    return steps


def step_windows(timesteps: Any, sample_steps: Any, fraction: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Select first and last windows on the rollout clock, before filtering sparse or missing samples."""
    steps = _clock(timesteps)
    samples = _clock(sample_steps)
    if steps is None or not steps.size or samples is None or not 0 < fraction <= 1:
        return None
    width = (steps[-1] - steps[0]) * fraction
    return samples <= steps[0] + width, (samples >= steps[-1] - width) & (samples <= steps[-1])


@dataclass(frozen=True)
class TerminationMix:
    """Reason counts among terminal events. Time-limit-only episodes emit no reason."""

    counts: dict[str, int] | None

    @property
    def total(self) -> int | None:
        return sum(self.counts.values()) if self.counts is not None else None

    @property
    def shares(self) -> dict[str, float]:
        total = self.total
        if not total or self.counts is None:
            return {}
        return {reason: count / total for reason, count in self.counts.items() if count}

    @property
    def label(self) -> str:
        if self.total is None:
            return "counts unavailable"
        return f"n={self.total}" if self.total else "no events"


def termination_mix(diag: Mapping[str, Any], *, last_fraction: float | None = None) -> TerminationMix:
    """Pool terminal event counts, optionally restricting by rollout end step.

    The term_timesteps clock omits rollouts without events. An entire stage
    without a terminal event has no sparse series at all, but still records
    rollout_falls. Historical fraction-only files cannot establish a pooled
    denominator. Never weight a one-event rollout as much as a 99-event one.
    """
    missing = TerminationMix(None)
    steps = _clock(diag.get("timesteps"))
    events = _clock(diag.get("term_timesteps", []))
    if steps is None or not steps.size or events is None or (events > steps[-1]).any():
        return missing
    selected = np.ones(events.shape, dtype=bool)
    if last_fraction is not None:
        windows = step_windows(steps, events, last_fraction)
        if windows is None:
            return missing
        _, selected = windows
    prefix = "rollout_term_count_"
    reasons = {key.removeprefix(prefix) for key in diag if key.startswith(prefix)}
    reasons.update(key.removeprefix("term_") for key in termination_fraction_keys(diag))
    if "term_timesteps" not in diag:
        # No sparse records. Require evidence that the rollout counts were measured.
        dense = step_windows(steps, steps, 1.0 if last_fraction is None else last_fraction)
        falls = np.asarray(diag.get("rollout_falls", diag.get("rollout_episodes")))
        if reasons or dense is None or falls.shape != dense[1].shape or not np.all(falls[dense[1]] == 0):
            return missing
        return TerminationMix({})
    if not selected.any():
        return TerminationMix({})
    if not reasons:
        return missing
    counts = {}
    for reason in sorted(reasons):
        values = np.asarray(diag.get(prefix + reason))
        if values.shape != selected.shape or values.dtype.kind not in "fiu":
            return missing
        measured = values[selected]
        if not np.isfinite(measured).all() or (measured < 0).any() or (measured != np.floor(measured)).any():
            return missing
        counts[reason] = int(measured.sum())
    return TerminationMix(counts)
