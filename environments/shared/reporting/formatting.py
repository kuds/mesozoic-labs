"""Value normalisation and duration formatting for result reporting.

Leaf helpers with no dependencies on the rest of the reporting package."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Literal

from ..curriculum.command_tracking_evidence import COMMAND_TRACKING_NUMERIC_SUMMARY_KEYS
from ..curriculum.recovery_gate import RECOVERY_COUNTS, RECOVERY_GATE_KIND, RECOVERY_SUMMARY_KEYS
from ..result_metrics import DECIMAL_PLACES, FINAL_METRICS, SELECTED_METRICS, TRAINING_METRICS


def json_safe_metrics(value: Any) -> Any:
    """Copy report data, representing unmeasured and non-finite floats as JSON null.

    Failing panels can contain NaN and infinity. Preserve their explanations
    in the report and the original values for ranking and text rendering.
    """
    if isinstance(value, Mapping):
        return {key: json_safe_metrics(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe_metrics(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def parse_optional_bool(value: Any) -> bool | None:
    """Parse a serialized boolean without treating non-empty strings as true."""
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "0", "no"}:
            return False
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(value, float) and math.isnan(value):
            return None
        if value == 1:
            return True
        if value == 0:
            return False
    scalar_item = getattr(value, "item", None)
    if callable(scalar_item):
        try:
            scalar = scalar_item()
        except (TypeError, ValueError):
            return None
        if scalar is not value:
            return parse_optional_bool(scalar)
    return None


def _optional_metric(value: Any, *, digits: int | None = None) -> int | float | None:
    """Normalize an optional numeric metric for JSON output."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError(f"result metric must be numeric or null, got {value!r}")
    if not isinstance(value, (int, float)):
        try:
            value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"result metric must be numeric or null, got {value!r}") from exc
    numeric = float(value)
    if not math.isfinite(numeric):
        return None
    if digits is None and isinstance(value, int):
        return int(value)
    return round(numeric, digits) if digits is not None else numeric


def stage_metric_values(
    result: Mapping[str, Any], *, target: Literal["summary", "csv"]
) -> dict[str, int | float | None]:
    """Round once at the export boundary, retaining each format's absent-field rules."""
    defaults = {"best_eval_timestep": result.get("best_eval_step"), "duration_seconds": 0.0}
    output: dict[str, int | float | None] = {}
    for metric in (*TRAINING_METRICS, *FINAL_METRICS, *SELECTED_METRICS):
        key = metric.column if target == "csv" else metric.summary
        if key is None:
            continue
        # Historical summaries can omit selected metrics. CSV always has the columns.
        if (
            target == "summary"
            and (metric in SELECTED_METRICS or metric.unit == "count")
            and metric.source not in result
        ):
            continue
        value = result.get(metric.source, defaults.get(metric.source))
        output[key] = _optional_metric(value, digits=metric.digits)
    if result.get("gate_kind") == RECOVERY_GATE_KIND:
        for key in RECOVERY_SUMMARY_KEYS:
            if key in result:
                output[key] = _optional_metric(result[key], digits=None if key in RECOVERY_COUNTS else 4)
    return output


def format_metric(unit: str, mean: Any, std: Any = None) -> str:
    """Format a measured value and its optional deviation for a human-readable report."""
    if mean is None or mean == "":
        return "not measured"
    digits = DECIMAL_PLACES[unit]
    spec = f".{digits}f" if digits is not None else ""
    value = format(float(mean), spec)
    if std is not None and std != "":
        value += f" +/- {float(std):{spec}}"
    return value


def format_duration(seconds: float) -> str:
    """Format seconds into a human-readable string (e.g. ``2h 15m 30s``)."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h}h {m}m {s}s"
    elif m > 0:
        return f"{m}m {s}s"
    return f"{s}s"


def format_duration_hms(seconds: float) -> str:
    """Format seconds as ``H:MM:SS``."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h}:{m:02d}:{s:02d}"


def command_panel_metrics(
    results: Mapping[str, Any], keys: tuple[str, ...] = COMMAND_TRACKING_NUMERIC_SUMMARY_KEYS
) -> dict[str, int | float | None]:
    """Use whole counts and the same precision for bounds in JSON and both CSVs."""
    return {
        key: _optional_metric(
            results.get(key),
            digits=None if key.endswith(("_episodes", "_successes", "_falls")) else DECIMAL_PLACES["fraction"],
        )
        for key in keys
    }


def hold_panel_columns(
    kind: str | None, results: Mapping[str, Any], curriculum: Mapping[str, Any]
) -> dict[str, int | float | None]:
    """The same Hold counts and bounds in both CSV writers and summary.json.

    A refused or skipped report supplies no observations. A valid, undersized
    panel still has measurements even though it failed. Preserve the judged
    thresholds independently of the original training configuration.
    """
    from ..curriculum.hold_panel import HOLD_STATISTICS

    if not isinstance(kind, str) or kind not in HOLD_STATISTICS:
        return {}
    count, fraction, bound = HOLD_STATISTICS[kind]
    return {
        "clean_stance_lcb_threshold": _optional_metric(
            curriculum.get("min_clean_hold_lcb", results.get("clean_stance_lcb_threshold"))
        ),
        "stance_required_seeds": _optional_metric(
            curriculum.get("min_eval_episodes", results.get("stance_required_seeds"))
        ),
        "stance_observed_seeds": _optional_metric(results.get("stance_observed_seeds")),
        "stance_heading_count": _optional_metric(results.get("stance_heading_count")),
        "stance_policy_episodes": _optional_metric(results.get("stance_policy_episodes")),
        count: _optional_metric(results.get(count)),
        fraction: _optional_metric(results.get(fraction), digits=DECIMAL_PLACES["fraction"]),
        bound: _optional_metric(results.get(bound), digits=DECIMAL_PLACES["fraction"]),
    }


def hold_panel_line(counts: Mapping[str, Any]) -> str:
    """Show only observed panel sizes, alongside the separately configured minimum."""
    from ..curriculum.hold_panel import HOLD_COUNTS

    if any(counts.get(key) is None for key in HOLD_COUNTS):
        return ""
    return (
        f"Hold panel  ·  unique reset seeds {counts['stance_observed_seeds']} "
        f"(minimum {counts['stance_required_seeds']})  ·  headings {counts['stance_heading_count']}  ·  "
        f"policy episodes {counts['stance_policy_episodes']}"
    )
