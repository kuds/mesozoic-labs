"""Read the robot drive advisories already reduced by the trainer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..curriculum.progress_report import PROGRESS_FILENAME
from ..file_io import read_json_object
from ..gait.balance_telemetry import FORCE_LIMIT_FRACTION
from .formatting import _optional_metric


def _metric(value: Any, spec: str = ".3g") -> str:
    try:
        number = _optional_metric(value)
        if number is not None and number >= 0:
            return format(number, spec)
    except (ValueError, OverflowError):
        pass
    return "n/a"


def _panel(panel: dict[str, Any], *, training: bool) -> list[str]:
    """Each source reports its own step, coverage and worst single-episode exposure."""
    label = "Training rollout" if training else "Evaluation"
    step = panel.get("timesteps")
    episodes = panel.get("episodes")
    measured = panel.get("measured_episodes" if training else "measured")
    affected = panel.get("affected_episodes" if training else "affected")
    if not all(type(n) is int and n >= 0 for n in (step, episodes, measured)) or not episodes or measured > episodes:
        return []
    line = f"  {label} at step {step:,} — {measured}/{episodes} episodes measured"
    if measured < episodes or panel.get("partial_episodes") or panel.get("unmeasured_drives"):
        line += " (incomplete coverage)"
    if not measured:
        return [line + ", near-limit exposure unknown"]
    if type(affected) is int and 0 <= affected <= measured:
        line += f", {affected} near limit"
        if affected:
            line = "  WARNING " + line.lstrip()
    lines = [line]
    worst = panel.get("worst")
    if isinstance(worst, dict) and isinstance(worst.get("actuator"), str):
        where = "worker" if training else "episode"
        lines.append(
            f"    {worst['actuator']} ({where} {worst.get(where, '?')})"
            f" peak {_metric(worst.get('peak_nm'))} N·m, max {_metric(worst.get('peak_fraction'), '.1%')} of cap,"
            f" longest near limit {_metric(worst.get('longest_near_limit_ms'), '.6g')} ms,"
            f" {_metric(worst.get('near_limit_ms'), '.6g')} ms total"
        )
    if isinstance(panel.get("rms_actuator"), str):
        lines.append(f"    Highest RMS {panel['rms_actuator']} {_metric(panel.get('peak_rms_nm'))} N·m")
    recurring = panel.get("recurring_drives")
    if isinstance(recurring, list) and recurring and all(isinstance(name, str) for name in recurring):
        lines.append("    Repeated near-limit exposure on " + ", ".join(recurring))
    return lines


def render_robot_health_summary(stage_dir: Path) -> str:
    """Latest evaluation and nonempty rollout from progress.json, when available."""
    progress = read_json_object(stage_dir / PROGRESS_FILENAME) or {}
    health = progress.get("robot_health")
    if not isinstance(health, dict):
        return ""
    lines = []
    for source in ("evaluation", "training"):
        panel = health.get(source)
        if isinstance(panel, dict):
            lines.extend(_panel(panel, training=source == "training"))
    if not lines:
        return ""
    header = (
        f"Robot drive loads (advisory, {PROGRESS_FILENAME})"
        f" — near limit ≥{FORCE_LIMIT_FRACTION:.0%} of simulated torque cap"
    )
    return "\n".join([header, *lines])
