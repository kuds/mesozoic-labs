"""Report command saturation at the last evaluation, across training and at the selected checkpoint.

An evaluation is one timestep in eval_episodes.csv. The selected checkpoint
can be earlier or later than the last evaluation. Match only its exact step.
The certificate's separate heading trials are shown by render_hold_summary.
The last evaluation shows:

* per actuator, the share of each episode's post-settle window steps at
  ``|command| >= SATURATION_ABS`` (the ledger's ``<actuator>_saturated_share``,
  the gate's own per-actuator fraction), averaged over the evaluation's
  episodes, with the worst episode and how many episodes put it over the
  hold gates' 10% bar, signed by the direction it saturates in;
* on a stage whose gate has no settle window (locomote, follow_direction,
  recover) the report-window columns instead (``settled_*``, which leave out
  the reset transient), the actuator each episode names and in how many;
* on a model whose env low-passes the command (the T. rex, the Triceratops
  robot) the same after the filter (``filtered_*``), since the gate reads the
  command before it.

An older ledger without the per-actuator columns falls back to the actuator
each episode names (``saturated_actuator``).  The block never judges: no
gate reads it.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..file_io import read_json_object
from ..gait.body_telemetry import PARKED_COMMAND_ABS, RAIL_STEP_SHARE, SATURATED_SHARE_SUFFIX
from ..gait.constants import SATURATION_ABS
from ..result_bundle import GATE_VERDICT_FILENAME
from ..run_layout import StageLayout
from ._history.ledgers import _number, _read_csv, named_classes, saturation_sign
from ._history.schema import EVAL_EPISODES_FILENAME
from .stage_artifacts import HANDOFF_SIDECAR_FILENAME, TRAINING_SELECTION_RULES

#: At most this many actuators are named.
TOP_ACTUATORS = 3


@dataclass(frozen=True)
class _Evaluation:
    step: int
    total: int
    measured: int
    over: int
    peak: float
    actuator: str

    def summary(self) -> str:
        coverage = f"{self.measured}/{self.total} measured"
        if not self.measured:
            return f"unmeasured ({coverage})"
        name = f" ({self.actuator})" if self.actuator else ""
        return f"{self.over}/{self.measured} over {RAIL_STEP_SHARE:.0%}, worst {_pct(self.peak)}{name}, {coverage}"


def _evaluation(step: int, rows: Sequence[Mapping[str, str]], prefix: str) -> _Evaluation:
    """A missing window supplies neither a violation nor a measured negative."""
    measured = over = 0
    peak, name = 0.0, ""
    for row in rows:
        value = _number(row.get(f"{prefix}saturated_actuator_fraction"))
        if not math.isfinite(value):
            continue
        measured += 1
        over += value > RAIL_STEP_SHARE
        if value > peak:
            peak = value
            name = (row.get(f"{prefix}saturated_actuator") or "").strip()
    return _Evaluation(step, len(rows), measured, over, peak, name)


def _history_lines(evals: Sequence[_Evaluation]) -> list[str]:
    """Rank by proportion over the bar, then worst episode, then earliest step."""
    measured = [item for item in evals if item.measured]
    coverage = f"{sum(item.measured for item in evals):,}/{sum(item.total for item in evals):,} episodes measured"
    if not measured:
        return [f" Training history unmeasured ({coverage})"]
    total = sum(item.over for item in measured)
    lines = [f" Training history ({coverage}) — {total} episodes over {RAIL_STEP_SHARE:.0%}"]
    if first := next((item for item in measured if item.over), None):
        lines.append(f"  First over at {first.step:,} steps — {first.summary()}")
    worst = max(measured, key=lambda item: (item.over / item.measured, item.peak))
    if worst.peak:
        lines.append(f"  Worst evaluation at {worst.step:,} steps — {worst.summary()}")
    return lines


def _parking_line(groups: Mapping[int, Sequence[Mapping[str, str]]], settled: bool, top: int) -> str:
    """Count each signed actuator once per evaluation, regardless of the episode count."""
    counts: Counter[str] = Counter()
    measured = 0
    for rows in groups.values():
        # Body columns use the original window, even on stages with a separate report window.
        valid = [row for row in rows if math.isfinite(_number(row.get("actuators_parked")))]
        if valid:
            measured += 1
            counts.update({label for row in valid for label in named_classes(row.get("parked_actuators"))})
    window = "whole episode" if settled else "post-settle"
    labels = [
        f"{name} in {n}/{measured}" for name, n in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:top]
    ]
    result = ", ".join(labels) or ("none recorded" if measured else "unmeasured")
    return (
        f" Parked ({window}, |mean| ≥ {PARKED_COMMAND_ABS:g}, {measured}/{len(groups)} evaluations measured) — {result}"
    )


def _selected_line(layout: StageLayout, evals: Sequence[_Evaluation]) -> str:
    """Use the checkpoint's own step, never a nearby evaluation or the best score's step."""
    record = read_json_object(layout.file(HANDOFF_SIDECAR_FILENAME))
    if not record:
        return " Selected checkpoint — training step unavailable"
    step = record.get("timesteps")
    name = record.get("selected")
    verdict = read_json_object(layout.file(GATE_VERDICT_FILENAME)) or {}
    checkpoint = verdict.get("checkpoint")
    if isinstance(checkpoint, str) and checkpoint and Path(checkpoint).stem != name:
        return " Selected checkpoint — training record differs from the gate verdict"
    label = " Selected checkpoint" + (f" {name}" if isinstance(name, str) and name else "")
    if type(step) is not int or step < 0:
        return f"{label} — training step unavailable"
    if not isinstance(name, str) or name not in TRAINING_SELECTION_RULES:
        return f"{label} at {step:,} steps — no training screen bound to this checkpoint"
    match = next((item for item in evals if item.step == step), None)
    result = f"in-training evaluation, {match.summary()}" if match else "no evaluation at this exact step"
    return f"{label} at {step:,} steps — {result}"


def _signs(rows: Sequence[Mapping[str, str]], prefix: str = "") -> dict[str, str]:
    """Combine all recorded directions, including rail entries for non-leading actuators."""
    signs: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        name = (row.get(f"{prefix}saturated_actuator") or "").strip()
        share = _number(row.get(f"{prefix}saturated_actuator_positive_share"))
        if name and math.isfinite(share):
            signs[name].add(saturation_sign(share))
        if not prefix:
            for token in (row.get("rail_actuators") or "").split(";"):
                entry = token.strip()
                if len(entry) > 1 and entry[-1] in "+-":
                    signs[entry[:-1]].add(entry[-1])
    return {name: next(iter(values)) if len(values) == 1 else "+/-" for name, values in signs.items()}


def _pct(value: float) -> str:
    return f"{value:.1%}" if math.isfinite(value) else "n/a"


def _per_actuator_lines(header: Sequence[str], rows: Sequence[Mapping[str, str]], top: int) -> list[str] | None:
    """The top actuators by mean share over the episodes; ``None`` when the ledger has no per-actuator columns."""
    columns = [column for column in header if column.endswith(SATURATED_SHARE_SUFFIX)]
    if not columns:
        return None
    signs = _signs(rows)
    ranked = []
    for column in columns:
        values = [v for v in (_number(row.get(column)) for row in rows) if math.isfinite(v)]
        if values:
            ranked.append(
                (statistics.fmean(values), max(values), sum(v > RAIL_STEP_SHARE for v in values), column, len(values))
            )
    ranked = [entry for entry in ranked if entry[0] > 0.0]
    ranked.sort(key=lambda entry: (-entry[0], entry[3]))
    lines = []
    for mean, worst, over, column, measured in ranked[:top]:
        name = column[: -len(SATURATED_SHARE_SUFFIX)]
        lines.append(
            f"  {name} {signs.get(name, '')}".rstrip()
            + f": {_pct(mean)} of window steps (episode mean), worst episode {_pct(worst)}, "
            f"over {RAIL_STEP_SHARE:.0%} in {over}/{measured} episodes"
        )
    return lines


def _named_lines(rows: Sequence[Mapping[str, str]], prefix: str, top: int) -> list[str]:
    """The actuators the episodes name (``<prefix>saturated_actuator``): in how many, and their fractions there."""
    fractions: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        name = (row.get(f"{prefix}saturated_actuator") or "").strip()
        fraction = _number(row.get(f"{prefix}saturated_actuator_fraction"))
        if name and math.isfinite(fraction):
            fractions[name].append(fraction)
    signs = _signs(rows, prefix)
    counts = Counter({name: len(values) for name, values in fractions.items()})
    lines = []
    for name, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:top]:
        values = fractions[name]
        lines.append(
            f"  {name} {signs.get(name, '')}".rstrip()
            + f": the most saturated actuator in {count}/{len(rows)} episodes, "
            f"{_pct(statistics.median(values))} of window steps there (median), worst {_pct(max(values))}"
        )
    return lines


def render_saturation_summary(stage_dir: str | Path, *, top: int = TOP_ACTUATORS) -> str:
    """Return an empty string when there is no ledger or no saturation evidence column."""
    layout = StageLayout(Path(stage_dir))
    table = _read_csv(layout.file(EVAL_EPISODES_FILENAME))
    if table is None:
        return ""
    header, all_rows = table
    if "saturated_actuator_fraction" not in header:
        return ""
    groups: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in all_rows:
        step = _number(row.get("timesteps"))
        if step.is_integer() and step >= 0:
            groups[int(step)].append(row)
    if not groups:
        return ""
    settled = "settled_saturated_actuator_fraction" in header
    prefix = "settled_" if settled else ""
    evals = [_evaluation(t, groups[t], prefix) for t in sorted(groups)]
    last = evals[-1]
    rows = groups[last.step]
    measured = [row for row in rows if math.isfinite(_number(row.get(f"{prefix}saturated_actuator_fraction")))]
    lines = [
        f"Actuator saturation — last evaluation (at {last.step:,} timesteps, {len(rows)} episodes; "
        f"{last.measured}/{last.total} measured; "
        f"|command| >= {SATURATION_ABS:g}; report only, never a verdict):"
    ]
    if settled:
        start = _number(rows[0].get("settled_window_start_step"))
        window = f"from step {int(start)}" if math.isfinite(start) else "after the reset transient"
        lines.append(f" This stage's gate has no settle window; read over a report window {window}:")
    else:
        lines.append(" Post-settle window, as the hold gate reads it:")
    if not measured:
        lines.append("  unmeasured — no valid windows")
    elif last.peak == 0:
        lines.append("  no actuator reached the threshold in the measured episodes")
    else:
        body = [] if settled else _per_actuator_lines(header, measured, top)
        lines += body or _named_lines(measured, prefix, top) or [f"  {last.summary()}"]
    if "filtered_saturated_actuator_fraction" in header:
        values = [_number(row.get("filtered_saturated_actuator_fraction")) for row in rows]
        finite = [v for v in values if math.isfinite(v)]
        if finite:
            worst_row = rows[values.index(max(finite))]
            name = (worst_row.get("filtered_saturated_actuator") or "").strip()
            lines.append(
                f" After the env's command filter (the gate reads the command before it): worst episode "
                f"{_pct(max(finite))}" + (f" ({name})" if name else "") + f", median {_pct(statistics.median(finite))}"
                f" ({len(finite)}/{len(rows)} measured)"
            )
        else:
            lines.append(f" After the env's command filter — unmeasured (0/{len(rows)} measured)")
    if len(evals) > 1:
        lines.extend(_history_lines(evals))
    if "parked_actuators" in header:
        lines.append(_parking_line(groups, settled, top))
    lines.append(_selected_line(layout, evals))
    return "\n".join(lines)
