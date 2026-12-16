"""A short console block naming a stage's most saturated actuators, read from its eval ledger (report only).

Printed after every stage, whatever its gate, so a habit like an actuator
parked at its limit is visible without opening a CSV.  It reads the
``eval_episodes.csv`` the evaluation callback already wrote, at its last
evaluation (the policy the stage ends on), and nothing else:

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
from pathlib import Path

from ..gait.body_telemetry import RAIL_STEP_SHARE, SATURATED_SHARE_SUFFIX
from ..gait.constants import SATURATION_ABS
from .training_history import EVAL_EPISODES_FILENAME, _read_csv, saturation_sign

#: At most this many actuators are named.
TOP_ACTUATORS = 3


def _number(value: str | None) -> float:
    try:
        return float(value) if value not in (None, "") else math.nan
    except ValueError:
        return math.nan


def _last_evaluation(rows: Sequence[Mapping[str, str]]) -> tuple[int | None, list[Mapping[str, str]]]:
    steps = [_number(row.get("timesteps")) for row in rows]
    finite = [step for step in steps if math.isfinite(step)]
    if not finite:
        return None, []
    last = max(finite)
    return int(last), [row for row, step in zip(rows, steps) if step == last]


def _signs(rows: Sequence[Mapping[str, str]], prefix: str = "") -> dict[str, str]:
    """Each actuator's sign: from the episodes that name it (their positive share), else its at-rail entries."""
    shares: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        name = (row.get(f"{prefix}saturated_actuator") or "").strip()
        share = _number(row.get(f"{prefix}saturated_actuator_positive_share"))
        if name and math.isfinite(share):
            shares[name].append(share)
    signs = {name: saturation_sign(statistics.fmean(values)) for name, values in shares.items()}
    if not prefix:
        for row in rows:
            for entry in (row.get("rail_actuators") or "").split(";"):
                entry = entry.strip()
                if entry and entry[-1] in "+-":
                    signs.setdefault(entry[:-1], entry[-1])
    return signs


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
            ranked.append((statistics.fmean(values), max(values), sum(v > RAIL_STEP_SHARE for v in values), column))
    ranked = [entry for entry in ranked if entry[0] > 0.0]
    ranked.sort(key=lambda entry: (-entry[0], entry[3]))
    lines = []
    for mean, worst, over, column in ranked[:top]:
        name = column[: -len(SATURATED_SHARE_SUFFIX)]
        lines.append(
            f"  {name} {signs.get(name, '')}".rstrip()
            + f": {_pct(mean)} of window steps (episode mean), worst episode {_pct(worst)}, "
            f"over {RAIL_STEP_SHARE:.0%} in {over}/{len(rows)} episodes"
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
    """The block for *stage_dir*'s last evaluation; ``""`` when it has no eval ledger or no saturation columns."""
    table = _read_csv(Path(stage_dir) / EVAL_EPISODES_FILENAME)
    if table is None:
        return ""
    header, all_rows = table
    if "saturated_actuator_fraction" not in header:
        return ""
    step, rows = _last_evaluation(all_rows)
    if step is None or not rows:
        return ""
    settled = "settled_saturated_actuator_fraction" in header
    lines = [
        f"Actuator saturation — last evaluation (at {step:,} timesteps, {len(rows)} episodes; "
        f"|command| >= {SATURATION_ABS:g}; report only, never a verdict):"
    ]
    if settled:
        start = _number(rows[0].get("settled_window_start_step"))
        window = f"from step {int(start)}" if math.isfinite(start) else "after the reset transient"
        lines.append(f" This stage's gate has no settle window; read over a report window {window}:")
        body = _named_lines(rows, "settled_", top)
    else:
        lines.append(" Post-settle window, as the hold gate reads it:")
        found = _per_actuator_lines(header, rows, top)
        body = found if found is not None else _named_lines(rows, "", top)
    lines += body or ["  no actuator reached the threshold in any episode"]
    if "filtered_saturated_actuator_fraction" in header:
        values = [_number(row.get("filtered_saturated_actuator_fraction")) for row in rows]
        finite = [v for v in values if math.isfinite(v)]
        if finite:
            worst_row = rows[values.index(max(finite))]
            name = (worst_row.get("filtered_saturated_actuator") or "").strip()
            lines.append(
                f" After the env's command filter (the gate reads the command before it): worst episode "
                f"{_pct(max(finite))}" + (f" ({name})" if name else "") + f", median {_pct(statistics.median(finite))}"
            )
    return "\n".join(lines)
