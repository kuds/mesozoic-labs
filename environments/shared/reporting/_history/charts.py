"""Render training history panels for individual runs and comparisons."""

from __future__ import annotations

import io
import math
import re
import textwrap
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Sequence

import numpy as np

from ...gait import body_telemetry as _body
from .ledgers import (
    _lr_label,
    _lr_prefixes,
    most_named,
    tally,
)
from .pages import (
    _SPREAD_NOTES,
    PageSpec,
    Quantity,
)
from .records import (
    RunHistory,
    _at,
    _fmt_steps,
    _k3_points,
    _pair_label,
    _row_max,
    _side,
    rollout_series,
)
from .schema import (
    _RIGHT_SIDES,
    _SHARE_KEYS,
    ACTUATOR_COLUMN,
    ACTUATOR_FRACTION_COLUMN,
    DIAGNOSTICS_FILENAME,
    DIAGNOSTICS_SHARES,
    K3_JOINT_MAX_FALLS,
    K3_JUDGE_SCHEMAS,
    K3_OWN_MAX_FALLS,
    NAMED_CLASS_COLUMNS,
    NOT_RECORDED_ACTUATOR,
    POLICY_PROBE_FILENAME,
    ROLLOUT_SHARE_LEVEL,
    ROLLOUT_SHARES,
    SATURATION_FLAG_EPISODES,
    SATURATION_REASON,
    UNMEASURED_ACTUATOR,
)

# The categorical palette (fixed order, never cycled), chart ink and status red.
_SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
_INK = "#0b0b0b"
_INK_2 = "#52514e"
_MUTED = "#898781"
_GRID = "#e1e0d9"
_AXIS = "#c3c2b7"
_SURFACE = "#fcfcfb"
_CRITICAL = "#d03b3b"
_HANDOFF = "#008300"
#: The palette less the handoff green, for lines drawn beside the handoff mark.
_OTHER_SERIES = tuple(colour for colour in _SERIES if colour != _HANDOFF)
#: Distinct colours for up to ten left/right pairs (the two five-drive quadrupeds).
_PAIR_SERIES = (*_OTHER_SERIES, "#8b542c", "#007f91", "#434d75")
_ZERO_CELL = "#ecebe6"
_GROUP_STYLES = ("-", "--", ":", "-.")
#: Sequential ramps for the count strips: blue (the clean count) and orange (every problem count), light to dark.
_RAMPS = {
    "blue": ("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"),
    "orange": ("#fde4d6", "#f9c3a6", "#f4a079", "#eb6834", "#c94f1d", "#9e3c14", "#70290c"),
}
#: At most this many runs on one comparison page (one categorical hue each).
MAX_RUNS = len(_SERIES)
#: The PNG resolution: 96 dpi draws a point size as a browser does (10.5 pt = 14 px), and the HTML shows each page
#: at its native width, never upscaled; it keeps a dozen reports of ten pages under about 30 MB.
DEFAULT_DPI = 96
#: A training-fall strip's colour scale tops out here (a window at or above it is the darkest cell).
TRAINING_FALL_CAP = 0.10


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    """A centred rolling mean over *window* evaluations of the finite values, the window cut at the ends.

    NaN where the window holds no finite value; the output is as long as the input.
    """
    values = np.asarray(values, dtype=float)
    if window <= 1 or values.size == 0:
        return values
    finite = np.isfinite(values)
    total = np.concatenate(([0.0], np.cumsum(np.where(finite, values, 0.0))))
    count = np.concatenate(([0.0], np.cumsum(finite.astype(float))))
    index = np.arange(values.size)
    low = np.clip(index - (window - 1) // 2, 0, values.size)
    high = np.clip(index + window // 2 + 1, 0, values.size)
    sums, counts = total[high] - total[low], count[high] - count[low]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(counts > 0, sums / np.where(counts > 0, counts, 1.0), np.nan)


def _quantity_feet(run: RunHistory, quantity: Quantity) -> list[str]:
    """Feet with hip roll for hip roll keys, otherwise feet with floor or centre-of-pressure readings."""
    return run.hip_roll_feet if "hip_roll" in quantity.key else run.feet


def member_columns(runs: Sequence[RunHistory], quantity: Quantity) -> list[str]:
    """The columns a multi-column quantity draws for *runs*: its members resolved against each run's reduced
    columns, in first-seen order; with ``nonzero_only``, those finite and non-zero at some evaluation of some run."""
    found: list[str] = []
    for run in runs:
        held = list(run.evaluations.get("columns", {}))
        if quantity.actuator_groups:
            held = [
                column
                for column in held
                if run.actuator_groups.get(member_label(quantity, column)) in quantity.actuator_groups
            ]
        for member in quantity.members:
            if member.startswith("re:"):
                pattern = re.compile(member[3:])
                matches = [column for column in held if pattern.fullmatch(column)]
            else:
                matches = [member] if member in held else []
            found += [column for column in matches if column not in found]
    if quantity.nonzero_only:

        def nonzero(column: str) -> bool:
            for run in runs:
                values = run.column(column)
                if values is not None and np.any(np.isfinite(values) & (values != 0.0)):
                    return True
            return False

        found = [column for column in found if nonzero(column)]
    return found


def member_label(quantity: Quantity, column: str) -> str:
    """A member column's label: its name without the quantity's ``strip_suffix``."""
    suffix = quantity.strip_suffix
    return column[: -len(suffix)] if suffix and column.endswith(suffix) else column


def member_styles(labels: Sequence[str]) -> dict[str, tuple[str, Any]]:
    """``{label: (colour, linestyle)}``: a left-right pair shares a colour (right solid, left dashed), every other
    label its own colour, in order; past the palette, the colours repeat with a dotted line."""
    colours: dict[str, str] = {}
    styles: dict[str, tuple[str, Any]] = {}
    for label in labels:
        side, rest = _side(label)
        key = _pair_label(side, rest)
        if key not in colours:
            index = len(colours)
            colours[key] = _PAIR_SERIES[index % len(_PAIR_SERIES)]
            repeat = index // len(_PAIR_SERIES)
        else:
            repeat = 0
        style: Any = "--" if side is not None and side not in _RIGHT_SIDES else ("-" if not repeat else ":")
        styles[label] = (colours[key], style)
    return styles


def _values(
    run: RunHistory, quantity: Quantity, foot: str | None, stat: str = "mean", member: str | None = None
) -> tuple[np.ndarray, np.ndarray] | None:
    """``(x in millions of steps, y)`` of one quantity for one run (one member column of a multi-column one), or
    ``None`` when absent."""
    if member is not None:
        if (
            quantity.actuator_groups
            and run.actuator_groups.get(member_label(quantity, member)) not in quantity.actuator_groups
        ):
            return None
        values = run.column(member, stat)
        return None if values is None else (run.steps / 1e6, values * quantity.scale)
    if quantity.kind == "training":
        if run.training is None:
            return None
        return run.training["window_end"] / 1e6, np.asarray(run.training[quantity.key], dtype=float)
    if quantity.kind in ("count", "series"):
        series = run.series(quantity.key)
        return None if series is None else (run.steps / 1e6, series)
    key = quantity.key
    if key.startswith("lr:"):
        column = run.lr.get(key[3:])
        if column is None:
            return None
        key = column
    elif foot is not None:
        key = key.format(foot=foot)
    values = run.column(key, stat)
    return None if values is None else (run.steps / 1e6, values * quantity.scale)


def _common(values: Iterable[float | None]) -> list[float]:
    return sorted({float(v) for v in values if v is not None and math.isfinite(v)})


def _band_text(runs: Sequence[RunHistory], lower: str, upper: str) -> str:
    """The band edges counted, as ``[-0.6, +0.4]``, or why there are none."""
    pairs = {(run.band_edges.get(lower), run.band_edges.get(upper)) for run in runs if run.band_edges}
    pairs = {pair for pair in pairs if None not in pair}
    if not pairs:
        return "(no band edges recorded: none counted)"
    if len(pairs) > 1:
        return "(each run's own edges)"
    low, high = pairs.pop()
    suffix = ""
    if any(run.band_edges_source and "reference" in run.band_edges_source for run in runs):
        suffix = (
            "; this run does not pay the band (reference edges)"
            if len(runs) == 1
            else "; runs that do not pay the band are counted against the same edges"
        )
    return f"[{low:+g}, {high:+g}]{suffix}"


def _bar_text(runs: Sequence[RunHistory], key: str, scale: float = 1.0, unit: str = "") -> str:
    values = _common(run.bars.get(key) for run in runs)
    if not values:
        return "the bar (none declared)"
    if len(values) > 1:
        return "each run's bar"
    value = values[0]
    if scale != 1.0:
        return f"{value * scale:g} {unit} ({value:g} m)"
    return f"{value:g}{(' ' + unit) if unit else ''}"


def _quantity_title(quantity: Quantity, runs: Sequence[RunHistory]) -> str:
    rail = quantity.key[: -len("_over_bar")] if quantity.key.endswith("_over_bar") else None
    bar = ""
    if rail == "max_sole_corner_lift_m":
        bar = _bar_text(runs, rail, 1000.0, "mm")
    elif rail == "max_sole_tilt_deg":
        bar = _bar_text(runs, rail, unit="degrees")
    elif rail is not None:
        bar = _bar_text(runs, rail)
    return quantity.title.format(
        bar=bar,
        band=_band_text(runs, "lower", "upper"),
        pad_band=_band_text(runs, "pad_lower", "pad_upper"),
        foot="{foot}",
        judges=_judges_text(runs),
    )


def _judges_text(runs: Sequence[RunHistory]) -> str:
    """Whose judge files the K3 readout read (``files of the stance5 judge``), or ``no judge files``."""
    read = {schema for run in runs for schema in (run.k3 or {}).get("schemas", [])}
    names = [name for schema, name in K3_JUDGE_SCHEMAS.items() if schema in read]
    if not names:
        return "no judge files"
    return "files of " + (names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1])


def _reference_lines(runs: Sequence[RunHistory], quantity: Quantity) -> list[tuple[float, str, str]]:
    """``(y, label, linestyle)`` of the bars, band edges, limits and zero lines a panel draws."""
    lines: list[tuple[float, str, str]] = []
    key = quantity.key

    def band_lines(lower: str, upper: str, what: str) -> None:
        edged = [run for run in runs if run.band_edges]
        for name in (lower, upper):
            for value in _common(run.band_edges.get(name) for run in edged):
                paid = any(run.band_active for run in edged)
                lines.append((value, f"{what} {value:+g}" + ("" if paid else " (not paid)"), ":"))

    if key == "{foot}_foot_cop_fore_aft":
        band_lines("lower", "upper", "band edge")
    elif key == "{foot}_sole_cop_fore_aft":
        band_lines("pad_lower", "pad_upper", "pad band edge")
    elif key in ("max_sole_cop_fore_aft", "max_foot_cop_fore_aft", "max_sole_tilt_deg", "max_sole_corner_lift_m"):
        for value in _common(run.bars.get(key) for run in runs):
            if key == "max_sole_corner_lift_m":
                text = f"bar {value * quantity.scale:g} mm ({value:g} m)"
            elif key == "max_sole_tilt_deg":
                text = f"bar {value:g} degrees"
            else:
                text = f"{key} bar {value:g}"
            lines.append((value * quantity.scale, text, "--"))
    elif key in ("saturated", "flagged_actuators"):
        lines.append((float(SATURATION_FLAG_EPISODES), f"flag: >= {SATURATION_FLAG_EPISODES} episodes", "--"))
    elif key == ACTUATOR_FRACTION_COLUMN:
        for value in _common(run.bars.get(SATURATION_REASON) for run in runs):
            lines.append((value, f"{SATURATION_REASON} bar {value:g}", "--"))
    elif key == "actuator_force_frac_max":
        lines.append((1.0, "limit 1.0", "--"))
    elif key in ROLLOUT_SHARES:
        lines.append((ROLLOUT_SHARE_LEVEL, f"named from {ROLLOUT_SHARE_LEVEL:g}", ":"))
    elif key in ("head_tip_height_mean_m", "head_tip_height_min_m"):
        for value in _common(run.head_target for run in runs):
            lines.append((value, f"head_clearance reward target {value:g} m", ":"))
    elif key == "k3":
        # One short label for both bars, above the upper one: the own-sigma bar sits one fall under the joint-space
        # bar, so two labels overprint once the falls axis spans more than a few falls.
        bars = f"K3 bars: joint <= {K3_JOINT_MAX_FALLS} (dashed), own <= {K3_OWN_MAX_FALLS} (dotted)"
        lines.append((float(K3_JOINT_MAX_FALLS), bars, "--"))
        lines.append((float(K3_OWN_MAX_FALLS), "", ":"))
    if key.endswith(_body.COMMAND_SUFFIX) and quantity.members:
        lines += [
            (_body.PARKED_COMMAND_ABS, f"parked +/-{_body.PARKED_COMMAND_ABS:g}", ":"),
            (-_body.PARKED_COMMAND_ABS, "", ":"),
            (1.0, "rail +/-1", "--"),
            (-1.0, "", "--"),
            (0.0, "", "-"),
        ]
    lines += list(quantity.lines)
    if quantity.zero:
        lines.append((0.0, "", "-"))
    if key in ("neck_pitch_mean_deg", "head_pitch_mean_deg", "{foot}_hip_roll_mean_deg"):
        lines.append((0.0, "", "-"))
    if key.endswith(("_fore_aft", "margin_min_m", "com_fore_aft_mean_m", "shear_over_normal")) and not key.startswith(
        "max_"
    ):
        lines.append((0.0, "", "-"))
    elif key.startswith("lr:"):
        lines.append((0.0, "", "-"))
    return lines


# Layout, in inches: every page's axes span the same x range, so a step falls at the same place on every page.
_LEFT_IN = 1.0
_RIGHT_IN = 2.8
_TICKS_IN = 0.34
_HEAD_IN = 0.16
_HEAD_LINE_IN = 0.2
_MARK_ROW_IN = 0.26
_LINE_IN = 2.0
#: A comparison's panel per column of a multi-column quantity (many to a page): lower than a line panel.
_MEMBER_IN = 1.5
_COUNT_IN = 1.4
_STRIP_ROW_IN = 0.25
_TITLE_PT = 10.5
_TICK_PT = 9.5


def _wrap(text: str, width_in: float, size: float = _TITLE_PT) -> str:
    return textwrap.fill(text, width=max(20, int(width_in * 72 / (size * 0.56))))


@dataclass
class _Panel:
    quantity: Quantity | None
    foot: str | None
    title: str
    unit: str
    height: float
    strip: bool = False
    #: One member column of a multi-column quantity (a comparison's panel per column).
    member: str | None = None


def _new_figure(
    panels: Sequence[_Panel],
    *,
    width: float,
    dpi: int,
    title: str,
    legend_rows: int,
    columns: int = 1,
    left: float = _LEFT_IN,
    right: float = _RIGHT_IN,
) -> tuple[Any, list[Any]]:
    """A figure of *panels* stacked (or in *columns*) at fixed margins in inches; returns it and the axes."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    gap = 0.75 if columns > 1 else 0.0
    axes_width = (width - left - right - gap * (columns - 1)) / columns
    rows = [panels[i : i + columns] for i in range(0, len(panels), columns)]
    heads = [_HEAD_IN + _HEAD_LINE_IN * max(_wrap(p.title, axes_width).count("\n") + 1 for p in row) for row in rows]
    title = "\n".join(_wrap(line, width - left - 0.3, 12.0) for line in title.split("\n"))
    title_in = 0.2 + 0.24 * (title.count("\n") + 1)
    bottom_in = 0.5 + 0.24 * legend_rows
    heights = [max(p.height for p in row) for row in rows]
    total = title_in + _MARK_ROW_IN + sum(h + head + _TICKS_IN for h, head in zip(heights, heads)) + bottom_in
    figure = Figure(figsize=(width, total), dpi=dpi)
    FigureCanvasAgg(figure)
    figure.patch.set_facecolor("white")
    figure.text(left / width, 1 - 0.14 / total, title, ha="left", va="top", fontsize=12, color=_INK)
    axes: list[Any] = []
    y = total - title_in - _MARK_ROW_IN
    for row, height, head in zip(rows, heights, heads):
        y -= head + height
        for column, _panel in enumerate(row):
            x = left + column * (axes_width + gap)
            axis = figure.add_axes(
                (x / width, y / total, axes_width / width, height / total), sharex=axes[0] if axes else None
            )
            axes.append(axis)
        y -= _TICKS_IN
    # Read by _colourbar and _figure_legend.
    figure._history_layout = {  # type: ignore[attr-defined]
        "width": width,
        "height": total,
        "left": left,
        "right": right,
        "bottom": bottom_in,
    }
    return figure, axes


def _style_axis(axis: Any, panel: _Panel, *, top: bool) -> None:
    width_in = axis.get_position().width * axis.figure.get_figwidth()
    axis.set_title(
        _wrap(panel.title, width_in),
        loc="left",
        fontsize=_TITLE_PT,
        color=_INK,
        pad=(4 + _MARK_ROW_IN * 72) if top else 5,
    )
    if not panel.strip:
        axis.set_ylabel(panel.unit, fontsize=_TICK_PT, color=_INK_2)
    axis.grid(True, color=_GRID, linewidth=0.7, axis="x" if panel.strip else "both")
    axis.set_facecolor(_SURFACE)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(_AXIS)
    axis.tick_params(colors=_INK_2, labelsize=_TICK_PT, labelbottom=True)


def _no_value_note(context: "_Context", quantity: Quantity, foot: str | None, member: str | None = None) -> str | None:
    """Why a column quantity the files hold draws no line (nan at every evaluation), or ``None``: not held.

    A missing site, an empty window and a failed capture can all produce
    all-NaN series. Only claim a specific reason if the recorder supplied it.
    """
    if quantity.kind != "column" or quantity.key.startswith("lr:"):
        return None
    if quantity.members:
        names = [member] if member is not None else member_columns(context.runs, quantity)
        if not names and quantity.nonzero_only:
            unfiltered = member_columns(context.runs, replace(quantity, nonzero_only=False))
            if unfiltered and any(
                np.isfinite(values).any()
                for run in context.runs
                for key in unfiltered
                if (values := run.column(key)) is not None
            ):
                return f"0 at every evaluation in these files ({quantity.key}: {len(unfiltered)} columns)"
            names = unfiltered
        if not names:
            if quantity.actuator_groups and any(
                key.endswith(_body.COMMAND_SUFFIX) for run in context.runs for key in run.ledger_header
            ):
                return "No matching actuator group in the available body layout."
            return None
    elif foot is not None:
        names = [quantity.key.replace("{foot}", foot)]
    elif quantity.per_foot:
        names = [quantity.key.replace("{foot}", f) for run in context.runs for f in _quantity_feet(run, quantity)]
    else:
        names = [quantity.key]
    held = [
        name for name in dict.fromkeys(names) if any(name in run.evaluations.get("columns", {}) for run in context.runs)
    ]
    if not held:
        return None
    shown = ", ".join(held) if foot is not None or not quantity.per_foot else quantity.key.replace("{foot}", "<foot>")
    if quantity.members and member is None:
        shown = quantity.key
    reasons = {
        run.missing_reasons.get(name, "reason unrecorded")
        for name in held
        for run in context.runs
        if name in run.posture_unmeasured or name in run.body_unmeasured
    }
    if reasons:
        return f"nan on every episode ({shown}): " + ", ".join(sorted(reasons))
    if quantity.log and any(
        np.isfinite(values).any() for run in context.runs for key in held if (values := run.column(key)) is not None
    ):
        return f"No positive value on the log scale ({shown})"
    return f"no finite value over the full-horizon episodes in these files ({shown})"


def _hold_span(axis: Any, span: float) -> None:
    """At least *span* of y around what the panel draws, centred, with plain tick labels (no offset)."""
    low, high = axis.get_ylim()
    if high - low < span:
        middle = 0.5 * (low + high)
        axis.set_ylim(middle - 0.5 * span, middle + 0.5 * span)
    axis.ticklabel_format(axis="y", useOffset=False)


def _absent(axis: Any, text: str) -> None:
    """*text* centred on *axis*, wrapped to the axis's own width (matplotlib's ``wrap`` wraps to the figure's, so a
    long note ran over the y-axis label)."""
    width_in = axis.get_position().width * axis.figure.get_figwidth()
    axis.text(
        0.5,
        0.5,
        _wrap(text, 0.94 * width_in, 9.5),
        transform=axis.transAxes,
        ha="center",
        va="center",
        fontsize=9.5,
        color=_MUTED,
    )


@dataclass
class _Context:
    runs: Sequence[RunHistory]
    marks: Sequence[int]
    comparison: bool
    smooth: int
    xmax: float
    colours: list[str]
    styles: list[Any]
    colour_note: str = ""
    #: The colour of each label ``flagged_actuators`` names, over every run (:func:`_named_colours`).
    named_colours: dict[str, str] = field(default_factory=dict)
    #: The same for the other per-evaluation actuator tallies (``rail_named``, ``parked_named``), by key.
    label_colours: dict[str, dict[str, str]] = field(default_factory=dict)

    def colours_for(self, key: str) -> dict[str, str]:
        """The label colours of the actuator tally *key*."""
        return self.named_colours if key == "flagged_actuators" else self.label_colours.get(key, {})


def _strip_cmap(ramp: str, top: int) -> tuple[Any, Any]:
    """A discrete colour map for counts 0..*top*: 0 neutral, then the ramp light to dark."""
    from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap

    steps = _RAMPS[ramp]
    ramp_map = LinearSegmentedColormap.from_list(ramp, steps)
    # Zero is neutral: light on a problem count (nothing wrong), a darker grey on the clean count (none clean).
    zero = _ZERO_CELL if ramp == "orange" else "#cfccc2"
    colours = [zero] + [ramp_map(i / max(1, top - 1)) for i in range(top)]
    return ListedColormap(colours), BoundaryNorm(np.arange(-0.5, top + 1.0, 1.0), top + 1)


def _training_cmap() -> tuple[Any, Any]:
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    return LinearSegmentedColormap.from_list("training", (_ZERO_CELL, *_RAMPS["orange"])), Normalize(
        0.0, TRAINING_FALL_CAP, clip=True
    )


def _spacing(x: np.ndarray, default: float) -> float:
    gaps = np.diff(np.asarray(x, dtype=float))
    gaps = gaps[gaps > 0]
    return float(np.median(gaps)) if gaps.size else default


def _draw_strips(axis: Any, context: _Context, quantity: Quantity) -> bool:
    """One row per run, one cell per evaluation (per window for training falls), coloured by the count."""
    from matplotlib.patches import Rectangle
    from matplotlib.transforms import blended_transform_factory

    training = quantity.kind == "training"
    sizes = [n for run in context.runs for n in run.episodes_per_evaluation]
    top = max(sizes) if sizes else 10
    cmap, norm = _training_cmap() if training else _strip_cmap(quantity.ramp, top)
    drawn = False
    for row, run in enumerate(context.runs):
        values = _values(run, quantity, None)
        drawn = drawn or values is not None
        if values is None or (quantity.key == "saturated" and not np.isfinite(values[1]).any()):
            axis.text(
                0.005,
                row,
                "not recorded" if values is None else "no evaluation measured",
                transform=blended_transform_factory(axis.transAxes, axis.transData),
                va="center",
                fontsize=8.5,
                color=_MUTED,
            )
            continue
        x, y = values
        finite = np.isfinite(y)
        if training and run.training is not None:
            # Windows are contiguous: each starts where the one before ends (the last ends at its last episode).
            starts = np.concatenate(([max(0.0, x[0] - run.training["window_timesteps"] / 1e6)], x[:-1]))
            widths = x - starts
            axis.bar(
                starts[finite],
                0.8,
                width=widths[finite],
                bottom=row - 0.4,
                align="edge",
                color=cmap(norm(y[finite])),
                linewidth=0,
            )
        else:
            width = _spacing(x, 0.1)
            axis.bar(
                x[finite], 0.8, width=width, bottom=row - 0.4, align="center", color=cmap(norm(y[finite])), linewidth=0
            )
        if quantity.annotate:
            for xi, yi in zip(x[finite], y[finite]):
                if yi > 0:
                    colour = "white" if yi >= 0.5 * top else _INK
                    axis.text(xi, row, f"{yi:g}", ha="center", va="center", fontsize=7.5, color=colour)
        if quantity.key == "saturated":
            width = _spacing(x, 0.1)
            for step in run.saturation.get("flagged", []):
                axis.add_patch(
                    Rectangle(
                        (step / 1e6 - width / 2, row - 0.4),
                        width,
                        0.8,
                        fill=False,
                        edgecolor=_INK,
                        linewidth=0.8,
                        zorder=3,
                    )
                )
            for entry in run.saturation.get("runs", []):
                axis.plot(
                    entry["alarm_at"] / 1e6,
                    row,
                    marker="v",
                    markersize=7,
                    markerfacecolor="white",
                    markeredgecolor=_INK,
                    markeredgewidth=1.0,
                    linestyle="none",
                    zorder=4,
                )
    axis.set_ylim(len(context.runs) - 0.5, -0.75)
    axis.set_yticks(range(len(context.runs)))
    axis.set_yticklabels([])
    axis.tick_params(axis="y", length=0)
    # Row names on the right, in ink, each beside a swatch of the run's line.
    transform = blended_transform_factory(axis.transAxes, axis.transData)
    for row, run in enumerate(context.runs):
        axis.plot(
            [1.008, 1.04],
            [row, row],
            transform=transform,
            color=context.colours[row],
            linestyle=context.styles[row],
            linewidth=2.0,
            clip_on=False,
        )
        axis.text(1.048, row, run.label, transform=transform, va="center", ha="left", fontsize=8.5, color=_INK)
    _colourbar(axis, cmap, norm, training=training, top=top)
    return drawn


def _colourbar(axis: Any, cmap: Any, norm: Any, *, training: bool, top: int, over: bool = False) -> None:
    """A colour key beside *axis*; *over*: the top count is a cap (labelled ``>= top``)."""
    from matplotlib.cm import ScalarMappable

    figure = axis.figure
    layout = figure._history_layout
    box = axis.get_position()
    x = box.x1 + 1.9 / layout["width"]
    cax = figure.add_axes((x, box.y0, 0.11 / layout["width"], box.height))
    bar = figure.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    bar.outline.set_visible(False)
    cax.tick_params(labelsize=8, colors=_INK_2, length=2)
    if training:
        bar.set_ticks([0.0, TRAINING_FALL_CAP / 2, TRAINING_FALL_CAP])
        bar.set_ticklabels(["0", f"{TRAINING_FALL_CAP / 2:g}", f">= {TRAINING_FALL_CAP:g}"])
    else:
        ticks = list(range(0, top + 1, 2 if top > 6 else 1))
        bar.set_ticks(ticks)
        bar.set_ticklabels([f">= {t}" if over and t == top else str(t) for t in ticks])
    cax.set_title("fraction" if training else "episodes", fontsize=8, color=_INK_2, loc="left")


def _draw_members_single(axis: Any, context: _Context, quantity: Quantity) -> bool:
    """One run's member columns of a multi-column quantity, one line each (a left-right pair in one colour)."""
    run = context.runs[0]
    columns = member_columns([run], quantity)
    styles = member_styles([member_label(quantity, column) for column in columns])
    drawn = False
    for column in columns:
        values = _values(run, quantity, None, member=column)
        if values is None or not np.isfinite(values[1]).any():
            continue
        x, y = values
        if quantity.log and not (np.isfinite(y) & (y > 0)).any():
            continue
        label = member_label(quantity, column)
        colour, style = styles[label]
        axis.plot(
            x,
            y,
            color=colour,
            linestyle=style,
            linewidth=1.6,
            label=label,
            marker="o" if x.size < 40 else None,
            markersize=3,
        )
        drawn = True
    return drawn


def _draw_line_single(axis: Any, context: _Context, quantity: Quantity) -> bool:
    if quantity.members:
        return _draw_members_single(axis, context, quantity)
    run = context.runs[0]
    feet: list[str | None] = list(_quantity_feet(run, quantity)) if quantity.per_foot else [None]
    drawn = False
    for foot_index, which in enumerate(feet):
        values = _values(run, quantity, which)
        if values is None or not np.isfinite(values[1]).any():
            continue  # absent, or nan at every evaluation: said on the panel (_no_value_note), not an empty line
        x, y = values
        drawn = True
        colour = _SERIES[foot_index % len(_SERIES)] if quantity.per_foot else _SERIES[0]
        label = f"foot {which}" if which is not None else ("mean" if quantity.spread else None)
        axis.plot(x, y, color=colour, linewidth=1.7, label=label, marker="o" if x.size < 40 else None, markersize=3)
        if quantity.band is not None:
            low = run.column(quantity.band[0], "min")
            high = run.column(quantity.band[1], "max")
            if low is not None and high is not None:
                axis.fill_between(
                    x,
                    low * quantity.scale,
                    high * quantity.scale,
                    color=colour,
                    alpha=0.15,
                    linewidth=0,
                    label="episodes' window min-max",
                )
        if quantity.spread == "std":
            spread = _values(run, quantity, which, "std")
            if spread is not None:
                axis.fill_between(x, y - spread[1], y + spread[1], color=colour, alpha=0.15, linewidth=0)
        elif quantity.spread in ("max", "min"):
            worst = _values(run, quantity, which, quantity.spread)
            if worst is not None:
                axis.plot(
                    x,
                    worst[1],
                    color=colour,
                    linewidth=1.0,
                    linestyle="--",
                    alpha=0.85,
                    label=f"episode {quantity.spread}{f' ({which})' if which else ''}",
                )
    return drawn


def _draw_count_single(axis: Any, context: _Context, quantity: Quantity) -> bool:
    run = context.runs[0]
    values = _values(run, quantity, None)
    if values is None:
        return False
    x, y = values
    axis.plot(x, y, color=_SERIES[0], linewidth=1.3, marker="o", markersize=3.2, label="_nolegend_")
    finite = y[np.isfinite(y)]
    peak = float(finite.max()) if finite.size else 0.0
    episodes = max(run.episodes_per_evaluation or [10])
    if quantity.key in ("clean", "saturated"):
        axis.set_ylim(-0.4, episodes + 0.4)
    else:
        axis.set_ylim(-0.3, max(3.0, peak + 1.0))
    if quantity.annotate:
        for xi, yi in zip(x, y):
            if np.isfinite(yi) and yi > 0:
                axis.annotate(
                    f"{yi:g}",
                    (xi, yi),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=_INK,
                )
    if quantity.key == "saturated":
        if not finite.size:
            _absent(axis, "no evaluation measured")
            return True
        hits = [i for step in run.saturation.get("flagged", []) if (i := _at(run, step)) is not None]
        axis.plot(
            x[hits], y[hits], linestyle="none", marker="o", markersize=5, color=_CRITICAL, label="flagged evaluation"
        )
    return True


def _named_label(context: _Context, label: str, key: str = "flagged_actuators") -> str:
    """The legend label a named actuator is drawn under: its own, or :data:`_OTHER_ACTUATORS` past the coloured ones."""
    return _OTHER_ACTUATORS if context.colours_for(key).get(label) == _MUTED else label


#: What an actuator tally's empty panel says.
_NONE_NAMED = {
    "flagged_actuators": "no saturation-flagged episode in measured evaluations",
    "rail_named": "no full-horizon episode with an actuator at rail in measured evaluations",
    "parked_named": "no full-horizon episode with an actuator parked in measured evaluations",
}


def _draw_actuators_single(axis: Any, context: _Context, quantity: Quantity) -> bool:
    """Per evaluation, its episodes stacked by the actuator each names (raw counts, a bar per evaluation)."""
    run = context.runs[0]
    named = run.evaluations.get(quantity.key)
    if named is None:
        return False
    colours = context.colours_for(quantity.key)
    x = run.steps / 1e6
    width = 0.8 * _spacing(x, 0.1)
    bottom = np.zeros(len(named))
    totals = tally(named)
    drawn: set[str] = set()
    for label in colours:
        heights = np.asarray([float((counts or {}).get(label, 0)) for counts in named])
        some = heights > 0
        if not some.any():
            continue
        shown = _named_label(context, label, quantity.key)
        legend = f"{shown} ({totals[label]})" if shown == label else shown
        axis.bar(
            x[some],
            heights[some],
            width=width,
            bottom=bottom[some],
            color=colours[label],
            linewidth=0,
            label=legend if shown not in drawn else "_nolegend_",
        )
        drawn.add(shown)
        bottom += heights
    episodes = max(run.episodes_per_evaluation or [10])
    axis.set_ylim(-0.4, max(episodes, float(bottom.max()) if bottom.size else 0.0) + 0.4)
    if not drawn:
        measured = any(counts is not None for counts in named)
        _absent(axis, _NONE_NAMED[quantity.key] if measured else "no evaluation measured")
    return True


def _draw_actuator_strips(axis: Any, context: _Context, quantity: Quantity) -> bool:
    """One row per run, a cell per evaluation with flagged episodes, coloured by the actuator most of them name."""
    from matplotlib.transforms import blended_transform_factory

    drawn = False
    colours = context.colours_for(quantity.key)
    for row, run in enumerate(context.runs):
        named = run.evaluations.get(quantity.key)
        drawn = drawn or named is not None
        if named is None or not any(counts is not None for counts in named):
            axis.text(
                0.005,
                row,
                "not recorded" if named is None else "no evaluation measured",
                transform=blended_transform_factory(axis.transAxes, axis.transData),
                va="center",
                fontsize=8.5,
                color=_MUTED,
            )
            continue
        x = run.steps / 1e6
        width = _spacing(x, 0.1)
        for xi, counts in zip(x, named):
            label = most_named(counts)
            if label is None:
                continue
            axis.bar(xi, 0.8, width=width, bottom=row - 0.4, color=colours.get(label, _MUTED), linewidth=0)
        for entry in run.saturation.get("runs", []) if quantity.key == "flagged_actuators" else []:
            axis.plot(
                entry["alarm_at"] / 1e6,
                row,
                marker="v",
                markersize=7,
                markerfacecolor="white",
                markeredgecolor=_INK,
                markeredgewidth=1.0,
                linestyle="none",
                zorder=4,
            )
    axis.set_ylim(len(context.runs) - 0.5, -0.75)
    axis.set_yticks(range(len(context.runs)))
    axis.set_yticklabels([])
    axis.tick_params(axis="y", length=0)
    transform = blended_transform_factory(axis.transAxes, axis.transData)
    for row, run in enumerate(context.runs):
        axis.plot(
            [1.008, 1.04],
            [row, row],
            transform=transform,
            color=context.colours[row],
            linestyle=context.styles[row],
            linewidth=2.0,
            clip_on=False,
        )
        axis.text(1.048, row, run.label, transform=transform, va="center", ha="left", fontsize=8.5, color=_INK)
    return drawn


def _draw_k3_single(axis: Any, context: _Context, quantity: Quantity) -> bool:
    """The judge's joint-space (circles) and own-sigma (squares) falls per judged checkpoint, K3's filled."""
    points = _k3_points(context.runs[0])
    if not points:
        return False
    x = np.asarray([p["timesteps"] for p in points], dtype=float) / 1e6
    slot = np.asarray([p["k3_slot"] for p in points], dtype=bool)
    top = 0.0
    for key, marker, colour, size, name in (
        ("joint_falls", "o", _SERIES[0], 7.5, "joint-space noise falls"),
        ("own_falls", "s", _SERIES[1], 4.5, "own-sigma falls"),
    ):
        y = np.asarray([p[key] for p in points], dtype=float)
        top = max(top, float(y.max()))
        axis.plot(x, y, color=colour, linewidth=0.8, alpha=0.5, label="_nolegend_")
        axis.plot(
            x[slot], y[slot], linestyle="none", marker=marker, markersize=size, color=colour, label=f"{name} (K3)"
        )
        axis.plot(
            x[~slot],
            y[~slot],
            linestyle="none",
            marker=marker,
            markersize=size,
            markerfacecolor="white",
            markeredgecolor=colour,
            label=f"{name} (report only)",
        )
    for xi, point in zip(x[slot], [p for p, k in zip(points, slot) if k]):
        axis.annotate(
            f"{point['joint_falls']}/{point['own_falls']}",
            (xi, max(point["joint_falls"], point["own_falls"])),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            color=_INK,
            zorder=6,  # over the marks and the bars' label: a J, alarm or checkpoint line through K3's step stays behind
            bbox={"facecolor": _SURFACE, "alpha": 0.85, "edgecolor": "none", "pad": 0.6},
        )
    axis.set_ylim(-0.6, max(float(K3_JOINT_MAX_FALLS) + 2.0, top + 2.0))
    return True


def _draw_k3_strips(axis: Any, context: _Context, quantity: Quantity) -> bool:
    """One row per run, a cell per judged checkpoint (``joint/own`` written in it), K3's checkpoints outlined."""
    from matplotlib.patches import Rectangle
    from matplotlib.transforms import blended_transform_factory

    cap = K3_JOINT_MAX_FALLS + 3  # the colour tops out a little over K3's bar; the counts are written in the cells
    cmap, norm = _strip_cmap("orange", cap)
    every = np.concatenate([np.asarray([p["timesteps"] for p in _k3_points(run)], dtype=float) for run in context.runs])
    width = 0.45 * _spacing(every / 1e6, 0.5) if every.size else 0.5
    drawn = False
    transform = blended_transform_factory(axis.transAxes, axis.transData)
    for row, run in enumerate(context.runs):
        points = _k3_points(run)
        if not points:
            why = "no judge files" if run.k3 is None else "no verified judge panels"
            axis.text(0.005, row, why, transform=transform, va="center", fontsize=8.5, color=_MUTED)
            continue
        drawn = True
        for point in points:
            xi = point["timesteps"] / 1e6
            shade = cmap(norm(min(point["joint_falls"], cap)))
            axis.bar(xi, 0.8, width=width, bottom=row - 0.4, color=shade, linewidth=0)
            if point["k3_slot"]:
                axis.add_patch(
                    Rectangle(
                        (xi - width / 2, row - 0.4), width, 0.8, fill=False, edgecolor=_INK, linewidth=1.0, zorder=3
                    )
                )
            colour = "white" if point["joint_falls"] >= 0.6 * cap else _INK
            axis.text(
                xi,
                row,
                f"{point['joint_falls']}/{point['own_falls']}",
                ha="center",
                va="center",
                fontsize=7.5,
                color=colour,
            )
    if every.size:  # the last cell (K3's final, as a rule) whole, not cut at the axes' right edge (x is shared)
        axis.set_xlim(right=max(axis.get_xlim()[1], float(every.max()) / 1e6 + 0.55 * width))
    axis.set_ylim(len(context.runs) - 0.5, -0.75)
    axis.set_yticks(range(len(context.runs)))
    axis.set_yticklabels([])
    axis.tick_params(axis="y", length=0)
    for row, run in enumerate(context.runs):
        axis.plot(
            [1.008, 1.04],
            [row, row],
            transform=transform,
            color=context.colours[row],
            linestyle=context.styles[row],
            linewidth=2.0,
            clip_on=False,
        )
        axis.text(1.048, row, run.label, transform=transform, va="center", ha="left", fontsize=8.5, color=_INK)
    _colourbar(axis, cmap, norm, training=False, top=cap, over=True)
    return drawn


def _share_source(run: RunHistory, key: str) -> tuple[dict[str, np.ndarray] | None, list[str]]:
    """The per-rollout arrays a share panel *key* draws, and their actuator labels: the probe's or diagnostics'."""
    if key in DIAGNOSTICS_SHARES:
        return run.training_saturation, run.training_saturation_actuators
    return run.rollout_shares, run.rollout_actuators


def _rollout_gap(run: RunHistory, key: str = "rollout_action_clip") -> str:
    """The rollouts of *run* its ``rollout_*`` arrays did not measure (0 buffer rows), in words; ``""`` for none.

    The leading ones are a resumed session's rows from a file written before the arrays; a later one is a rollout
    whose buffer pass failed.  *key* picks the arrays (:func:`_share_source`).
    """
    shares, _names = _share_source(run, key)
    if shares is None:
        return ""
    measured = np.flatnonzero(shares["rollout_rows"] > 0)
    if not measured.size:
        return "no rollout measured"
    leading = int(measured[0])
    later = len(shares["rollout_rows"]) - leading - measured.size
    gaps = [f"not measured before {_fmt_steps(int(shares['timesteps'][leading]))}"] if leading else []
    if later:
        gaps.append(f"{later} later rollout{'s' if later > 1 else ''} not measured")
    return "; ".join(gaps)


def _rollout_axis(axis: Any, peak: float) -> None:
    """A share axis from 0 to a little above *peak*: at least 0.05, at most 1."""
    axis.set_ylim(0.0, min(1.0, max(0.05, 1.15 * peak)) if math.isfinite(peak) else 0.05)


def _rollout_colours(context: _Context, labels: Sequence[str]) -> dict[str, str]:
    """A colour per actuator the named *labels* draw: its flagged-episode colour where it has one, else a free one.

    A free colour is one no flagged label on the page holds, so a colour names one actuator across the page; when
    the flagged labels hold them all, one this panel does not use (which some flagged label above also holds),
    then the mid grey.
    """
    colours: dict[str, str] = {}
    for label in labels:
        name = label.rsplit(" ", 1)[0]
        flagged = [context.named_colours.get(f"{name} {sign}") for sign in ("+", "-", "+/-")]
        colours.setdefault(name, next((c for c in flagged if c is not None and c != _MUTED), ""))
    taken = set(context.named_colours.values())
    free = [colour for colour in _NAMED_SERIES if colour not in taken]
    free += [colour for colour in _NAMED_SERIES if colour in taken and colour not in colours.values()]
    spare = iter(free)
    return {name: colour or next(spare, _MUTED) for name, colour in colours.items()}


def _draw_rollout_single(axis: Any, context: _Context, quantity: Quantity) -> bool:
    """One run's named (actuator, bound) shares per rollout (+ solid, - dashed) and the rest's maximum in grey."""
    run = context.runs[0]
    shares, labels = _share_source(run, quantity.key)
    if shares is None:
        return False
    x = shares["timesteps"] / 1e6
    named, others, count = rollout_series(shares, labels, quantity.key)
    colours = _rollout_colours(context, [label for label, _ in named])
    peak = 0.0
    for label, values in named:
        name, sign = label.rsplit(" ", 1)
        axis.plot(x, values, color=colours[name], linestyle="-" if sign == "+" else "--", linewidth=1.4, label=label)
        peak = max(peak, float(np.nanmax(values)))
    if others is not None:
        what = "the rest, largest" if named else f"all {count} actuators, largest"
        axis.plot(x, others, color=_MUTED, linewidth=1.0, label=what)
        finite = others[np.isfinite(others)]
        peak = max(peak, float(finite.max()) if finite.size else 0.0)
    _rollout_axis(axis, peak)
    gap = _rollout_gap(run, quantity.key)
    if gap:
        axis.text(0.006, 0.94, gap, transform=axis.transAxes, fontsize=8.5, va="top", color=_MUTED)
    if not named and np.any(shares["rollout_rows"] > 0):
        axis.text(
            0.5,
            0.6,
            f"no actuator reaches {ROLLOUT_SHARE_LEVEL:g} at either bound in any measured rollout",
            transform=axis.transAxes,
            ha="center",
            va="center",
            fontsize=9.5,
            color=_MUTED,
        )
    return True


def _draw_rollout_compare(axis: Any, context: _Context, quantity: Quantity) -> list[tuple]:
    """Each run's largest actuator share per rollout, its two bounds summed (never smoothed), with its peak's actuator."""
    ends: list[tuple] = []
    peak = 0.0
    unrecorded = [run.label for run in context.runs if _share_source(run, quantity.key)[0] is None]
    notes = [f"not recorded: {', '.join(unrecorded)}"] if unrecorded else []
    notes += [f"{run.label}: {gap}" for run in context.runs if (gap := _rollout_gap(run, quantity.key))]
    for row, note in enumerate(notes):
        axis.text(0.006, 0.94 - 0.09 * row, note, transform=axis.transAxes, fontsize=8.5, va="top", color=_MUTED)
    for index, run in enumerate(context.runs):
        shares, labels = _share_source(run, quantity.key)
        if shares is None:
            continue
        high, low = (np.asarray(shares[key], dtype=float) for key in _SHARE_KEYS[quantity.key])
        values = _row_max(high + low)
        x = shares["timesteps"] / 1e6
        colour, style = context.colours[index], context.styles[index]
        axis.plot(x, values, color=colour, linestyle=style, linewidth=1.3, label="_nolegend_")
        finite = np.flatnonzero(np.isfinite(values))
        if not finite.size:
            continue
        top = int(finite[np.argmax(values[finite])])
        peak = max(peak, float(values[top]))
        # The actuator the line traces at its peak rollout (the lowest index on a tie), once it reaches the level.
        actuator = labels[int(np.nanargmax(high[top] + low[top]))]
        named = f" ({actuator})" if values[top] >= ROLLOUT_SHARE_LEVEL else ""
        ends.append((float(x[finite[-1]]), float(values[finite[-1]]), f"{run.label}{named}", colour, style))
    if ends:
        _rollout_axis(axis, peak)
    return ends


def _named_handles(context: _Context, key: str = "flagged_actuators") -> tuple[list[Any], list[str]]:
    """The key of the actuator colours a comparison's strips draw, for the figure legend (the strip has no room)."""
    from matplotlib.patches import Patch

    drawn = {most_named(counts) for run in context.runs for counts in run.evaluations.get(key) or []}
    shown: dict[str, str] = {}
    for label, colour in context.colours_for(key).items():
        if label in drawn:
            shown.setdefault(_named_label(context, label, key), colour)
    prefix = {"flagged_actuators": "flagged", "rail_named": "at rail", "parked_named": "parked"}.get(key, key)
    return [Patch(color=colour) for colour in shown.values()], [f"{prefix}: {label}" for label in shown]


def _draw_training_single(axis: Any, context: _Context, quantity: Quantity) -> bool:
    run = context.runs[0]
    values = _values(run, quantity, None)
    if values is None:
        return False
    x, y = values
    axis.plot(x, y, color=_SERIES[0], linewidth=1.3, marker="o", markersize=3, label="_nolegend_")
    rest = y[1:][np.isfinite(y[1:])]
    top = max(0.02, 1.2 * float(rest.max())) if rest.size else 1.0
    axis.set_ylim(0.0, top)
    if y.size and np.isfinite(y[0]) and y[0] > top:
        axis.annotate(
            f"first window {y[0]:.2f} (start-up; off scale)",
            (x[0], top),
            xytext=(8, -2),
            textcoords="offset points",
            ha="left",
            va="top",
            fontsize=8.5,
            color=_INK_2,
        )
        axis.plot([x[0]], [top], marker="^", color=_SERIES[0], clip_on=False, markersize=6)
    return True


def _draw_line_compare(
    axis: Any, context: _Context, quantity: Quantity, foot: str | None, member: str | None = None
) -> list[tuple]:
    """Each run's smoothed line (raw values faint behind); returns the end-label entries."""
    ends: list[tuple] = []
    for index, run in enumerate(context.runs):
        values = _values(run, quantity, foot, member=member)
        if values is None or not np.isfinite(values[1]).any():
            continue  # absent, or nan at every evaluation: no line and no end label
        x, y = values
        if quantity.log and not (np.isfinite(y) & (y > 0)).any():
            continue  # nothing a log axis can draw
        colour, style = context.colours[index], context.styles[index]
        axis.plot(x, y, color=colour, linewidth=0.8, alpha=0.22, label="_nolegend_")
        smooth = _smooth(y, context.smooth)
        axis.plot(x, smooth, color=colour, linestyle=style, linewidth=1.8, label="_nolegend_")
        finite = np.flatnonzero(np.isfinite(smooth))
        if finite.size:
            ends.append((float(x[finite[-1]]), float(smooth[finite[-1]]), run.label, colour, style))
    return ends


def _end_labels(axis: Any, ends: Sequence[tuple]) -> None:
    """Each run's name at the right of the axes, at its line's last value, nudged apart."""
    if not ends:
        return
    # The lines and reference lines only request an autoscale, applied lazily: settle the view limits before the
    # transform reads them, or a label sits where the line would be under the limits before them.
    axis.autoscale_view()
    to_axes = axis.transScale + axis.transLimits
    height_in = axis.get_position().height * axis.figure.get_figheight()
    gap = 0.16 / height_in
    entries = sorted(
        ((float(to_axes.transform((x, y))[1]), label, colour, style) for x, y, label, colour, style in ends),
        key=lambda e: e[0],
    )
    positions = [min(1.02, max(-0.02, e[0])) for e in entries]
    for k in range(1, len(positions)):
        positions[k] = max(positions[k], positions[k - 1] + gap)
    overflow = positions[-1] - 1.04
    if overflow > 0:
        positions = [p - overflow for p in positions]
        for k in range(len(positions) - 2, -1, -1):
            positions[k] = min(positions[k], positions[k + 1] - gap)
    for (_, label, colour, style), y in zip(entries, positions):
        axis.plot(
            [1.008, 1.04], [y, y], transform=axis.transAxes, color=colour, linestyle=style, linewidth=2.0, clip_on=False
        )
        axis.text(1.048, y, label, transform=axis.transAxes, va="center", ha="left", fontsize=8.5, color=_INK)


def _draw_references(axis: Any, context: _Context, quantity: Quantity) -> None:
    from matplotlib.transforms import blended_transform_factory

    transform = blended_transform_factory(axis.transAxes, axis.transData)
    for level, label, style in _reference_lines(context.runs, quantity):
        colour = _AXIS if style == "-" else _INK_2
        axis.axhline(level, color=colour, linestyle=style, linewidth=1.1 if style != "-" else 0.9, zorder=1)
        if label:
            axis.text(
                0.006,
                level,
                label,
                transform=transform,
                ha="left",
                va="bottom",
                fontsize=8.5,
                color=_INK_2,
                zorder=5,
                bbox={"facecolor": _SURFACE, "alpha": 0.8, "edgecolor": "none", "pad": 0.6},
            )


def _draw_marks(axis: Any, context: _Context, *, top: bool, strip: bool = False) -> None:
    """The J checkpoints, the handoff and best checkpoints (one run), the checkpoints kept and the alarms.

    One run's pages mark every alarm (each run of flagged evaluations); a
    comparison's line panels mark each run's first, in its colour (its strips
    mark every alarm in the run's row).
    """
    from matplotlib.transforms import blended_transform_factory

    transform = blended_transform_factory(axis.transData, axis.transAxes)
    # A half-width panel (the std comparison) has no room for "J 4.19M" beside "J 5.24M".
    wide = axis.get_position().width * axis.figure.get_figwidth() > 6.0
    for step in context.marks:
        x = step / 1e6
        if x <= context.xmax * 1.001:
            axis.axvline(x, color=_INK_2, linewidth=1.0, alpha=0.85, zorder=2.5)
            if top:
                axis.text(
                    x,
                    1.012,
                    f"J {_fmt_steps(step)}" if wide else f"J{step / 1e6:.1f}",
                    transform=transform,
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    color=_INK,
                    fontweight="bold",
                )
    if not context.comparison:
        run = context.runs[0]
        for kind, style in (("robust_best", "--"), ("best", ":")):
            saved = run.checkpoint_steps.get(kind)
            if isinstance(saved, int) and (kind == "robust_best" or saved != run.checkpoint_steps.get("robust_best")):
                axis.axvline(saved / 1e6, color=_HANDOFF, linestyle=style, linewidth=1.3, zorder=1)
        kept = [c["timesteps"] / 1e6 for c in run.saved_checkpoints if isinstance(c.get("timesteps"), int)]
        if kept:
            axis.plot(
                kept,
                [0.0] * len(kept),
                transform=transform,
                linestyle="none",
                marker="^",
                markersize=6,
                color=_INK_2,
                clip_on=False,
                zorder=4,
            )
    if strip:
        return
    for index, run in enumerate(context.runs):
        alarms = run.saturation.get("runs", []) if run.saturation.get("alarm") else []
        for number, entry in enumerate(alarms[:1] if context.comparison else alarms):
            x = entry["alarm_at"] / 1e6
            colour = context.colours[index] if context.comparison else _CRITICAL
            axis.axvline(x, color=colour, linestyle=(0, (1.5, 1.5)), linewidth=1.9, zorder=2)
            if top:
                text = f"{run.label} alarm" if context.comparison else ("first alarm" if number == 0 else "alarm")
                named = f"\n({entry['named']})" if entry.get("named") else ""
                axis.text(
                    x,
                    0.97,
                    f"{text} {_fmt_steps(entry['alarm_at'])}{named} ",
                    transform=transform,
                    rotation=90,
                    ha="right",
                    va="top",
                    fontsize=8,
                    color=_INK_2,
                    zorder=5,
                    bbox={"facecolor": _SURFACE, "alpha": 0.75, "edgecolor": "none", "pad": 0.4},
                )


def _legend(axis: Any) -> None:
    """The panel's own legend, in the right margin, so that it hides no data."""
    handles, labels = axis.get_legend_handles_labels()
    if labels:
        # Long anatomical drive names can run past the right edge, particularly at low DPI.
        options = dict(loc="upper left", bbox_to_anchor=(1.008, 1.0), frameon=False, borderaxespad=0.0)
        legend = axis.legend(fontsize=8.5, **options)
        box = legend.get_window_extent()
        available = axis.figure.bbox.x1 - box.x0 - 3
        if box.width > available:
            axis.legend(fontsize=max(6, 8.3 * available / box.width), handlelength=1.4, **options)


def _run_handles(context: _Context) -> tuple[list[Any], list[str]]:
    from matplotlib.lines import Line2D

    handles: list[Any] = []
    labels: list[str] = []
    for index, run in enumerate(context.runs):
        handles.append(Line2D([], [], color=context.colours[index], linestyle=context.styles[index], linewidth=2))
        named = (run.saturation.get("runs") or [{}])[0].get("named") if run.saturation.get("alarm") else None
        labels.append(
            f"{run.label}" + (f" ({run.group})" if run.group else "") + (f"; first alarm: {named}" if named else "")
        )
    if context.marks:
        handles.append(Line2D([], [], color=_INK_2, linewidth=1.0))
        labels.append("J checkpoint")
    if any(run.saturation.get("alarm") for run in context.runs):
        handles.append(Line2D([], [], color=_INK_2, linestyle=(0, (1.5, 1.5)), linewidth=1.9))
        labels.append("first saturation alarm (run colour); strip triangles: every alarm")
    return handles, labels


def _single_handles(context: _Context) -> tuple[list[Any], list[str]]:
    from matplotlib.lines import Line2D

    run = context.runs[0]
    handles: list[Any] = []
    labels = []
    if context.marks:
        handles.append(Line2D([], [], color=_INK_2, linewidth=1.0))
        labels.append("J checkpoint")
    if isinstance(run.checkpoint_steps.get("robust_best"), int):
        handles.append(Line2D([], [], color=_HANDOFF, linestyle="--", linewidth=1.3))
        labels.append(f"robust_best {run.checkpoint_steps['robust_best']:,}")
    best = run.checkpoint_steps.get("best")
    if isinstance(best, int) and best != run.checkpoint_steps.get("robust_best"):
        handles.append(Line2D([], [], color=_HANDOFF, linestyle=":", linewidth=1.3))
        labels.append(f"best {best:,}")
    if run.saturation.get("alarm"):
        handles.append(Line2D([], [], color=_CRITICAL, linestyle=(0, (1.5, 1.5)), linewidth=1.9))
        count = len(run.saturation["runs"])
        named = run.saturation["runs"][0].get("named")
        labels.append(
            f"saturation alarm (first {run.saturation['first_alarm_at']:,}"
            + (f", {named}" if named else "")
            + (f"; {count} runs of flagged evaluations)" if count > 1 else ")")
        )
    if run.saved_checkpoints:
        handles.append(Line2D([], [], linestyle="none", marker="^", color=_INK_2, markersize=6))
        labels.append(f"saved checkpoint ({len(run.saved_checkpoints)})")
    return handles, labels


def _figure_legend(figure: Any, handles: list[Any], labels: list[str], ncol: int) -> None:
    if not labels:
        return
    layout = figure._history_layout
    figure.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(layout["left"] / layout["width"], 0.06 / layout["height"]),
        ncol=ncol,
        fontsize=9,
        frameon=False,
    )


def _png(figure: Any, dpi: int) -> bytes:
    """The figure as PNG bytes, quantised to a 256-colour palette when Pillow is importable (line art keeps)."""
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=dpi, facecolor="white")
    data = buffer.getvalue()
    try:
        from PIL import Image
    except ImportError:
        return data
    image = Image.open(io.BytesIO(data)).convert("RGB")
    quantised = image.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    out = io.BytesIO()
    quantised.save(out, format="PNG", optimize=True)
    return out.getvalue() if len(out.getvalue()) < len(data) else data


def _panels(spec: PageSpec, context: _Context) -> list[_Panel]:
    panels: list[_Panel] = []
    for quantity in spec.quantities:
        if quantity.kind == "k3" and not any(_k3_points(run) for run in context.runs):
            continue  # drawn only from the judge files a caller named
        title = _quantity_title(quantity, context.runs)
        strip = context.comparison and quantity.kind in ("count", "training", "actuators", "k3")
        if strip:
            height = _STRIP_ROW_IN * len(context.runs) + 0.3
        elif quantity.kind in ("count", "training", "actuators", "k3"):
            height = _COUNT_IN
        else:
            height = _LINE_IN
        if context.comparison and quantity.kind == "rollout":
            title += " [each run's largest actuator share per rollout, its two bounds summed, never smoothed]"
        elif context.comparison and quantity.kind in ("column", "series"):
            spacing = _spacing(np.concatenate([run.steps for run in context.runs]), 0.0) if context.runs else 0.0
            title += (
                f" [centred rolling mean over {context.smooth} evaluations"
                + (f", about {_fmt_steps(spacing * context.smooth)} steps" if spacing else "")
                + "; faint: each evaluation]"
                if context.smooth > 1
                else ""
            )
        elif not context.comparison and quantity.spread in _SPREAD_NOTES and quantity.kind == "column":
            title += _SPREAD_NOTES[quantity.spread]
        if strip and quantity.kind == "k3":
            title += (
                " [one cell per judged checkpoint, joint-space/own-sigma falls written in it and coloured by the "
                "joint-space falls; outlined: the checkpoints K3 reads]"
            )
        elif strip and quantity.kind == "training":
            title += f" [one cell per window; colour capped at {TRAINING_FALL_CAP:g}]"
        elif strip and quantity.kind == "actuators":
            which = {"rail_named": "an episode at rail", "parked_named": "an episode parked"}.get(
                quantity.key, "a flagged episode"
            )
            title += f" [one cell per evaluation with {which}, coloured by the actuator most of them name]"
        elif strip:
            title += " [one cell per evaluation, never smoothed]"
        if quantity.key.startswith("lr:"):
            for prefix in _lr_prefixes(key for run in context.runs for key in run.lr):
                paired = replace(quantity, key=f"lr:{prefix}{quantity.key[3:]}")
                pair_title = _lr_label(prefix) + title[0].lower() + title[1:] if prefix else title
                panels.append(_Panel(paired, None, pair_title, quantity.unit, height))
        elif quantity.members and context.comparison:
            columns: list[str | None] = [*member_columns(context.runs, quantity)] or [None]
            panels += [
                _Panel(
                    quantity,
                    None,
                    f"{member_label(quantity, column)}: {title}" if column is not None else title,
                    quantity.unit,
                    _MEMBER_IN,
                    member=column,
                )
                for column in columns
            ]
        elif quantity.members:
            count = len(member_columns(context.runs, quantity))
            panels.append(_Panel(quantity, None, title, quantity.unit, max(height, 0.19 * count + 0.4)))
        elif quantity.per_foot and context.comparison:
            feet: list[str] = []
            for run in context.runs:
                feet += [foot for foot in _quantity_feet(run, quantity) if foot not in feet]
            panels += [
                _Panel(quantity, foot, f"Foot {foot}: {title}", quantity.unit, height) for foot in (feet or ["r", "l"])
            ]
        else:
            panels.append(_Panel(quantity, None, title, quantity.unit, height, strip))
    return panels


def _page_figure(spec: PageSpec, context: _Context, *, title: str, dpi: int, width: float) -> Any:
    panels = _panels(spec, context)
    handles, labels = _run_handles(context) if context.comparison else _single_handles(context)
    ncol = min(4, len(labels)) or 1
    if context.comparison and any(quantity.kind == "actuators" for quantity in spec.quantities):
        for tallied in spec.quantities:
            if tallied.kind == "actuators":
                named_handles, named_labels = _named_handles(context, tallied.key)
                handles, labels = handles + named_handles, labels + named_labels
        ncol = min(3, len(labels))  # the actuator names are long: three columns fit the page's width
    figure, axes = _new_figure(
        panels, width=width, dpi=dpi, title=f"{title}\n{spec.title}", legend_rows=math.ceil(len(labels) / ncol)
    )
    for index, (axis, panel) in enumerate(zip(axes, panels)):
        quantity = panel.quantity
        assert quantity is not None
        _style_axis(axis, panel, top=index == 0)
        axis.set_xlim(0.0, context.xmax * 1.01 if context.xmax > 0 else 1.0)
        ends: list[tuple] = []
        if panel.strip and quantity.kind == "actuators":
            drawn = _draw_actuator_strips(axis, context, quantity)
        elif panel.strip and quantity.kind == "k3":
            drawn = _draw_k3_strips(axis, context, quantity)
        elif quantity.kind == "k3":
            drawn = _draw_k3_single(axis, context, quantity)
        elif panel.strip:
            drawn = _draw_strips(axis, context, quantity)
        elif quantity.kind == "rollout" and context.comparison:
            ends = _draw_rollout_compare(axis, context, quantity)
            drawn = bool(ends)
        elif quantity.kind == "rollout":
            drawn = _draw_rollout_single(axis, context, quantity)
        elif context.comparison:
            ends = _draw_line_compare(axis, context, quantity, panel.foot, panel.member)
            drawn = bool(ends)
        elif quantity.kind == "count":
            drawn = _draw_count_single(axis, context, quantity)
        elif quantity.kind == "actuators":
            drawn = _draw_actuators_single(axis, context, quantity)
        elif quantity.kind == "training":
            drawn = _draw_training_single(axis, context, quantity)
        else:
            drawn = _draw_line_single(axis, context, quantity)
        if not drawn:
            column = (
                NAMED_CLASS_COLUMNS.get(quantity.key, ACTUATOR_COLUMN)
                if quantity.kind == "actuators"
                else f"{DIAGNOSTICS_FILENAME} {' / '.join(DIAGNOSTICS_SHARES[quantity.key])}"
                if quantity.kind == "rollout" and quantity.key in DIAGNOSTICS_SHARES
                else f"{POLICY_PROBE_FILENAME} {quantity.key}_*"
                if quantity.kind == "rollout"
                else "the left and right <foot>_hip_roll_mean_deg"
                if quantity.key.startswith("lr:") and quantity.key.endswith("hip_roll")
                else panel.member or quantity.key.replace("{foot}", panel.foot or "<foot>")
            )
            _absent(
                axis,
                _no_value_note(context, quantity, panel.foot, panel.member)
                or f"not recorded in these files ({column})",
            )
        elif not panel.strip:
            _draw_references(axis, context, quantity)
            if quantity.key == "actuator_force_frac_max":
                axis.set_ylim(0.0, 1.08)
            if quantity.log:
                axis.set_yscale("log")
                _log_ticks_auto(axis)
            elif quantity.min_span > 0:
                _hold_span(axis, quantity.min_span)
        _draw_marks(axis, context, top=index == 0, strip=panel.strip)
        if context.comparison:
            _end_labels(axis, ends)
        else:
            _legend(axis)
    axes[-1].set_xlabel("training steps (millions)", fontsize=_TICK_PT + 0.5, color=_INK_2)
    _figure_legend(figure, handles, labels, ncol)
    return figure


def _log_ticks(axis: Any) -> None:
    """Plain decimal tick labels on a log axis (``0.2``, not ``2x10^-1``)."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    axis.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0, 1.5, 2.0, 3.0, 5.0, 7.0)))
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.3g}"))
    axis.yaxis.set_minor_formatter(NullFormatter())


def _log_ticks_auto(axis: Any) -> None:
    """:func:`_log_ticks`, or one tick per decade when the axis spans more than two decades (no crowding)."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    axis.autoscale_view()
    low, high = axis.get_ylim()
    if low > 0 and high / low > 100.0:
        axis.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,)))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.3g}"))
        axis.yaxis.set_minor_formatter(NullFormatter())
    else:
        _log_ticks(axis)


def _colours(runs: Sequence[RunHistory]) -> tuple[list[str], str]:
    """One colour per run: by seed when every run records one and no (seed, group) repeats, else by position."""
    seeds = [run.seed for run in runs]
    keys = [(run.seed, run.group) for run in runs]
    if all(seed is not None for seed in seeds) and len(set(keys)) == len(keys) and len(set(seeds)) <= len(_SERIES):
        order = sorted(set(seeds))  # type: ignore[type-var]
        return [_SERIES[order.index(seed)] for seed in seeds], "colour per seed, line style per group"
    return [_SERIES[i % len(_SERIES)] for i in range(len(runs))], "colour per run, line style per group"


#: The actuators drawn in their own colour (the most-named first); the rest share :data:`_OTHER_ACTUATORS`' grey.
NAMED_COLOURS = 6
_OTHER_ACTUATORS = "other actuators"
#: The named actuators' colours: the palette less the handoff green and the alarm red, from its far end, so the
#: most-named actuator is not the first runs' blue or orange.
_NAMED_SERIES = tuple(reversed(_OTHER_SERIES[:-1]))


def _named_colours(runs: Sequence[RunHistory], key: str = "flagged_actuators") -> dict[str, str]:
    """A fixed colour per label the runs' flagged episodes name, by how many name it over every run (then by label).

    The first :data:`NAMED_COLOURS` take :data:`_NAMED_SERIES` in order (never
    cycled) and the rest share a mid grey; :data:`UNMEASURED_ACTUATOR` is a
    dark grey and :data:`NOT_RECORDED_ACTUATOR` a light one.  A label only
    :func:`most_named` gives (``+/-`` for an actuator's ``+`` and ``-``
    episodes tied in one evaluation) comes after the counted ones.
    """
    named = [entry for run in runs for entry in run.evaluations.get(key) or []]
    counts = tally(named)
    unnamed = {UNMEASURED_ACTUATOR: _INK_2, NOT_RECORDED_ACTUATOR: _AXIS}
    ranked = [label for label in counts if label not in unnamed]
    ranked += sorted({label for entry in named if (label := most_named(entry)) is not None} - set(counts))
    colours = {label: _NAMED_SERIES[i] if i < NAMED_COLOURS else _MUTED for i, label in enumerate(ranked)}
    colours.update({label: colour for label, colour in unnamed.items() if label in counts})
    return colours


def _make_context(runs: Sequence[RunHistory], *, marks: Sequence[int], smooth: int) -> _Context:
    """The drawing context of *runs*: one run's pages, or a comparison (colours, line styles, smoothing)."""
    if len(runs) > MAX_RUNS:
        raise ValueError(f"at most {MAX_RUNS} runs per comparison (one categorical colour each), not {len(runs)}")
    comparison = len(runs) > 1
    groups: list[str] = []
    for run in runs:
        if (run.group or "") not in groups:
            groups.append(run.group or "")
    colours, colour_note = _colours(runs)
    return _Context(
        runs=runs,
        marks=marks,
        comparison=comparison,
        smooth=max(1, int(smooth)) if comparison else 1,
        xmax=max((run.last_step for run in runs), default=0) / 1e6,
        colours=colours,
        styles=[_GROUP_STYLES[groups.index(run.group or "") % len(_GROUP_STYLES)] for run in runs],
        colour_note=colour_note,
        named_colours=_named_colours(runs),
        label_colours={key: _named_colours(runs, key) for key in NAMED_CLASS_COLUMNS},
    )
