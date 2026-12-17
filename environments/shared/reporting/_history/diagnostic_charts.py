"""Render policy, exploration, normalization and gait diagnostics using the shared chart primitives."""

from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

import numpy as np

from ...gait import body_telemetry as _body
from ...gait.constants import SATURATION_ABS
from .charts import (
    _AXIS,
    _COUNT_IN,
    _CRITICAL,
    _GRID,
    _INK,
    _INK_2,
    _KEY_COLOURS,
    _LEFT_IN,
    _LINE_IN,
    _MEMBER_IN,
    _MUTED,
    _OTHER_SERIES,
    _SERIES,
    _SURFACE,
    _TICK_PT,
    _absent,
    _Context,
    _draw_marks,
    _end_labels,
    _figure_legend,
    _legend,
    _log_ticks,
    _log_ticks_auto,
    _new_figure,
    _Panel,
    _run_handles,
    _single_handles,
    _smooth,
    _spacing,
    _style_axis,
    _wrap,
    member_styles,
)
from .ledgers import (
    _number,
)
from .normalization import (
    NORMALIZATION_BANK_ROW,
)
from .records import (
    _k3_points,
    _side,
    _stem,
    exploration_std,
    exploration_why,
)
from .schema import (
    _LR_COLUMN,
    _RIGHT_SIDES,
    ACTUATOR_COLUMN,
    ACTUATOR_FRACTION_COLUMN,
    EXPLORATION_REFERENCE_STD,
    GAIT_HEAD_RATE_COLUMN,
    GAIT_LATERAL_COLUMN,
    GAIT_LEDGER_BARS,
    GAIT_LEDGER_EVALUATIONS,
    GAIT_ROLL_COLUMN,
    GAIT_YAW_CAVEAT,
    GAIT_YAW_COLUMN,
    K3_EPISODES,
    K3_JOINT_MAX_FALLS,
    K3_OWN_MAX_FALLS,
    KEY_ACTUATORS,
    POLICY_STD_JOIN_GAP,
)


def _std_segments(points: Sequence[Mapping[str, Any]]) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Index pairs to join: solid between adjacent periodic checkpoints at most :data:`POLICY_STD_JOIN_GAP` times
    the run's periodic spacing apart, a faint dotted connector across every other gap."""
    steps = [p["timesteps"] for p in points]
    periodic = [s for p, s in zip(points, steps) if p["kind"] == "periodic"]
    spacing = _spacing(np.asarray(periodic, dtype=float), 0.0) if len(periodic) > 1 else 0.0
    solid, dotted = [], []
    for i in range(len(points) - 1):
        both = points[i]["kind"] == "periodic" and points[i + 1]["kind"] == "periodic"
        if both and spacing > 0 and steps[i + 1] - steps[i] <= POLICY_STD_JOIN_GAP * spacing:
            solid.append((i, i + 1))
        else:
            dotted.append((i, i + 1))
    return solid, dotted


def _plot_std(
    axis: Any, points: Sequence[Mapping[str, Any]], values: np.ndarray, colour: str, style: Any, label: str | None
) -> None:
    markers = {"periodic": "o", "robust_best": "D", "best": "^", "final": "s"}
    x = np.asarray([p["timesteps"] for p in points], dtype=float) / 1e6
    solid, dotted = _std_segments(points)
    for i, j in dotted:
        axis.plot(x[[i, j]], values[[i, j]], color=colour, linestyle=":", linewidth=0.9, alpha=0.5)
    first = True
    for i, j in solid:
        axis.plot(
            x[[i, j]],
            values[[i, j]],
            color=colour,
            linestyle=style,
            linewidth=1.6,
            label=label if first else "_nolegend_",
        )
        first = False
    for kind, marker in markers.items():
        picks = [k for k, p in enumerate(points) if p["kind"] == kind]
        axis.plot(
            x[picks],
            values[picks],
            linestyle="none",
            marker=marker,
            markersize=5,
            color=colour,
            label=label if first and picks else "_nolegend_",
        )
        first = first and not picks


def _pairs(names: Sequence[str]) -> dict[str, tuple[int | None, int | None]]:
    """``{joint: (right index, left index)}`` of the actuator names (``r_``/``l_`` or ``right_``/``left_``)."""
    found: dict[str, list[int | None]] = {}
    for i, name in enumerate(names):
        stem = _stem(name)
        match = re.match(r"^(r|l|right|left)_(.+)$", stem)
        joint = match.group(2) if match else stem
        entry = found.setdefault(joint, [None, None])
        side = 1 if match and match.group(1) in ("l", "left") else 0
        entry[side] = i
    return {joint: (entry[0], entry[1]) for joint, entry in found.items()}


def _left_equals_right(stds: np.ndarray, pairs: Mapping[str, tuple[int | None, int | None]]) -> bool | None:
    """True when every left actuator's std equals its right one's at every checkpoint; ``None`` with no pair."""
    both = [(right, left) for right, left in pairs.values() if right is not None and left is not None]
    if not both or not stds.size:
        return None
    return all(np.allclose(stds[:, right], stds[:, left], rtol=1e-6, atol=0.0) for right, left in both)


def _std_figure(context: _Context, *, title: str, dpi: int, width: float) -> Any:
    """Per-actuator std at the checkpoints: one run's actuators, or one panel per key actuator across runs."""
    from matplotlib.lines import Line2D

    names = next((run.actuators for run in context.runs if run.actuators), None)
    markers = {"periodic": "o", "robust_best": "D", "best": "^", "final": "s"}
    marker_handles = [Line2D([], [], linestyle="none", marker=m, color=_INK_2) for m in markers.values()]
    marker_labels = [f"{kind} checkpoint" for kind in markers]
    connector = "solid: adjacent periodic checkpoints; dotted: a longer gap (nothing read between)"
    if not context.comparison or names is None:
        run = context.runs[0]
        points = [p for p in run.policy_std.get("checkpoints", []) if p["timesteps"] is not None]
        stds = np.asarray([p["std"] for p in points], dtype=float) if points else np.zeros((0, 0))
        labels = (
            [_stem(n) for n in run.actuators]
            if run.actuators
            else [f"actuator {i}" for i in range(stds.shape[1] if stds.size else 0)]
        )
        pairs = _pairs(labels) if run.actuators else {}
        equal = _left_equals_right(stds, pairs)
        read = f"std from {run.policy_std.get('read', 0)} of {run.policy_std.get('available', 0)} checkpoints"
        side_note = (
            "left = right at every checkpoint read, so one line per pair"
            if equal
            else "right solid, left dashed"
            if equal is False
            else ""
        )
        key = [i for i, n in enumerate(labels) if any(k in n for k in KEY_ACTUATORS)] if run.actuators else []
        rest = [i for i in range(len(labels)) if i not in key]
        groups = (
            (key, f"Legs and tail_3 ({side_note}; colour per joint); {read}"),
            (rest, f"The other actuators ({side_note}); {read}" if side_note else f"The other actuators; {read}"),
        )
        panels = [_Panel(None, None, heading, "std (action units, log)", 3.0) for _, heading in groups]
        handles, legend_labels = _single_handles(context)
        handles += marker_handles
        legend_labels += marker_labels
        ncol = 4
        figure, axes = _new_figure(
            panels,
            width=width,
            dpi=dpi,
            title=f"{title}\nPer-actuator policy std, exp(log_std), at the checkpoints ({connector})",
            legend_rows=math.ceil(len(legend_labels) / ncol),
        )
        for axis_index, (axis, panel, (indices, _)) in enumerate(zip(axes, panels, groups)):
            _style_axis(axis, panel, top=axis_index == 0)
            axis.set_xlim(0.0, context.xmax * 1.01 if context.xmax > 0 else 1.0)
            if not points or not indices:
                _absent(axis, "no per-actuator std: " + (run.policy_std.get("skipped") or "no actuator names"))
                _draw_marks(axis, context, top=axis_index == 0)
                continue
            joints: list[str] = []
            for i in indices:
                stem = labels[i]
                is_left = bool(re.match(r"^(l|left)_", stem))
                joint = re.sub(r"^(r|l|right|left)_", "", stem)
                if is_left and equal:
                    continue
                if joint not in joints:
                    joints.append(joint)
                fixed = next((k for k in KEY_ACTUATORS if k in joint), None) if axis_index == 0 else None
                colour = _KEY_COLOURS[fixed] if fixed else _OTHER_SERIES[joints.index(joint) % len(_OTHER_SERIES)]
                pair = pairs.get(joint, (None, None))
                label = f"{joint} (r = l)" if equal and None not in pair else stem
                _plot_std(axis, points, stds[:, i], colour, "--" if is_left else "-", label)
            axis.set_yscale("log")
            _log_ticks(axis)
            _draw_marks(axis, context, top=axis_index == 0)
            _legend(axis)
        axes[-1].set_xlabel("training steps (millions)", fontsize=_TICK_PT + 0.5, color=_INK_2)
        _figure_legend(figure, handles, legend_labels, ncol)
        return figure

    pairs = _pairs([_stem(n) for n in names])
    all_stds = [
        np.asarray([p["std"] for p in run.policy_std.get("checkpoints", [])], dtype=float)
        for run in context.runs
        if run.actuators == names and run.policy_std.get("checkpoints")
    ]
    verdicts = [_left_equals_right(stds, pairs) for stds in all_stds]
    equal = bool(verdicts) and all(v is True for v in verdicts)

    def order(index: int) -> tuple[int, int, int]:
        stem = _stem(names[index])
        joint = next(i for i, k in enumerate(KEY_ACTUATORS) if k in stem)
        return joint, 1 if re.match(r"^(l|left)_", stem) else 0, index

    chosen = sorted(
        (
            i
            for i, n in enumerate(names)
            if any(k in n for k in KEY_ACTUATORS) and not (equal and re.match(r"^(l|left)_", _stem(n)))
        ),
        key=order,
    )
    reads = "; ".join(
        f"{run.label} {run.policy_std.get('read', 0)}/{run.policy_std.get('available', 0)}" for run in context.runs
    )
    panels = [
        _Panel(None, None, _stem(names[i]) + (" (left = right in every run)" if equal else ""), "std (log)", 2.2)
        for i in chosen
    ]
    handles, labels = _run_handles(context)
    handles += marker_handles
    labels += marker_labels
    ncol = 4
    figure, axes = _new_figure(
        panels,
        width=width,
        dpi=dpi,
        title=f"{title}\nPer-actuator policy std, exp(log_std), at each run's checkpoints ({connector})\n"
        f"std from checkpoints read/available: {reads}",
        legend_rows=math.ceil(len(labels) / ncol),
        columns=2,
        right=0.4,
    )
    for position, (axis, panel, index) in enumerate(zip(axes, panels, chosen)):
        _style_axis(axis, panel, top=position < 2)
        axis.set_xlim(0.0, context.xmax * 1.01 if context.xmax > 0 else 1.0)
        for run_index, run in enumerate(context.runs):
            points = [p for p in run.policy_std.get("checkpoints", []) if p["timesteps"] is not None]
            if not points or run.actuators != names:
                continue
            values = np.asarray([p["std"][index] for p in points], dtype=float)
            _plot_std(axis, points, values, context.colours[run_index], context.styles[run_index], None)
        axis.set_yscale("log")
        _log_ticks(axis)
        _draw_marks(axis, context, top=position < 2)
    for axis in axes[-2:]:
        axis.set_xlabel("training steps (millions)", fontsize=_TICK_PT + 0.5, color=_INK_2)
    _figure_legend(figure, handles, labels, ncol)
    return figure


def _draw_exploration_std(axis: Any, context: _Context) -> str | None:
    """The leg actuators' std on a log axis (one run: a colour per joint, right solid, left dashed, a tied pair once;
    a comparison: each run's mean leg std), with the stance3 reference; returns why nothing was drawn, or ``None``."""
    drawn = False
    if not context.comparison:
        found = exploration_std(context.runs[0])
        if found is None:
            return exploration_why(context.runs[0])
        x = found["timesteps"] / 1e6
        styles = member_styles(found["names"])
        for column, name in enumerate(found["names"]):
            side, rest = _side(name)
            if found["tied"] and side is not None and side not in _RIGHT_SIDES:
                continue  # tied to its right partner: drawn once
            colour, style = styles[name]
            label = f"{rest} (r = l, tied)" if found["tied"] and side is not None else name
            dense = x.size > 40
            axis.plot(
                x,
                found["std"][:, column],
                color=colour,
                linestyle=style,
                linewidth=1.3 if dense else 1.6,
                marker=None if dense else "o",
                markersize=3,
                label=label,
            )
            drawn = True
    else:
        for index, run in enumerate(context.runs):
            found = exploration_std(run)
            if found is None:
                continue
            axis.plot(
                found["timesteps"] / 1e6,
                found["std"].mean(axis=1),
                color=context.colours[index],
                linestyle=context.styles[index],
                linewidth=1.5,
                label=run.label,
            )
            drawn = True
    if not drawn:
        return "; ".join(sorted({f"{run.label}: {exploration_why(run)}" for run in context.runs}))
    axis.axhline(EXPLORATION_REFERENCE_STD, color=_INK_2, linestyle="--", linewidth=1.1, zorder=1)
    from matplotlib.transforms import blended_transform_factory

    axis.text(
        0.006,
        EXPLORATION_REFERENCE_STD,
        f"stance3 line-2 floor {EXPLORATION_REFERENCE_STD:g} (not applied)",
        transform=blended_transform_factory(axis.transAxes, axis.transData),
        ha="left",
        va="bottom",
        fontsize=8.5,
        color=_INK_2,
        bbox={"facecolor": _SURFACE, "alpha": 0.8, "edgecolor": "none", "pad": 0.6},
    )
    axis.set_yscale("log")
    _log_ticks_auto(axis)
    return None


def _draw_k3_falls(axis: Any, context: _Context) -> str | None:
    """Joint-space (diamonds) and own-sigma (crosses) falls per judged checkpoint, from the judge files named:
    filled markers with a dark edge; K3's bars (in the legend) where a point is 20 episodes, the K3 checkpoints
    annotated ``joint/own`` (stacked at one step).  Returns why nothing was drawn, or ``None``."""
    top, drawn, bars = 0.0, False, False
    for index, run in enumerate(context.runs):
        colours = (
            (_SERIES[0], _SERIES[1]) if not context.comparison else (context.colours[index], context.colours[index])
        )
        who = f"{run.label}: " if context.comparison else ""
        judged = _k3_points(run)
        if judged:
            x = np.asarray([p["timesteps"] for p in judged], dtype=float) / 1e6
            for key, marker, colour, name in (
                ("joint_falls", "D", colours[0], "judge joint-space falls"),
                ("own_falls", "P", colours[1], "judge own-sigma falls"),
            ):
                y = np.asarray([p[key] for p in judged], dtype=float)
                axis.plot(
                    x,
                    y,
                    linestyle="none",
                    marker=marker,
                    markersize=8,
                    markerfacecolor=colour,
                    markeredgecolor=_INK,
                    markeredgewidth=0.9,
                    zorder=5,
                    label=f"{who}{name}",
                )
                top = max(top, float(y.max()))
            drawn = True
            bars = bars or any(p.get("joint_episodes") == K3_EPISODES for p in judged)
        if not context.comparison:
            # Two judged points at one step are stacked above the higher of their marks.
            labelled = [
                p
                for p in judged
                if p.get("k3_slot") and p.get("joint_falls") is not None and p.get("own_falls") is not None
            ]
            anchor: dict[int, int] = {}
            for p in labelled:
                step = int(p["timesteps"])
                anchor[step] = max(anchor.get(step, 0), int(p["joint_falls"]), int(p["own_falls"]))
            level: dict[int, int] = {}
            for p in labelled:
                step = int(p["timesteps"])
                # At the right edge the label ends at its step, clear of the legend beside the axis.
                edge = context.xmax > 0 and step / 1e6 >= 0.96 * context.xmax
                axis.annotate(
                    f"{p['joint_falls']}/{p['own_falls']}",
                    (step / 1e6, anchor[step]),
                    xytext=(4 if edge else 0, 8 + 13 * level.get(step, 0)),
                    textcoords="offset points",
                    ha="right" if edge else "center",
                    va="bottom",
                    fontsize=8,
                    color=_INK,
                    zorder=6,
                    bbox={"facecolor": _SURFACE, "alpha": 0.85, "edgecolor": "none", "pad": 0.6},
                )
                level[step] = level.get(step, 0) + 1
            top = max([top, *(value + 0.6 * (level[step] - 1) for step, value in anchor.items())])
    if not drawn:
        return "no K3 source: no judge files named (--judged)"
    if bars:
        # In the legend, not written on the axis, where the markers at 2 falls would cover it.
        axis.axhline(
            float(K3_JOINT_MAX_FALLS),
            color=_INK_2,
            linestyle="--",
            linewidth=1.1,
            zorder=1,
            label=f"K3 bar: joint-space <= {K3_JOINT_MAX_FALLS} of {K3_EPISODES}",
        )
        axis.axhline(
            float(K3_OWN_MAX_FALLS),
            color=_INK_2,
            linestyle=":",
            linewidth=1.1,
            zorder=1,
            label=f"K3 bar: own-sigma <= {K3_OWN_MAX_FALLS} of {K3_EPISODES}",
        )
    axis.set_ylim(-0.6, max(float(K3_JOINT_MAX_FALLS) + 2.0, top + 2.0))
    return None


def _two_panel_figure(
    context: _Context, *, title: str, subtitle: str, panels: Sequence[_Panel], dpi: int, width: float
) -> tuple[Any, list[Any]]:
    handles, labels = _run_handles(context) if context.comparison else _single_handles(context)
    ncol = min(4, len(labels))
    figure, axes = _new_figure(
        panels, width=width, dpi=dpi, title=f"{title}\n{subtitle}", legend_rows=math.ceil(len(labels) / ncol)
    )
    for index, (axis, panel) in enumerate(zip(axes, panels)):
        _style_axis(axis, panel, top=index == 0)
        axis.set_xlim(0.0, context.xmax * 1.01 if context.xmax > 0 else 1.0)
    figure._history_legend = (handles, labels, ncol)  # type: ignore[attr-defined]
    return figure, axes


def _exploration_figure(context: _Context, *, title: str, dpi: int, width: float) -> Any:
    """Page ``17_exploration_k3``: the leg actuators' exploration std over training above K3's noise falls."""
    panels = [
        _Panel(
            None,
            None,
            "Leg actuators' exploration std, exp(log_std)"
            + (": each run's mean over the leg actuators" if context.comparison else "")
            + " (log); dashed: the stance3 line-2 reference, not applied",
            "std (action units, log)",
            3.0,
        ),
        _Panel(
            None,
            None,
            "K3's noise falls of 20 at each judged checkpoint, from the judge files (--judged), a readout of the "
            "stance5 replication judge's K3 criterion, never a verdict",
            "falls",
            2.2,
        ),
    ]
    figure, axes = _two_panel_figure(
        context,
        title=title,
        subtitle="Exploration std beside K3: the policy's own noise and its robustness to K3's two noise tests",
        panels=panels,
        dpi=dpi,
        width=width,
    )
    for index, (axis, draw) in enumerate(zip(axes, (_draw_exploration_std, _draw_k3_falls))):
        why = draw(axis, context)
        if why:
            _absent(axis, why)
        _draw_marks(axis, context, top=index == 0)
        if context.comparison or index == 1 or why is None:
            _legend(axis)
    axes[-1].set_xlabel("training steps (millions)", fontsize=_TICK_PT + 0.5, color=_INK_2)
    handles, labels, ncol = figure._history_legend
    _figure_legend(figure, handles, labels, ncol)
    return figure


def _draw_normalization(axis: Any, context: _Context, keys: Sequence[tuple[str, str, Any]], dense: bool) -> bool:
    """Per checkpoint, each of *keys* ``(field, label, marker)`` of the runs' ``obs_norm`` (log y); with *dense*, the
    probe's per-update ``shift_final_max`` faint behind."""
    drawn = False
    for index, run in enumerate(context.runs):
        points = [p for p in (run.obs_norm or {}).get("checkpoints", []) if p.get("timesteps") is not None]
        for name_key, label, marker in keys:
            have = [p for p in points if p.get(name_key) is not None and p[name_key] > 0]
            if not have:
                continue
            x = np.asarray([p["timesteps"] for p in have], dtype=float) / 1e6
            y = np.asarray([p[name_key] for p in have], dtype=float)
            colour = context.colours[index] if context.comparison else _SERIES[keys.index((name_key, label, marker))]
            name = f"{run.label}: {label}" if context.comparison else label
            axis.plot(x, y, color=colour, linewidth=1.4, marker=marker, markersize=4, label=name)
            drawn = True
        probe = (run.obs_norm or {}).get("probe")
        if dense and probe is not None and np.asarray(probe["shift_final_max"]).size:
            y = np.asarray(probe["shift_final_max"], dtype=float)
            ok = np.isfinite(y) & (y > 0)
            if ok.any():
                colour = context.colours[index] if context.comparison else _MUTED
                axis.plot(
                    np.asarray(probe["timesteps"], dtype=float)[ok] / 1e6,
                    y[ok],
                    color=colour,
                    linewidth=0.9,
                    alpha=0.55,
                    label=("policy_probe.npz per update (float32)" if not context.comparison else "_nolegend_"),
                )
                drawn = True
    if drawn:
        axis.set_yscale("log")
        _log_ticks_auto(axis)
    return drawn


def _normalization_figure(context: _Context, *, title: str, dpi: int, width: float) -> Any:
    """Page ``18_obs_normalization``: the observation normalization's drift per checkpoint."""
    top = [
        (f"{run.label}: " if context.comparison else "")
        + ", ".join(f"{d['dim']} {d['shift_prev_peak']:.3g}" for d in run.obs_norm["most_drifting_dims"])
        for run in context.runs
        if (run.obs_norm or {}).get("most_drifting_dims")
    ]
    drifting = "; the most drifting dimensions (peak |shift|): " + "; ".join(top) if top else ""
    panels = [
        _Panel(
            None,
            None,
            "Change from the checkpoint before, in normalized units: max and median over the observation dimensions "
            "of |mean_k - mean_k-1| / sqrt(var_k-1 + eps) (log)" + drifting,
            "normalized units (log)",
            2.2,
        ),
        _Panel(
            None,
            None,
            "Scale change from the checkpoint before: max and median over the dimensions of "
            "|0.5 ln((var_k + eps) / (var_k-1 + eps))| (log)",
            "|log scale| (log)",
            2.2,
        ),
        _Panel(
            None,
            None,
            "Distance from the end: max over the dimensions of the shift and the scale change against the final pickle "
            "(else the last one kept); faint: the same shift from policy_probe.npz at every PPO update (float32)",
            "normalized units (log)",
            2.2,
        ),
        _Panel(
            None,
            None,
            f"The probe's {NORMALIZATION_BANK_ROW} observation as each checkpoint's normalization sees it: its change "
            "from the checkpoint before, max and Euclidean norms over the clipped normalized input (log)",
            "normalized units (log)",
            2.2,
        ),
    ]
    figure, axes = _two_panel_figure(
        context,
        title=title,
        subtitle="Observation normalization drift per checkpoint, from the saved VecNormalize pickles (float64)",
        panels=panels,
        dpi=dpi,
        width=width,
    )
    specs: tuple[tuple[tuple[tuple[str, str, Any], ...], bool], ...] = (
        ((("shift_prev_max", "max over dims", "o"), ("shift_prev_median", "median over dims", "s")), False),
        ((("scale_prev_max", "max over dims", "o"), ("scale_prev_median", "median over dims", "s")), False),
        ((("shift_final_max", "shift, max over dims", "o"), ("scale_final_max", "scale, max over dims", "s")), True),
        ((("bank_change_inf", "max norm", "o"), ("bank_change_l2", "Euclidean norm", "s")), False),
    )
    reasons = sorted({str(run.obs_norm.get("why")) for run in context.runs if (run.obs_norm or {}).get("why")})
    for index, (axis, (keys, dense)) in enumerate(zip(axes, specs)):
        if not _draw_normalization(axis, context, keys, dense):
            _absent(
                axis,
                "; ".join(reasons)
                or "fewer than two saved VecNormalize pickles (or no probe bank row): nothing to compare",
            )
        _draw_marks(axis, context, top=index == 0)
        _legend(axis)
    axes[-1].set_xlabel("training steps (millions)", fontsize=_TICK_PT + 0.5, color=_INK_2)
    handles, labels, ncol = figure._history_legend
    _figure_legend(figure, handles, labels, ncol)
    return figure


#: The gait page's line text: a fired flag in the status red, the context and notes in the secondary ink.
_GAIT_TEXT_PT = 9.0
_GAIT_LINE_IN = 0.165
_GAIT_MEMBER_STYLES = ("-", "--", ":", "-.")
#: The single-run stop panel draws at most this many joints (highest peak first) so its legend fits the panel.
_GAIT_STOP_JOINTS = 6


def _gait_trend(ledger: Mapping[str, Any], key: str, name: str = "median") -> tuple[np.ndarray, np.ndarray] | None:
    """``(steps in millions, values)`` of one per-evaluation series of a gait ledger, or ``None`` with no finite
    value."""
    trend = ledger.get("trend") or {}
    entry = trend.get(key)
    if not isinstance(entry, Mapping) or name not in entry:
        return None
    y = np.asarray(entry[name], dtype=float)
    if not np.isfinite(y).any():
        return None
    return np.asarray(trend["timesteps"], dtype=float) / 1e6, y


def _gait_keys(ledgers: Sequence[Mapping[str, Any]], test: Any) -> list[str]:
    """The trend keys of any ledger that pass *test*, in the first ledger's order."""
    keys: list[str] = []
    for ledger in ledgers:
        keys += [key for key in (ledger.get("trend") or {}) if key != "timesteps" and test(key) and key not in keys]
    return keys


def _gait_absent(ledgers: Sequence[Mapping[str, Any]], keys: Sequence[str]) -> str:
    """Why a gait panel draws nothing: the first ledger's reason for one of *keys*, or its not-computed reason."""
    for ledger in ledgers:
        if not ledger.get("computed"):
            return f"not computed: {ledger.get('why')}"
        for key in keys:
            if key in (ledger.get("absent") or {}):
                return f"{key}: {ledger['absent'][key]}"
    return f"not recorded in these files ({', '.join(keys)})"


def draw_gait_ledger(
    context: _Context, ledgers: Sequence[Mapping[str, Any]], *, title: str, dpi: int, width: float
) -> Any:
    """Page ``20_gait_ledger``: the gait ledger's lines above its per-evaluation trends (report only)."""
    text_width = width - _LEFT_IN - 0.4
    lines: list[tuple[str, str]] = []
    for index, (run, ledger) in enumerate(zip(context.runs, ledgers)):
        fired = {flag["text"] for flag in ledger.get("flags", []) if flag.get("fired")}
        if context.comparison:
            lines.append((f"{run.label}:", _INK))
        for number, line in enumerate(ledger.get("lines") or []):
            if context.comparison and number == 0 and index > 0:
                continue  # the report-only header once
            muted = line.startswith(("context", "Not ", "Absent", "Flags not", "GAIT LEDGER"))
            colour = _CRITICAL if line in fired else _INK_2 if muted else _INK
            for part in _wrap(line, text_width, _GAIT_TEXT_PT).split("\n"):
                lines.append((part, colour))
    requested = sorted({int(ledger.get("evaluations_requested") or GAIT_LEDGER_EVALUATIONS) for ledger in ledgers})
    window = "/".join(str(k) for k in requested)
    single = not context.comparison
    yaw = GAIT_YAW_COLUMN
    run_note = "" if single else " Runs: smoothed, each evaluation faint behind; the run's name at its line's end."
    panels = [
        _Panel(
            None,
            None,
            f"The ledger's gait lines over the last {window} evaluations (red: a report-only flag; its bar is a choice)",
            "",
            _GAIT_LINE_IN * max(1, len(lines)) + 0.1,
        ),
        _Panel(
            None,
            None,
            f"{yaw}: median over each evaluation's full-horizon episodes"
            + ("; dots: each episode" if single else "")
            + f"; shaded: the last {window} evaluations the lines pool; {GAIT_YAW_CAVEAT}."
            + run_note,
            "deg (+ left turn)",
            _LINE_IN,
        ),
        _Panel(
            None,
            None,
            f"Share of each evaluation's full-horizon episodes turning right ({yaw} < 0); dashed: VEER's bar, a choice "
            f"(a same-sign share >= {GAIT_LEDGER_BARS['VEER']:g} either way). Never smoothed",
            "share",
            _COUNT_IN,
        ),
        _Panel(None, None, f"{GAIT_LATERAL_COLUMN}: median." + run_note, "m (+ left)", _MEMBER_IN),
        _Panel(
            None,
            None,
            "leg_q_<left>_minus_<right>_<joint>_deg (the window-mean angle from home, left minus right): median"
            + ("" if single else " (solid hip pitch, dashed knee, dotted ankle)")
            + "."
            + run_note,
            "deg (+ left above right)",
            _LINE_IN,
        ),
        _Panel(
            None,
            None,
            f"Right over left, per episode then the median (log): <foot>_{_body.LEG_WORK_FIELD}"
            + (" (solid)" if not single else "")
            + " and <foot>_slip_m"
            + (" (dashed)" if not single else "")
            + f"; dashed grey: ASYMMETRY's bar on leg work, a choice (max/min > {GAIT_LEDGER_BARS['ASYMMETRY']:g})."
            + run_note,
            "right / left (log)",
            _LINE_IN,
        ),
        _Panel(
            None,
            None,
            f"{GAIT_ROLL_COLUMN}: median; dashed: LEAN's bar, a choice (|median| > {GAIT_LEDGER_BARS['LEAN']:g} deg)."
            + run_note,
            "deg (+ right side down)",
            _MEMBER_IN,
        ),
        _Panel(
            None,
            None,
            f"{ACTUATOR_FRACTION_COLUMN}: median (the named actuator's share of window steps at |action| >= "
            f"{SATURATION_ABS:g}); the {ACTUATOR_COLUMN} most named over the window in the legend." + run_note,
            "share",
            _MEMBER_IN,
        ),
        _Panel(
            None,
            None,
            "<joint>_stop_share: median"
            + (
                f", the joints above 0 at some evaluation (at most {_GAIT_STOP_JOINTS}, highest peak first)"
                if single
                else ", each run's largest joint"
            )
            + f"; dashed: ON STOP's bar, a choice ({GAIT_LEDGER_BARS['ON STOP']:g}, set on the share of steps, which "
            "is never below this share of substeps)." + run_note,
            "share of substeps",
            _MEMBER_IN,
        ),
        _Panel(None, None, f"{GAIT_HEAD_RATE_COLUMN}: median." + run_note, "deg/s", _MEMBER_IN),
    ]
    handles, labels = _run_handles(context) if context.comparison else _single_handles(context)
    ncol = min(4, len(labels))
    figure, axes = _new_figure(
        panels,
        width=width,
        dpi=dpi,
        title=f"{title}\nGait ledger: the gait columns of eval_episodes.csv over training (report only; no rollout)",
        legend_rows=math.ceil(len(labels) / ncol),
    )
    for index, (axis, panel) in enumerate(zip(axes, panels)):
        _style_axis(axis, panel, top=index == 1)
        axis.set_xlim(0.0, context.xmax * 1.01 if context.xmax > 0 else 1.0)
    text_axis = axes[0]
    text_axis.set_axis_off()
    height = panels[0].height
    for number, (line, colour) in enumerate(lines):
        top = 1.0 - (number * _GAIT_LINE_IN + 0.04) / height
        text_axis.text(
            0.0, top, line, transform=text_axis.transAxes, ha="left", va="top", fontsize=_GAIT_TEXT_PT, color=colour
        )

    def plot_line(
        axis: Any, index: int, x: np.ndarray, y: np.ndarray, colour: str, style: Any, label: str | None
    ) -> tuple:
        if context.comparison:
            axis.plot(x, y, color=colour, linewidth=0.8, alpha=0.22, label="_nolegend_")
            y = _smooth(y, context.smooth)
            axis.plot(x, y, color=colour, linestyle=style, linewidth=1.8, label="_nolegend_")
        else:
            axis.plot(
                x,
                y,
                color=colour,
                linestyle=style,
                linewidth=1.7,
                label=label,
                marker="o" if x.size < 40 else None,
                markersize=3,
            )
        finite = np.flatnonzero(np.isfinite(y))
        return (
            (float(x[finite[-1]]), float(y[finite[-1]]), context.runs[index].label, colour, style)
            if finite.size
            else ()
        )

    def shade(axis: Any) -> None:
        for ledger in ledgers:
            window_block = ledger.get("window") or {}
            if window_block:
                axis.axvspan(
                    window_block["from_timesteps"] / 1e6,
                    window_block["to_timesteps"] / 1e6,
                    color=_GRID,
                    alpha=0.55,
                    linewidth=0,
                    zorder=0,
                )

    def bar_lines(axis: Any, levels: Sequence[float], text: str) -> None:
        for number, level in enumerate(levels):
            axis.axhline(
                level,
                color=_INK_2,
                linestyle="--",
                linewidth=1.1,
                zorder=1,
                label=text if number == 0 else "_nolegend_",
            )

    def colour_of(index: int, member: int) -> tuple[str, Any]:
        if context.comparison:
            return context.colours[index], _GAIT_MEMBER_STYLES[member % len(_GAIT_MEMBER_STYLES)]
        return _SERIES[member % len(_SERIES)], "-"

    def draw(axis: Any, keys: Sequence[str], name: str = "median", member_styles: bool = False) -> list[tuple]:
        ends: list[tuple] = []
        for index, ledger in enumerate(ledgers):
            labelled = False
            for member, key in enumerate(keys):
                series = _gait_trend(ledger, key, name)
                if series is None:
                    continue
                colour, style = colour_of(index, member if (member_styles or single) else 0)
                if not member_styles and not single:
                    style = context.styles[index]
                end = plot_line(axis, index, *series, colour, style, key if single else None)
                if end and (single or not labelled):  # a comparison names each run once
                    ends.append(end)
                    labelled = True
        return ends

    drawn_axes = axes[1:]
    yaw_axis, share_axis, lateral_axis, offset_axis, ratio_axis, roll_axis, sat_axis, stop_axis, head_axis = drawn_axes
    results: list[tuple[Any, list[tuple], Sequence[str]]] = []
    # The signed yaw: each episode's dots behind one run's median.
    if single and ledgers[0].get("computed") and yaw in (ledgers[0].get("trend") or {}):
        run = context.runs[0]
        xs = [step / 1e6 for step, group in zip(run.steps.tolist(), run.fh_rows) for _ in group]
        ys = [_number(row.get(yaw)) for group in run.fh_rows for row in group]
        yaw_axis.scatter(xs, ys, s=5, color=_MUTED, alpha=0.5, linewidths=0, label="each episode", zorder=2)
    results.append((yaw_axis, draw(yaw_axis, [yaw]), [yaw]))
    # The share turning right, never smoothed.
    ends: list[tuple] = []
    for index, ledger in enumerate(ledgers):
        negative = _gait_trend(ledger, yaw, "negative")
        n = _gait_trend(ledger, yaw, "n")
        if negative is None or n is None:
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            share = np.where(n[1] > 0, negative[1] / np.where(n[1] > 0, n[1], 1.0), np.nan)
        colour = context.colours[index] if context.comparison else _SERIES[1]
        style = context.styles[index] if context.comparison else "-"
        share_axis.plot(
            negative[0],
            share,
            color=colour,
            linestyle=style,
            linewidth=1.7,
            label="turning right" if single else "_nolegend_",
            marker="o" if share.size < 40 else None,
            markersize=3,
        )
        finite = np.flatnonzero(np.isfinite(share))
        if finite.size:
            ends.append(
                (float(negative[0][finite[-1]]), float(share[finite[-1]]), context.runs[index].label, colour, style)
            )
    if ends:
        bar_lines(share_axis, [GAIT_LEDGER_BARS["VEER"], 1.0 - GAIT_LEDGER_BARS["VEER"]], "VEER bar (a choice)")
        share_axis.set_ylim(-0.04, 1.04)
    results.append((share_axis, ends, [yaw]))
    results.append((lateral_axis, draw(lateral_axis, [GAIT_LATERAL_COLUMN]), [GAIT_LATERAL_COLUMN]))
    offsets = _gait_keys(ledgers, lambda key: _LR_COLUMN.match(key) is not None)
    results.append(
        (
            offset_axis,
            draw(offset_axis, offsets, member_styles=True),
            offsets or ["leg_q_<left>_minus_<right>_<joint>_deg"],
        )
    )
    ratios = _gait_keys(ledgers, lambda key: "_over_" in key)
    ratio_ends = draw(ratio_axis, ratios, member_styles=True)
    if ratio_ends:
        ratio_axis.set_yscale("log")
        ratio_axis.axhline(1.0, color=_AXIS, linewidth=0.9, zorder=1)
        bar = GAIT_LEDGER_BARS["ASYMMETRY"]
        bar_lines(ratio_axis, [bar, 1.0 / bar], "ASYMMETRY bar on leg work (a choice)")
        _log_ticks_auto(ratio_axis)
    results.append((ratio_axis, ratio_ends, ratios or [f"<right>_over_<left>_{_body.LEG_WORK_FIELD}"]))
    roll_ends = draw(roll_axis, [GAIT_ROLL_COLUMN])
    if roll_ends:
        bar_lines(roll_axis, [GAIT_LEDGER_BARS["LEAN"], -GAIT_LEDGER_BARS["LEAN"]], "LEAN bar (a choice)")
    results.append((roll_axis, roll_ends, [GAIT_ROLL_COLUMN]))
    sat_ends = draw(sat_axis, [ACTUATOR_FRACTION_COLUMN])
    if sat_ends and single:
        named = (ledgers[0].get("metrics") or {}).get(ACTUATOR_COLUMN) or {}
        if named.get("most_named"):
            ties = list(named.get("most_named_ties") or [])
            sat_axis.plot(  # one actuator a line: the legend sits in the right margin
                [],
                [],
                linestyle="none",
                label=f"most named ({named['most_named_episodes']} {'each ' if ties else ''}of {named['episodes']}):\n"
                + "\n".join([named["most_named"], *ties]),
            )
    results.append((sat_axis, sat_ends, [ACTUATOR_FRACTION_COLUMN]))
    stops = _gait_keys(ledgers, lambda key: key.endswith("_stop_share"))
    stop_ends: list[tuple] = []
    if single:
        peaks = {key: float(np.nanmax(s[1])) for key in stops if (s := _gait_trend(ledgers[0], key)) is not None}
        # The joints above 0 at some evaluation, highest peak first; at most one colour each, the rest named.
        moving = sorted((key for key, peak in peaks.items() if peak > 0.0), key=lambda key: -peaks[key])
        stop_ends = draw(stop_axis, moving[:_GAIT_STOP_JOINTS])
        if len(moving) > _GAIT_STOP_JOINTS:
            stop_axis.plot(
                [],
                [],
                linestyle="none",
                label=f"+{len(moving) - _GAIT_STOP_JOINTS} more above 0 (JSON trend)",
            )
        stop_note = f"0 at every evaluation ({len(stops)} <joint>_stop_share columns)" if stops and not moving else None
    else:
        for index, ledger in enumerate(ledgers):
            series = [s for key in stops if (s := _gait_trend(ledger, key)) is not None]
            if not series:
                continue
            x = series[0][0]
            y = np.fmax.reduce(np.vstack([s[1] for s in series]), axis=0)  # nan where every joint is nan
            end = plot_line(stop_axis, index, x, y, context.colours[index], context.styles[index], None)
            if end:
                stop_ends.append(end)
        stop_note = None
    if stop_ends:
        bar_lines(stop_axis, [GAIT_LEDGER_BARS["ON STOP"]], "ON STOP bar (a choice)")
    results.append((stop_axis, stop_ends, stops or ["<joint>_stop_share"]))
    results.append((head_axis, draw(head_axis, [GAIT_HEAD_RATE_COLUMN]), [GAIT_HEAD_RATE_COLUMN]))
    for number, (axis, axis_ends, keys) in enumerate(results):
        if axis_ends:
            shade(axis)
            if axis not in (share_axis, ratio_axis, stop_axis, sat_axis, head_axis):
                axis.axhline(0.0, color=_AXIS, linewidth=0.9, zorder=1)
        elif axis is stop_axis and stop_note:
            _absent(axis, stop_note)
        else:
            _absent(axis, _gait_absent(ledgers, keys))
        _draw_marks(axis, context, top=number == 0)
        if context.comparison:
            _end_labels(axis, axis_ends)
        else:
            _legend(axis)
    axes[-1].set_xlabel("training steps (millions)", fontsize=_TICK_PT + 0.5, color=_INK_2)
    _figure_legend(figure, handles, labels, ncol)
    return figure
