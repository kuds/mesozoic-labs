"""Headless Hold progress and swimmer PPO charts from the same rows as the CSV reports."""

from collections import Counter
from io import BytesIO
from pathlib import Path

import numpy as np

from environments.shared.file_io import atomic_write_bytes
from environments.shared.hold_timing import SWIM_TIMESTEPS_MS
from examples.shared.swim_screen import horizon_s

from . import ACTION_NAMES

_INK = "#163248"
_COLORS = ("#05756d", "#b35122", "#384c94", "#8e4585", "#607d91", "#896900", "#33759f")


def _panel(ax, title):
    count = len(ax.get_legend_handles_labels()[0])
    ax.set_title(title, pad=44 if count > 5 else 27, fontsize=12, color=_INK, weight="bold", loc="left")
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=0.7, color="#dbe5eb")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=_INK, labelsize=9)
    if not count:
        return
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1),
        ncols=4 if count > 5 else 5,
        fontsize=8,
        frameon=False,
        borderaxespad=0,
        columnspacing=1,
    )


def _save(fig, path):
    image = BytesIO()
    fig.savefig(image, dpi=135, format="png")
    atomic_write_bytes(path, image.getvalue())


def _history(ax, title, rows, series, *, percent=False):
    """Use absolute training decisions, retaining gaps where PPO reported no finite value."""
    from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter

    steps = [int(row["total_decisions"]) for row in rows]
    for i, (key, label) in enumerate(series.items()):
        values = [float(row[key]) if row.get(key) not in (None, "") else np.nan for row in rows]
        ax.plot(
            steps,
            values,
            color=_COLORS[i % len(_COLORS)],
            lw=1.5,
            label=label,
            marker="o" if len(steps) < 50 else None,
            markersize=max(2, 10 - 2 * i),
            markerfacecolor="none",
            markeredgewidth=1.4,
        )
    if len(steps) == 1 or (len(steps) <= 5 and min(np.diff(steps)) > 0.2 * np.ptp(steps)):
        ax.set_xticks(steps)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("Training decisions", fontsize=9, color=_INK)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.margins(x=0.04, y=0.12)
    _panel(ax, title)


def _weighted(rows, key):
    """Pool complete decision intervals, excluding unavailable metrics and reset samples."""
    measured = [(r[key], r["decisions"]) for r in rows if r["decisions"] and r.get(key) is not None]
    if not measured:
        return np.nan
    return sum(x * n for x, n in measured) / sum(n for _, n in measured)


def _bars(ax, title, groups, metrics):
    from matplotlib.ticker import PercentFormatter

    width = 0.8 / len(groups)
    for i, (name, rows) in enumerate(groups.items()):
        values = [_weighted(rows, key) for key in metrics]
        positions = np.arange(len(metrics)) + width * (i - (len(groups) - 1) / 2)
        bars = ax.bar(positions, values, width=width * 0.91, color=_COLORS[i], label=f"{name} ({len(rows)})")
        labels = ["<0.1%" if 0 < v < 0.001 else f"{v:.1%}" if np.isfinite(v) else "" for v in values]
        ax.bar_label(bars, labels, padding=2, color=_INK, fontsize=8)
    ax.set_xticks(np.arange(len(metrics)), list(metrics.values()))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylim(0, 1.12)
    _panel(ax, title)


def plot_report(output: Path, episodes: list[dict], checkpoints: list[dict], learning: list[dict]) -> None:
    """Compare paired Hold screens and recorded training episodes. Legacy screens have no PPO rows."""
    from matplotlib.figure import Figure

    if learning:
        plot_learning(output, learning)
    if not checkpoints:
        return
    history = sorted(checkpoints, key=lambda r: r["total_decisions"])
    latest = history[-1]
    step = latest["total_decisions"]
    title = f"Hold   /   {step:,} decisions    ·    {latest['passed_both']} of {latest['trials']} starts passed both timesteps"
    hold = [r for r in episodes if r["task"] == "hold" and r["decisions"]]
    groups = {"Recorded training": [r for r in hold if r["phase"] == "training"]}
    for ms in SWIM_TIMESTEPS_MS:
        groups[f"Latest policy {ms} ms"] = [
            r
            for r in hold
            if r["phase"] == "policy" and r.get("total_decisions") == step and r["timestep_s"] == ms / 1000
        ]
    groups = {label: rows for label, rows in groups.items() if rows}
    fig = Figure(figsize=(13, 7.5 if groups else 4), layout="constrained")
    fig.suptitle(title, color=_INK, fontsize=16, weight="bold")
    grid = fig.subplots(2 if groups else 1, 2, squeeze=False)
    keys = {f"passed_{ms}ms": f"{ms} ms" for ms in SWIM_TIMESTEPS_MS}
    keys["passed_both"] = "Both on the same start"
    fractions = [dict(r, **{k: r[k] / r["trials"] for k in keys}) for r in history]
    _history(grid[0, 0], f"Starts held for {horizon_s('hold'):g} s", fractions, keys, percent=True)
    if not any(r[k] for r in history for k in keys):
        # A flat zero pass rate leaves room to show the latest failures.
        failures = Counter(
            e["first_failure"].replace("_", " ")
            for e in episodes
            if e["task"] == "hold"
            and e["phase"] == "policy"
            and e.get("total_decisions") == step
            and e.get("first_failure")
        )
        if failures:
            details = "   ·   ".join(f"{name.capitalize()} {n}" for name, n in failures.most_common())
            grid[0, 0].text(
                0.5,
                0.58,
                "Latest first violations across both timesteps\n" + details,
                transform=grid[0, 0].transAxes,
                ha="center",
                va="center",
                color=_INK,
                fontsize=10,
                linespacing=1.7,
                bbox=dict(facecolor="white", edgecolor="none"),
            )
    grid[0, 0].set_ylim(-0.06, 1.06)
    _history(
        grid[0, 1],
        "Time to first violation (s)  ·  earlier of both trials",
        history,
        {"mean_hold_s": "Mean across starts", "worst_hold_s": "Worst start"},
    )
    grid[0, 1].set_ylim(bottom=min(-1, grid[0, 1].get_ylim()[0]))
    for row in history:
        if row.get("selected"):
            for ax in grid[0]:
                ax.axvline(row["total_decisions"], color=_INK, alpha=0.6, ls=":", lw=1, zorder=0)
            grid[0, 1].set_xlabel(
                f"Training decisions   ·   Dotted line marks selected checkpoint at {row['total_decisions']:,}"
            )

    if groups:
        _bars(
            grid[1, 0],
            "Fin commands and actuator limits",
            groups,
            {
                "mean_abs_action": "Mean |amplitude|",
                "action_bound_fraction": "Amplitude at ±1",
                "any_limit_fraction": "Any servo at cap (substeps)",
            },
        )
        _bars(
            grid[1, 1],
            "Pooled physics substeps at the torque limit",
            groups,
            {f"{joint}_force_cap_share": joint.replace("_", " ").capitalize() for joint in ACTION_NAMES},
        )
    _save(fig, output / "report.png")


def plot_learning(
    output: Path, learning: list[dict], *, title: str = "Hold", action_names: tuple[str, ...] = ACTION_NAMES
) -> None:
    """Read reward columns from this task's update log, using its own action labels."""
    from matplotlib.figure import Figure

    learning = sorted(learning, key=lambda r: int(r["total_decisions"]))
    fig = Figure(figsize=(13, 10), layout="constrained")
    fig.suptitle(f"{title}   /   PPO training by update", color=_INK, fontsize=16, weight="bold")
    grid = fig.subplots(3, 2)
    _history(grid[0, 0], "Mean reward per decision", learning, {"reward_mean": "Total"})
    _history(
        grid[0, 1],
        "Mean reward contributions",
        learning,
        {
            key: "In bounds"
            if key == "reward_within_limits"
            else key.removeprefix("reward_").replace("_", " ").capitalize()
            for key in learning[0]
            if key.startswith("reward_") and key != "reward_mean"
        },
    )
    _history(grid[1, 0], "Policy change", learning, {"approx_kl": "Approximate KL divergence"})
    _history(
        grid[1, 1],
        "Clipping",
        learning,
        {"clip_fraction": "PPO ratio", "action_clip_fraction": "Action"},
        percent=True,
    )
    _history(grid[2, 0], "Value prediction", learning, {"explained_variance": "Explained variance"})
    _history(
        grid[2, 1],
        "Exploration standard deviation",
        learning,
        {f"{joint}_std": joint.replace("_", " ").capitalize() for joint in action_names},
    )
    _save(fig, output / "learning.png")
