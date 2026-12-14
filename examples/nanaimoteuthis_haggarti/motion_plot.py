"""Headless, aligned diagnostics for recorded swimmer decisions."""

from pathlib import Path

import numpy as np

_INK = "#163248"
_TRACE = "#067c78"
_LIMIT = "#a96511"
_FAILURE = "#bb3346"
_HINGES = ("Left flap", "Left pitch", "Right flap", "Right pitch")


def plot_motion(traces: list[dict], path: Path) -> None:
    """Compare a swimmer episode at one or two timesteps on shared time and value axes."""
    from matplotlib.figure import Figure

    task = traces[0]["task"]
    seed = traces[0]["seed"]
    forces = all("forces" in trace for trace in traces)
    fig = Figure(figsize=(7.1 * len(traces), 16 if forces else 11), layout="constrained")
    label = {"hold": "Hold", "cruise": "Cruise", "heading": "Heading control"}[task]
    if task == "hold":
        controller = traces[0].get("controller")
        if controller in ("policy", "zero"):
            label += "   ·   PPO policy" if controller == "policy" else "   ·   Neutral fins"
    if seed is not None:
        label += f"   ·   Seed {seed}"
    if "source_timestep_s" in traces[0]:
        inputs = "steering actions" if task == "heading" else "fin targets"
        label += f"   ·   Fixed {inputs} from {1000 * traces[0]['source_timestep_s']:g} ms"
    fig.suptitle(label, fontsize=17, weight="bold", color=_INK)
    grid = fig.subplots(9 if forces else 6, len(traces), sharex=True, sharey="row", squeeze=False)
    for trace, axes in zip(traces, grid.T):
        samples = trace["samples"]

        def values(key):
            return np.array([row[key] for row in samples])

        t = values("time_s")
        first = min(trace["failures"], key=lambda item: item["time_s"], default=None)
        status = "Partial" if trace.get("partial") else "Passed"
        if first:
            prefix = "Partial   ·   " if trace.get("partial") else ""
            status = f"{prefix}{first['reason'].replace('_', ' ')} at {first['time_s']:g} s"
        heading = f"{1000 * trace['timestep_s']:g} ms   ·   {status}"
        axes[0].annotate(
            heading,
            xy=(0.5, 1),
            xycoords="axes fraction",
            xytext=(0, 24),
            textcoords="offset points",
            ha="center",
            fontsize=13,
            weight="bold",
            color=_FAILURE if first else (_LIMIT if trace.get("partial") else _TRACE),
        )

        def panel(ax, title, series, *limits):
            ax.set_title(title, loc="left", fontsize=10, color=_INK)
            ax.plot(t, series, color=_TRACE, lw=1.3)
            for limit in limits:
                ax.axhline(limit, color=_LIMIT, ls="--", lw=1)
            ax.grid(color="#dae4eb", lw=0.6)
            ax.margins(y=0.11)

        if task == "hold":
            drift = values("drift_m")
            panel(axes[0], f"Horizontal drift (m)   ·   peak {drift.max():.2f} m   ·   limit 5 m", drift, 5)
            panel(axes[1], "Forward speed (m/s)   ·   target 0 m/s", values("forward_speed_m_s"), 0)
        elif task == "cruise":
            target = trace["target_speed_m_s"]
            title = f"Forward speed (m/s)   ·   target {target:g} ± 5%"
            if t[-1] >= 40:
                start, end = np.interp([10, 40], t, values("forward_m"))
                mean = (end - start) / 30
                title += f"   ·   10–40 s mean {mean:.3f}"
                axes[0].fill_between([10, 40], 0.95 * target, 1.05 * target, color="#f9e7be")
                axes[0].hlines(mean, 10, 40, color=_INK, lw=2, zorder=3)
            panel(axes[0], title, values("forward_speed_m_s"), target)
            course = np.unwrap(values("heading_deg"), period=360)
            panel(axes[1], "Heading change from start (°)", course - course[0], 0)
        else:
            target = trace["target_heading_deg"]
            yaw = np.unwrap(values("heading_deg"), period=360)
            rates = np.diff(yaw) / np.diff(t)
            title = f"Heading (°)   ·   target {target:+.2f}°"
            rate_title = "Yaw rate (°/s)"
            if t[-1] >= 12:
                # The pilot scores the last five 0.2 s decisions using absolute errors.
                final_error = np.abs((yaw[-5:] - target + 180) % 360 - 180).mean()
                title += f"   ·   final 1 s mean |error| {final_error:.3f}° (limit 0.5°)"
                rate_title += f"   ·   final 1 s mean |rate| {np.abs(rates[-5:]).mean():.3f}°/s (limit 0.3°/s)"
                for ax in (axes[0], axes[3]):
                    ax.axvspan(11, 12, color="#f9e7be", zorder=0)
            disturbance = trace.get("reset_options", {})
            if disturbance.get("yaw_torque_N_m"):
                dt = trace["timestep_s"]
                onset = round(disturbance["torque_onset_s"] / dt) * dt
                if onset <= t[-1]:
                    for ax in (axes[0], axes[3]):
                        ax.axvspan(onset, min(onset + 1, t[-1]), color="#dee7f7", zorder=0)
                    axes[0].text(
                        onset + 0.5,
                        0.94,
                        f"{disturbance['yaw_torque_N_m']:+.0f} N·m",
                        transform=axes[0].get_xaxis_transform(),
                        color=_INK,
                        size=8,
                        ha="center",
                        va="top",
                        bbox=dict(facecolor="white", edgecolor="none", pad=1),
                    )
            panel(axes[0], title, yaw, target)
            panel(axes[1], "Forward travel (m)   ·   required at finish 1 m", values("forward_m"), 1)
            panel(axes[3], rate_title, np.r_[0, rates])
        depth = 0.4 if task == "heading" else 0.5
        panel(axes[2], f"Height change (m)   ·   limit ±{depth} m", values("vertical_m"), -depth, depth)
        if task != "heading":
            tilt = values("tilt_deg")
            panel(axes[3], f"Tilt (°)   ·   peak {tilt.max():.2f}°   ·   limit 15°", tilt, 15)

        # Each sample after reset describes the interval ending at its timestamp.
        error = np.abs(values("target_rad") - values("position_rad"))
        for ax, data, cmap, title in (
            (axes[4], error, "Oranges", "Absolute fin angle error   ·   pale 0 to dark ≥1 rad"),
            (axes[5], values("saturation_fraction"), "Blues", "Time at torque limit   ·   pale 0% to dark 100%"),
        ):
            if len(t) > 1:
                ends = t
                activity = data[1:]
                if task != "heading":
                    # Pool the 0.1 s decisions by second so the long runs stay legible.
                    edges = np.r_[np.arange(0, len(activity), 10), len(activity)]
                    ends = t[edges]
                    activity = np.add.reduceat(activity, edges[:-1], axis=0) / np.diff(edges)[:, None]
                    title += "   ·   1 s means"
                ax.pcolormesh(ends, np.arange(5), activity.T, cmap=cmap, vmin=0, vmax=1, rasterized=True)
            ax.set_title(title, loc="left", fontsize=10, color=_INK)
            ax.set_yticks(np.arange(4) + 0.5, _HINGES)
            ax.set_ylim(4, 0)
        if forces:
            from .motion_metrics import stroke_rows

            strokes = stroke_rows(trace)
            load = trace["forces"]["weight_N"] - trace["forces"]["buoyancy_N"]
            for ax, key, title, reference in (
                (axes[6], "water_vertical_N", f"Upward water force (N)   ·   excess weight {load:.2f} N", load),
                (axes[7], "water_forward_N", "Water force along the initial heading (N)", 0),
                (axes[8], "positive_actuator_power_W", "Positive actuator power (W)", 0),
            ):
                ax.set_title(f"{title}   ·   stroke means", loc="left", fontsize=10, color=_INK)
                if strokes:
                    ax.stairs(
                        [s[key] for s in strokes], [0, *(s["end_s"] for s in strokes)], color=_TRACE, baseline=None
                    )
                ax.axhline(reference, color=_LIMIT, ls="--", lw=1)
                ax.grid(color="#dae4eb", lw=0.6)
        for ax in axes:
            if first:
                ax.axvline(first["time_s"], color=_FAILURE, ls=":", lw=1.7, zorder=4)
            ax.tick_params(length=0, colors=_INK, labelsize=9)
            ax.spines[:].set_visible(False)
            ax.use_sticky_edges = False
            ax.margins(x=0.012)
        axes[-1].set_xlabel("Elapsed time (s)", color=_INK)
    fig.savefig(path, dpi=140)
