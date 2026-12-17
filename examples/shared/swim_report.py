"""Paired, experimental open-water screens from saved trials. No policy loading or physics replay."""

import csv
import hashlib
import json
from collections import Counter
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean

from environments.shared.file_io import atomic_write_csv, atomic_write_json, atomic_write_text
from examples.nanaimoteuthis_haggarti.report_plot import _COLORS, _INK, _history, _save, plot_learning

_SPATIAL_TARGETS = ("target_elevation_deg", "target_horizontal_speed_m_s", "target_vertical_speed_m_s")
#: Report-only saturation columns of ``episodes.csv``, by suffix: the policy command's share of completed decisions at
#: ``|a| >= SATURATION_ABS`` (every swimmer), the Keuppia's torque motors' share at their limit (normalized torque:
#: it has no force-limited actuator), and with ``--record-forces`` each force-limited actuator's share of substeps
#: at its forcerange cap (the Nanaimoteuthis fins).
ACTION_SATURATION_SUFFIX = "_saturated_share"
MOTOR_SATURATION_SUFFIX = "_torque_saturated_share"
FORCE_CAP_SUFFIX = "_force_cap_share"
#: The fin Hold's own per-joint force-limit column (``motion_metrics``: physics steps at the servo's forcerange end).
LIMIT_FRACTION_SUFFIX = "_limit_fraction"


def _saturation(trace: dict, actions: list, intervals: list[dict]) -> dict:
    """The episode's saturation columns: per action and, where they apply, per motor and per force-limited actuator.

    *actions* are the completed decisions' commands (the one a physics fault cut short is left out).  Each group
    also names its most saturated member (``saturated_<group>``, the first on a tie; empty when none saturates)
    and that share.  Report only; nothing reads these for a verdict.
    """
    import numpy as np

    from environments.shared.gait.reductions import saturated_shares

    row: dict = {}

    def group(kind: str, names, shares) -> None:
        if shares is None or not len(names):
            return
        suffix = MOTOR_SATURATION_SUFFIX if kind == "motor" else FORCE_CAP_SUFFIX if kind == "force" else ""
        suffix = suffix or ACTION_SATURATION_SUFFIX
        for name, share in zip(names, shares, strict=True):
            row[f"{name}{suffix}"] = float(share)
        top = int(np.argmax(shares))
        row[f"saturated_{kind}"] = names[top] if shares[top] > 0 else ""
        row[f"saturated_{kind}_fraction"] = float(shares[top])

    names = list(trace["action_names"])
    if actions:
        group("action", names, saturated_shares(np.asarray(actions, dtype=float)))
        if trace["species"] == "keuppia_levante":
            from environments.shared.actuator_bounds import CLIP_EPS
            from examples.keuppia_levante.swim import MOTOR_NAMES, normalized_motor_commands

            motors = np.abs(normalized_motor_commands(actions)) >= CLIP_EPS
            group("motor", list(MOTOR_NAMES), motors.mean(axis=0))
    capped = sorted({key[: -len(FORCE_CAP_SUFFIX)] for s in intervals for key in s if key.endswith(FORCE_CAP_SUFFIX)})
    if intervals and capped:
        shares = [fmean(s[f"{name}{FORCE_CAP_SUFFIX}"] for s in intervals) for name in capped]
        group("force", capped, np.asarray(shares))
    return row


def saturation_summary(latest: list[dict]) -> dict:
    """Per saturation column, the latest policy episodes' mean and worst share, the largest mean first."""
    suffixes = (ACTION_SATURATION_SUFFIX, FORCE_CAP_SUFFIX, LIMIT_FRACTION_SUFFIX)
    columns = sorted({key for e in latest for key in e if key.endswith(suffixes) and key != "any_limit_fraction"})
    out = {}
    for column in columns:
        values = [e[column] for e in latest if isinstance(e.get(column), (int, float)) and isfinite(e[column])]
        if values:
            out[column] = {"mean": fmean(values), "worst": max(values), "episodes": len(values)}
    return dict(sorted(out.items(), key=lambda item: (-item[1]["mean"], item[0])))


def saturation_block(summary: dict, top: int = 3) -> str:
    """The notebook's short saturation block from ``summary.json``'s ``saturation`` (``""`` when it has none)."""
    saturation = summary.get("saturation") or {}
    if not saturation:
        return ""
    lines = [
        "Actuator saturation — latest checkpoint's policy episodes (report only, never a verdict):",
    ]
    groups = (
        (
            "Commands at |a| >= 0.99",
            lambda c: c.endswith(ACTION_SATURATION_SUFFIX) and not c.endswith(MOTOR_SATURATION_SUFFIX),
            ACTION_SATURATION_SUFFIX,
        ),
        (
            "Torque motors at their limit (normalized torque; no force limit)",
            lambda c: c.endswith(MOTOR_SATURATION_SUFFIX),
            MOTOR_SATURATION_SUFFIX,
        ),
        (
            "Force-limited actuators at their forcerange cap (--record-forces)",
            lambda c: c.endswith(FORCE_CAP_SUFFIX),
            FORCE_CAP_SUFFIX,
        ),
        (
            "Fin servos at their torque limit (share of physics steps)",
            lambda c: c.endswith(LIMIT_FRACTION_SUFFIX),
            LIMIT_FRACTION_SUFFIX,
        ),
    )
    for title, keep, suffix in groups:
        chosen = [(c, v) for c, v in saturation.items() if keep(c)]
        if not chosen:
            continue
        lines.append(f" {title}:")
        shown = [(c, v) for c, v in chosen if v["mean"] > 0][:top]
        for column, value in shown:
            lines.append(
                f"  {column[: -len(suffix)]}: {value['mean']:.1%} of decisions (episode mean), "
                f"worst episode {value['worst']:.1%}, over {value['episodes']} episodes"
            )
        if not shown:
            lines.append("  none reached it")
    return "\n".join(lines)


def _read(path: Path) -> dict:
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return record


def _episode(trace: dict, trial: dict, identity: dict, path: Path) -> dict:
    """Keep partial trials, excluding the action cut short by a physics fault from interval statistics."""
    samples = trace["samples"]
    intervals = samples[1:]
    n = len(intervals)
    scored = [s for s in intervals if s["scored"]]
    dt = trace["decision_s"]
    passed = trace["passed"]
    fault = trace["physics_failure"]
    miss = trace["first_failure_s"]
    if (
        any(trace[k] != identity[k] for k in ("species", "behavior", "seed", "timestep_s"))
        or trace.get("command_schema") != identity.get("command_schema")
        or trial.get("command_schema") != identity.get("command_schema")
        or trace["controller"] != identity["phase"]
        or any(trace[k] != trial[k] for k in ("is_success", "physics_failure", "first_failure", "first_failure_s"))
        or passed != trace["is_success"]
        or (
            passed
            and (
                fault
                or not scored
                or miss is not None
                or n != trace["max_steps"]
                or not trial["truncated"]
                or trial["terminated"]
            )
        )
        or not isclose(n * dt, trace["duration_s"], abs_tol=1e-8)
        or (
            not passed
            and (miss is None or not trace["first_failure"] or not 0 <= miss <= len(trace["actions"]) * dt + 1e-8)
        )
        or len(trace["actions"]) != trial["decisions"]
        or len(trace["actions"]) != n + int(fault)
        or not samples
        or any(not isclose(s["time_s"], i * dt, abs_tol=1e-8) for i, s in enumerate(samples))
    ):
        raise ValueError(f"Invalid or mismatched swimmer trial: {path}")

    last = samples[-1]
    target = trace["target_speed_m_s"]
    row = dict(
        **identity,
        trace=str(path),
        passed=passed,
        physics_failure=fault,
        first_failure=trace["first_failure"],
        first_failure_s=miss,
        decisions=n,
        duration_s=last["time_s"],
        push_vertical_N=trace["push_vertical_N"],
        target_speed_m_s=target,
        target_heading_deg=trace["target_heading_deg"],
        speed_m_s=last["speed_m_s"],
        heading_error_deg=last["heading_error_deg"],
        peak_vertical_m=trace["peak_vertical_m"],
        peak_tilt_deg=trace["peak_tilt_deg"],
        peak_drift_m=trace["peak_drift_m"],
        scored_decisions=len(scored),
        speed_mae_m_s=fmean(abs(s["speed_m_s"] - target) for s in scored) if scored else None,
        heading_mae_deg=fmean(abs(s["heading_error_deg"]) for s in scored) if target and scored else None,
        within_limits_fraction=fmean(s["within_limits"] for s in scored) if scored else None,
    )
    if "command_schema" in identity:
        # The two axes are independent commands. A correct horizontal turn can still miss a dive.
        for key in ("target_speed_m_s", "target_heading_deg", *_SPATIAL_TARGETS):
            value = trace.get(key)
            if (
                not isinstance(value, (int, float))
                or not isfinite(value)
                or trial.get(key) != value
                or any(sample.get(key) != value for sample in samples)
            ):
                raise ValueError(f"Mismatched commands for {key} in {path}")
        if any(sample.get("command_schema") != identity["command_schema"] for sample in samples):
            raise ValueError(f"Mismatched command schema in {path}")
        row.update(
            **{key: trace[key] for key in _SPATIAL_TARGETS},
            horizontal_speed_m_s=last["horizontal_speed_m_s"],
            vertical_speed_m_s=last["vertical_speed_m_s"],
            vertical_error_m=last["vertical_error_m"],
            peak_vertical_error_m=trace["peak_vertical_error_m"],
            vertical_mae_m=fmean(abs(s["vertical_error_m"]) for s in scored) if scored else None,
            mean_velocity_error_m_s=fmean(s["velocity_error_m_s"] for s in scored) if scored else None,
        )
        for axis in ("horizontal", "vertical"):
            key = f"{axis}_speed_m_s"
            row[f"{axis}_speed_mae_m_s"] = (
                fmean(abs(s[key] - trace[f"target_{key}"]) for s in scored) if scored else None
            )
    row.update(_saturation(trace, trace["actions"][:n], intervals))
    row["return"] = trial.get("return")
    row.update({f"reward_{k}": v for k, v in trial.get("reward_totals", {}).items()})
    if n and trace["record_forces"]:
        row["water_vertical_N"] = fmean(s["water_vertical_N"] for s in intervals)
        row["water_forward_N"] = fmean(s["water_forward_N"] for s in intervals)
        row["positive_actuator_work_J"] = sum(s["positive_actuator_work_J"] for s in intervals)
        row["positive_actuator_power_W"] = row["positive_actuator_work_J"] / row["duration_s"]
    return row


def _checkpoint(screen: dict, pairs: list[dict], directory: Path) -> dict:
    policy = [p for p in pairs if p["phase"] == "policy"]
    times = [p["earlier_time_s"] for p in policy]
    checkpoint = Path(screen["checkpoint"])
    local = directory / checkpoint.name
    digest = screen["checkpoint_sha256"]
    if local.is_file():
        if hashlib.sha256(local.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checkpoint changed since evaluation: {local}")
        checkpoint = local
    return dict(
        checkpoint=str(checkpoint),
        checkpoint_sha256=digest,
        total_decisions=screen["total_decisions"],
        trials=len(policy),
        passed_4ms=sum(p["passed_4ms"] for p in policy),
        passed_1ms=sum(p["passed_1ms"] for p in policy),
        passed_both=sum(p["passed_both"] for p in policy),
        neutral_passed_both=sum(p["passed_both"] for p in pairs if p["phase"] == "zero"),
        physics_failures=sum(p["physics_failure_4ms"] + p["physics_failure_1ms"] for p in pairs),
        paired_disagreements=sum(p["disagreement"] for p in policy),
        worst_time_s=min(times),
        mean_time_s=fmean(times),
        selected=False,
    )


def _overview(output: Path, title: str, history: list[dict]) -> None:
    from matplotlib.figure import Figure

    fig = Figure(figsize=(13, 4.3), layout="constrained")
    fig.suptitle(f"{title}   /   Paired starts", color=_INK, fontsize=16, weight="bold")
    left, right = fig.subplots(1, 2)
    series = {
        "passed_4ms": "Policy 4 ms",
        "passed_1ms": "Policy 1 ms",
        "passed_both": "Policy both",
        "neutral_passed_both": "Neutral both",
    }
    fractions = [dict(r, **{k: r[k] / r["trials"] for k in series}) for r in history]
    _history(left, "Starts passing the screen", fractions, series, percent=True)
    left.set_ylim(-0.06, 1.06)
    _history(
        right,
        "Time to first miss (s)   ·   earlier of both trials",
        history,
        {"mean_time_s": "Mean", "worst_time_s": "Worst"},
    )
    right.set_ylim(bottom=0)
    _save(fig, output / "report.png")


def _motion(path: Path, title: str, runs: list[dict]) -> None:
    from matplotlib.figure import Figure

    speed, heading = runs[0]["target_speed_m_s"], runs[0]["target_heading_deg"]
    axis = "command" if speed else "initial heading"
    target = f"Target {speed:.3f} m/s, {heading:+.1f}°" if speed else "Hold station"
    metrics = {
        "speed_m_s": f"Speed along {axis} (m/s)",
        "heading_error_deg": "Target minus actual heading (°)" if speed else "Heading command masked at station",
        "vertical_m": "Vertical displacement (m)",
        "tilt_deg": "Tilt (°)",
        "drift_m": "Horizontal displacement (m)",
        "lateral_speed_m_s": "Lateral speed (m/s)",
    }
    targets = {"speed_m_s": speed, "heading_error_deg": 0.0}
    if "command_schema" in runs[0]:
        target += f" turn, {runs[0]['target_elevation_deg']:+.1f}° elevation"
        metrics = {
            "speed_m_s": "Speed along the 3D direction (m/s)",
            "heading_error_deg": "Target minus actual heading (°)",
            "horizontal_speed_m_s": "Speed along the horizontal bearing (m/s)",
            "vertical_speed_m_s": "Vertical speed, positive upward (m/s)",
            "x_m": "World X displacement (m)",
            "y_m": "World Y displacement (m)",
            "vertical_m": "Vertical displacement (m)",
            "vertical_error_m": "Vertical displacement minus target (m)",
            "tilt_deg": "Tilt (°)",
            "lateral_speed_m_s": "Lateral speed (m/s)",
        }
        targets.update(
            horizontal_speed_m_s=runs[0]["target_horizontal_speed_m_s"],
            vertical_speed_m_s=runs[0]["target_vertical_speed_m_s"],
            vertical_error_m=0.0,
            lateral_speed_m_s=0.0,
        )
    # A policy may stop before the neutral control. Show the reference through the last recorded sample.
    reference = max((r["samples"] for r in runs), key=len)
    if any("water_vertical_N" in r["samples"][-1] for r in runs):
        metrics.update(water_vertical_N="Upward water force (N)", water_forward_N=f"Water force along {axis} (N)")
    fig = Figure(figsize=(13, 1.5 * len(metrics)), layout="constrained")
    fig.suptitle(
        f"{title}   /   Start {runs[0]['seed']}   ·   {target}",
        color=_INK,
        weight="bold",
    )
    grid = fig.subplots(len(metrics) // 2, 2, sharex=True)
    for ax, (key, label) in zip(grid.flat, metrics.items(), strict=True):
        ax.set_title(label, fontsize=11, loc="left", color=_INK, weight="bold")
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", lw=0.6, color="#dbe5eb")
        if key in targets:
            ax.axhline(targets[key], color=_INK, ls=":", linewidth=1.5, label="Target")
        elif key in ("x_m", "y_m", "vertical_m") and "command_schema" in runs[0]:
            ax.plot(
                [s["time_s"] for s in reference],
                [s[f"target_{key}"] for s in reference],
                color=_INK,
                ls=":",
                lw=1.5,
            )
        for idx, r in enumerate(runs):
            samples = r["samples"]
            name = "Policy" if idx < 2 else "Neutral"
            ax.plot(
                [s["time_s"] for s in samples],
                [s.get(key) for s in samples],
                lw=1.3,
                ls="-" if idx % 2 == 0 else "--",
                color=_COLORS[idx],
                label=f"{name} {1000 * r['timestep_s']:g} ms",
            )
    for ax in grid[-1]:
        ax.set_xlabel("Elapsed seconds")
    grid[0, 0].legend(fontsize=8, frameon=False, ncols=2)
    _save(fig, path)


def _markdown(title: str, history: list[dict], selected: dict | None, latest: list[dict]) -> str:
    lines = [
        f"# {title}",
        "",
        "Experimental screens only. A paired pass requires the same start to pass at both 4 ms and 1 ms.",
        "",
        "| Decisions | Policy 4 ms | Policy 1 ms | Policy both | Neutral both | Worst time | Physics faults |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in history:
        n = c["trials"]
        lines.append(
            f"| {c['total_decisions']:,} | {c['passed_4ms']}/{n} | {c['passed_1ms']}/{n} | {c['passed_both']}/{n} | {c['neutral_passed_both']}/{n} | {c['worst_time_s']:.1f} s | {c['physics_failures']} |"
        )
    lines += [
        "",
        "Ranking uses paired policy passes, then worst and mean time before the earlier miss. Any physics fault excludes the checkpoint.",
        f"Leading candidate for further testing at **{selected['total_decisions']:,} decisions**."
        if selected
        else "No eligible checkpoint.",
        "",
        "## Latest policy",
        "",
        "Speed and signed heading error are the last valid values. The episode table includes mean absolute errors during scoring.",
        "",
        "| Start | Step | Target speed | Speed | Target turn | Heading error | First miss |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for e in latest[:28]:
        failure = "Passed" if e["passed"] else f"{e['first_failure']} at {e['first_failure_s']:.2f} s"
        turn = f"{e['target_heading_deg']:+.1f}°" if e["target_speed_m_s"] else "—"
        error = f"{e['heading_error_deg']:+.1f}°" if e["target_speed_m_s"] else "—"
        lines.append(
            f"| {e['seed']} | {e['timestep_s'] * 1000:g} ms | {e['target_speed_m_s']:.3f} m/s | {e['speed_m_s']:.3f} m/s | {turn} | {error} | {failure} |"
        )
    if len(latest) > 28:
        lines += ["", "Only the first 28 trials are shown here."]
    if "command_schema" in latest[0]:
        lines += [
            "",
            "### Vertical tracking",
            "",
            "Speed above is measured along the 3D command. Positive vertical speed means ascent. "
            "The last column shows the mean magnitude of the 3D velocity error over scored decisions.",
            "",
            "| Start | Step | Elevation | Target vertical speed | Vertical speed | Height error | Mean velocity error |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for e in latest[:28]:
            error = e["mean_velocity_error_m_s"]
            measured = f"{error:.4f} m/s" if error is not None else "—"
            lines.append(
                f"| {e['seed']} | {e['timestep_s'] * 1000:g} ms | {e['target_elevation_deg']:+.1f}° "
                f"| {e['target_vertical_speed_m_s']:+.4f} m/s | {e['vertical_speed_m_s']:+.4f} m/s "
                f"| {e['vertical_error_m']:+.3f} m | {measured} |"
            )
    if any("water_vertical_N" in e for e in latest):
        lines += [
            "",
            "Whole-body water forces and positive actuator work are recorded in `episodes.csv` and `latest_samples.csv`. Force means exclude the reset pose and interrupted decisions.",
        ]
    return "\n".join(lines) + "\n"


def _pair(meta: dict, trials: list[dict]) -> dict:
    """Only the same start succeeding twice counts as a paired success."""
    a, b = trials
    pair = dict(
        **meta,
        target_speed_m_s=a["target_speed_m_s"],
        target_heading_deg=a["target_heading_deg"],
        push_vertical_N=a["push_vertical_N"],
        passed_both=a["passed"] and b["passed"],
        disagreement=a["passed"] != b["passed"],
        earlier_time_s=min(e["duration_s"] if e["passed"] else e["first_failure_s"] for e in trials),
    )
    if "command_schema" in meta:
        pair.update({key: a[key] for key in _SPATIAL_TARGETS})
    for e in trials:
        ms = round(1000 * e["timestep_s"])
        for field in (
            "passed",
            "physics_failure",
            "first_failure",
            "first_failure_s",
            "duration_s",
            "speed_m_s",
            "heading_error_deg",
            "trace",
        ):
            pair[f"{field}_{ms}ms"] = e[field]
        if "command_schema" in meta:
            for field in ("horizontal_speed_m_s", "vertical_speed_m_s", "vertical_error_m", "mean_velocity_error_m_s"):
                pair[f"{field}_{ms}ms"] = e[field]
    return pair


def build_report(root: Path) -> dict:
    """Rebuild from completed screens only, checking controller, command, seed and timestep identity."""
    paths = list(root.glob("checkpoints/*/screen.json"))
    if (root / "screen.json").is_file():
        paths.append(root / "screen.json")
    screens = sorted([(_read(p), p.parent) for p in paths], key=lambda t: t[0]["total_decisions"])
    if not screens:
        raise ValueError("No completed swimmer screens")
    latest, latest_dir = screens[-1]
    seeds = sorted(latest["seeds"])
    if not seeds or len(set(seeds)) != len(seeds) or len({s["total_decisions"] for s, _ in screens}) != len(screens):
        raise ValueError("Expected distinct starts and checkpoint steps")
    task = {key: latest[key] for key in ("species", "behavior")}
    title = f"{task['species'].replace('_', ' ').capitalize()}   ·   {task['behavior'].replace('_', ' ').capitalize()}"
    if "command_schema" in latest:
        from .swimming import FOLLOW_COMMAND_SCHEMA

        if task["behavior"] != "follow_direction" or latest["command_schema"] != FOLLOW_COMMAND_SCHEMA:
            raise ValueError("Unsupported swimmer command schema")
        task["command_schema"] = latest["command_schema"]
        title += " (3D)"
    elif task["behavior"] == "follow_direction":
        title += " (legacy horizontal)"
    history, episodes, pairs, rows = [], [], [], []
    commands: dict[int, tuple] = {}
    for screen, directory in screens:
        if screen.get("command_schema") != latest.get("command_schema"):
            raise ValueError("Compare identical swimmer command schemas only")
        if any(screen[k] != v for k, v in task.items()) or sorted(screen["seeds"]) != seeds:
            raise ValueError("Compare identical swimmer tasks and starts only")
        if any(sorted(p["seed"] for p in screen[phase]["pairs"]) != seeds for phase in ("policy", "zero")):
            raise ValueError("Expected a policy and a neutral pair for each start")
        current = []
        for seed in seeds:
            runs = []
            for phase in ("policy", "zero"):
                meta = dict(**task, total_decisions=screen["total_decisions"], phase=phase, seed=seed)
                recorded = next(p for p in screen[phase]["pairs"] if p["seed"] == seed)
                trials = []
                for ms in (4, 1):
                    path = directory / "evaluation" / f"{phase}-{seed}-{ms}ms.json"
                    trace = _read(path)
                    identity = dict(**meta, timestep_s=ms / 1000)
                    e = _episode(trace, recorded[f"{ms}ms"], identity, path.relative_to(root))
                    command = (e["target_speed_m_s"], e["target_heading_deg"], e["push_vertical_N"], trace["max_steps"])
                    if "command_schema" in task:
                        command += tuple(e[k] for k in _SPATIAL_TARGETS)
                    if any(trace[k] != screen[k] for k in ("action_names", "record_forces")):
                        raise ValueError(f"Different actuator or measurement settings: {path}")
                    if commands.setdefault(seed, command) != command:
                        raise ValueError(f"Mismatched commands for start {seed}")
                    trials.append(e)
                    runs.append(trace)
                    if directory == latest_dir:
                        for sample, action in zip(trace["samples"][1:], trace["actions"]):
                            rows.append(
                                {**identity, **sample, **dict(zip(screen["action_names"], action, strict=True))}
                            )
                episodes.extend(trials)
                current.append(_pair(meta, trials))
            if directory == latest_dir:
                _motion(directory / "evaluation" / f"policy-{seed}.png", title, runs)
        pairs.extend(current)
        history.append(_checkpoint(screen, current, root if directory == root else directory.parent))
    eligible = [c for c in history if not c["physics_failures"]]
    selected = max(eligible, key=lambda c: (c["passed_both"], c["worst_time_s"], c["mean_time_s"]), default=None)
    if selected:
        selected["selected"] = True
    last = [e for e in episodes if e["phase"] == "policy" and e["total_decisions"] == latest["total_decisions"]]
    summary = dict(
        **task,
        screen_only=True,
        selected=selected,
        checkpoints=history,
        episodes=len(episodes),
        pairs=len(pairs),
        first_failures=dict(Counter(e["first_failure"] for e in last if e["first_failure"])),
        saturation=saturation_summary(last),
    )
    output = root / "reports"
    for name, table in (("episodes", episodes), ("checkpoints", history), ("pairs", pairs), ("latest_samples", rows)):
        columns = list(dict.fromkeys(k for r in table for k in r))
        # A panel of first-step physics faults must clear the previous snapshot too.
        atomic_write_csv(output / f"{name}.csv", columns or ["phase", "seed", "timestep_s", "time_s"], table)
    _overview(output, title, history)
    if (root / "learning.csv").is_file():
        with (root / "learning.csv").open(newline="", encoding="utf-8") as handle:
            learning = list(csv.DictReader(handle))
        if learning:
            plot_learning(output, learning, title=title, action_names=tuple(latest["action_names"]))
    markdown = _markdown(title, history, selected, last)
    if block := saturation_block(summary):
        markdown += "\n## Actuator saturation\n\n```\n" + block + "\n```\n"
    atomic_write_text(output / "summary.md", markdown)
    atomic_write_json(output / "summary.json", summary, allow_nan=False)
    return summary
