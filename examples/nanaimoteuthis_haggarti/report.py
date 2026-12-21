"""Report saved Hold screens and swimmer-motion/v1 traces without loading policy archives."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Callable
from math import hypot, isclose
from pathlib import Path

from environments.shared.action_statistics import OSCILLATION_FIELDS
from environments.shared.file_io import atomic_write_csv
from environments.shared.hold_timing import SWIM_TIMESTEPS_MS
from environments.shared.swimmer_config import FIN
from examples.shared.swim_report import write_summary
from examples.shared.swim_saturation import control_summary
from examples.shared.swim_screen import (
    DECISION_S,
    checkpoint_metrics,
    checkpoint_table,
    finite,
    hard_stop,
    hold_violations,
    horizon_s,
    screen_identity,
    select_checkpoint,
    validate_trial_inputs,
)

from . import ACTION_NAMES
from .hold import FinHoldEnv
from .motion_metrics import stroke_rows, summarize_motion


def _read(path: Path) -> dict:
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return record


def _csv(path: Path, rows: list[dict]) -> None:
    # Columns vary by task, force instrumentation and whether any valid interval survived.
    if rows:
        atomic_write_csv(path, list(dict.fromkeys(key for row in rows for key in row)), rows)


def _screens(root: Path) -> list[Path]:
    screens = sorted(root.glob("checkpoints/*/screen.json"))
    if (root / "screen.json").is_file():
        screens.append(root / "screen.json")
    return screens


def write_comparison(
    roots: list[Path], output: Path, *, record: Callable[[dict, dict, dict], None] | None = None
) -> list[dict]:
    """Check both controllers against their samples before ranking or publishing any rows."""
    rows = []
    for root in roots:
        for path in _screens(root):
            screen = _read(path)
            identity = screen_identity(screen)
            if (
                identity["species"] != FIN
                or identity["behavior"] != "hold"
                or screen.get("action_names") != list(ACTION_NAMES)
            ):
                raise ValueError(f"Expected a Nanaimoteuthis Hold screen: {path}")
            try:
                for trace, meta, metrics in _evaluations(root, path, screen):
                    if record:
                        record(trace, meta, metrics)
                row = checkpoint_metrics(screen)
            except (KeyError, IndexError, TypeError, FileNotFoundError) as error:
                raise ValueError(f"Incomplete Hold screen or evaluation evidence: {path} ({error})") from error
            row["mean_hold_s"] = row.pop("mean_time_s")
            row["worst_hold_s"] = row.pop("worst_time_s")
            # Prefer the local copy in an extracted run folder over stale training-machine paths.
            local = root / "hold.zip" if path.parent == root else path.parent.with_suffix(".zip")
            if local.is_file():
                if row["checkpoint_sha256"] != hashlib.sha256(local.read_bytes()).hexdigest():
                    raise ValueError(f"Checkpoint changed since evaluation: {local}")
                row["checkpoint"] = str(local)
            rows.append(row)
    rows.sort(key=lambda r: r["total_decisions"])
    select_checkpoint(rows, time_label="hold")
    _csv(output / "checkpoints.csv", rows)
    return rows


def _training(root: Path) -> list[dict]:
    """New ledgers include successes. Older runs only saved motion on failed training episodes."""
    ledger = root / "training.csv"
    if ledger.is_file():
        with ledger.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:
            for key, text in row.items():
                if key not in {
                    "trace",
                    "task",
                    "controller",
                    "first_failure",
                    "failures",
                    "saturated_action",
                    "saturated_force",
                }:
                    row[key] = json.loads(text) if text else None
            # EpisodeLedger writes flags as 0/1. Use the same types as the JSON evaluations.
            for key in ("passed", "complete", "physics_failure"):
                row[key] = bool(row[key])
            row["phase"] = "training"
        return rows
    monitor = root / "episodes.monitor.csv"
    if not monitor.exists() or not (root / "training.json").is_file():
        return []
    run = _read(root / "training.json")
    decisions = run["total_decisions"] - run["trained_decisions"]
    old = []
    with monitor.open(newline="", encoding="utf-8") as handle:
        episodes = csv.DictReader(line for line in handle if not line.startswith("#"))
        for episode, info in enumerate(episodes, 1):
            decisions += int(info["l"])
            path = root / "training" / f"{episode:04d}.json"
            if path.is_file():
                old.append(
                    dict(
                        summarize_motion(_read(path)),
                        phase="training",
                        total_decisions=decisions,
                        episode=episode,
                        trace=str(path.relative_to(root)),
                    )
                )
    return old


def _validate_hold_trial(trace: dict, trial: dict, metrics: dict) -> None:
    """A screen must end at the horizon, on a severe departure or during a physics fault."""
    samples = trace["samples"]
    last = samples[-1]
    fault = metrics["physics_failure"]
    validate_trial_inputs(trace, trial, metrics["decisions"])
    stop = hard_stop(last["vertical_m"], last["tilt_deg"])
    terminated = stop or fault
    if (
        trace.get("partial")
        or trace["decision_s"] != DECISION_S
        or trace["horizon_s"] != horizon_s("hold")
        or trace["max_steps"] != FinHoldEnv.max_steps
        or not 1 <= trial["decisions"] <= FinHoldEnv.max_steps
        or any(hard_stop(s["vertical_m"], s["tilt_deg"]) for s in samples[1:-1])
        or (stop and fault)
        or not (terminated or metrics["complete"])
        or any(
            record["terminated"] is not terminated or record["truncated"] is not (not terminated)
            for record in (trace, trial)
        )
    ):
        raise ValueError("Inconsistent Hold horizon or termination")
    violations = hold_violations(last["vertical_m"], last["tilt_deg"], last["drift_m"])
    if (
        samples[0]["vertical_m"] != 0
        or samples[0]["drift_m"] != 0
        or any(not isclose(hypot(s["forward_m"], s["lateral_m"]), s["drift_m"], abs_tol=1e-8) for s in samples)
        or any(
            not finite(trial[key]) or not isclose(trial[key], expected[key], abs_tol=1e-8)
            for expected, keys in (
                (last, ("vertical_m", "tilt_deg", "drift_m")),
                (metrics, ("peak_vertical_m", "peak_tilt_deg", "peak_drift_m")),
            )
            for key in keys
        )
        or trial["within_limits"] is not (not fault and not any(violations.values()))
    ):
        raise ValueError("Hold screen limits or offsets disagree with sampled motion")


def _evaluations(root: Path, path: Path, screen: dict):
    """Read evaluation traces by their recorded identities. Never discover new trials from stray files."""
    for phase in ("policy", "zero"):
        for pair in screen[phase]["pairs"]:
            for ms in SWIM_TIMESTEPS_MS:
                trial = pair[f"{ms}ms"]
                trace_path = path.parent / "evaluation" / f"{phase}-{pair['seed']}-{ms}ms.json"
                trace = _read(trace_path)
                metrics = summarize_motion(trace)
                if (
                    trace["seed"] != pair["seed"]
                    or trial["seed"] != pair["seed"]
                    or trace["controller"] != phase
                    or trace["task"] != "hold"
                    or trace["timestep_s"] != ms / 1000
                    or trace["target_speed_m_s"] != 0
                    or trace.get("target_heading_deg") is not None
                    or trace["joints"] != screen["action_names"]
                    or screen["record_forces"] is not ("forces" in trace)
                    or trace["passed"] is not metrics["passed"]
                    or metrics["passed"] is not trial["is_success"]
                    or metrics["physics_failure"] is not trial["physics_failure"]
                    or metrics["first_failure"] != trial["first_failure"]
                    or metrics["first_failure_s"] != trial["first_failure_s"]
                ):
                    raise ValueError(f"Trace does not match its screen: {trace_path}")
                _validate_hold_trial(trace, trial, metrics)
                meta = {
                    "run": str(root),
                    "phase": phase,
                    "total_decisions": screen["total_decisions"],
                    "trace": str(trace_path.relative_to(root)),
                }
                rewards = {
                    "return": trial["return"],
                    **{f"reward_{k}": v for k, v in trial["reward_totals"].items()},
                }
                yield trace, meta, {**metrics, **rewards}


def _standalone(root: Path):
    """Scripted studies, steering pilot output and fixed-action replays have no training screen."""
    files = [root] if root.is_file() else sorted(root.rglob("*.json"))
    for path in files:
        trace = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(trace, dict) or trace.get("schema") != "swimmer-motion/v1":
            continue
        phase = trace.get("phase", trace.get("controller"))
        if "source_timestep_s" in trace or phase in (None, "saved targets"):
            phase = "replay"
        elif phase == "hold policy" and "training_seed" in trace:
            phase = "training"
        elif phase not in ("training", "policy", "zero", "scripted"):
            phase = "scripted"
        yield (
            trace,
            {
                "phase": phase,
                "source_timestep_s": trace.get("source_timestep_s"),
                "run": str(root.parent if root.is_file() else root),
                "trace": path.name if root.is_file() else str(path.relative_to(root)),
            },
            summarize_motion(trace),
        )


def _paired(episodes: list[dict]) -> list[dict]:
    """Align only a unique pair for a particular start, controller and checkpoint."""
    groups = defaultdict(list)
    keys = (
        "run",
        "phase",
        "task",
        "controller",
        "total_decisions",
        "seed",
        "target_speed_m_s",
        "target_heading_deg",
        "source_timestep_s",
        "decision_s",
        "horizon_s",
        "start_heading_deg",
        "yaw_torque_N_m",
        "torque_onset_s",
    )
    for row in episodes:
        # The heading pilot records its actual reset and disturbance instead of a seed.
        pinned = row["task"] == "heading" and all(
            row.get(k) is not None
            for k in ("target_heading_deg", "start_heading_deg", "yaw_torque_N_m", "torque_onset_s")
        )
        if row["phase"] != "training" and (row.get("seed") is not None or pinned):
            groups[(Path(row["trace"]).parent, tuple(row.get(k) for k in keys))].append(row)
    pairs = []
    for (_, key), rows in groups.items():
        # The motion reader checks the two allowed physics rates for each task.
        if len(rows) != 2 or rows[0]["timestep_s"] == rows[1]["timestep_s"]:
            continue
        a, b = rows
        pair = dict(zip(keys, key))
        pair.update(passed_both=a["passed"] and b["passed"], disagreement=a["passed"] != b["passed"])
        fields: tuple[str, ...] = (
            "trace",
            "passed",
            "complete",
            "duration_s",
            "physics_failure",
            "first_failure",
            "first_failure_s",
            "speed_error_m_s",
            "final_heading_mae_deg",
            "final_yaw_rate_abs_mean_deg_s",
            "peak_vertical_m",
            "peak_tilt_deg",
            "peak_drift_m",
        )
        if "action_alternating_rms" in a:
            fields += OSCILLATION_FIELDS
        for row in rows:
            ms = round(row["timestep_s"] * 1000)
            for field in fields:
                pair[f"{field}_{ms}ms"] = row.get(field)
        pairs.append(pair)
    return pairs


def _summary(episodes: list[dict], checkpoints: list[dict], paired: list[dict]) -> dict:
    selected = next((r for r in checkpoints if r["selected"]), None)
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in episodes:
        groups[row["task"], row["phase"], row["timestep_s"]].append(row)
    counts = []
    for (task, phase, dt), rows in groups.items():
        counts.append(
            dict(
                task=task,
                phase=phase,
                timestep_s=dt,
                trials=len(rows),
                passed=sum(r["passed"] for r in rows),
                physics_failures=sum(r["physics_failure"] for r in rows),
                first_failures=dict(Counter(r["first_failure"] for r in rows if r["first_failure"])),
            )
        )
    tasks = {row["task"] for row in episodes}
    behavior = "mixed" if len(tasks) > 1 else next(iter(tasks), "unknown")
    return dict(
        species=FIN,
        behavior="heading_pilot" if behavior == "heading" else behavior,
        plant_sha256=checkpoints[0]["plant_sha256"] if checkpoints else None,
        screen_only=True,
        selected=selected,
        episodes=len(episodes),
        groups=counts,
        pairs=len(paired),
        paired_disagreements=sum(r["disagreement"] for r in paired),
    )


def _markdown(summary: dict, checkpoints: list[dict], episodes: list[dict]) -> str:
    lines = ["# Swimmer diagnostics", "", "These trials screen behavior. They do not certify a policy.", ""]
    if checkpoints:
        lines += [
            "## Hold by checkpoint",
            "",
            f"A pass requires {horizon_s('hold'):g} seconds within the depth, tilt and drift limits. "
            "Times use the earlier violation on each start across both physics rates.",
            "",
            "A physics fault in either the policy or neutral trials excludes the checkpoint from selection.",
            "",
            *checkpoint_table(checkpoints, time_label="hold"),
        ]
        best = summary["selected"]
        lines += [
            "",
            f"The leading checkpoint for further testing is at **{best['total_decisions']:,} decisions**."
            if best
            else "Physics faults excluded every checkpoint from selection.",
            "",
        ]
    lines += [
        "## Recorded episodes",
        "",
        "Counts pool all recorded checkpoints. Older training runs only retained failed traces.",
        "",
        "| Task | Phase | Step | Passed | First violations |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for g in summary["groups"]:
        reasons = ", ".join(f"{n} {k}" for k, n in g["first_failures"].items())
        lines.append(
            f"| {g['task']} | {g['phase']} | {g['timestep_s'] * 1000:g} ms | {g['passed']}/{g['trials']} | {reasons or '—'} |"
        )
    if summary["pairs"]:
        lines += [
            "",
            f"Pass verdicts differed on {summary['paired_disagreements']} of {summary['pairs']} paired starts.",
        ]
    # Keep the overview short on a long run. The CSVs retain every checkpoint and neutral trial.
    latest = checkpoints[-1]["total_decisions"] if checkpoints else None
    measured = [
        e for e in episodes if "water_vertical_N" in e and e["phase"] != "zero" and e.get("total_decisions") == latest
    ]
    if measured:
        lines += [
            "",
            "## Water forces and work",
            "",
            "Means use valid intervals. Water forces cover the whole body and include the acceleration reaction. Vertical balance also includes buoyancy and weight. Power counts positive actuator work only.",
            "",
            "| Task | Start | Step | Time | Forward | Upward | Vertical balance | Power |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in measured[:28]:
            start = row["seed"] if row["seed"] is not None else row["trace"]
            lines.append(
                f"| {row['task']} | {start} | {row['timestep_s'] * 1000:g} ms | {row['duration_s']:.1f} s | "
                f"{row['water_forward_N']:+.2f} N | {row['water_vertical_N']:+.2f} N | {row['net_vertical_N']:+.2f} N | {row['positive_actuator_power_W']:.1f} W |"
            )
        if len(measured) > 28:
            lines += ["", f"Showing the first 28 of {len(measured)} measured trials."]
    lines += ["", "See the episode and stroke tables for signed displacement, fin tracking and individual trials.", ""]
    return "\n".join(lines)


def _learning(root: Path) -> list[dict]:
    path = root / "learning.csv"
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def plot_progress(root: Path, latest: Path, output: Path) -> None:
    """Refresh live charts from the latest trials after validating the complete ranking."""
    from .report_plot import plot_report

    episodes = _training(root)

    def record_latest(trace, meta, metrics):
        if (root / meta["trace"]).parent.parent == latest:
            episodes.append({**meta, **metrics})

    checkpoints = write_comparison([root], output, record=record_latest)
    plot_report(output, episodes, checkpoints, _learning(root))


def build_report(roots: list[Path], output: Path, *, plot: bool = True) -> dict:
    """Aggregate comparable sessions or recorded motion. Never unpickle or evaluate a model here."""
    episodes: list[dict] = []
    strokes: list[dict] = []
    learning: list[dict] = []

    def record(trace, meta, metrics):
        episodes.append({**meta, **metrics})
        strokes.extend({**meta, **r} for r in stroke_rows(trace))

    checkpoints = write_comparison(roots, output, record=record)
    for root in roots:
        screens = _screens(root)
        if screens or (root / "learning.csv").exists() or (root / "training.csv").exists():
            episodes.extend(dict(run=str(root), **r) for r in _training(root))
            learning.extend(_learning(root))
        else:
            for trace, meta, metrics in _standalone(root):
                record(trace, meta, metrics)
    if not episodes and not learning:
        raise ValueError("No swimmer traces found")
    paired = _paired(episodes)
    _csv(output / "episodes.csv", episodes)
    _csv(output / "strokes.csv", strokes)
    _csv(output / "pairs.csv", paired)
    if plot and (checkpoints or learning):
        from .report_plot import plot_report

        plot_report(output, episodes, checkpoints, learning)
    summary = _summary(episodes, checkpoints, paired)
    policy = [e for e in episodes if e.get("phase") == "policy" and e.get("total_decisions") is not None]
    newest = max((e["total_decisions"] for e in policy), default=None)
    summary.update(control_summary([e for e in policy if e["total_decisions"] == newest]))
    write_summary(roots, output, summary, _markdown(summary, checkpoints, episodes))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs", type=Path, nargs="+", help="Hold run folders, or recorded swimmer traces or directories"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-plot", action="store_true", help="Write tables and summaries without training charts")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose a fresh report directory")
    summary = build_report(args.inputs, args.output, plot=not args.no_plot)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
