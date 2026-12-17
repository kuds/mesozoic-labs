"""Report saved Hold screens and swimmer-motion/v1 traces without loading policy archives."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from environments.shared.file_io import atomic_write_csv, atomic_write_json, atomic_write_text

from .hold import FinHoldEnv
from .motion_metrics import stroke_rows, summarize_motion

HORIZON = FinHoldEnv.max_steps * FinHoldEnv.decision_dt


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
    screens = sorted(root.glob("checkpoints/hold-*/screen.json"))
    if (root / "screen.json").is_file():
        screens.append(root / "screen.json")
    return screens


def _screen(path: Path) -> dict:
    screen = _read(path)
    if "total_decisions" not in screen:
        # Early runs stored the step only in the final training record.
        screen["total_decisions"] = _read(path.with_name("training.json"))["total_decisions"]
    return screen


def _measure(screen: dict) -> dict:
    """A miss sticks. For each start, use the earlier miss across the two integrations."""
    pairs = screen["policy"]["pairs"]
    seeds = sorted(pair["seed"] for pair in pairs)
    baseline = sorted(pair["seed"] for pair in screen["zero"]["pairs"])
    if not seeds or len(set(seeds)) != len(seeds) or seeds != baseline:
        raise ValueError("Policy and neutral fins must share distinct starts")
    held = []
    faults = disagreements = both = 0
    for pair in pairs:
        runs = [pair["4ms"], pair["1ms"]]
        times = []
        for trial in runs:
            fault = trial["physics_failure"]
            faults += int(fault)
            miss = trial["first_failure_s"]
            if trial["is_success"]:
                if fault or miss is not None or trial["decisions"] != FinHoldEnv.max_steps:
                    raise ValueError("Inconsistent successful Hold")
                times.append(HORIZON)
            elif miss is None or not 0 <= miss <= HORIZON:
                raise ValueError("Failed Hold needs a valid first violation time")
            else:
                times.append(miss)
        held.append(min(times))
        disagreements += int(runs[0]["is_success"] != runs[1]["is_success"])
        both += int(all(run["is_success"] for run in runs))
    return {
        "total_decisions": screen["total_decisions"],
        "checkpoint": screen["checkpoint"],
        "checkpoint_sha256": screen.get("checkpoint_sha256"),
        "trials": len(seeds),
        "seeds": " ".join(map(str, seeds)),
        "passed_4ms": sum(p["4ms"]["is_success"] for p in pairs),
        "passed_1ms": sum(p["1ms"]["is_success"] for p in pairs),
        "passed_both": both,
        "paired_disagreements": disagreements,
        "physics_failures": faults,
        "mean_hold_s": fmean(held),
        "worst_hold_s": min(held),
        "selected": False,
    }


def write_comparison(roots: list[Path], output: Path) -> list[dict]:
    """Fast interim comparison. Rank only checkpoints tested on identical starts, without faults."""
    rows = []
    for root in roots:
        for path in _screens(root):
            row = _measure(_screen(path))
            # Prefer the local copy in an extracted run folder over stale training-machine paths.
            local = root / "hold.zip" if path.parent == root else path.parent.with_suffix(".zip")
            if local.is_file():
                digest = hashlib.sha256(local.read_bytes()).hexdigest()
                if row["checkpoint_sha256"] and row["checkpoint_sha256"] != digest:
                    raise ValueError(f"Checkpoint changed since evaluation: {local}")
                row.update(checkpoint=str(local), checkpoint_sha256=digest)
            rows.append(row)
    rows.sort(key=lambda r: r["total_decisions"])
    if not rows:
        return []
    if len({r["seeds"] for r in rows}) != 1 or len({r["total_decisions"] for r in rows}) != len(rows):
        raise ValueError("Compare distinct checkpoints on identical evaluation starts")
    eligible = [r for r in rows if not r["physics_failures"]]
    if eligible:
        winner = max(eligible, key=lambda r: (r["passed_both"], r["worst_hold_s"], r["mean_hold_s"]))
        winner["selected"] = True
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
                if key not in {"trace", "task", "controller", "first_failure", "failures"}:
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


def _evaluations(root: Path, screens: list[Path]):
    """Read evaluation traces by their recorded identities. Never discover new trials from stray files."""
    for path in screens:
        screen = _screen(path)
        for phase in ("policy", "zero"):
            for pair in screen[phase]["pairs"]:
                for ms in (4, 1):
                    trial = pair[f"{ms}ms"]
                    trace_path = path.parent / "evaluation" / f"{phase}-{pair['seed']}-{ms}ms.json"
                    trace = _read(trace_path)
                    metrics = summarize_motion(trace)
                    if (
                        trace["seed"] != pair["seed"]
                        or trace["controller"] != phase
                        or trace["task"] != "hold"
                        or trace["timestep_s"] != ms / 1000
                        or metrics["passed"] != trial["is_success"]
                        or metrics["physics_failure"] != trial["physics_failure"]
                        or metrics["first_failure"] != trial["first_failure"]
                        or metrics["first_failure_s"] != trial["first_failure_s"]
                        or len(trace["actions"]) != trial["decisions"]
                    ):
                        raise ValueError(f"Trace does not match its screen: {trace_path}")
                    meta = {
                        "phase": phase,
                        "total_decisions": screen["total_decisions"],
                        "trace": str(trace_path.relative_to(root)),
                    }
                    rewards = {
                        "return": trial["return"],
                        **{f"reward_{k}": v for k, v in trial.get("reward_totals", {}).items()},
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
        by_ms = {r["timestep_s"]: r for r in rows}
        if len(rows) != 2 or set(by_ms) != {0.004, 0.001}:
            continue
        a, b = by_ms[0.004], by_ms[0.001]
        pair = dict(zip(keys, key))
        pair.update(passed_both=a["passed"] and b["passed"], disagreement=a["passed"] != b["passed"])
        for field in (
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
        ):
            pair[f"{field}_4ms"] = a.get(field)
            pair[f"{field}_1ms"] = b.get(field)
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
    return dict(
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
            "A pass requires 120 seconds within the depth, tilt and drift limits. Times use the earlier violation on each start across 4 ms and 1 ms.",
            "",
            "| Decisions | 4 ms | 1 ms | Both | Mean time | Worst time | Physics faults |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in checkpoints:
            n = row["trials"]
            lines.append(
                f"| {row['total_decisions']:,} | {row['passed_4ms']}/{n} | {row['passed_1ms']}/{n} | {row['passed_both']}/{n} | {row['mean_hold_s']:.1f} s | {row['worst_hold_s']:.1f} s | {row['physics_failures']} |"
            )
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
    """Refresh live charts from the latest trial and compact prior scores without replaying the run."""
    from .report_plot import plot_report

    checkpoints = write_comparison([root], output)
    episodes = _training(root)
    episodes.extend({**meta, **metrics} for _, meta, metrics in _evaluations(root, [latest / "screen.json"]))
    plot_report(output, episodes, checkpoints, _learning(root))


def build_report(roots: list[Path], output: Path, *, plot: bool = True) -> dict:
    """Aggregate comparable sessions or recorded motion. Never unpickle or evaluate a model here."""
    checkpoints = write_comparison(roots, output)
    episodes: list[dict] = []
    strokes: list[dict] = []
    learning: list[dict] = []
    for root in roots:
        screens = _screens(root)
        if screens or (root / "learning.csv").exists() or (root / "training.csv").exists():
            episodes.extend(dict(run=str(root), **r) for r in _training(root))
            learning.extend(_learning(root))
            traces = _evaluations(root, screens)
        else:
            traces = _standalone(root)
        for trace, meta, metrics in traces:
            common = {"run": str(root.parent if root.is_file() else root), **meta}
            episodes.append({**common, **metrics})
            strokes.extend({**common, **r} for r in stroke_rows(trace))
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
    # Report only: the latest checkpoint's policy episodes' saturation, ranked (the swim report's summary and block).
    from examples.shared.swim_report import saturation_block, saturation_summary

    policy = [e for e in episodes if e.get("phase") == "policy" and e.get("total_decisions") is not None]
    newest = max((e["total_decisions"] for e in policy), default=None)
    summary["saturation"] = saturation_summary([e for e in policy if e["total_decisions"] == newest])
    markdown = _markdown(summary, checkpoints, episodes)
    if block := saturation_block(summary):
        markdown += "\n## Actuator saturation\n\n```\n" + block + "\n```\n"
    atomic_write_text(output / "summary.md", markdown)
    atomic_write_json(output / "summary.json", summary, allow_nan=False)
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
