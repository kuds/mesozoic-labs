"""The diagnostic sheet's classes and answers, applied by code (runs/trike60-main-stance-diag_STEPS.md, 3.1-3.3).

Fixed before any checkpoint is rolled. Two uses, both read-only (the files are read as data; nothing in them is run):

  python -I -B stance_probe_summary.py one DIR STATUE.json --out SUMMARY.json
      One checkpoint. DIR is stance_diag_run.sh's output folder: control.json, filter_25hz.json, filter_2p5hz.json,
      filter_1hz.json, hold_after_settle.json, hold_after_settle_ramped.json, hold_from_reset.json
      (stance_floor_probe.py panels), certificate/ and noise_off/ (stance_gate_report.py). Each file is checked to be
      the panel its name says, all policy panels the same checkpoint, normalisation and task, the statue the same task,
      each certificate's rows the ones its report stamps, the noise-off certificate the same gate under another task;
      then every panel gets a class (3.1), and each question its answer (3.2). control.json and certificate/ are
      required; any other missing panel is shown as "missing", and the question that needs it is "not read".
  python -I -B stance_probe_summary.py combine SEED42.json SEED43.json
      The two checkpoints' answers side by side, with the reading of 3.3: a question is read only where both give
      the same answer, and that answer has a reading.

The classes, in this order (median over the panel's 40 episodes; 38 is the certificate's 0.95 full-horizon rail;
0.25 and 0.98 are the bars of the touchdown rate and the all-feet support):
  F  falls                       fewer than 38 episodes reach the 1000-step horizon
  S  stepping stops              touchdowns at most 0.25 a foot a second, and all-feet support at least 0.98
  L  little stepping, low support  touchdowns at most 0.25, support below 0.98
  R  reduced                     touchdowns at most half the control's
  W  worse                       touchdowns above 1.25 times the control's, or support below 0.8 times the control's
  U  unchanged                   none of these
The control is the reference and gets no class. A class reads touchdowns and support only: the clean count,
displacement, settle force and turn are shown beside it and not read.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

MIN_FULL = 38
TOUCHDOWN_BAR = 0.25
SUPPORT_BAR = 0.98
REDUCED = 0.5
WORSE_TOUCHDOWN = 1.25
WORSE_SUPPORT = 0.8
SEEDS = list(range(3042, 3082))

# label, file, expected probe settings (filter_hz, hold label)
PANELS = (
    ("control", "control.json", (None, None)),
    ("filter 25 Hz (mild)", "filter_25hz.json", (25.0, None)),
    ("filter 2.5 Hz", "filter_2p5hz.json", (2.5, None)),
    ("filter 1.0 Hz", "filter_1hz.json", (1.0, None)),
    ("hold after settle", "hold_after_settle.json", (None, "after_settle")),
    ("hold after settle, ramped", "hold_after_settle_ramped.json", (None, "after_settle_ramped")),
    ("hold from reset", "hold_from_reset.json", (None, "from_reset")),
)
STATUE = "statue (zero action)"
NOISE = "noise off (certificate, 0 deg cell)"
# The answers that carry a reading (3.2); any other answer is reported as found, with no reading about the cause.
READ = {"a": {"S", "R", "U", "F"}, "b": {"S", "F"}, "c": {"S", "R", "U"}}


def _median(values: list[float]) -> float:
    finite = sorted(v for v in values if math.isfinite(v))
    if not finite:
        return float("nan")
    mid = len(finite) // 2
    return finite[mid] if len(finite) % 2 else 0.5 * (finite[mid - 1] + finite[mid])


def _figures(rows: list[dict], horizon: int) -> dict:
    def column(name: str) -> list[float]:
        return [float(row[name]) for row in rows]

    names = ("touchdown_rate", "all_feet_support", "window_displacement_m", "settle_peak_floor_force_bw", "episode_yaw_change_deg")
    return {
        "n": len(rows),
        "full": sum(float(row["length"]) >= horizon for row in rows),
        "clean": sum(row["clean"] in (True, "True", "true", "1") for row in rows),
        "touchdown": _median(column("touchdown_rate")),
        "support": _median(column("all_feet_support")),
        "displacement": _median(column("window_displacement_m")),
        "settle_peak": _median(column("settle_peak_floor_force_bw")),
        "yaw": _median(column("episode_yaw_change_deg")),
        "n_finite_min": min(sum(math.isfinite(v) for v in column(name)) for name in names),
    }


def _probe(path: Path, expect: tuple | None, *, statue: bool = False) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    problems = []
    if not data.get("report_only") or data.get("yaw_deg") != 0.0 or data.get("episodes") != 40 or data.get("seed") != 3042:
        problems.append("not a 40-episode report-only panel at 0 degrees from seed 3042")
    if [row["panel_seed"] for row in data["rows"]] != SEEDS:
        problems.append("its seeds are not 3042-3081")
    if data.get("scripted_oscillation"):
        problems.append("a scripted oscillation, not a policy")
    if statue:
        if not data.get("zero_action") or any(data["probe"].values()):
            problems.append("not the statue")
    else:
        hold = (data["probe"].get("hold") or {}).get("label")
        if data.get("zero_action") or (data["probe"].get("filter_hz"), hold) != expect:
            problems.append(f"probe {data['probe'].get('filter_hz')}, {hold}; expected {expect}")
    if problems:
        raise SystemExit(f"{path}: " + "; ".join(problems))
    figures = _figures(data["rows"], data["horizon"])
    figures.update(
        per_foot=data["summary"]["touchdown_rate_per_foot_median"],
        identity=(data.get("model_sha256"), data.get("vecnorm_sha256"), data.get("task_sha256")),
        tool_sha256=data.get("tool_sha256"),
        ac_rms=data["action"]["ac_rms"],
        freq=data["action"]["effective_freq_hz"],
    )
    return figures


def _certificate(directory: Path) -> tuple[dict, dict]:
    report = json.loads((directory / "stance_heading_report.json").read_text(encoding="utf-8"))
    with (directory / "stance_heading_panel_selected.csv").open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("role", "policy") == "policy" and float(row["yaw_deg"]) == 0.0]
    if sorted(int(row["panel_seed"]) for row in rows) != SEEDS:
        raise SystemExit(f"{directory}: the 0 degree rows are not seeds 3042-3081")
    rows.sort(key=lambda row: int(row["panel_seed"]))
    handoff = report.get("handoff") or {}
    for column, want in (
        ("checkpoint_sha256", handoff.get("checkpoint_sha256")),
        ("normalization_sha256", handoff.get("normalization_sha256")),
        ("task_sha256", report["task_sha256"]),
        ("gate_sha256", report["gate_sha256"]),
    ):
        if {row.get(column) for row in rows} != {want}:
            raise SystemExit(f"{directory}: the CSV's {column} is not its report's ({want})")
    figures = _figures(rows, int(report["horizon"]))
    figures.update(per_foot=None, ac_rms=None, freq=None)
    grid = {
        "task_sha256": report["task_sha256"],
        "gate_sha256": report["gate_sha256"],
        "checkpoint_sha256": handoff.get("checkpoint_sha256"),
        "normalization_sha256": handoff.get("normalization_sha256"),
        "n_clean_seeds": report["result"]["n_clean_seeds"],
        "n_seeds": report["result"]["n_seeds"],
        "clean_seed_lcb": report["result"]["clean_seed_lcb"],
        "per_heading_clean": {f"{h['yaw_deg']:+g}": h["result"]["n_clean"] for h in report["headings"]},
    }
    return figures, grid


def classify(panel: dict, control: dict) -> str:
    if panel["full"] < MIN_FULL:
        return "F"
    if panel["touchdown"] <= TOUCHDOWN_BAR:
        return "S" if panel["support"] >= SUPPORT_BAR else "L"
    if panel["touchdown"] <= REDUCED * control["touchdown"]:
        return "R"
    if panel["touchdown"] > WORSE_TOUCHDOWN * control["touchdown"] or panel["support"] < WORSE_SUPPORT * control["support"]:
        return "W"
    return "U"


def answer_a(c25: str, c10: str) -> str:
    """Question (a) is answered by the pair (2.5 Hz, 1.0 Hz)."""
    if c25 == c10:
        return c25
    if {c25, c10} == {"S", "R"}:
        return "R"
    if c25 in ("S", "R") and c10 == "F":
        return "S/R then F"
    return "mixed"


def one(args: argparse.Namespace) -> int:
    # The control, the local certificate and the statue are required; any other missing panel is "missing", and the
    # question that needs it is not read (sheet V5).
    if not (args.directory / "control.json").is_file() or not (args.directory / "certificate").is_dir():
        raise SystemExit(f"{args.directory}: no control.json or no certificate/: no class can be given")
    panels, missing = {}, []
    for label, name, expect in PANELS:
        if (args.directory / name).is_file():
            panels[label] = _probe(args.directory / name, expect)
        else:
            missing.append(label)
    identities = {panel["identity"] for panel in panels.values()}
    if len(identities) != 1 or None in next(iter(identities)):
        raise SystemExit(f"the policy panels are not one checkpoint and task: {identities}")
    model_sha, vecnorm_sha, task = next(iter(identities))
    panels[STATUE] = _probe(args.statue, None, statue=True)
    if panels[STATUE]["identity"][2] != task:
        raise SystemExit(f"{args.statue}: the statue is another task ({panels[STATUE]['identity'][2]})")
    local, local_grid = _certificate(args.directory / "certificate")
    checks = {
        "certificate scored this checkpoint": local_grid["checkpoint_sha256"] == model_sha,
        "certificate used this normalisation": local_grid["normalization_sha256"] == vecnorm_sha,
        "certificate is the stance's task": local_grid["task_sha256"] == task,
    }
    noise_grid = None
    if (args.directory / "noise_off").is_dir():
        noise, noise_grid = _certificate(args.directory / "noise_off")
        checks.update({
            "noise-off scored this checkpoint": noise_grid["checkpoint_sha256"] == model_sha,
            "noise-off used this normalisation": noise_grid["normalization_sha256"] == vecnorm_sha,
            "noise-off is another task": noise_grid["task_sha256"] != task,
            "noise-off has the same gate": noise_grid["gate_sha256"] == local_grid["gate_sha256"],
        })
        panels[NOISE] = noise
    else:
        missing.append(NOISE)
    if not all(checks.values()):
        raise SystemExit(f"{args.directory}: {checks}")
    control = panels["control"]
    classes = {label: ("-" if label == "control" else classify(panel, control)) for label, panel in panels.items()}
    classes.update({label: "missing" for label in missing})
    not_read = "not read (missing panel)"
    answers = {
        "a": not_read if "missing" in (classes["filter 2.5 Hz"], classes["filter 1.0 Hz"])
        else answer_a(classes["filter 2.5 Hz"], classes["filter 1.0 Hz"]),
        "b": not_read if classes["hold from reset"] == "missing" else classes["hold from reset"],
        "c": not_read if classes[NOISE] == "missing" else classes[NOISE],
    }

    print(f"{args.directory}: report only, not a verdict (40 episodes from seed 3042 at 0 degrees, floor truth)")
    print(f"  checkpoint {model_sha}; task {task}; checks {sum(checks.values())}/{len(checks)}")
    print(f"  {'panel':<38}{'class':>6}{'full':>6}{'clean':>6}{'touchdn/s':>11}{'support':>9}{'displ m':>10}{'settle BW':>10}{'yaw deg':>9}")
    for label in missing:
        print(f"  {label:<38}{'missing':>8}")
    for label, panel in panels.items():
        note = "" if panel["n_finite_min"] == panel["n"] else f"  (a median on {panel['n_finite_min']} finite values)"
        print(
            f"  {label:<38}{classes[label]:>6}{panel['full']:>6}{panel['clean']:>6}{panel['touchdown']:>11.4g}"
            f"{panel['support']:>9.4g}{panel['displacement']:>10.4g}{panel['settle_peak']:>10.4g}{panel['yaw']:>9.4g}{note}"
        )
    print("  touchdowns per foot (median, /s; the probe panels only: the certificate CSV has none):")
    for label, panel in panels.items():
        if panel["per_foot"] is not None:
            print(f"    {label:<36} {panel['per_foot']}")
    print(f"  control: action AC rms {control['ac_rms']:.4g}, effective frequency {control['freq']:.4g} Hz")
    for name, grid in (("local certificate", local_grid), ("noise-off certificate", noise_grid)):
        if grid is None:
            continue
        print(
            f"  {name}, six headings: {grid['n_clean_seeds']}/{grid['n_seeds']} seeds clean at every heading "
            f"(LCB95 {grid['clean_seed_lcb']:.4f}); per heading {grid['per_heading_clean']}; task {grid['task_sha256']}"
        )
    print(f"  answers: (a) {answers['a']}   (b) {answers['b']}   (c) {answers['c']}   (the noise-off task is not a verdict)")
    if args.out:
        args.out.write_text(
            json.dumps({"directory": str(args.directory), "checkpoint_sha256": model_sha, "classes": classes,
                        "answers": answers, "panels": panels, "certificate": local_grid, "noise_off": noise_grid},
                       indent=1, allow_nan=True, default=list),
            encoding="utf-8",
        )
    return 0


def combine(args: argparse.Namespace) -> int:
    first, second = (json.loads(path.read_text(encoding="utf-8")) for path in (args.first, args.second))
    if first["checkpoint_sha256"] == second["checkpoint_sha256"]:
        raise SystemExit("the two summaries are one checkpoint")
    print(f"two checkpoints: {first['checkpoint_sha256']} / {second['checkpoint_sha256']}")
    for question in ("a", "b", "c"):
        pair = (first["answers"][question], second["answers"][question])
        if any(answer.startswith("not read") for answer in pair):
            reading = "not read: a panel it needs is missing"
        elif pair[0] != pair[1]:
            reading = "differs between the seeds: no reading about the cause"
        elif pair[0] in READ[question]:
            reading = f"both {pair[0]}: read as 3.2 ({question}) {pair[0]} says"
        else:
            reading = f"both {pair[0]}: reported as found, no reading about the cause"
        print(f"  ({question}) {pair[0]} / {pair[1]}  ->  {reading}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    p_one = sub.add_parser("one")
    p_one.add_argument("directory", type=Path)
    p_one.add_argument("statue", type=Path)
    p_one.add_argument("--out", type=Path)
    p_combine = sub.add_parser("combine")
    p_combine.add_argument("first", type=Path)
    p_combine.add_argument("second", type=Path)
    args = parser.parse_args()
    return one(args) if args.mode == "one" else combine(args)


if __name__ == "__main__":
    raise SystemExit(main())
