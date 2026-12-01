"""The diagnostic sheet's readings, applied mechanically (runs/trike60-main-stance-diag_STEPS.md, section 3): fixed before any probe is rolled.

Reads, for one checkpoint, the stance_floor_probe.py JSONs and the noise-off certificate's files, and the shared
statue JSON; puts each panel in one of four classes against the bars and against the checkpoint's own control; and
prints one table. The rules are the sheet's 3.1 and live here so that they are applied exactly as written.

  F  falls       fewer than 38 of the 40 episodes reach the 1000-step horizon
  S  stops       at least 38 reach it, and the median touchdown rate is at most 0.25 per foot per second, and the
                 median all-feet support is at least 0.98 (the bars of the two stepping criteria)
  R  reduced     at least 38 reach it, not S, and the median touchdown rate is at most half the control's
  U  unchanged   none of the above

Usage (files are read as data; nothing in them is executed):
  python -I -B stance_probe_summary.py DIR STATUE.json [--out SUMMARY.json]
DIR holds control.json, filter_25hz.json, filter_2p5hz.json, filter_1hz.json, hold_after_settle.json,
hold_after_settle_ramped.json, hold_from_reset.json (stance_floor_probe.py outputs) and noise_off/ (the
stance_gate_report.py --out-dir of the noise-off certificate: stance_heading_panel_selected.csv and
stance_heading_report.json). Nothing printed is a verdict.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

MIN_FULL = 38          # of 40: the certificate's full-horizon rail, 0.95
TOUCHDOWN_BAR = 0.25   # max_touchdown_rate
SUPPORT_BAR = 0.98     # min_all_feet_support
REDUCED = 0.5          # "reduced": the median touchdown rate at most half the control's

PANELS = (
    ("control", "control.json"),
    ("filter 25 Hz (mild)", "filter_25hz.json"),
    ("filter 2.5 Hz", "filter_2p5hz.json"),
    ("filter 1.0 Hz", "filter_1hz.json"),
    ("hold after settle", "hold_after_settle.json"),
    ("hold after settle, ramped", "hold_after_settle_ramped.json"),
    ("hold from reset", "hold_from_reset.json"),
)


def _median(values: list[float]) -> float:
    finite = sorted(v for v in values if math.isfinite(v))
    if not finite:
        return float("nan")
    mid = len(finite) // 2
    return finite[mid] if len(finite) % 2 else 0.5 * (finite[mid - 1] + finite[mid])


def _from_probe(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not data.get("report_only") or data.get("yaw_deg") != 0.0 or data.get("episodes") != 40 or data.get("seed") != 3042:
        raise SystemExit(f"{path}: not a 40-episode report-only probe at 0 degrees from seed 3042")
    rows = data["rows"]
    return {
        "n": len(rows),
        "full": sum(row["length"] >= data["horizon"] for row in rows),
        "clean": sum(bool(row["clean"]) for row in rows),
        "touchdown": _median([row["touchdown_rate"] for row in rows]),
        "support": _median([row["all_feet_support"] for row in rows]),
        "displacement": _median([row["window_displacement_m"] for row in rows]),
        "settle_peak": _median([row["settle_peak_floor_force_bw"] for row in rows]),
        "yaw": _median([row["episode_yaw_change_deg"] for row in rows]),
        "per_foot": data["summary"]["touchdown_rate_per_foot_median"],
        "freq": data["action"]["effective_freq_hz"],
        "ac_rms": data["action"]["ac_rms"],
        "scripted": bool(data.get("scripted_oscillation")),
    }


def _from_certificate(directory: Path) -> tuple[dict, dict]:
    with (directory / "stance_heading_panel_selected.csv").open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if float(row["yaw_deg"]) == 0.0]
    if len(rows) != 40:
        raise SystemExit(f"{directory}: {len(rows)} rows at 0 degrees, not 40")

    def column(name: str) -> list[float]:
        return [float(row[name]) if row[name] not in ("", "nan", "None") else float("nan") for row in rows]

    cell = {
        "n": len(rows),
        "full": sum(row["reached_horizon"] in ("True", "true", "1") for row in rows),
        "clean": sum(row["clean"] in ("True", "true", "1") for row in rows),
        "touchdown": _median(column("touchdown_rate")),
        "support": _median(column("all_feet_support")),
        "displacement": _median(column("window_displacement_m")),
        "settle_peak": _median(column("settle_peak_floor_force_bw")),
        "yaw": _median(column("episode_yaw_change_deg")),
        "per_foot": None,
        "freq": None,
        "ac_rms": None,
    }
    report = json.loads((directory / "stance_heading_report.json").read_text(encoding="utf-8"))
    grid = {
        "task_sha256": report["task_sha256"],
        "gate_sha256": report["gate_sha256"],
        "n_clean_seeds": report["result"]["n_clean_seeds"],
        "n_seeds": report["result"]["n_seeds"],
        "clean_seed_lcb": report["result"]["clean_seed_lcb"],
        "per_heading_clean": {str(h["yaw_deg"]): h["result"]["n_clean"] for h in report["headings"]},
    }
    return cell, grid


def classify(panel: dict, control: dict) -> str:
    if panel["full"] < MIN_FULL:
        return "F"
    if panel["touchdown"] <= TOUCHDOWN_BAR and panel["support"] >= SUPPORT_BAR:
        return "S"
    if panel["touchdown"] <= REDUCED * control["touchdown"]:
        return "R"
    return "U"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("statue", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    panels = {label: _from_probe(args.directory / name) for label, name in PANELS}
    panels["statue (zero action)"] = _from_probe(args.statue)
    noise_cell, noise_grid = _from_certificate(args.directory / "noise_off")
    panels["noise off (certificate, 0 deg cell)"] = noise_cell
    control = panels["control"]
    classes = {label: classify(panel, control) for label, panel in panels.items()}

    print(f"{args.directory}: report only, not a verdict (40 episodes from seed 3042 at 0 degrees, floor truth)")
    if any(panel.get("scripted") for panel in panels.values()):
        print("  NOTE: scripted-oscillation panels (the rehearsal's positive control), not a policy")
    print(f"  {'panel':<38}{'class':>6}{'full':>6}{'clean':>6}{'touchdn/s':>11}{'support':>9}{'displ m':>10}{'settle BW':>10}{'yaw deg':>9}")
    for label, panel in panels.items():
        print(
            f"  {label:<38}{classes[label]:>6}{panel['full']:>6}{panel['clean']:>6}{panel['touchdown']:>11.4g}"
            f"{panel['support']:>9.4g}{panel['displacement']:>10.4g}{panel['settle_peak']:>10.4g}{panel['yaw']:>9.4g}"
        )
    print(
        f"  noise-off certificate, all six headings: {noise_grid['n_clean_seeds']}/{noise_grid['n_seeds']} seeds clean at "
        f"every heading (LCB95 {noise_grid['clean_seed_lcb']:.4f}), per heading {noise_grid['per_heading_clean']}; "
        f"task {noise_grid['task_sha256']}, gate {noise_grid['gate_sha256']} (another task: not a verdict)"
    )
    print(f"  control, touchdowns per foot (median, /s): {control['per_foot']}; action AC rms {control['ac_rms']}, ~{control['freq']} Hz")
    if args.out:
        args.out.write_text(
            json.dumps({"classes": classes, "panels": panels, "noise_off_grid": noise_grid}, indent=1, allow_nan=True),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
