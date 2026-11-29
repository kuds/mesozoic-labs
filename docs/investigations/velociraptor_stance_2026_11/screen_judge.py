"""The fixed judge of the Velociraptor stance-drift screens (VELOCIRAPTOR_STANCE_DRIFT_2026_11.md §5).

Reads one stance stage directory (``<run>/01_stance``) as the notebook writes it, and optionally the
``stance_gate_report.py`` output directories of its 1M and 2M archives, and prints each pre-registered
readout beside the control's value and the bar, then the arm's verdict for that seed. It reads files only:
``numpy.load(..., allow_pickle=False)`` and the csv module, so a downloaded run directory is safe to point at.

    python docs/investigations/velociraptor_stance_2026_11/screen_judge.py STAGE_DIR \\
        [--report-1m OUT/1M] [--report-2m OUT/2M]

The live readouts (no simulation; all four must hold):

* the critic lean probe: the first update after which the 8-update running mean of
  V(ankle_minus_0.03) - V(statue) (``policy_probe.npz`` ``bank_value_now``) stays above 0 for 25 updates
  (control 139264 / 172032; no T. rex run ever); the arm fails if that happens before 1M;
* ``gate_progress.npz`` ``leg_dc_l_r_mean_hip_pitch_deg`` at the 1M evaluation (control 6.2 / 6.1); fails above 2;
* ``leg_dc_l_r_mean_ankle_deg`` at 1M (control -2.05 / -1.67); fails below -1;
* the median ``com_fore_aft_mean_m`` of the truncated training episodes in [0.5M, 1M) (``train_episodes.csv``;
  control 0.084 / 0.092 m); fails above 0.075.

The offline bars, per archive report given (the policy rows, every heading):

* the lighter metatarsal pad's share of its foot's window load, min(``support_geom_share``[0], [3]) (the geoms
  are r_mtp_pad, r_toe_d3, r_toe_d4, l_mtp_pad, l_toe_d3, l_toe_d4), at least 0.15 on at least 36 of 40 seeds
  (statue least 0.267, the certified s46 handoff 0.169, the control's 1M-11M archives 0.000);
* ``min_support_geom_duty`` >= 0.5 and ``min_support_geom_coverage`` >= 0.8 on 40 of 40 seeds;
* the seeds that end early: none.

The thresholds are the proposed mid-gap values of the investigation, not calibrated bars.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ONE_M = 1_000_000
LEAN_SMOOTH, LEAN_HOLD = 8, 25
HIP_BAR_DEG, ANKLE_BAR_DEG, COM_BAR_M = 2.0, -1.0, 0.075
PAD_BAR, PAD_MIN_SEEDS = 0.15, 36
PAD_INDICES = (0, 3)
#: (task, recipe) digest prefixes as each arm's stage_config.json records them, the critic phase on (§5).
ARMS = {
    ("9bb2c75d", "752fd4bd"): "control (main 02d5551e)",
    ("04770e4f", "752fd4bd"): "arm A",
    ("04770e4f", "08ac74b7"): "arm B",
}


def arm_of(stage: Path) -> str:
    path = stage / "stage_config.json"
    if not path.exists():
        return "unknown (no stage_config.json)"
    record = json.loads(path.read_text(encoding="utf-8"))
    task = record["task_fingerprint"]["task_sha256"].removeprefix("sha256:")[:8]
    recipe = record["run"]["hyperparameters_sha256"].removeprefix("sha256:")[:8]
    return f"{ARMS.get((task, recipe), 'UNKNOWN: not a screen arm')} (task {task}, recipe {recipe})"


def lean_onset(stage: Path) -> tuple[int | None, int]:
    """The onset step (None if never), and the last update step the probe holds."""
    probe = np.load(stage / "policy_probe.npz", allow_pickle=False)
    labels = [str(label) for label in probe["bank_labels"]]
    value, steps = probe["bank_value_now"], probe["update_timesteps"]
    statue = [i for i, label in enumerate(labels) if label == "statue"]
    lean = [i for i, label in enumerate(labels) if label == "ankle_minus_0.03"]
    if not statue or not lean:
        raise SystemExit(f"{stage}/policy_probe.npz has no statue / ankle_minus_0.03 bank rows: {sorted(set(labels))}")
    gap = value[:, lean].mean(axis=1) - value[:, statue].mean(axis=1)
    smooth = np.convolve(gap, np.ones(LEAN_SMOOTH) / LEAN_SMOOTH, mode="valid")
    for i in range(len(smooth) - LEAN_HOLD):
        if (smooth[i : i + LEAN_HOLD] > 0).all():
            return int(steps[i + LEAN_SMOOTH - 1]), int(steps[-1])
    return None, int(steps[-1])


def at_one_million(stage: Path, key: str) -> tuple[float, int] | None:
    """The evaluation nearest 1M (None when no evaluation lies within 50k of it)."""
    progress = np.load(stage / "gate_progress.npz", allow_pickle=False)
    steps = progress["timesteps"]
    index = int(np.argmin(np.abs(steps - ONE_M)))
    if abs(int(steps[index]) - ONE_M) > 50_000:
        return None
    return float(progress[key][index]), int(steps[index])


def com_median(stage: Path) -> tuple[float, int, bool]:
    """The median over truncated episodes in [0.5M, 1M), their count, and whether the ledger reaches 1M."""
    values, last = [], 0.0
    with open(stage / "train_episodes.csv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            step = float(row["timesteps"])
            last = max(last, step)
            if row["cause"] == "truncated" and 500_000 <= step < ONE_M:
                values.append(float(row["com_fore_aft_mean_m"]))
    return (float(np.median(values)) if values else float("nan")), len(values), last >= ONE_M


def _mark(ok: bool | None) -> str:
    return "ok" if ok else ("not reached" if ok is None else "FAIL")


def offline(report: Path) -> dict[str, object]:
    with open(report / "stance_heading_panel_selected.csv", newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["role"] == "policy"]
    seeds: dict[int, list[dict[str, str]]] = {}
    for row in rows:
        seeds.setdefault(int(row["panel_seed"]), []).append(row)
    pad_ok = duty_ok = early = 0
    least_pad = float("inf")
    for cells in seeds.values():
        pads = [min(json.loads(cell["support_geom_share"])[i] for i in PAD_INDICES) for cell in cells]
        least_pad = min(least_pad, *pads)
        pad_ok += min(pads) >= PAD_BAR
        duty_ok += all(
            float(cell["min_support_geom_duty"]) >= 0.5 and float(cell["min_support_geom_coverage"]) >= 0.8
            for cell in cells
        )
        early += any(cell["reached_horizon"] not in ("True", "true", "1") for cell in cells)
    n = len(seeds)
    return {
        "seeds": n,
        "pad_ok": pad_ok,
        "least_pad": least_pad,
        "duty_ok": duty_ok,
        "early": early,
        "pass": n == 40 and pad_ok >= PAD_MIN_SEEDS and duty_ok == n and early == 0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stage", type=Path, help="the run's 01_stance directory")
    parser.add_argument("--report-1m", type=Path, help="stance_gate_report.py --out-dir of the 1M archive")
    parser.add_argument("--report-2m", type=Path, help="stance_gate_report.py --out-dir of the 2M archive")
    args = parser.parse_args(argv)
    verdicts: list[bool | None] = []

    print(f"run trained             {arm_of(args.stage)}")
    onset, last = lean_onset(args.stage)
    ok = False if onset is not None and onset < ONE_M else (None if last < ONE_M else True)
    verdicts.append(ok)
    print(f"critic lean onset        {onset!s:>10}   control 139264 / 172032   fail before 1M      {_mark(ok)}")
    for key, bar, control, worse in (
        ("leg_dc_l_r_mean_hip_pitch_deg", HIP_BAR_DEG, "6.2 / 6.1", lambda v: v > HIP_BAR_DEG),
        ("leg_dc_l_r_mean_ankle_deg", ANKLE_BAR_DEG, "-2.05 / -1.67", lambda v: v < ANKLE_BAR_DEG),
    ):
        got = at_one_million(args.stage, key)
        if got is None:
            verdicts.append(None)
            print(f"{key[11:]:<24} {'-':>10}   control {control:<16} bar {bar:+.1f} at 1M      {_mark(None)}")
            continue
        value, step = got
        ok = not worse(value)
        verdicts.append(ok)
        print(f"{key[11:]:<24} {value:>10.2f}   control {control:<16} bar {bar:+.1f} at {step}   {_mark(ok)}")
    com, n, reached = com_median(args.stage)
    ok = None if not reached else com <= COM_BAR_M
    verdicts.append(ok)
    print(
        f"com fore-aft 0.5-1M      {com:>10.3f}   control 0.084 / 0.092     fail above {COM_BAR_M} (n={n})  {_mark(ok)}"
    )

    for name, report in (("1M", args.report_1m), ("2M", args.report_2m)):
        if report is None:
            verdicts.append(None)
            print(f"offline {name}: not given")
            continue
        got = offline(report)
        verdicts.append(bool(got["pass"]))
        print(
            f"offline {name}: pad >= {PAD_BAR} on {got['pad_ok']}/{got['seeds']} seeds (least {got['least_pad']:.3f}),"
            f" duty+coverage {got['duty_ok']}/{got['seeds']}, early ends {got['early']}"
            f"   {_mark(bool(got['pass']))}"
        )
    if any(v is False for v in verdicts):
        verdict = "FAIL"
    elif any(v is None for v in verdicts):
        verdict = "INCOMPLETE (nothing failed yet)"
    else:
        verdict = "PASS"
    print(f"seed verdict: {verdict}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
