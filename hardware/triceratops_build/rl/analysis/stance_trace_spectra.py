"""Per-actuator spectra of episode_trace_report.py CSVs over the gate window (runs/trike60-main-stance-diag_STEPS.md, question d). Report only.

For each traced episode, actuator and field (command = the policy's action before the robot's own 5.2 Hz filter,
ctrl = the servo target after it, joint_vel, force), prints the window's rms about the mean, the peak frequency and
the share of the AC power in a band (default 15-25 Hz; 25 Hz is the Nyquist frequency at the 50 Hz control rate),
with a Hann window; then the share of the band's command power each leg carries. The CSVs are read as data.

Usage: python -I -B stance_trace_spectra.py TRACE_DIR [--band 15,25] [--out SPECTRA.json]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

FIELDS = ("command", "ctrl", "joint_vel", "force")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("trace_dir")
    p.add_argument("--band", default="15,25")
    p.add_argument("--out")
    a = p.parse_args()
    lo, hi = (float(x) for x in a.band.split(","))
    summary = json.loads((Path(a.trace_dir) / "episode_trace.json").read_text())
    dt = float(summary["control_dt"])
    names = summary["traced_actuators"]
    result: dict = {"control_dt": dt, "band_hz": [lo, hi], "episodes": {}}
    for csv_path in sorted(Path(a.trace_dir).glob("episode_trace_seed*.csv")):
        with csv_path.open() as fh:
            rows = [r for r in csv.DictReader(fh) if r["in_window"] == "1"]
        n = len(rows)
        if n < 16:
            continue
        freqs = np.fft.rfftfreq(n, dt)
        band = (freqs >= lo) & (freqs <= hi)
        per = {}
        for name in names:
            per[name] = {}
            for field in FIELDS:
                col = f"{name}_{field}"
                if col not in rows[0]:
                    continue
                x = np.array([float(r[col]) if r[col] != "" else np.nan for r in rows])
                if not np.isfinite(x).all():
                    continue
                x = x - x.mean()
                power = np.abs(np.fft.rfft(x * np.hanning(n))) ** 2
                total = float(power[1:].sum())
                per[name][field] = {
                    "rms": float(np.sqrt(np.mean(x * x))),
                    "peak_hz": float(freqs[1:][np.argmax(power[1:])]),
                    "band_share": float(power[band].sum() / total) if total > 0 else float("nan"),
                    "band_power": float(power[band].sum()),
                }
        legs = {}
        for leg in ("fl", "fr", "rl", "rr"):
            legs[leg] = float(sum(per[n].get("command", {}).get("band_power", 0.0) for n in names if n.startswith(leg + "_")))
        total_leg = sum(legs.values()) or float("nan")
        result["episodes"][csv_path.stem] = {
            "window_steps": n,
            "per_actuator": per,
            "leg_share_of_band_command_power": {k: v / total_leg for k, v in legs.items()},
        }
        print(f"\n{csv_path.name}: {n} window steps, fs {1 / dt:g} Hz, band {lo:g}-{hi:g} Hz")
        print(f"  {'actuator':<12} {'cmd rms':>8} {'cmd pk':>7} {'cmd band':>8} {'ctrl rms':>9} {'ctrl pk':>7} {'jvel pk':>7} {'force pk':>8}")
        for name in names:
            c, t, v, f = (per[name].get(k, {}) for k in FIELDS)
            print(
                f"  {name:<12} {c.get('rms', np.nan):8.4f} {c.get('peak_hz', np.nan):7.2f} {c.get('band_share', np.nan):8.3f}"
                f" {t.get('rms', np.nan):9.5f} {t.get('peak_hz', np.nan):7.2f} {v.get('peak_hz', np.nan):7.2f} {f.get('peak_hz', np.nan):8.2f}"
            )
        print("  leg share of band command power:", {k: round(v, 3) for k, v in result["episodes"][csv_path.stem]["leg_share_of_band_command_power"].items()})
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
