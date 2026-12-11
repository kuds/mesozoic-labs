"""Isolated size and speed experiments on the revised 15.5 kg model. Simulation only.

Run from the hardware build with python validation60/size_speed.py --out /tmp/size-speed.csv --jobs 4.
"""

import argparse
import csv
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from math import pi, sqrt
from pathlib import Path
from unittest.mock import patch

import numpy as np

if __package__:
    from . import trials as tr
else:
    import trials as tr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
import build_scaled_trike as scale  # noqa: E402

BASE = tr.model_xml
DESIGN = tr.Case("design")


def scaled_xml(case, gait, cm, mode):
    xml = BASE(case, gait)
    if cm == 60:
        return xml
    root = ET.fromstring(xml)
    s = cm / 60
    scale._scale_geometry(root, s)
    if mode == "ledger":
        # Apply the existing mass rules only to parts in the original ledger.
        # Keep the 2.75 kg of subsequent additions constant for this comparison.
        parts = scale.part_masses(cm / 100)
        for geom in root.iter("geom"):
            name = geom.get("name")
            if name in parts and float(geom.get("mass", 0)) > 0:
                row = parts[name]
                geom.set("mass", str(float(geom.get("mass")) * row["kg"] / row["kg60"]))
    return ET.tostring(root, encoding="unicode")


def scenarios():
    for name in ("brisk", "trot", "fast"):
        for speed in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 1.00):
            yield "speed", 60, name, speed
    for mode in ("fixed_mass", "ledger"):
        for cm in (50, 55, 60, 65, 70, 75, 80):
            for name in ("stand", "brisk", "trot", "run"):
                yield mode, cm, name, None


def evaluate(args):
    mode, cm, name, speed = args
    g = tr.GAITS[name]
    s = cm / 60
    burst = name == "run"
    cycles = {"brisk": 6, "trot": 5, "fast": 6, "run": 7, "stand": 5}[name]
    if mode == "speed":
        profile = replace(g, speed=speed)
    else:
        # Match joint targets at equal phase. Snap stride periods to the 100 Hz clock.
        period = round(g.period * sqrt(s), 2) if name != "stand" else g.period
        profile = replace(g, period=period, speed=g.speed * g.period / period)
    ramp = 4 * profile.period if burst else None
    record = dict(
        study=mode,
        frill_cm=cm,
        gait=name,
        period_s=profile.period,
        command_mps=speed if mode == "speed" else "",
        matched_reference_mps=round(g.speed * s * g.period / profile.period, 5) if mode != "speed" else "",
    )
    peak = np.zeros(12)
    steady = np.zeros(12)
    start = round(1000 * (0.52 + ramp)) if burst else 3000
    end = start + round(1000 * cycles * profile.period)

    def capture(i, m, d):
        vel = np.abs(d.actuator_velocity[:12])
        np.maximum(vel, peak, out=peak)
        if start <= i < end:
            np.maximum(vel, steady, out=steady)

    try:
        for t in np.arange(0, profile.period, 0.01):
            tr.targets(profile, t)
    except ValueError as e:
        if "math domain" not in str(e):
            raise
        return dict(**record, status="outside_IK_reach")
    with patch.object(tr, "model_xml", lambda c, g: scaled_xml(c, g, cm, mode)):
        row = tr.trial(DESIGN, name, profile, cycles=cycles, capture=capture, burst_ramp=ramp)
    if row["fell"]:
        return dict(**record, status="fall", **row)
    flags = []
    for k, limit in [
        ("overtravel_deg", 0),
        ("x4_rpm", 83),
        ("x6_rpm", 107.8),
        ("gear_fraction", 1),
        ("rms_fraction", 1),
        ("body_contact", 0),
        ("self_contact", 0),
    ]:
        if row[k] > limit:
            flags.append(k)
    x4 = ~tr.motors(DESIGN)
    return dict(
        **record,
        status=",".join(flags) or "within_selected_limits",
        peak_x4_joint=tr.LEGS[np.argmax(peak * x4)],
        steady_x4_rpm=round(steady[x4].max() * 30 / pi, 3),
        steady_x6_rpm=round(steady[~x4].max() * 30 / pi, 3),
        **row,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    cli = parser.parse_args()
    rows = []
    with ProcessPoolExecutor(cli.jobs) as pool:
        for row in pool.map(evaluate, scenarios()):
            rows.append(row)
            print(
                row["study"],
                row["frill_cm"],
                row["gait"],
                row["command_mps"],
                row["status"],
                *[
                    round(row.get(k, -1), 3)
                    for k in (
                        "mass_kg",
                        "mps",
                        "x4_rpm",
                        "steady_x4_rpm",
                        "rms_fraction",
                        "gear_fraction",
                        "flights_20ms",
                    )
                ],
                row.get("peak_x4_joint", ""),
                flush=True,
            )
    cli.out.parent.mkdir(exist_ok=True, parents=True)
    with cli.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
