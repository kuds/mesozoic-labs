"""Compare short, straight running bursts. Uses the same 100 Hz controller as trials.py."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

if __package__:
    from .trials import CASES, trial
else:
    from trials import CASES, trial

RAMP = 1.28
STRIDES = 7
MODELS = {c.name: c for c in CASES}


def scenarios():
    for name in ("design", "hind_X6"):
        base = MODELS[name]
        for strides in (STRIDES, 10, 15):
            yield "duration", base, strides, RAMP
        for seed in range(201, 211):
            yield "calibration", replace(base, seed=seed, steer=True), STRIDES, RAMP
        # Additional patterns beyond those used in the original tuning.
        for seed in range(301, 311):
            yield "additional", replace(base, seed=seed, steer=True), STRIDES, RAMP
    for name in (
        "half_step",
        "design_pad",
        "low_J",
        "high_J_clean",
        "heavy",
        "smooth",
        "hind_X6_high",
        "hind_X6_fine",
        "hind_X6_heavy",
    ):
        yield "sensitivity", MODELS[name], STRIDES, RAMP
    for ramp in (0.64, 0.8, 0.96, 1.12, 1.36, 1.5):
        yield "ramp", MODELS["design"], STRIDES, ramp


def evaluate(args):
    group, case, cycles, ramp = args
    row = trial(case, "run", cycles=cycles, burst_ramp=ramp)
    return dict(group=group, seed=case.seed, steer=case.steer, requested_strides=cycles, requested_ramp_s=ramp, **row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(evaluate, scenarios()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        cols = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "simulated bursts,", sum(r["fell"] for r in rows), "falls")


if __name__ == "__main__":
    main()
