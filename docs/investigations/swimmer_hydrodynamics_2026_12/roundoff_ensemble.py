"""Replay hold starts with the water's added inertia scaled by a few units in the last place.

recheck.py runs each start once per timestep. Here the archived hold controller repeats
one start on the operating solver with the added inertia multiplied by 1 + eps. The
moving-frame bias is unchanged. With |eps| from 1e-15 to 1e-14, the change is about the
size of a difference between BLAS kernels or platforms. A verdict that changes under it
comes from the closed loop's sensitivity to roundoff. A single run cannot separate that
from a real timestep effect.

From the repository root, run with PYTHONPATH=. and OPENBLAS_NUM_THREADS=1, for example

    python docs/investigations/swimmer_hydrodynamics_2026_12/roundoff_ensemble.py --seed 9004 --timestep 0.001 \
        -- 1e-15 -1e-15 1e-14

Put the values of eps last, after --, so that argparse reads -1e-15 as a number.

Each line is one 120 s hold episode judged as in recheck.py: depth within ±0.5 m, tilt
at most 15° and drift at most 5 m throughout. eps=0 is the unperturbed replay in
panel.jsonl. On one core an episode takes about 10 s at 4 ms and 40 s at 1 ms. The
defaults, seeds 9004 and 8006 at both timesteps with six values of eps, run the 24 episodes
of the README's 2026-12-14 table: about 10 CPU minutes, or 4 minutes with --workers 4.

With --open-loop the same perturbation is applied to the 12 s open-loop trials of
examples/nanaimoteuthis_haggarti/validate.py instead, at 4 ms, in about 5 s per value.
Each line gives the largest relative change of a metric from validation.json, among
metrics larger than 1e-6.
"""

import argparse
import json
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager

from docs.investigations.swimmer_hydrodynamics_2026_12 import recheck
from examples.nanaimoteuthis_haggarti.physics import MODEL_PATH
from examples.nanaimoteuthis_haggarti.validate import run_validation
from examples.shared.hydrodynamics import AddedMass

SEEDS = (9004, 8006)
EPSILONS = (0.0, 1e-15, -1e-15, 3e-15, 1e-14, -1e-14)


@contextmanager
def scaled_added_inertia(eps: float) -> Iterator[None]:
    """Multiply the added inertia, but not the bias, by 1 + eps in every AddedMass solver."""
    original = AddedMass._inertia_and_bias

    def scaled(self, data):
        added, bias = original(self, data)
        return added * (1 + eps), bias

    if eps:
        AddedMass._inertia_and_bias = scaled  # type: ignore[method-assign]
    try:
        yield
    finally:
        AddedMass._inertia_and_bias = original  # type: ignore[method-assign]


def hold(case: tuple[int, float, float]) -> str:
    seed, dt, eps = case
    with scaled_added_inertia(eps):
        row = recheck.replay(("hold", seed, dt))
    return (
        f"seed={seed} dt={dt} eps={eps:g} passed={row['passed']} drift_max={row['drift_max']:.3f} "
        f"worst_dz={row['worst_dz']:.3f} worst_tilt={row['worst_tilt']:.2f}"
    )


def open_loop(eps: float) -> str:
    record = json.loads(MODEL_PATH.with_name("validation.json").read_text())["metrics"]
    with scaled_added_inertia(eps):
        metrics = run_validation()["metrics"]
    worst = max(
        abs(value - record[mode][name]) / abs(record[mode][name])
        for mode, row in metrics.items()
        for name, value in row.items()
        if abs(record[mode][name]) > 1e-6
    )
    return f"open-loop eps={eps:g} worst relative metric change = {worst:.3g}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, action="append", help=f"Repeat for several starts (default {SEEDS})")
    parser.add_argument(
        "--timestep", type=float, action="append", choices=recheck.TIMESTEPS, help="Repeat for both (default)"
    )
    parser.add_argument(
        "eps", type=float, nargs="*", default=EPSILONS, help=f"Relative scales after -- (default {EPSILONS})"
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--open-loop", action="store_true", help="Perturb the open-loop validation trials instead")
    args = parser.parse_args()
    if args.open_loop:
        if args.seed or args.timestep:
            parser.error("--open-loop runs the validation trials at 4 ms and takes no seed or timestep")
        run, cases = open_loop, args.eps
    else:
        timesteps = args.timestep or recheck.TIMESTEPS
        run = hold
        cases = [(seed, dt, eps) for seed in args.seed or SEEDS for dt in timesteps for eps in args.eps]
    with ProcessPoolExecutor(args.workers) as pool:
        for line in pool.map(run, cases):
            print(line, flush=True)


if __name__ == "__main__":
    main()
