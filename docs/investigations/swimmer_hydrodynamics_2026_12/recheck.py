"""Replay the frozen full-state controller panel with the operational swimmer.

From the repository root, run with PYTHONPATH=. and OPENBLAS_NUM_THREADS=1.
Each process has its own model and reuses only the historical scoring and controller code.
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco

from examples.nanaimoteuthis_haggarti.physics import NET_WEIGHT_FRACTION, AddedMass, load_swimmer

STUDY = Path("docs/investigations/swimmer_hold_2026_12")
sys.path.insert(0, str(STUDY.resolve()))
import harness  # noqa: E402

CONTROLLERS = {"hold": "s_A4_loiter_r_d0.0005", "cruise": "crC_V0.27_d0.0005"}


class Swimmer:
    def __init__(self, dt):
        self.m = load_swimmer()
        self.m.opt.timestep = dt
        self.mm = self.m  # measure dry COM in separate MjData on the same unchanged body masses
        self._step = AddedMass(self.m).step
        self.nsub = round(0.1 / dt)

    def reset(self):
        # The harness allocates new data for each episode. The solver is stateless.
        pass


def replay(case):
    task, seed, dt = case
    controller = str(STUDY / "controllers" / (CONTROLLERS[task] + ".json"))
    harness._P["operational", NET_WEIGHT_FRACTION, dt] = Swimmer(dt)
    row = harness.episode("operational", NET_WEIGHT_FRACTION, controller, seed, T=120 if task == "hold" else 40, dt=dt)
    if not row["full"] or row["warn"]:
        raise RuntimeError(row)
    passed = row["loiter"] if task == "hold" else row["held_0.5"] and 0.95 <= row["speed_ratio_10_T"] <= 1.05
    fields = ("seed", "dt", "worst_dz", "worst_tilt", "drift_max", "speed_10_T", "sat_share", "flip_share", "warn")
    return {"task": task, "passed": passed, **{k: row[k] for k in fields}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    seeds = [*range(9001, 9009), *range(8001, 8007)]
    cases = [(task, seed, dt) for dt in (0.004, 0.001) for task in CONTROLLERS for seed in seeds]
    print(f"MuJoCo {mujoco.__version__}, net weight fraction {NET_WEIGHT_FRACTION}", file=sys.stderr)
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(replay, cases):
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
