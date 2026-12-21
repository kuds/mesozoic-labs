"""Replay the frozen full-state controller panel with the operational swimmer.

From the repository root, run with PYTHONPATH=. and OPENBLAS_NUM_THREADS=1.
Each process has its own model and reuses only the historical scoring and controller code.
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import mujoco

from examples.nanaimoteuthis_haggarti.motion import MotionTrace, save_trace
from examples.nanaimoteuthis_haggarti.physics import NET_WEIGHT_FRACTION, load_swimmer
from examples.shared.hydrodynamics import AddedMass

STUDY = Path(__file__).resolve().parents[1] / "swimmer_hold_2026_12"
sys.path.insert(0, str(STUDY))
import harness  # noqa: E402

CONTROLLERS = {"hold": "s_A4_loiter_r_d0.0005", "cruise": "crC_V0.27_d0.0005"}
TIMESTEPS = (0.004, 0.001)


class Swimmer:
    def __init__(self, dt, trace_task=None, seed=None, *, record_forces=False):
        self.m = load_swimmer()
        self.m.opt.timestep = dt
        self.mm = self.m  # measure dry COM in separate MjData on the same unchanged body masses
        solver = AddedMass(self.m, record_forces=record_forces)
        self._step = solver.step
        self.nsub = round(0.1 / dt)
        self.motion = None
        if trace_task:

            def observe(data):
                if self.motion is None:
                    self.motion = MotionTrace(data, trace_task, 0.1, seed=seed, record_forces=record_forces)
                solver.step(data)
                self.motion.after_step(data, solver)

            self._step = observe

    def reset(self):
        # The harness allocates new data for each episode. The solver is stateless.
        self.motion = None


def diagnose(motion, controller, actions, *, target_speed=0.0, cruise_mean=None):
    """Explain the original judge's gates, keeping the full trace after the first crossing."""
    report = motion.report
    task = report["task"]
    report["controller"] = controller
    # A solver reset can leave nonfinite controller inputs after the last valid interval.
    report["actions"] = actions[: len(motion.samples) - 1] if motion.invalid else actions
    report["target_speed_m_s"] = target_speed
    if task == "cruise":
        report["target_heading_deg"] = motion.samples[0]["heading_deg"]
    for sample in motion.samples:
        t = sample["time_s"]
        if abs(sample["vertical_m"]) > 0.5:
            motion.fail("depth", t, vertical_m=sample["vertical_m"])
        if sample["tilt_deg"] > 15:
            motion.fail("tilt", t, tilt_deg=sample["tilt_deg"])
        if task == "hold" and sample["drift_m"] > 5:
            motion.fail("drift", t, drift_m=sample["drift_m"])
    if task == "cruise" and cruise_mean is not None and not motion.invalid:
        # Speed is judged only at 40 s. A slow startup or a single slow stroke isn't a failure.
        error = cruise_mean - target_speed
        report.update(speed_10_40_m_s=cruise_mean, speed_error_m_s=error)
        ratio = cruise_mean / target_speed
        if not 0.95 <= ratio <= 1.05:
            motion.fail("underspeed" if ratio < 0.95 else "overspeed", 40.0, speed_error_m_s=error)
    motion.failures.sort(key=lambda event: event["time_s"])
    report["passed"] = not motion.failures
    return report


def trace_file(directory, task, seed, dt):
    return directory / f"{task}-{seed}-{round(dt * 1000)}ms.json"


def replay(case, trace_dir=None, *, record_forces=False):
    task, seed, dt = case
    controller = str(STUDY / "controllers" / (CONTROLLERS[task] + ".json"))
    swimmer = Swimmer(dt, task if trace_dir else None, seed, record_forces=record_forces)
    harness._P["operational", NET_WEIGHT_FRACTION, dt] = swimmer
    row = harness.episode(
        "operational",
        NET_WEIGHT_FRACTION,
        controller,
        seed,
        T=120 if task == "hold" else 40,
        dt=dt,
        keep=bool(trace_dir),
    )
    if trace_dir:
        report = diagnose(
            swimmer.motion,
            CONTROLLERS[task],
            row["trace"]["acts"],
            target_speed=row.get("cruise_speed", 0.0),
            cruise_mean=row.get("speed_10_T"),
        )
        save_trace(report, trace_file(trace_dir, task, seed, dt))
    if not row["full"] or row["warn"]:
        raise RuntimeError({k: v for k, v in row.items() if k != "trace"})
    passed = row["loiter"] if task == "hold" else row["held_0.5"] and 0.95 <= row["speed_ratio_10_T"] <= 1.05
    fields = ("seed", "dt", "worst_dz", "worst_tilt", "drift_max", "speed_10_T", "sat_share", "flip_share", "warn")
    result = {"task": task, "passed": passed, **{k: row[k] for k in fields}}
    if trace_dir:
        if report["passed"] != passed or len(report["samples"]) != len(report["actions"]) + 1:
            raise RuntimeError(f"Motion trace disagrees with the original judge for {case}")
        result["failures"] = report["failures"]
    return result


def parse_case(value):
    task, _, seed = value.partition(":")
    if task not in CONTROLLERS or not seed.isdecimal():
        raise argparse.ArgumentTypeError("Use hold:SEED or cruise:SEED")
    return task, int(seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--case", type=parse_case, action="append", help="Repeat for specific cases, e.g. hold:9004")
    parser.add_argument("--trace-dir", type=Path, help="Write a decision trace per case and timestep")
    parser.add_argument("--record-forces", action="store_true", help="Include water forces and actuator work in traces")
    parser.add_argument("--plot", action="store_true", help="Plot both timesteps together (requires --trace-dir)")
    args = parser.parse_args()
    if args.plot and not args.trace_dir:
        parser.error("--plot requires --trace-dir")
    if args.record_forces and not args.trace_dir:
        parser.error("--record-forces requires --trace-dir")
    seeds = [*range(9001, 9009), *range(8001, 8007)]
    selected = list(dict.fromkeys(args.case)) if args.case else [(task, seed) for task in CONTROLLERS for seed in seeds]
    cases = [(task, seed, dt) for dt in TIMESTEPS for task, seed in selected]
    print(f"MuJoCo {mujoco.__version__}, net weight fraction {NET_WEIGHT_FRACTION}", file=sys.stderr)
    with ProcessPoolExecutor(args.workers) as pool:
        run = partial(replay, trace_dir=args.trace_dir, record_forces=args.record_forces)
        for row in pool.map(run, cases):
            print(json.dumps(row, allow_nan=False), flush=True)
    if args.plot:
        from examples.nanaimoteuthis_haggarti.motion_plot import plot_motion

        for task, seed in selected:
            traces = [json.loads(trace_file(args.trace_dir, task, seed, dt).read_text()) for dt in TIMESTEPS]
            plot_motion(traces, args.trace_dir / f"{task}-{seed}.png")


if __name__ == "__main__":
    main()
