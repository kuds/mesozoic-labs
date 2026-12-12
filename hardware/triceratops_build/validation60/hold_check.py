"""Reproduce the 60 cm neutral hold and its disturbance checks in MuJoCo."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from hardware.triceratops_build.rl.hold import BasicHold, hold_env

from .idle_check import sample, stability

# World axes at the chassis COM. The 100 ms pulse spans five control ticks.
PULSES = ((2, 1, 0), (4, -1, 0), (6, 0, 1), (8, 0, -1))
WIDTH = 0.10


def recovery(states, dt):
    """Worst time after release to remain quiet through the next pulse (or end)."""
    delays = []
    for i, (start, _, _) in enumerate(PULSES):
        stop = round(PULSES[i + 1][0] / dt) if i + 1 < len(PULSES) else len(states)
        after = states[round((start + WIDTH) / dt) : stop]
        if len(after) < round(1.0 / dt):
            return None
        # The final two columns are true linear and angular speed magnitudes.
        origin = states[round(start / dt) - 1, :2]
        offset = np.linalg.norm(after[:, :2] - origin, axis=1)
        moving = np.flatnonzero((after[:, -2] > 0.002) | (after[:, -1] > np.deg2rad(1)) | (offset > 0.0005))
        delays.append((moving[-1] + 1) * dt if moving.size else 0.0)
    return max(delays)


def trial(seed=600, force=0, seconds=30, on_step=None, *, policy=None):
    """Seed 600 uses nominal dynamics. Other seeds include reset and plant variation."""
    if seconds < (10 if force else 1):
        raise ValueError("Use at least 10 seconds for pushes or 1 second for a quiet hold")
    env = hold_env(seconds, randomized=seed != 600, residuals=policy is not None)
    dt = env.physics_dt
    n = round(0.5 / dt)
    history, ready = [], None
    pulses = {round(t / env.dt): (force * x, force * y) for t, x, y in PULSES}
    width = round(WIDTH / env.dt)

    def capture(e):
        rates = e.data.qvel[:6].reshape(2, 3)
        history.append(np.concatenate((sample(e), np.linalg.norm(rates, axis=1))))

    try:
        obs, _ = env.reset(seed=seed)
        touchdowns = 0
        hold = BasicHold(env)
        hold.enter()
        env.substep_hook = capture
        for tick in range(round(seconds / env.dt)):
            if force:
                if tick in pulses:
                    env.data.xfrc_applied[env._chassis, :2] = pulses[tick]
                elif tick - width in pulses:
                    env.data.xfrc_applied[env._chassis, :2] = 0
            action = None
            if policy is not None:
                action = np.asarray(policy(obs), dtype=np.float64)
                if action.shape != (12,) or not np.isfinite(action).all():
                    raise ValueError("Hold policy must return a finite action of shape (12,)")
            obs, _, terminated, truncated, info = hold.step(action)
            if tick >= round(0.5 / env.dt):
                touchdowns += info["touchdowns"]
            if ready is None and hold.settled:
                ready = info["time_s"]
            if on_step is not None:
                on_step(env, info)
            if terminated or truncated:
                break

        states = np.asarray(history)
        row = dict(
            seed=seed,
            mass_kg=env.model.body_mass.sum(),
            delay_ms=env.delay_steps * dt * 1000,
            push_N=force,
            seconds=info["time_s"],
            termination=info["termination"] or ("complete" if truncated else "short"),
            first_quiet_s=ready,
            quiet_end=hold.settled,
            startup_peak_foot_N=states[:n, 3:7].max(),
            peak_drive_ratio=np.max(np.abs(states[:, 7:19]) / env.model.actuator_forcerange[env._leg_act, 1]),
            recovery_s=recovery(states, dt) if force else None,
        )
        row.update(stability(env, states[:, :-2]))
        if policy is not None:
            row["touchdowns"] = touchdowns
        if "min_feet" in row:
            row["min_feet"] = int(row["min_feet"])
        row["passed"] = bool(
            row["termination"] == "complete"
            and ready is not None
            and ready <= 1.0
            and hold.settled
            and row.get("min_feet") == 4
            and row["tilt_deg"] < 2
            and row["drift_mm"] < 3
            and row["leg_rms_ratio"] < 1
            and row["peak_drive_ratio"] < 0.999
            and (not force or (row["recovery_s"] is not None and row["recovery_s"] <= 1.0))
        )
        return {k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v for k, v in row.items()}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", action="store_true", help="Repeat with randomized starts and four-way pushes")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if args.suite:
        cases = [(seed, force, 12 if force else 30) for force in (0, 10, 20) for seed in range(600, 621)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(trial, *zip(*cases)))
    else:
        rows = [trial()]
    if args.csv:
        with args.csv.open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
    for row in rows:
        if len(rows) == 1 or not row["passed"]:
            print(row)
    passed = sum(r["passed"] for r in rows)
    print(f"{passed}/{len(rows)} neutral hold trials passed")
    return int(passed != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
