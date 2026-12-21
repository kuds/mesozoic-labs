"""Replay the fixed fin commands from a recorded hold or cruise at both timesteps with feedback disabled."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from docs.investigations.swimmer_hydrodynamics_2026_12 import recheck
from examples.nanaimoteuthis_haggarti.motion import MotionTrace, save_trace
from examples.nanaimoteuthis_haggarti.motion_plot import plot_motion
from examples.nanaimoteuthis_haggarti.physics import load_swimmer
from examples.shared.hydrodynamics import AddedMass

INTERVALS = {"hold": 1200, "cruise": 400}


def _recorded_targets(source, dt):
    """Use only complete intervals, including those before a fall or physics fault."""
    task = source.get("task")
    if source.get("schema") != "swimmer-motion/v1" or task not in INTERVALS or source.get("decision_s") != 0.1:
        raise ValueError("Expected a hold or cruise trace with 0.1 s decisions")
    if task == "cruise" and not 0 < source["target_speed_m_s"] < np.inf:
        raise ValueError("Expected a positive, finite cruise speed")
    rows = source["samples"]
    count = len(rows) - 1
    if not 1 <= count <= INTERVALS[task]:
        raise ValueError(f"Expected 1 to {INTERVALS[task]} complete {task} intervals")
    if not np.allclose([row["time_s"] for row in rows], np.arange(count + 1) * 0.1, rtol=0, atol=1e-8):
        raise ValueError("Expected consecutive sample times starting at reset")
    # Hold records the attempted action before advancing. A fault part-way through
    # its interval has no closing row, so it provides no target to replay.
    actions = source["actions"]
    if len(actions) != count:
        interrupted = any(
            event["reason"].startswith(("nonfinite_", "physics_"))
            and rows[-1]["time_s"] < event["time_s"] <= (count + 1) * 0.1 + 1e-8
            for event in source["failures"]
        )
        if not interrupted or len(actions) != count + 1 or count == INTERVALS[task]:
            raise ValueError("Expected one action for each complete interval")
    # Row k+1 records the last target applied during interval k.
    targets = np.asarray([row["target_rad"] for row in rows[1:]], dtype=float)
    if targets.shape != (count, 4) or not np.isfinite(targets).all():
        raise ValueError("Expected four finite joint targets for each action")
    nsub = round(source["decision_s"] / dt)
    if "target_timing" not in source:
        # In the original study the last target was held for the whole decision.
        return np.broadcast_to(targets[:, None, :], (count, nsub, 4))
    if source["target_timing"] != "stroke_phase" or task != "hold" or source["timestep_s"] not in recheck.TIMESTEPS:
        raise ValueError("Unknown fin command timing")
    from examples.nanaimoteuthis_haggarti.hold import fin_targets

    original = round(source["decision_s"] / source["timestep_s"])
    for i, recorded in enumerate(targets):
        if not np.allclose(fin_targets(actions[i], i, original)[-1], recorded, rtol=0, atol=1e-12):
            raise ValueError("Recorded fin target disagrees with the action and stroke clock")
    return np.stack([fin_targets(action, i, nsub) for i, action in enumerate(actions[:count])])


def replay(source, dt, *, record_forces=False):
    targets = _recorded_targets(source, dt)
    model = load_swimmer()
    model.opt.timestep = dt
    record_forces = record_forces or "forces" in source
    solver = AddedMass(model, record_forces=record_forces)
    data = mujoco.MjData(model)
    seed = source["seed"]
    recheck.harness.apply_start(model, data, recheck.harness.start_of(seed))
    motion = MotionTrace(data, source["task"], source["decision_s"], seed=seed, record_forces=record_forces)
    if source["joints"] != motion.report["joints"]:
        raise ValueError("Joint order changed")
    if "target_timing" in source:
        motion.report["target_timing"] = source["target_timing"]
    for interval in targets:
        for angles in interval:
            data.ctrl[:] = angles
            solver.step(data)
            motion.after_step(data, solver)
            if motion.invalid:
                break
        if motion.invalid:
            break

    mean = None
    count = len(motion.samples) - 1
    partial = count < INTERVALS[source["task"]]
    if source["task"] == "cruise" and not partial:
        mean = (motion.samples[-1]["forward_m"] - motion.samples[100]["forward_m"]) / 30
    result = recheck.diagnose(
        motion, "saved targets", source["actions"][:count], target_speed=source["target_speed_m_s"], cruise_mean=mean
    )
    if partial:
        result.update(partial=True, replayed_s=motion.samples[-1]["time_s"], passed=False)
    result["source_timestep_s"] = source["timestep_s"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--record-forces", action="store_true", help="Include water forces and actuator work in replays"
    )
    args = parser.parse_args()
    source = json.loads(args.input.read_text(encoding="utf-8"))
    if any((args.output / name).exists() for name in ("fixed-4ms.json", "fixed-1ms.json", "comparison.png")):
        parser.error("Choose a fresh output directory for this target sequence")
    traces = []
    for dt in recheck.TIMESTEPS:
        try:
            result = replay(source, dt, record_forces=args.record_forces)
        except (ValueError, KeyError, TypeError) as error:
            parser.error(f"Invalid replay input: {error}")
        save_trace(result, args.output / f"fixed-{round(dt * 1000)}ms.json")
        keys = ("task", "seed", "timestep_s", "passed", "failures", "partial", "replayed_s")
        print(json.dumps({k: result[k] for k in keys if k in result}))
        traces.append(result)
    plot_motion(traces, args.output / "comparison.png")


if __name__ == "__main__":
    main()
