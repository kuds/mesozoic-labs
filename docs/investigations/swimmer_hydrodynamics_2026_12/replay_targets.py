"""Replay the exact fin targets from a recorded hold or cruise at both timesteps with feedback disabled."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from docs.investigations.swimmer_hydrodynamics_2026_12 import recheck
from examples.nanaimoteuthis_haggarti.motion import MotionTrace, save_trace
from examples.nanaimoteuthis_haggarti.motion_plot import plot_motion
from examples.nanaimoteuthis_haggarti.physics import AddedMass, load_swimmer


def replay(source, dt):
    model = load_swimmer()
    model.opt.timestep = dt
    solver = AddedMass(model)
    data = mujoco.MjData(model)
    seed = source["seed"]
    recheck.harness.apply_start(model, data, recheck.harness.start_of(seed))
    motion = MotionTrace(data, source["task"], source["decision_s"], seed=seed)
    if source["joints"] != motion.report["joints"]:
        raise ValueError("Joint order changed")
    # The target in row k+1 drove every physics step of interval k.
    targets = np.asarray([row["target_rad"] for row in source["samples"][1:]])
    if targets.shape != (len(source["actions"]), model.nu) or not np.isfinite(targets).all():
        raise ValueError("Expected four finite joint targets for each action")
    for angles in targets:
        data.ctrl[:] = angles
        for _ in range(motion.nsub):
            solver.step(data)
            motion.after_step(data)
            if motion.invalid:
                raise RuntimeError(motion.failures)

    mean = None
    if source["task"] == "cruise":
        mean = (motion.samples[-1]["forward_m"] - motion.samples[100]["forward_m"]) / 30
    result = recheck.diagnose(
        motion, "saved targets", source["actions"], target_speed=source["target_speed_m_s"], cruise_mean=mean
    )
    result["source_timestep_s"] = source["timestep_s"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = json.loads(args.input.read_text(encoding="utf-8"))
    expected = {"hold": 1201, "cruise": 401}
    if (
        source.get("schema") != "swimmer-motion/v1"
        or source["decision_s"] != 0.1
        or len(source["samples"]) != expected.get(source["task"])
    ):
        parser.error("A complete hold or cruise panel trace is required")
    if any((args.output / name).exists() for name in ("fixed-4ms.json", "fixed-1ms.json", "comparison.png")):
        parser.error("Choose a fresh output directory for this target sequence")
    traces = []
    for dt in recheck.TIMESTEPS:
        result = replay(source, dt)
        save_trace(result, args.output / f"fixed-{round(dt * 1000)}ms.json")
        print(json.dumps({k: result[k] for k in ("task", "seed", "timestep_s", "passed", "failures")}))
        traces.append(result)
    plot_motion(traces, args.output / "comparison.png")


if __name__ == "__main__":
    main()
