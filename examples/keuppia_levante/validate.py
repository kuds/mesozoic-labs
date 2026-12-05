"""Exercise the three physical tendon paths and measure the display arm in metres."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import mujoco
import numpy as np

from .build import MODEL_PATH

FrameCallback = Callable[[mujoco.MjModel, mujoco.MjData], None]


def _ramp(t: float, start: float, end: float) -> float:
    return min(1.0, max(0.0, (t - start) / (end - start)))


def tension_command(time: float) -> tuple[float, float, float]:
    """Pull A to curl sideways, then briefly pull the opposite pair for return."""
    curl = 0.32 * _ramp(time, 0.50, 1.75) * (1 - _ramp(time, 2.60, 3.90))
    reopen = 0.15 * _ramp(time, 3.20, 4.00) * (1 - _ramp(time, 4.15, 4.80))
    return curl, reopen, reopen


def run_trial(model: mujoco.MjModel, *, on_frame: FrameCallback | None = None) -> dict:
    data = mujoco.MjData(model)
    dt = model.opt.timestep
    tip = data.site("arm0_tip")
    line = data.tendon("line_A")
    mujoco.mj_forward(model, data)
    neutral_tip = tip.xpos.copy()
    curled_tip = neutral_tip.copy()
    neutral_length = curled_length = float(line.length[0])
    frames_every = round(1 / (25 * dt))
    start = round(0.50 / dt)
    hold = round(2.60 / dt)
    if on_frame:
        on_frame(model, data)
    for step in range(1, round(6.0 / dt) + 1):
        data.ctrl[:] = tension_command(data.time)
        mujoco.mj_step(model, data)
        if step % frames_every == 0 or step in (start, hold):
            mujoco.mj_forward(model, data)
            if step == start:
                neutral_tip = tip.xpos.copy()
                neutral_length = float(line.length[0])
            if step == hold:
                curled_tip = tip.xpos.copy()
                curled_length = float(line.length[0])
            if on_frame and step % frames_every == 0:
                on_frame(model, data)

    curl = float(np.linalg.norm(curled_tip - neutral_tip))
    return_error = float(np.linalg.norm(tip.xpos - neutral_tip))
    shortening = neutral_length - curled_length
    checks = {
        "tip_displacement_above_50_mm": curl > 0.050,
        "shortening_above_0_5_mm": shortening > 0.0005,
        "unloaded_return_within_10_mm": return_error < 0.010,
        "finite_state_without_warnings": bool(np.all(np.isfinite(data.qpos)) and not data.warning.number.any()),
    }
    return {
        "mujoco_version": mujoco.__version__,
        "simulation_seconds": round(data.time, 6),
        "timestep_seconds": float(dt),
        "settled_tip_m": neutral_tip.tolist(),
        "curled_tip_m": curled_tip.tolist(),
        "released_tip_m": tip.xpos.tolist(),
        "tip_displacement_m": curl,
        "tip_return_error_m": return_error,
        "line_A_shortening_m": shortening,
        "checks": checks,
        "passed": all(checks.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="also write the measurement report")
    args = parser.parse_args()
    report = run_trial(mujoco.MjModel.from_xml_path(str(MODEL_PATH)))
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.json:
        args.json.write_text(output, encoding="utf-8")
    print(output, end="")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
