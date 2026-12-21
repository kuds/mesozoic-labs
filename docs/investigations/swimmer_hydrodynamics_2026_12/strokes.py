"""Measure open-loop authority at 0.05% net weight with the study's 0.1 s stroke generator."""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

from examples.nanaimoteuthis_haggarti.physics import load_swimmer
from examples.shared.hydrodynamics import AddedMass

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "swimmer_hold_2026_12"))
from hold_core import STROKE_PERIOD, actions_to_ctrl

STROKES = {
    "rest": [0, 0, 0, 0],
    "slow": [0.5, 0.5, 0.5, 0.5],
    "normal": [0.8, 0.8, 0.8, 0.8],
    "full": [1, 1, 1, 1],
    "reverse": [1, -1, 1, -1],
    "counter": [1, -1, 1, 1],
}


def measure(stroke, dt):
    model = load_swimmer()
    model.opt.timestep = dt
    solve = AddedMass(model)
    data = mujoco.MjData(model)
    mantle = data.body("mantle")
    samples = []
    for tick in range(401):
        mujoco.mj_forward(model, data)
        rotation = mantle.xmat.reshape(3, 3)
        yaw = np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))
        tilt = np.degrees(np.arccos(np.clip(rotation[2, 2], -1, 1)))
        samples.append((*mantle.subtree_com, yaw, tilt))
        if tick == 400:
            break
        phase = 2 * np.pi * (tick * 0.1) / STROKE_PERIOD
        data.ctrl[:] = actions_to_ctrl("A4", np.array(STROKES[stroke]), phase)
        for _ in range(round(0.1 / dt)):
            solve.step(data)
    if data.warning.number.any() or not np.isclose(data.time, 40) or not np.isfinite(samples).all():
        raise RuntimeError((stroke, dt))
    x, _, z, yaw, tilt = np.array(samples).T
    yaw = np.unwrap(yaw, period=360.0)  # counter-stroking crosses the heading wrap
    depth = np.abs(z - z[0])
    bad = np.flatnonzero((depth > 0.5) | (tilt > 15))
    return dict(
        stroke=stroke,
        dt=dt,
        speed_10_40_m_s=(x[-1] - x[100]) / 30,
        yaw_deg_s=(yaw[-1] - yaw[100]) / 30,
        worst_dz=depth.max(),
        worst_tilt=tilt.max(),
        trim_exit_s=float(bad[0] / 10) if bad.size else None,
    )


if __name__ == "__main__":
    for timestep in (0.004, 0.001):
        for name in STROKES:
            print(json.dumps(measure(name, timestep), allow_nan=False), flush=True)
