"""Trial loop shared by the validation scripts (mirrors examples/shared/open_water.sample_swimmer)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from functools import partial

import added_mass_exact as amB
import mujoco
import numpy as np

from examples.nanaimoteuthis_haggarti.strokes import set_fin_controls
from examples.shared.open_water import SwimTrace

FLAP = [0, 2]  # actuator indices: left_flap_target, right_flap_target
PITCH = [1, 3]


def run_trial(m, ctx, control, seconds, sample_hz=25.0, d=None, check_warn=True):
    dt = m.opt.timestep
    steps = round(seconds / dt)
    stride = max(1, round(1 / (dt * sample_hz)))
    body = m.body("mantle").id
    if d is None:
        d = mujoco.MjData(m)
    times, poses, centers, headings = [], [], [], []
    max_contacts = 0
    P = np.zeros(steps)
    flap_peak = 0.0
    pitch_peak = 0.0
    fin_lim = 0  # noqa: F841
    fin_j = [m.joint(n).id for n in ("left_flap", "left_pitch", "right_flap", "right_pitch")]  # noqa: F841
    for step in range(steps + 1):
        if step % stride == 0 or step == steps:
            mujoco.mj_forward(m, d)
            times.append(d.time)
            poses.append(d.qpos.copy())
            centers.append(d.subtree_com[body].copy())
            headings.append(d.xmat[body].reshape(3, 3)[:, 0].copy())
        max_contacts = max(max_contacts, d.ncon)
        if step < steps:
            control(m, d)
            amB.step(m, d, ctx)
            # post-step actuator force is the force used in this step (computed pre-integration)
            P[step] = float(np.dot(d.actuator_force, d.actuator_velocity))
            flap_peak = max(flap_peak, float(np.abs(d.actuator_force[FLAP]).max()))
            pitch_peak = max(pitch_peak, float(np.abs(d.actuator_force[PITCH]).max()))
    ok = (not np.any(d.warning.number)) and np.isclose(d.time, steps * dt) and np.isfinite(poses).all()
    if check_warn and not ok:
        raise RuntimeError("Invalid or unstable swimmer rollout")
    tr = SwimTrace(np.array(times), np.array(poses), np.array(centers), np.array(headings), max_contacts)
    met = tr.metrics()
    last = slice(int(steps * (1 - 2.0 / seconds)), steps) if seconds > 2 else slice(0, steps)
    met.update(
        power_mean_W=float(P.mean()),
        power_mean_last2_W=float(P[last].mean()),
        power_pos_mean_W=float(np.clip(P, 0, None).mean()),
        flap_peak_Nm=flap_peak,
        pitch_peak_Nm=pitch_peak,
        ok=bool(ok),
    )
    return met, tr, d


def stroke(mode):
    return partial(set_fin_controls, mode=mode)
