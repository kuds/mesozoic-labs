"""Check 5: 120 s runs at 4 ms (and 1 ms for comparison), S7 fins, scaled gains, complete model.

usage: t5_long.py OUTNAME dt_ms delta action [seconds] [refresh_every]
actions: stroke (published straight stroke, control every step, as the validator)
         A4flip (A4 amplitudes all +1 / all -1, switching every 0.1 s decision, ctrl held per decision)
         A8rand (A8: 8 values uniformly random in {-1,+1} every 0.1 s, seed 0)
         bang   (ctrl = +-(1,-1,1,-1) switching every 0.1 s: full-range command steps)
"""

import json
import sys
import time
from math import cos, pi, sin
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import added_mass_exact as amB
import mujoco
import numpy as np

from examples.nanaimoteuthis_haggarti.strokes import set_fin_controls

OUT_DIR = Path(__file__).resolve().parent / "out"

name, dt_ms, delta, action = sys.argv[1:5]
T = float(sys.argv[5]) if len(sys.argv) > 5 else 120.0
refresh = int(sys.argv[6]) if len(sys.argv) > 6 else 1
dt = float(dt_ms) / 1000
import os  # noqa: E402

m, ctx = amB.make(
    delta=float(delta),
    fins="S7",
    gains="scaled",
    added_mass=os.environ.get("DRY", "0") != "1",
    timestep=dt,
    refresh_every=refresh,
)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
b = m.body("mantle").id
com0 = d.subtree_com[b].copy()
rng = np.random.default_rng(0)
FLAP, FEATHER, AMP, BIAS = 0.76, -0.67, 1.25, 0.3


def ctrl_from(design, a, t):
    ph = 2 * pi * t / 2.0
    S, C = sin(ph), cos(ph)
    c = np.array([AMP * a[0] * FLAP * S, AMP * a[1] * FEATHER * C, AMP * a[2] * FLAP * S, AMP * a[3] * FEATHER * C])
    if design == "A8":
        c[0] += BIAS * a[4]
        c[2] += BIAS * a[5]
        c[1] += BIAS * a[6]
        c[3] += BIAS * a[7]
    return np.clip(c, -1, 1)


steps = int(round(T / dt))
sub = int(round(0.1 / dt))
fin_dofs = [m.jnt_dofadr[m.joint(n).id] for n in ("left_flap", "left_pitch", "right_flap", "right_pitch")]
fin_q = [m.jnt_qposadr[m.joint(n).id] for n in ("left_flap", "left_pitch", "right_flap", "right_pitch")]
arm_dofs = [i for i in range(6, m.nv) if i not in fin_dofs]
mx = dict(fin_qvel=0.0, arm_qvel=0.0, mantle_w=0.0, com_speed=0.0, fin_angle_deg=0.0, tilt_deg=0.0, abs_dz=0.0)
P = 0.0
nsat = 0
nefc_steps = 0
k = 0
t0 = time.time()
sign = 1.0
for i in range(steps):
    if action == "stroke":
        set_fin_controls(m, d, "straight")
    elif i % sub == 0:
        if action == "A4flip":
            d.ctrl[:] = ctrl_from("A4", sign * np.ones(4), d.time)
            sign = -sign
        elif action == "A8rand":
            d.ctrl[:] = ctrl_from("A8", rng.choice([-1.0, 1.0], 8), d.time)
        elif action == "bang":
            d.ctrl[:] = sign * np.array([1.0, -1.0, 1.0, -1.0])
            sign = -sign
    amB.step(m, d, ctx)
    f = d.actuator_force
    P += float(f @ d.actuator_velocity)
    nsat += int((np.abs(f) >= 1800 - 1e-6).any())
    nefc_steps += int(d.nefc > 0)
    if not np.isfinite(d.qvel).all():
        break
    if i % 25 == 24:
        mujoco.mj_forward(m, d)
        mx["fin_qvel"] = max(mx["fin_qvel"], float(np.abs(d.qvel[fin_dofs]).max()))
        mx["arm_qvel"] = max(mx["arm_qvel"], float(np.abs(d.qvel[arm_dofs]).max()))
        mx["mantle_w"] = max(mx["mantle_w"], float(np.linalg.norm(d.qvel[3:6])))
        jc = np.zeros((3, m.nv))
        mujoco.mj_jacSubtreeCom(m, d, jc, b)
        mx["com_speed"] = max(mx["com_speed"], float(np.linalg.norm(jc @ d.qvel)))
        mx["fin_angle_deg"] = max(mx["fin_angle_deg"], float(np.degrees(np.abs(d.qpos[fin_q]).max())))
        R = d.xmat[b].reshape(3, 3)
        mx["tilt_deg"] = max(mx["tilt_deg"], float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))))
        mx["abs_dz"] = max(mx["abs_dz"], float(abs(d.subtree_com[b][2] - com0[2])))
mujoco.mj_forward(m, d)
ok = bool(
    np.isfinite(d.qpos).all()
    and np.isfinite(d.qvel).all()
    and not np.any(d.warning.number)
    and abs(d.time - steps * dt) < 1e-6
)
res = dict(
    name=name,
    dt_ms=float(dt_ms),
    delta=float(delta),
    action=action,
    seconds=T,
    refresh_every=refresh,
    ok=ok,
    warnings=[int(x) for x in d.warning.number],
    time=float(d.time),
    com_disp_m=(d.subtree_com[b] - com0).tolist(),
    mean_power_W=P / max(1, i + 1),
    sat_frac=nsat / max(1, i + 1),
    constraint_step_frac=nefc_steps / max(1, i + 1),
    maxima=mx,
    wall_s=time.time() - t0,
    us_per_step=(time.time() - t0) / max(1, i + 1) * 1e6,
)
print(json.dumps(res))
json.dump(res, open(f"{OUT_DIR}/t5_{name}.json", "w"), indent=1)
