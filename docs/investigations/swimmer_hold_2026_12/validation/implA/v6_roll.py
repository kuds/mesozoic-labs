"""Check 6: neutral stability.  delta = 0.5% on every body, animal held at 10 deg roll (and 10 deg pitch), qvel = 0.
Whole-animal external wrench from the free-joint rows of qfrc_smooth (gravity, gravcomp, the module's couple):
force (world) and torque about the root (mantle origin) and about the dry COM."""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import added_mass_lagged as amA

OUT_DIR = Path(__file__).resolve().parent / "out"


def wrench(m, ctx, d, use_couple=True):
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    d.xfrc_applied[:] = 0
    if use_couple:
        amA.static_xfrc(m, d, ctx, d.xfrc_applied)
    mujoco.mj_forward(m, d)
    f = d.qfrc_smooth[:6].copy()
    F = f[:3]
    R = d.xmat[1].reshape(3, 3)
    tau_root = R @ f[3:]  # world frame, about mantle origin
    c = amA.dry_com(d, ctx)
    tau_com = tau_root - np.cross(c - d.xpos[1], F)
    tau_wet = tau_root - np.cross(d.subtree_com[1] - d.xpos[1], F)
    return F, tau_root, tau_com, tau_wet, c


out = {}
for label, am, cpl in (
    ("today_model_gravcomp_1-delta", False, True),
    ("complete", True, True),
    ("complete_without_couple", True, False),
):
    m, ctx = amA.make(0.005, fins="S7", gains="scaled", added_mass=am)
    for axis, name in (((1, 0, 0), "roll10"), ((0, 1, 0), "pitch10"), ((0, 0, 1), "yaw10")):
        d = mujoco.MjData(m)
        q = np.zeros(4)
        mujoco.mju_axisAngle2Quat(q, np.array(axis, float), np.radians(10))
        d.qpos[3:7] = q
        F, tr, tc, tw, c = wrench(m, ctx, d, cpl)
        out[f"{label}_{name}"] = dict(
            force_N=F.tolist(),
            torque_about_root_Nm=tr.tolist(),
            torque_about_dry_com_Nm=tc.tolist(),
            torque_about_wet_com_Nm=tw.tolist(),
        )
        print(
            f"{label:30s} {name:7s} F {np.round(F, 3)} N  |tau_root| {np.linalg.norm(tr):8.3f}  "
            f"tau_root {np.round(tr, 3)}  |tau_dryCOM| {np.linalg.norm(tc):.2e} N m   |tau_wetCOM| {np.linalg.norm(tw):.3f}"
        )
out["expected_net_weight_N"] = 0.005 * ctx.dry_total * 9.81
print("expected net weight 0.005*M_dry*g =", out["expected_net_weight_N"])
json.dump(out, open(f"{OUT_DIR}/v6_roll.json", "w"), indent=1)
