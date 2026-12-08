"""Check 6: neutral stability with delta = 0.5% on every body and a held 10 deg roll (and pitch)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import added_mass_exact as amB
import mujoco
import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "out"

out = {}
for am in (False, True):
    m, ctx = amB.make(delta=0.005, fins="S7", gains="scaled", added_mass=am)
    b = m.body("mantle").id
    net_w = float(sum((1 - m.body_gravcomp[i]) * m.body_mass[i] for i in range(m.nbody))) * 9.81
    for axis, name in ((np.array([1.0, 0, 0]), "roll10"), (np.array([0, 1.0, 0]), "pitch10")):
        d = mujoco.MjData(m)
        q = np.zeros(4)
        mujoco.mju_axisAngle2Quat(q, axis, np.radians(10))
        d.qpos[3:7] = q
        mujoco.mj_forward(m, d)
        F = d.qfrc_gravcomp + d.qfrc_passive * 0 - d.qfrc_bias  # gravity + gravcomp only (v = 0)
        R = d.xmat[b].reshape(3, 3)
        fnet = F[0:3]  # world
        tau_root_local = F[3:6]  # about the mantle origin, mantle axes
        tau_root = R @ tau_root_local
        com = d.subtree_com[b]
        tau_com = tau_root - np.cross(com - d.xpos[b], fnet)
        # independent check: sum of each body's net weight about the CoM
        tc = np.zeros(3)
        for i in range(1, m.nbody):
            w = np.array([0, 0, -(1 - m.body_gravcomp[i]) * m.body_mass[i] * 9.81])
            tc += np.cross(d.xipos[i] - com, w)
        internal = F[6:]
        # dynamic: 10 s from rest, fins commanded to 0
        rolls = []
        for k in range(2500):
            d.ctrl[:] = 0
            amB.step(m, d, ctx)
        mujoco.mj_forward(m, d)
        R1 = d.xmat[b].reshape(3, 3)
        roll1 = np.degrees(np.arctan2(R1[2, 1], R1[2, 2]))
        pitch1 = np.degrees(-np.arcsin(R1[2, 0]))
        key = f"added_mass={am} {name}"
        out[key] = dict(
            net_weight_N=net_w,
            net_force_world_N=fnet.tolist(),
            torque_about_com_Nm=tau_com.tolist(),
            torque_about_com_check_Nm=tc.tolist(),
            torque_about_root_Nm=tau_root.tolist(),
            com_minus_root_m=(com - d.xpos[b]).tolist() if False else None,
            max_internal_joint_torque_Nm=float(np.abs(internal).max()),
            after_10s_roll_deg=float(roll1),
            after_10s_pitch_deg=float(pitch1),
            after_10s_com_dz_m=float(d.subtree_com[b][2]),
        )
        print(
            key,
            "net F",
            np.round(fnet, 3),
            "| tau_com",
            np.round(tau_com, 6),
            "| check",
            np.round(tc, 6),
            "| tau_root",
            np.round(tau_root, 3),
            "| max internal",
            round(float(np.abs(internal).max()), 3),
            f"| after 10 s roll {roll1:.3f} pitch {pitch1:.3f} com z {d.subtree_com[b][2]:.3f}",
        )
json.dump(out, open(f"{OUT_DIR}/t6_neutral.json", "w"), indent=1)
