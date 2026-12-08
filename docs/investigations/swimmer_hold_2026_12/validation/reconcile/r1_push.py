"""S2 push test, my own version: rigid animal (hinges deleted), delta 0, from rest. A constant 100 N force or
100 N m torque at the dry CoM along each mantle axis for 0.2 s. Effective 6x6 inertia at the dry CoM in mantle
axes from the mean acceleration of the dry CoM point and the mantle angular velocity, (a) over 0.1-0.2 s
(settled, what impl A needs) and (b) over the first step only. Added = effective - dry (today's model)."""

import json
import sys  # noqa: F401
from pathlib import Path

import mujoco  # noqa: F401
import numpy as np
import rc

OUT_DIR = Path(__file__).resolve().parent / "out"


def run(impl, dt, T=0.2):
    p = rc.Plant(impl, 0.0, "shipped", "shipped", timestep=dt, edit=rc.lock_all)
    m = p.m  # noqa: F841
    b = p.root
    d0 = p.data()
    R0 = d0.xmat[b].reshape(3, 3).copy()
    com_w = p.com(d0)
    r_loc = R0.T @ (com_w - d0.xpos[b])  # dry CoM in mantle frame
    n = int(round(T / dt))
    n1 = n // 2
    C_set = np.zeros((6, 6))
    C_one = np.zeros((6, 6))
    for k in range(6):
        d = p.data()
        W = np.zeros(6)
        W[k] = 100.0
        V = []
        for s in range(n + 1):
            R = d.xmat[b].reshape(3, 3)
            w_loc = d.qvel[3:6].copy()
            v_pt = d.qvel[0:3] + np.cross(R @ w_loc, R @ r_loc)
            V.append(np.concatenate([R.T @ v_pt, w_loc]))
            if s == n:
                break
            R = d.xmat[b].reshape(3, 3)
            F = R @ W[:3]
            Tq = R @ W[3:]
            pt = d.xpos[b] + R @ r_loc
            d.xfrc_applied[b, :3] = F
            d.xfrc_applied[b, 3:] = Tq + np.cross(pt - d.xipos[b], F)
            p.step(d)
        V = np.array(V)
        C_set[:, k] = (V[n] - V[n1]) / ((n - n1) * dt) / 100.0
        C_one[:, k] = (V[1] - V[0]) / dt / 100.0
    return np.linalg.inv(C_set), np.linalg.inv(C_one)


out = {}
names = ["surge", "sway", "heave", "roll", "pitch", "yaw"]
for dt in (0.004, 0.0005):
    Mb, _ = run("base", dt)
    out[f"dry_{dt}"] = np.diag(Mb).tolist()
    for impl in ("A", "B"):
        Ms, M1 = run(impl, dt)
        add_s = np.diag(Ms) - np.diag(Mb)
        add_1 = np.diag(M1) - np.diag(Mb)
        rel = np.diag(Ms)[3:] / np.diag(Mb)[3:] - 1
        out[f"{impl}_{dt}"] = dict(
            added_settled=add_s.tolist(),
            added_first_step=add_1.tolist(),
            rot_ratio_settled=rel.tolist(),
            full6x6_settled=Ms.tolist(),
        )
        print(f"{impl} dt={dt}: dry diag " + " ".join(f"{x:.1f}" for x in np.diag(Mb)))
        print(
            "   added (0.1-0.2 s): "
            + " ".join(f"{n} {x:+.1f}" for n, x in zip(names, add_s))
            + "  rot ratio "
            + " ".join(f"{x:.3f}" for x in rel),
            flush=True,
        )
        print("   added (first step): " + " ".join(f"{n} {x:+.1f}" for n, x in zip(names, add_1)), flush=True)
        print(f"   off-diag sway-yaw {Ms[1, 5] - Mb[1, 5]:+.1f}  heave-pitch {Ms[2, 4] - Mb[2, 4]:+.1f}", flush=True)
json.dump(out, open(f"{OUT_DIR}/r1_push.json", "w"), indent=1)
