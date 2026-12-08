"""Identical trials on impl A, impl B (and today's model for scale) at 4 ms, S7 fins, scaled gains, delta 0.5%:
straight stroke 40 s, left-turn stroke 40 s, statue (zero ctrl) 40 s, A8 random +-1 chatter every 0.1 s 40 s
(ctrl held for 25 steps).  Then 120 s stability runs (stroke, A4 sign flip every 0.1 s, A8 random chatter).
Samples every 0.1 s: dry CoM, mantle rotation, hinge angles."""

import json
import sys
import time
from math import pi
from pathlib import Path

import mujoco
import numpy as np
import rc

from examples.nanaimoteuthis_haggarti.strokes import set_fin_controls

OUT_DIR = Path(__file__).resolve().parent / "out"


def episode(p, kind, T, seed=1):
    m = p.m
    d = p.data()
    rng = np.random.default_rng(seed)
    n = int(round(T / 0.1))
    COM = []
    ROT = []
    HNG = []
    ANG = []
    qv = 0.0
    fmax = 0.0
    nlim = 0
    steps = 0
    t0 = time.time()
    for k in range(n + 1):
        mujoco.mj_forward(m, d)
        COM.append(p.com(d))
        ROT.append(d.xmat[p.root].copy())
        HNG.append(d.qpos[7:].copy())
        ANG.append(rc.mantle_angles(d, p.root))
        if k == n:
            break
        phase = 2 * pi * d.time / 2.0
        if kind == "chatter":
            a = rng.choice([-1.0, 1.0], 8)
            d.ctrl[:] = rc.actions_to_ctrl("A8", a, phase)
        elif kind == "a4flip":
            a = np.full(4, 1.0 if k % 2 == 0 else -1.0)
            d.ctrl[:] = rc.actions_to_ctrl("A4", a, phase)
        elif kind == "statue":
            d.ctrl[:] = 0
        for _ in range(25):
            if kind in ("straight", "left"):
                set_fin_controls(m, d, kind)
            p.step(d)
            steps += 1
            qv = max(qv, float(np.abs(d.qvel).max()))
            fmax = max(fmax, float(np.abs(d.actuator_force).max()))
            nlim += int(d.nefc > 0)
        if not np.isfinite(d.qpos).all():
            break
    wall = time.time() - t0
    return dict(
        com=np.array(COM),
        rot=np.array(ROT),
        hinge=np.array(HNG),
        ang=np.array(ANG),
        qvel_peak=qv,
        fmax=fmax,
        lim_share=nlim / max(steps, 1),
        warn=int(d.warning.number.sum()),
        finite=bool(np.isfinite(d.qpos).all()),
        wall=wall,
        us=wall / max(steps, 1) * 1e6,
    )


def rotdiff(R1, R2):
    R1 = R1.reshape(-1, 3, 3)
    R2 = R2.reshape(-1, 3, 3)
    c = (np.einsum("nij,nij->n", R1, R2) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def summary(e):
    c = e["com"] - e["com"][0]
    return dict(
        dx=float(c[-1, 0]),
        dy=float(c[-1, 1]),
        dz=float(c[-1, 2]),
        worst_dz=float(np.abs(c[:, 2]).max()),
        roll_end=float(e["ang"][-1, 0]),
        pitch_end=float(e["ang"][-1, 1]),
        yaw_end=float(e["ang"][-1, 2]),
        qvel_peak=e["qvel_peak"],
        fmax=e["fmax"],
        lim_share=e["lim_share"],
        warn=e["warn"],
        finite=e["finite"],
        wall=e["wall"],
        us=e["us"],
    )


def compare(e1, e2):
    n = min(len(e1["com"]), len(e2["com"]))
    dc = np.linalg.norm(e1["com"][:n] - e2["com"][:n], axis=1)
    dr = rotdiff(e1["rot"][:n], e2["rot"][:n])
    dh = np.abs(e1["hinge"][:n] - e2["hinge"][:n]).max(1)
    disp = np.linalg.norm(e2["com"][:n] - e2["com"][0], axis=1).max()
    return dict(
        max_dcom_m=float(dc.max()),
        t_max_dcom=float(np.argmax(dc) * 0.1),
        max_drot_deg=float(dr.max()),
        max_dhinge_rad=float(dh.max()),
        end_dcom_m=float(dc[-1]),
        ref_max_disp_m=float(disp),
    )


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "compare"
    res = {}
    if which == "compare":
        trials = [("straight", 40.0), ("left", 40.0), ("statue", 40.0), ("chatter", 40.0)]
        for kind, T in trials:
            E = {impl: episode(rc.Plant(impl, 0.005, "S7", "scaled"), kind, T) for impl in ("base", "A", "B")}
            res[kind] = {impl: summary(e) for impl, e in E.items()}
            res[kind]["A_vs_B"] = compare(E["A"], E["B"])
            res[kind]["base_vs_B"] = compare(E["base"], E["B"])
            print(
                kind,
                json.dumps(
                    {
                        k: {kk: round(vv, 5) if isinstance(vv, float) else vv for kk, vv in v.items()}
                        for k, v in res[kind].items()
                    }
                ),
                flush=True,
            )
            np.savez_compressed(
                f"{OUT_DIR}/r4_{kind}.npz", **{f"{i}_{f}": E[i][f] for i in E for f in ("com", "rot", "hinge", "ang")}
            )
        json.dump(res, open(f"{OUT_DIR}/r4_compare.json", "w"), indent=1)
    else:
        for kind in ("straight", "a4flip", "chatter"):
            E = {}
            for impl in ("A", "B", "base"):
                E[impl] = episode(rc.Plant(impl, 0.005, "S7", "scaled"), kind, 120.0)
            res[kind] = {impl: summary(e) for impl, e in E.items()}
            res[kind]["A_vs_B"] = compare(E["A"], E["B"])
            print(
                kind,
                json.dumps(
                    {
                        k: {kk: round(vv, 5) if isinstance(vv, float) else vv for kk, vv in v.items()}
                        for k, v in res[kind].items()
                    }
                ),
                flush=True,
            )
        json.dump(res, open(f"{OUT_DIR}/r3_stab120.json", "w"), indent=1)
