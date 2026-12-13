"""Exploratory vertical swing trim on top of the archived nominal joint commands."""

import mujoco
import numpy as np


def trim(b, path, mm):
    """Shift each airborne foot up, tapering the offset smoothly to zero at contact.

    Solve both foot translations and rotations using its six leg joints.
    Keep the original balance targets and inverse-dynamics feedforward torque.
    Apply the corresponding changes in position, velocity and acceleration to
    the tracker's reference in memory. Nothing is written to the NPZ files.
    """
    assert b.cond.name in ("nominal", "brisk")
    p, m = b.p, b.p.m
    d = mujoco.MjData(m)
    nz = len(p.joints)
    ids = [np.flatnonzero([j.startswith(prefix) for j in p.joints]) for prefix in ("left_", "right_")]
    assert all(len(i) == 6 for i in ids)
    jac = np.empty((6, m.nv))
    for seg in b.track.segments:
        folder = "refs" if seg.kind == "periodic" else "transitions"
        with np.load(path / folder / (seg.name + ".npz")) as archive:
            q, t = archive["q"], archive["t"]
        n = len(t)
        delta = np.zeros((n, nz))
        for k, (side, u) in enumerate(zip(seg.info["swing"], seg.info["u"], strict=True)):
            if side < 0:
                continue
            a = np.clip(min(u, 1 - u) / 0.30, 0.0, 1.0)
            height = mm * 0.001 * a**3 * (10 + a * (-15 + 6 * a))
            ii, foot = ids[side], p.feet[side]
            d.qpos[:] = q[k]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            mujoco.mj_jacBody(m, d, jac[:3], jac[3:], foot)
            delta[k, ii] = np.linalg.solve(jac[:, p.dofs[ii]], [0, 0, height, 0, 0, 0])
        # Stance joins have zero slope. Keep the original endpoints.
        v = np.gradient(delta, t, axis=0)
        v[[0, -1]] = 0
        seg.S[:n, :nz] += delta
        seg.S[:n, nz : 2 * nz] += v
        seg.S[:n, 3 * nz :] += np.gradient(v, t, axis=0)
