"""Checks for the two added-mass implementations kept in this folder.

Run from the repository root:
    PYTHONPATH=. OMP_NUM_THREADS=1 pytest docs/investigations/swimmer_hold_2026_12/test_added_mass.py

1. added_mass=False is today's model: same qpos, bit for bit, as plain mj_step on model.xml.
2. Push test (validation/reconcile/r1_push.py, 4 ms): settled surge/sway/heave added mass of both
   implementations matches the saved validation/reconcile/out/r1_push.json.
3. Statue (zero action, delta 1 %, 20 s): implementations A and B end at the same depth within 1 mm, B at the
   saved -3.80278 m within 1 mm, and today's model (no added-mass term) more than 2 cm away from B.
4. Welded lift probe (probe.py): implementation B, "flap 1 + flap bias +1" at 4 ms, matches results/probe.json.
"""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "validation" / "reconcile"))
import added_mass_exact  # noqa: E402
import added_mass_lagged  # noqa: E402

from examples.nanaimoteuthis_haggarti.strokes import set_fin_controls  # noqa: E402

MODEL = REPO / "examples" / "nanaimoteuthis_haggarti" / "model.xml"
IMPLS = {"exact": added_mass_exact, "lagged": added_mass_lagged}


@pytest.mark.parametrize("name", sorted(IMPLS))
def test_added_mass_off_is_todays_model(name):
    impl = IMPLS[name]
    m, ctx = impl.make(0.0, "shipped", "shipped", added_mass=False)
    d = mujoco.MjData(m)
    m0 = mujoco.MjModel.from_xml_path(str(MODEL))
    d0 = mujoco.MjData(m0)
    for _ in range(500):  # 2 s at the shipped 4 ms step, straight stroke
        set_fin_controls(m, d, "straight")
        impl.step(m, d, ctx)
        set_fin_controls(m0, d0, "straight")
        mujoco.mj_step(m0, d0)
    assert d.time == d0.time
    assert np.array_equal(d.qpos, d0.qpos)
    assert np.array_equal(d.qvel, d0.qvel)


def _push_added_mass(impl, dt=0.004, T=0.2):
    """validation/reconcile/r1_push.py's run(): settled 6x6 effective inertia at the dry CoM, mantle axes."""
    import rc

    p = rc.Plant(impl, 0.0, "shipped", "shipped", timestep=dt, edit=rc.lock_all)
    b = p.root
    d0 = p.data()
    R0 = d0.xmat[b].reshape(3, 3).copy()
    r_loc = R0.T @ (p.com(d0) - d0.xpos[b])
    n = int(round(T / dt))
    n1 = n // 2
    C = np.zeros((6, 6))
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
            F = R @ W[:3]
            pt = d.xpos[b] + R @ r_loc
            d.xfrc_applied[b, :3] = F
            d.xfrc_applied[b, 3:] = R @ W[3:] + np.cross(pt - d.xipos[b], F)
            p.step(d)
        C[:, k] = (V[n] - V[n1]) / ((n - n1) * dt) / 100.0
    return np.diag(np.linalg.inv(C))


def test_push_added_mass_matches_saved():
    saved = json.load(open(HERE / "validation" / "reconcile" / "out" / "r1_push.json"))
    dry = _push_added_mass("base")
    for impl in ("A", "B"):
        added = _push_added_mass(impl) - dry
        np.testing.assert_allclose(added[:3], saved[f"{impl}_0.004"]["added_settled"][:3], rtol=1e-3)


def test_statue_depth_agrees_between_implementations():
    import harness

    dz = [harness.episode(impl, 0.01, "zero", 9001, T=20.0)["dz_end"] for impl in ("A", "B", "today")]
    assert dz[0] < -0.1  # it sinks at delta 1 %
    assert abs(dz[0] - dz[1]) < 1e-3
    # Pinned to the values measured when the folder was made (A -3.80288 m, B -3.80278 m, today's model
    # -3.83664 m), so that a plant that silently drops the added-mass term fails here.
    assert dz[1] == pytest.approx(-3.80278, abs=1e-3)
    assert abs(dz[2] - dz[1]) > 0.02


def test_welded_lift_probe_matches_saved():
    import probe

    saved = json.load(open(HERE / "results" / "probe.json"))
    ref = next(r for r in saved if r["impl"] == "B" and r["pattern"] == "flap 1 + flap bias +1" and r["dt"] == 0.004)
    r = probe.run("B", "flap 1 + flap bias +1")
    assert r["Fz"] == pytest.approx(ref["Fz"], abs=0.05)
    assert r["Fz"] == pytest.approx(38.6, abs=0.05)
