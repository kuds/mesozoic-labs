"""Judge's own welded-body lift probe (checks reconcile/out/r5_probe.out).

Mantle welded to the world (equality weld, solref 0.002 1), S7 fins, scaled gains, delta 0, 4 ms (and 1 ms for B).
Control target per 0.1 s decision, held for the decision (zoh), from A8-style patterns
(amplitude a scales 1.25 x the published stroke term, bias b adds 0.3 b; sin phase for flap, -cos for feather).
Lift = -qfrc_constraint[2] of the free joint (the weld's push on the body, sign flipped), averaged over 4-10 s.
Plants: B (full_am / frozen implB), A (implA), today (MuJoCo as shipped), proxy (today with the fins'
geom_fluid[6:12] = 0).  Lift is also given as a share of the dry weight (2842 kg x 9.81)."""

import json
import sys
from math import pi, sin
from pathlib import Path

import mujoco
import numpy as np

HF = str(Path(__file__).resolve().parent)
sys.path.insert(0, HF)
import added_mass_lagged as amA  # noqa: E402
import full_am  # noqa: E402

MP = str(Path(__file__).resolve().parents[3] / "examples" / "nanaimoteuthis_haggarti" / "model.xml")


def weld(spec):
    e = spec.add_equality()
    e.type = mujoco.mjtEq.mjEQ_WELD
    e.name1 = "mantle"
    e.objtype = mujoco.mjtObj.mjOBJ_BODY
    e.solref = [0.002, 1.0]


class _Shim:  # make amA.make load the welded model
    def __init__(self, model):
        self._m = model
        self.MjModel = type("X", (), {"from_xml_path": staticmethod(lambda p: self._m)})

    def __getattr__(self, n):
        return getattr(mujoco, n)


def build(impl, dt):
    if impl in ("B", "today", "proxy"):
        m, ctx = full_am._impl.make(
            delta=0.0, fins="S7", gains="scaled", added_mass=(impl == "B"), timestep=dt, spec_edit=weld
        )
        if impl == "proxy":
            for n in ("left_blade", "right_blade"):
                m.geom_fluid[m.geom(n).id, 6:12] = 0
        stepf = (lambda d: full_am.step(m, d, ctx)) if impl == "B" else (lambda d: mujoco.mj_step(m, d))
    else:
        spec = mujoco.MjSpec.from_file(MP)
        weld(spec)
        mw = spec.compile()
        amA.mujoco = _Shim(mw)
        try:
            m, ctx = amA.make(0.0, "S7", "scaled", True, timestep=dt)
        finally:
            amA.mujoco = mujoco
        stepf = lambda d: amA.step(m, d, ctx)  # noqa: E731
    assert m.neq >= 1 and m.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
    return m, stepf


# pattern: (flap amplitude, feather amplitude, flap bias, feather bias); amplitude may be "S" (= sin phase)
PATS = {
    "stroke a=0.8": (0.8, 0.8, 0, 0),
    "flap a=+sin(phase)": ("S", 0, 0, 0),
    "flap 0.8 + flap bias +1": (0.8, 0, 1, 0),
    "flap 1 + flap bias +1": (1.0, 0, 1, 0),
    "flap 1 + flap bias +1 + feather bias -1": (1.0, 0, 1, -1),
    "flap 0 + flap bias +1 (static)": (0.0, 0, 1, 0),
}


def run(impl, pat, dt=0.004):
    m, stepf = build(impl, dt)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    fa, pa, fb, pb = PATS[pat]
    nsub = int(round(0.1 / dt))
    F = []
    for k in range(100):
        ph = 2 * pi * (k * 0.1) / 2.0
        S = sin(ph)
        C = np.cos(ph)
        a_f = S if fa == "S" else fa
        c = np.clip([1.25 * a_f * 0.76 * S + 0.3 * fb, 1.25 * pa * -0.67 * C + 0.3 * pb] * 2, -1, 1)
        d.ctrl[:] = c
        for _ in range(nsub):
            stepf(d)
            if d.time > 4.0 + 1e-9:
                F.append(-d.qfrc_constraint[0:3].copy())
    F = np.mean(F, 0)
    W = 2842.0 * 9.81
    return dict(
        impl=impl,
        pattern=pat,
        dt=dt,
        Fx=float(F[0]),
        Fy=float(F[1]),
        Fz=float(F[2]),
        lift_pct_weight=float(100 * F[2] / W),
        finite=bool(np.isfinite(d.qpos).all()),
    )


if __name__ == "__main__":
    out = []
    for impl in ("B", "A", "today", "proxy"):
        for pat in PATS:
            r = run(impl, pat)
            out.append(r)
            print(
                f"{impl:6s} {pat:42s} Fx {r['Fx']:+8.1f}  Fz {r['Fz']:+8.1f} N  ({r['lift_pct_weight']:+.3f}% of weight)",
                flush=True,
            )
    for pat in ("flap 1 + flap bias +1", "flap 0.8 + flap bias +1"):
        r = run("B", pat, dt=0.001)
        out.append(r)
        print(
            f"B 1ms  {pat:42s} Fx {r['Fx']:+8.1f}  Fz {r['Fz']:+8.1f} N  ({r['lift_pct_weight']:+.3f}% of weight)",
            flush=True,
        )
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else HF + "/results/probe.json", "w"), indent=1)
