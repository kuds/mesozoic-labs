"""Reconciliation helpers: build today's model, the proxy, impl A and impl B on the same footing.
Nothing here edits the two implementations; A's make() is fed spec-edited models through a shim of
mujoco.MjModel.from_xml_path (A has no spec_edit argument)."""

import sys
import time  # noqa: F401
from math import cos, pi, sin  # noqa: F401
from pathlib import Path

import mujoco
import numpy as np

HF = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, HF)
import added_mass_exact as amB  # noqa: E402
import added_mass_lagged as amA  # noqa: E402

MODEL_PATH = str(Path(__file__).resolve().parents[5] / "examples" / "nanaimoteuthis_haggarti" / "model.xml")
FLAP_ACT, PITCH_ACT = [0, 2], [1, 3]
AMP_MAX, BIAS_MAX, FLAP, FEATHER = 1.25, 0.3, 0.76, -0.67


def compile_edit(edit):
    spec = mujoco.MjSpec.from_file(MODEL_PATH)
    if edit is not None:
        edit(spec)
    return spec.compile()


class _MjModelShim:
    def __init__(self, model):
        self.model = model

    def from_xml_path(self, p):
        return self.model


class _Shim:
    def __init__(self, model):
        self.MjModel = _MjModelShim(model)

    def __getattr__(self, n):
        return getattr(mujoco, n)


def lock_all(spec):
    """Rigid animal: delete actuators and every non-free joint."""
    for a in list(spec.actuators):
        spec.delete(a)
    for j in list(spec.joints):
        if j.type != mujoco.mjtJoint.mjJNT_FREE:
            spec.delete(j)


def weld_mantle(spec):
    e = spec.add_equality()
    e.type = mujoco.mjtEq.mjEQ_WELD
    e.name1 = "mantle"
    e.objtype = mujoco.mjtObj.mjOBJ_BODY
    e.solref = [0.002, 1.0]


class Plant:
    """impl in {'base', 'proxy', 'A', 'B'}; same delta/fins/gains semantics for all."""

    def __init__(self, impl, delta=0.0, fins="S7", gains="scaled", timestep=None, edit=None):
        self.impl = impl
        if impl == "A":
            if edit is None:
                m, ctx = amA.make(delta, fins, gains, True, timestep=timestep)
            else:
                amA.mujoco = _Shim(compile_edit(edit))
                try:
                    m, ctx = amA.make(delta, fins, gains, True, timestep=timestep)
                finally:
                    amA.mujoco = mujoco
            self.dry_mass, self.dry_ipos = ctx.dry_mass.copy(), ctx.dry_ipos.copy()
            self._step = lambda d: amA.step(m, d, ctx)
        else:
            am = impl == "B"
            m, ctx = amB.make(delta, fins, gains, am, timestep=timestep, spec_edit=edit)
            if impl == "proxy":
                for n in ("left_blade", "right_blade"):
                    m.geom_fluid[m.geom(n).id, 6:12] = 0
            self.dry_mass, self.dry_ipos = m.body_mass.copy(), m.body_ipos.copy()
            if am:
                self._step = lambda d: amB.step(m, d, ctx)
            else:
                self._step = lambda d: mujoco.mj_step(m, d)
        self.m, self.ctx = m, ctx
        self.M = float(self.dry_mass.sum())
        self.root = m.body("mantle").id

    def step(self, d):
        self._step(d)

    def data(self):
        d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, d)
        return d

    def com(self, d):
        pos = d.xpos + np.einsum("nij,nj->ni", d.xmat.reshape(-1, 3, 3), self.dry_ipos)
        return (self.dry_mass[:, None] * pos).sum(0) / self.M


def actions_to_ctrl(design, a, phase):
    a = np.clip(a, -1.0, 1.0)
    S, C = sin(phase), cos(phase)
    ctrl = np.array(
        [
            AMP_MAX * a[0] * FLAP * S,
            AMP_MAX * a[1] * FEATHER * C,
            AMP_MAX * a[2] * FLAP * S,
            AMP_MAX * a[3] * FEATHER * C,
        ]
    )
    if design == "A8":
        ctrl[0] += BIAS_MAX * a[4]
        ctrl[2] += BIAS_MAX * a[5]
        ctrl[1] += BIAS_MAX * a[6]
        ctrl[3] += BIAS_MAX * a[7]
    return np.clip(ctrl, -1.0, 1.0)


def mantle_angles(d, root):
    R = d.xmat[root].reshape(3, 3)
    yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    pitch = np.degrees(np.arcsin(np.clip(R[2, 0], -1, 1)))
    roll = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
    return roll, pitch, yaw
