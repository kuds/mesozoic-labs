"""Complete added-mass model for the hold measurement phase (chosen in reconcile/: implementation B, frozen copy).

The physics is implB/amB.py, copied unchanged to _amB_frozen.py (sha256 recorded in reconcile/out/r6_timing.json):
(M + A) qacc = f_MuJoCo - c_A, with A = sum_g J_g^T Lambda_g J_g and c_A the velocity-product half of Lamb's
d/dt(nu_g); A is added to MuJoCo's mass matrix after mj_step1 and refactored, -c_A goes into qfrc_applied for that
step only.  Stateless, no real mass, no armature: gravcomp = 1 - delta on every gravity-compensated body, so
d.subtree_com is the animal's (dry) centre of mass and jh.py's metrics and the controllers' features need no change.

API (exactly):
    make(delta, fins="S7", gains="scaled", added_mass=True) -> (m, ctx)
    step(m, d, ctx)                      one physics step, in place of mujoco.mj_step(m, d)
Helpers:
    step_n(m, d, ctx, n)                 n physics steps (for 0.1 s decisions: n = 25)
    new_data(m)                          MjData after mj_forward
Notes: after step(), d.qM / d.M / d.qLD hold M + A until the next mj_step1 or mj_forward; call mj_forward before
reading them.  Rebuild A every step (do not use refresh_every > 1).  Not for RK4.  opt.wind must stay 0.
"""

import sys
from pathlib import Path

import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parent))
import added_mass_exact as _impl  # noqa: E402

SCALED_GAINS = _impl.SCALED_GAINS
S7_FIN_COEFS = _impl.S7_FIN_COEFS


def make(delta, fins="S7", gains="scaled", added_mass=True):
    """delta: weight in water / weight in air (every gravcomp body gets 1 - delta).  fins 'S7'|'shipped'.
    gains 'scaled' (flap kp 26800 kv 1133, pitch kp 5560 kv 262) | 'shipped'.  added_mass=False is today's model."""
    return _impl.make(delta=delta, fins=fins, gains=gains, added_mass=added_mass)


def step(m, d, ctx):
    _impl.step(m, d, ctx)


def step_n(m, d, ctx, n):
    for _ in range(n):
        _impl.step(m, d, ctx)


def new_data(m):
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return d


describe = _impl.describe
