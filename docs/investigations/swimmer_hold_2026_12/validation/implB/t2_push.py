"""Check 2 (S1/S2): effective whole-animal mass and inertia pushed from rest.

(a) analytic: rigid 6x6 of the whole animal at its CoM in mantle axes (internal joints locked),
    dry vs added, from A(qpos0) = sum of independent ellipsoids;
(b) dynamic: a model with every hinge joint removed (rigid animal, free joint only) built through
    amB.make(spec_edit=...), pushed from rest for one 4 ms step by a 10 N force at the CoM along each
    mantle axis, or a 10 N m torque about each mantle axis; the realised acceleration gives
    F/a and tau/alpha. Also the full articulated model (joints free, servos at ctrl=0).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import added_mass_exact as amB
import mujoco
import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "out"


def lock_all(spec):
    for a in list(spec.actuators):
        spec.delete(a)
    for j in list(spec.joints):
        if j.type != mujoco.mjtJoint.mjJNT_FREE:
            spec.delete(j)


out = {}
m, ctx = amB.make(fins="shipped", gains="shipped")
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
rig = amB.rigid_whole_animal(m, d, ctx)
dry, add = rig["dry"], rig["added"]
names = ["surge", "sway", "heave", "roll", "pitch", "yaw"]
out["analytic_diag"] = {
    n: dict(dry=float(dry[k, k]), added=float(add[k, k]), ratio=float(add[k, k] / dry[k, k]))
    for k, n in enumerate(names)
}
out["analytic_dry_6x6"] = dry.round(3).tolist()
out["analytic_added_6x6"] = add.round(3).tolist()
print("analytic rigid diag (dry, added, added/dry):")
for n, v in out["analytic_diag"].items():
    print(f"  {n:6s} {v['dry']:10.2f} {v['added']:10.2f} {v['ratio']:6.3f}")
print("added 6x6 (lin;rot) at CoM, mantle axes:\n", np.array2string(add, precision=1, suppress_small=True))


def push(m, ctx, kind, k, mag):
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    b = m.body("mantle").id
    R = d.xmat[b].reshape(3, 3).copy()
    com = d.subtree_com[b].copy()
    e = R[:, k]
    f = mag * e if kind == "force" else np.zeros(3)
    t = mag * e if kind == "torque" else np.zeros(3)
    mujoco.mj_applyFT(m, d, f, t, com, b, d.qfrc_applied)
    jc = np.zeros((3, m.nv))
    mujoco.mj_jacSubtreeCom(m, d, jc, b)
    v0 = d.qvel.copy()
    amB.step(m, d, ctx)
    h = m.opt.timestep
    qacc = (d.qvel - v0) / h
    a_com = jc @ qacc  # CoM acceleration (jacobian at the start state)
    # mantle angular acceleration: free-joint rotational dofs are in local (mantle) axes
    fj = m.body_dofadr[b]
    alpha_local = qacc[fj + 3 : fj + 6]
    a_local = R.T @ a_com
    if kind == "force":
        return mag / a_local[k], a_local, alpha_local
    return mag / alpha_local[k], a_local, alpha_local


for label, edit in (("rigid (joints removed)", lock_all), ("articulated (joints free)", None)):
    for am in (False, True):
        mm, cc = amB.make(fins="shipped", gains="shipped", added_mass=am, spec_edit=edit)
        if edit is None and not am:
            pass
        row = {}
        for kind, base in (("force", 0), ("torque", 3)):
            for k in range(3):
                eff, a, al = push(mm, cc, kind, k, 10.0)
                row[names[base + k]] = float(eff)
        out[f"push {label} added_mass={am}"] = row
        print(label, "added_mass", am, {k: round(v, 1) for k, v in row.items()})

# rigid dynamic vs analytic: added = eff(am) - eff(dry); compare to analytic "1/compliance" values
C_dry = np.linalg.inv(dry)
C_tot = np.linalg.inv(dry + add)
pred_push_dry = {names[k]: float(1 / C_dry[k, k]) for k in range(6)}
pred_push_tot = {names[k]: float(1 / C_tot[k, k]) for k in range(6)}
out["analytic_push_effective_dry"] = pred_push_dry
out["analytic_push_effective_complete"] = pred_push_tot
print("analytic push-effective (1/compliance) dry:", {k: round(v, 1) for k, v in pred_push_dry.items()})
print("analytic push-effective complete:", {k: round(v, 1) for k, v in pred_push_tot.items()})
json.dump(out, open(f"{OUT_DIR}/t2_push.json", "w"), indent=1)
