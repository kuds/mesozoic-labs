"""The compact (sparse) step path equals the dense reference: A, c_A, and one realised step; then trial reruns."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import added_mass_exact as amB
import lib
import mujoco
import numpy as np

from examples.nanaimoteuthis_haggarti.strokes import set_fin_controls

OUT_DIR = Path(__file__).resolve().parent / "out"
m, ctx = amB.make(fins="shipped", gains="shipped")
d = mujoco.MjData(m)
for i in range(1500):
    set_fin_controls(m, d, "left")
    mujoco.mj_step(m, d)
d.qvel[:] += np.random.default_rng(1).standard_normal(m.nv) * 0.3
mujoco.mj_forward(m, d)
A = amB.joint_added_mass(m, d, ctx)
X, Jc = amB._compact_maps(m, d, ctx)
dM, dqM = amB._compact_A(ctx, Jc)
out = {
    "dM_vs_dense": float(np.abs(dM - A[ctx.M_rows, ctx.M_cols]).max()),
    "dqM_vs_dense": float(np.abs(dqM - A[ctx.qM_rows, ctx.qM_cols]).max()),
    "cA_vs_dense": float(np.abs(amB._compact_bias(m, d, ctx, X, Jc) - amB.bias_force(m, d, ctx)).max()),
    "A_max": float(np.abs(A).max()),
}
print(out)
res = {}
for dt in (4.0, 0.5):
    mm, cc = amB.make(fins="shipped", gains="shipped", timestep=dt / 1000)
    old = json.load(open(f"{OUT_DIR}/t3_am_sh_sh_{'4' if dt == 4.0 else '0p5'}.json"))
    for mode in ("straight", "left"):
        met, _, _ = lib.run_trial(mm, cc, lib.stroke(mode), 12.0)
        res[f"{dt} {mode}"] = dict(
            new_forward=met["forward_m"],
            old_forward=old[mode]["forward_m"],
            new_yaw=met["yaw_deg"],
            old_yaw=old[mode]["yaw_deg"],
        )
        print(dt, mode, res[f"{dt} {mode}"], flush=True)
out["trials"] = res
json.dump(out, open(f"{OUT_DIR}/t10_compact_equiv.json", "w"), indent=1)
