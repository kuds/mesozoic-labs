"""Check 2b (S2, fin): effective fin hinge inertia.  Root free joint held by a large implicit damping (1e8 on its
six dofs), servo gains zero, all other joints free; a 20 N m torque on one fin hinge for 0.1 s from rest.
Drag and lift coefficients are zeroed (virtual mass kept) so drag does not inflate the probe.
Effective inertia = impulse / change of hinge rate (second half of the push, lag settled).
Expected (S2 / Lamb): flap dry 21.6 + armature 2 = 23.6, added 98.0; pitch dry 3.44 + 1 = 4.44, added 10.1."""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import added_mass_lagged as amA

OUT_DIR = Path(__file__).resolve().parent / "out"
out = {}
for am in (False, True):
    for dt in (0.004, 0.0005):
        for jn in ("left_flap", "left_pitch"):
            m, ctx = amA.make(0.0, fins="shipped", gains="shipped", added_mass=am, timestep=dt)
            m.dof_damping[:6] = 1e8
            m.geom_fluid[:, 1:6] = 0
            m.opt.viscosity = 0  # drag and lift off: isolate inertia
            m.actuator_gainprm[:, 0] = 0
            m.actuator_biasprm[:, :3] = 0
            j = m.joint(jn).dofadr[0]
            m.dof_damping[j] = 0  # remove the joint's own damping for a clean inertia probe
            d = mujoco.MjData(m)
            amA.reset(ctx)
            n = round(0.1 / dt)
            tau = 20.0
            for k in range(n):
                if k == n // 2:
                    w_mid, t_mid = d.qvel[j], d.time
                d.qfrc_applied[j] = tau
                amA.step(m, d, ctx)
            I_eff = tau * (d.time - t_mid) / (d.qvel[j] - w_mid)
            I_all = tau * d.time / d.qvel[j]
            out[f"{jn}_am{am}_dt{dt}"] = dict(I_eff_settled=I_eff, I_eff_whole_push=I_all)
            print(
                f"{jn:10s} added_mass={am!s:5s} dt={dt * 1e3:.1f} ms: effective hinge inertia {I_eff:7.2f} kg m^2 (settled), "
                f"{I_all:7.2f} (whole 0.1 s push)",
                flush=True,
            )
json.dump(out, open(f"{OUT_DIR}/v2b_hinge.json", "w"), indent=1)
