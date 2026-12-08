"""Check 4 (S3): ideal flow (all drag/lift coefficients geom_fluid[1:6] = 0, viscosity 0; virtual mass kept).
Published straight stroke, 12 s from rest, shipped gains.  Shipped model (velocity-only) vs complete model."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import added_mass_lagged as amA
import trials

OUT_DIR = Path(__file__).resolve().parent / "out"
res = {}
for am in (False, True):
    for dt in (0.004, 0.0005):
        m, ctx = amA.make(0.0, fins="shipped", gains="shipped", added_mass=am, timestep=dt)
        m.geom_fluid[:, 1:6] = 0
        m.opt.viscosity = 0
        met = trials.run(m, ctx, trials.stroke("straight"), 12.0)
        res[f"am{am}_dt{dt}"] = met
        print(
            f"ideal flow, added_mass={am}, dt={dt * 1e3:.1f} ms: forward {met['forward_m']:+.3f} m, vertical {met['vertical_m']:+.3f}, "
            f"yaw {met['yaw_deg']:+.2f}, stable {met['stable']}",
            flush=True,
        )
json.dump(res, open(f"{OUT_DIR}/v4_ideal.json", "w"), indent=1)
