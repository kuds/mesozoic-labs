"""Check 5 (supplement): 4 ms vs 0.5 ms COM agreement over 12 s of the chattering actions, for the complete model AND
for today's velocity-only model (added_mass=False), so the lag's share of the timestep error is visible.
Also: where the large explicit correction forces occur (fraction coinciding with an active joint limit)."""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import added_mass_lagged as amA
import v5_stability as v5

OUT_DIR = Path(__file__).resolve().parent / "out"

out = []
for case in v5.CASES:
    row = dict(case=case)
    for am in (False, True):
        tr = {}
        for dt in (0.004, 0.0005):
            ctl, _ = v5.CASES[case]
            m, ctx = amA.make(0.005, fins="S7", gains="scaled", added_mass=am, timestep=dt)
            d = mujoco.MjData(m)
            amA.reset(ctx)
            n = round(12.0 / dt)
            stride = round(0.1 / dt)
            com, big, big_lim = [], 0, 0
            for k in range(n):
                ctl(m, d)
                amA.step(m, d, ctx)
                if am and np.abs(ctx.last_xfrc[:, :3]).max() > 3000:
                    big += 1
                    big_lim += bool(d.nefc and np.any(d.efc_type[: d.nefc] == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT))
                if (k + 1) % stride == 0:
                    com.append(amA.dry_com(d, ctx))
            tr[dt] = np.array(com)
            if am and dt == 0.004:
                row["steps_with_corr_over_3kN"] = big
                row["of_which_joint_limit_active"] = big_lim
        dev = float(np.linalg.norm(tr[0.004] - tr[0.0005], axis=1).max())
        span = float(np.linalg.norm(tr[0.0005] - tr[0.0005][0], axis=1).max())
        row[f"am{am}"] = dict(max_dev_m=dev, excursion_m=span)
        print(
            f"{case:24s} added_mass={am!s:5s}: max|COM 4ms - COM 0.5ms| {dev * 1e3:5.1f} mm (excursion {span * 1e3:.0f} mm)",
            flush=True,
        )
    print("   ", {k: v for k, v in row.items() if k.startswith("steps") or k.startswith("of_which")}, flush=True)
    out.append(row)
json.dump(out, open(f"{OUT_DIR}/v5b_chatter_compare.json", "w"), indent=1)
