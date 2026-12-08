"""Checks 3, 5 (trial part): validator trials under configurable plant, timestep and integrator.

usage: t3_trials.py OUTNAME fins gains added_mass dt_ms integrator refresh_every [trials...]
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import os

import added_mass_exact as amB
import lib
import mujoco
import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "out"
VARIANT = os.environ.get("VARIANT", "full")
FRESH_BIAS = os.environ.get("FRESH_BIAS", "0") == "1"

name, fins, gains, am, dt_ms, integ, refresh = sys.argv[1:8]
trials = sys.argv[8:] or ["locked", "straight", "left", "right", "fluid_off"]
am = am == "1"
m, ctx = amB.make(
    fins=fins, gains=gains, added_mass=am, timestep=float(dt_ms) / 1000, refresh_every=int(refresh), variant=VARIANT
)
m.opt.integrator = {"implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST, "euler": mujoco.mjtIntegrator.mjINT_EULER}[
    integ
]
ctx.fresh_bias = FRESH_BIAS
res = dict(
    config=dict(
        fresh_bias=FRESH_BIAS,
        fins=fins,
        gains=gains,
        added_mass=am,
        dt_ms=float(dt_ms),
        integrator=integ,
        refresh_every=int(refresh),
        variant=VARIANT,
    )
)
for tr in trials:
    t0 = time.time()
    if tr == "fluid_off":
        mm, cc = amB.make(
            fins=fins,
            gains=gains,
            added_mass=am,
            timestep=float(dt_ms) / 1000,
            refresh_every=int(refresh),
            variant=VARIANT,
        )
        mm.opt.integrator = m.opt.integrator
        mm.opt.density = mm.opt.viscosity = 0
        cc = amB.Ctx(mm, am, int(refresh), VARIANT)  # rebuilt with rho = 0: A = 0
        met, _, _ = lib.run_trial(mm, cc, lib.stroke("straight"), 12.0)
    elif tr == "ideal":  # drag and lift off everywhere, added-mass velocity terms kept
        mm, cc = amB.make(
            fins=fins,
            gains=gains,
            added_mass=am,
            timestep=float(dt_ms) / 1000,
            refresh_every=int(refresh),
            variant=VARIANT,
        )
        mm.opt.integrator = m.opt.integrator
        mm.geom_fluid[:, 1:6] = 0.0
        mm.opt.viscosity = 0.0
        met, trc, _ = lib.run_trial(mm, cc, lib.stroke("straight"), 12.0)
        b = trc.com - trc.com[0]
        met["forward_at_2s_m"] = [float(b[np.searchsorted(trc.time, t - 1e-9), 0]) for t in (2, 4, 6, 8, 10, 12)]
    else:
        ctx.counter = 0
        ctx.A = None
        met, _, _ = lib.run_trial(m, ctx, lib.stroke(tr), 12.0)
    met["wall_s"] = time.time() - t0
    res[tr] = met
    print(
        name,
        tr,
        {
            k: (round(v, 4) if isinstance(v, float) else v)
            for k, v in met.items()
            if k
            in (
                "forward_m",
                "yaw_deg",
                "lateral_m",
                "max_vertical_excursion_m",
                "max_com_displacement_m",
                "power_mean_W",
                "flap_peak_Nm",
                "wall_s",
            )
        },
        flush=True,
    )
json.dump(res, open(f"{OUT_DIR}/t3_{name}.json", "w"), indent=1)
