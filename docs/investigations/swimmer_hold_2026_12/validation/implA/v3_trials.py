"""Checks 3 and 5b: the validator's straight/left/right trials (12 s, published stroke, from rest) for a list of
configurations fins:gains:added_mass:dt.  COM = dry-mass COM (the water mass is not part of the animal).
usage: v3_trials.py tag cfg [cfg ...]   cfg like shipped:shipped:1:0.0005"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import added_mass_lagged as amA
import trials

OUT_DIR = Path(__file__).resolve().parent / "out"

tag, cfgs = sys.argv[1], sys.argv[2:]
res = []
for cfg in cfgs:
    fins, gains, am, dt = cfg.split(":")
    for mode in ("straight", "left", "right"):
        m, ctx = amA.make(0.0, fins=fins, gains=gains, added_mass=bool(int(am)), timestep=float(dt))
        t0 = time.time()
        met = trials.run(m, ctx, trials.stroke(mode), 12.0)
        met.update(fins=fins, gains=gains, added_mass=bool(int(am)), dt=float(dt), mode=mode, wall_s=time.time() - t0)
        res.append(met)
        print(
            f"{fins:7s} {gains:7s} am={am} dt={float(dt) * 1e3:.1f}ms {mode:8s} fwd {met['forward_m']:.3f} yaw {met['yaw_deg']:+7.2f} "
            f"lat {met['lateral_m']:+.3f} vert {met['max_vertical_excursion_m']:.3f} P {met['power_mean_W']:6.0f} "
            f"(last4s {met['power_last4s_W']:6.0f}) flapPk {met['flap_peak_Nm']:5.0f} pitchPk {met['pitch_peak_Nm']:4.0f} "
            f"sat {met['flap_sat_frac']:.3f} ok {met['stable']} {met['wall_s']:.0f}s",
            flush=True,
        )
        json.dump(res, open(f"{OUT_DIR}/v3_{tag}.json", "w"), indent=1)
