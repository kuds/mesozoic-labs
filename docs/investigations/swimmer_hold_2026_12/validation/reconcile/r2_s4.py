"""S4 trials (12 s, validator modes straight/left/right), shipped fins, delta 0: today's model, impl A, impl B,
shipped and scaled gains, at 4 ms and 0.5 ms."""

import json
from pathlib import Path

import rc
import trial

OUT_DIR = Path(__file__).resolve().parent / "out"
out = {}
for dt in (0.004, 0.0005):
    for gains in ("shipped", "scaled"):
        for impl in ("base", "A", "B"):
            if impl == "base" and gains == "scaled" and dt == 0.0005:
                continue
            for mode in ("straight", "left", "right"):
                p = rc.Plant(impl, 0.0, "shipped", gains, timestep=dt)
                met, _ = trial.run_trial(p, trial.stroke(mode), 12.0)
                key = f"{impl}|{gains}|{dt}|{mode}"
                out[key] = met
                print(
                    f"{key:32s} fwd {met['forward_m']:.4f} yaw {met['yaw_deg']:+.3f} vexc {met['max_vertical_excursion_m']:.4f}"
                    f" P {met['power_W']:.1f} P4 {met['power_last4_W']:.1f} flap {met['flap_peak_Nm']:.0f} ({met['flap_peak_Nm'] / 18:.1f}%)"
                    f" ok {met['ok']} {met['us_per_step']:.0f}us",
                    flush=True,
                )
                json.dump(out, open(f"{OUT_DIR}/r2_s4.json", "w"), indent=1)
