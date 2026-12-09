"""Waveforms of the found controllers: python wave.py OUT.json TAG:DELTA [TAG:DELTA ...]
One 120 s episode (fresh start 7001) per controller with the trace kept; prints the stroke-phase-binned mean ctrl
(flap L/R, feather L/R, rad) over t = 20-120 s against the published stroke, the per-decision spread inside each bin,
the share of decisions where an amplitude changes sign, and the path (heading change, path length, net drift)."""

import json
import sys
from math import pi
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mh

M1 = str(Path(__file__).resolve().parents[1] / "controllers")  # m1's s_*.json controllers
out = {}
for spec in sys.argv[2:]:
    tag, dl = spec.split(":")
    dl = float(dl)
    path = f"{M1}/s_{tag}_d{dl:g}.json"
    j = json.load(open(path))
    P = mh.plant(dl, j.get("physics", "full"))
    ctl = mh.load_ctl(path, latched=j.get("latched", False))
    r = mh.episode(P, ctl, ("fresh", 7001), T=120.0, keep_trace=True)
    tr = r.pop("trace")
    C = np.array(tr["ctrls"])
    A = np.array(tr["acts"])
    k = np.arange(len(C))
    sel = k >= 200
    b = k % 20
    ph = 2 * pi * np.arange(20) * 0.1 / 2.0
    ref = np.stack([0.76 * np.sin(ph), -0.67 * np.cos(ph), 0.76 * np.sin(ph), -0.67 * np.cos(ph)], 1)
    mean = np.array([C[sel & (b == i)].mean(0) for i in range(20)])
    sd = np.array([C[sel & (b == i)].std(0) for i in range(20)])
    flips = float(np.mean(np.sign(A[1:]) != np.sign(A[:-1])))
    xy = np.array(tr["xy"])
    rec = dict(
        tag=tag,
        delta=dl,
        summary=r,
        bin_mean=mean.round(3).tolist(),
        bin_sd=sd.round(3).tolist(),
        ref=ref.round(3).tolist(),
        sign_flip_share=flips,
        xy_every_5s=xy[::50].round(2).tolist(),
    )
    out[spec] = rec
    print(
        f"== {tag} {dl * 100:.2f}%: held {r['held_0.25']}/{r['held_0.5']}/{r['held_1.0']} dz {r['worst_dz']:.2f} drift {r['drift_max']:.2f} "
        f"heading change {r['heading_change_deg']:.0f} deg, path {r['path_len']:.1f} m, pitch mean {r['pitch_mean']:.1f}, "
        f"amp sign flips {flips:.2f} of decisions, chatter {r['chatter']:.2f}, sat {r['sat_share']:.2f}"
    )
    print("bin  ref_flap  flapL(sd)    flapR(sd)   | ref_feath featherL(sd)  featherR(sd)")
    for i in range(20):
        print(
            f"{i:3d} {ref[i, 0]:7.2f} {mean[i, 0]:6.2f}({sd[i, 0]:.2f}) {mean[i, 2]:6.2f}({sd[i, 2]:.2f}) | {ref[i, 1]:7.2f} "
            f"{mean[i, 1]:6.2f}({sd[i, 1]:.2f}) {mean[i, 3]:6.2f}({sd[i, 3]:.2f})"
        )
    print("xy every 10 s:", xy[::100].round(2).tolist())
json.dump(out, open(sys.argv[1], "w"), indent=1)
