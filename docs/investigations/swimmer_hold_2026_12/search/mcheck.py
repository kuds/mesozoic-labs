"""Checks on chosen controllers (complete model unless stated).

python mcheck.py wave --ctl X.json --design A8 --delta 0.001 [--T 120 --seed 7001]
    one recorded episode: phase-binned fin targets vs the published stroke, chatter and reshaping measures.
python mcheck.py dt --ctl X.json --design A8 --delta 0.001     120 s on 7001-7008 at 1 ms (100 steps per decision)
python mcheck.py sens --ctl X.json --design A8 --delta 0.001   shipped gains; shipped fins; delta +-0.1 %; hard starts
"""

import argparse
import json
import os
import sys
from math import pi

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mcore as mc  # noqa: E402
import msearch as ms  # noqa: E402

M2 = mc.M2


def wave(a):
    j = json.load(open(a.ctl))
    m, ctx = mc.get_model(a.delta, a.fins, a.gains)
    ep = mc.episode(m, ctx, a.design, j["theta"], a.seed, T=a.T, record=True)
    s = mc.summarize(ep)
    C = ep["ctrls"]
    A = ep["acts"]
    n = len(C)
    k = np.arange(n)
    ph = k % 20
    phase = 2 * pi * k * 0.1 / 2.0
    pub = np.stack([0.76 * np.sin(phase), -0.67 * np.cos(phase)], 1)
    out = dict(ctl=a.ctl, design=a.design, delta=a.delta, seed=a.seed, T=a.T, fins=a.fins, gains=a.gains, summary=s)
    names = ["flap_L", "feather_L", "flap_R", "feather_R"]
    bins = {}
    for c, nm in enumerate(names):
        mean_bin = [float(C[ph == b, c].mean()) for b in range(20)]
        std_bin = [float(C[ph == b, c].std()) for b in range(20)]
        bins[nm] = dict(mean=mean_bin, std_across_strokes=std_bin)
    out["phase_bins"] = bins
    out["published"] = dict(
        flap=[float(0.76 * np.sin(2 * pi * b / 20)) for b in range(20)],
        feather=[float(-0.67 * np.cos(2 * pi * b / 20)) for b in range(20)],
    )
    # first-harmonic fit per channel; residual = reshaping beyond a scaled/shifted sinusoid
    X = np.stack([np.ones(n), np.sin(phase), np.cos(phase)], 1)
    fit = {}
    for c, nm in enumerate(names):
        coef, *_ = np.linalg.lstsq(X, C[:, c], rcond=None)
        res = C[:, c] - X @ coef
        fit[nm] = dict(
            mean=float(coef[0]),
            sin=float(coef[1]),
            cos=float(coef[2]),
            rms=float(np.sqrt(np.mean(C[:, c] ** 2))),
            resid_rms=float(np.sqrt(np.mean(res**2))),
        )
    out["harmonic_fit"] = fit
    dC = np.abs(np.diff(C, axis=0))
    dP = np.abs(np.diff(np.stack([pub[:, 0], pub[:, 1], pub[:, 0], pub[:, 1]], 1), axis=0))
    out["mean_abs_dctrl"] = dC.mean(0).tolist()
    out["mean_abs_dctrl_published"] = dP.mean(0).tolist()
    # sign flips of the action components between consecutive decisions
    sg = np.sign(A)
    out["action_sign_flip_share"] = (np.mean(sg[1:] * sg[:-1] < 0, axis=0)).tolist()
    out["action_mean"] = A.mean(0).tolist()
    out["action_abs_mean"] = np.abs(A).mean(0).tolist()
    out["at_bound_share"] = np.mean(np.abs(A) >= 0.999, axis=0).tolist()
    out["yaw_turned_deg"] = s["yaw_turned_deg"]
    out["drift_every_10s"] = [float(x) for x in ep["drift"][::100]]
    out["dz_every_10s"] = [float(x) for x in ep["dz"][::100]]
    out["tilt_every_10s"] = [float(x) for x in ep["tilt"][::100]]
    with open(f"{M2}/raw/waves.jsonl", "a") as fo:
        fo.write(mc.jdump(out) + "\n")
    print(
        f"{a.ctl} {a.design} d={a.delta} seed {a.seed}: held.5 {s['held_0.5']} dz {s['worst_dz']:.3f} tilt {s['worst_tilt']:.1f} "
        f"drift_max {s['drift_max']:.2f} yaw_turned {s['yaw_turned_deg']:.0f} sat {s['sat_share']:.2f}"
    )
    print("  phase/20        " + " ".join(f"{b:5d}" for b in range(20)))
    for nm in names:
        print(f"  {nm:10s} mean " + " ".join(f"{x:+.2f}" for x in bins[nm]["mean"]) + f"   mean {fit[nm]['mean']:+.3f}")
        print(f"  {nm:10s} std  " + " ".join(f"{x:5.2f}" for x in bins[nm]["std_across_strokes"]))
    print("  published flap  " + " ".join(f"{x:+.2f}" for x in out["published"]["flap"]))
    print("  published feath " + " ".join(f"{x:+.2f}" for x in out["published"]["feather"]))
    print(
        "  harmonic fit (mean, sin, cos, resid_rms): "
        + "; ".join(
            f"{nm} {fit[nm]['mean']:+.2f} {fit[nm]['sin']:+.2f} {fit[nm]['cos']:+.2f} {fit[nm]['resid_rms']:.2f}"
            for nm in names
        )
    )
    print(
        "  mean |dctrl| per decision: "
        + " ".join(f"{x:.3f}" for x in out["mean_abs_dctrl"])
        + "  (published stroke: "
        + " ".join(f"{x:.3f}" for x in out["mean_abs_dctrl_published"])
        + ")"
    )
    print(
        "  action sign-flip share: "
        + " ".join(f"{x:.2f}" for x in out["action_sign_flip_share"])
        + "  at +-1: "
        + " ".join(f"{x:.2f}" for x in out["at_bound_share"])
    )
    print("  action mean: " + " ".join(f"{x:+.2f}" for x in out["action_mean"]))
    print(f"  drift every 10 s: {np.round(out['drift_every_10s'], 2).tolist()}")
    print(f"  dz every 10 s: {np.round(out['dz_every_10s'], 3).tolist()}")


def dt(a):
    j = json.load(open(a.ctl))
    agg, rows = ms.confirm(
        a.design,
        a.delta,
        j["theta"],
        T=a.T,
        timestep=0.001,
        label=f"dt1ms:{os.path.basename(a.ctl)}",
        raw=f"{M2}/raw/dt.jsonl",
        extra=dict(ctl=a.ctl, check="1ms"),
    )
    with open(f"{M2}/raw/checks.jsonl", "a") as fo:
        fo.write(mc.jdump(agg) + "\n")
    print("1ms", mc.jdump({k: v for k, v in agg.items() if k != "seeds"}), flush=True)


def sens(a):
    j = json.load(open(a.ctl))
    variants = [
        ("shipped_gains", dict(gains="shipped")),
        ("shipped_fins", dict(fins="shipped")),
        ("delta_minus_0.1pct", dict(delta=round(a.delta - 0.001, 6))),
        ("delta_plus_0.1pct", dict(delta=a.delta + 0.001)),
        ("hard_starts", dict(seeds=list(range(8001, 8007)))),
    ]
    only = a.only.split(",") if a.only else None
    for name, kw in variants:
        if only and name not in only:
            continue
        delta = kw.get("delta", a.delta)
        agg, rows = ms.confirm(
            a.design,
            delta,
            j["theta"],
            seeds=kw.get("seeds", ms.FRESH),
            T=a.T,
            fins=kw.get("fins", "S7"),
            gains=kw.get("gains", "scaled"),
            label=f"sens:{name}",
            raw=f"{M2}/raw/sens.jsonl",
            extra=dict(ctl=a.ctl, check=name, design_delta=a.delta),
        )
        with open(f"{M2}/raw/checks.jsonl", "a") as fo:
            fo.write(mc.jdump(agg) + "\n")
        print(name, mc.jdump({k: v for k, v in agg.items() if k != "seeds"}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--ctl", required=True)
    ap.add_argument("--design", required=True)
    ap.add_argument("--delta", type=float, required=True)
    ap.add_argument("--T", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=7001)
    ap.add_argument("--fins", default="S7")
    ap.add_argument("--gains", default="scaled")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    {"wave": wave, "dt": dt, "sens": sens}[a.cmd](a)


if __name__ == "__main__":
    main()
