"""Resumed run (after the 21:44 container restart): cruise cells, 1 ms re-checks, sensitivity of A8 0.05 % in place.

python mcr2.py cells --deltas 0,0.0005,0.001 --tagp crB --gens 8 --deadline <unix>    cruise cells at V = 0.27 (chained)
python mcr2.py evalc --ctl ctl/X.json --timestep 0.001 --label dt1ms:X                 re-evaluate a cruise controller
python mcr2.py sens2                                                                  A8 0.05 % in place: delta +-0.02 %,
                                                                                      hard starts 8001-8006, shipped gains
All physics steps are full_am.step (complete added mass, S7 fins, scaled gains unless stated); decisions every 0.1 s.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mcore as mc  # noqa: E402
import mcruise as mcr  # noqa: E402
import msearch as ms  # noqa: E402

M2 = mc.M2
J = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "controllers")
FRESH = list(range(7001, 7009))


def tracks(agg, lo=0.95, hi=1.05):
    return bool(
        agg.get("all_full")
        and agg["held_0.5"] == 8
        and agg.get("speed_ratio_min", 0) >= lo
        and agg.get("speed_ratio_max", 9) <= hi
    )


def last_cell(label):
    rows = [json.loads(l) for l in open(f"{M2}/raw/cruise_cells.jsonl")]  # noqa: E741
    rows = [r for r in rows if r["label"] == label]
    return rows[-1]


def run_search(tag, delta, V, inits, hold, gens, deadline, pop=8, T=40.0, starts="7101,7102", sigma=0.2):
    ns = argparse.Namespace(
        tag=tag,
        delta=delta,
        V=V,
        init=",".join(p for p in inits if p and os.path.exists(p)),
        hold=hold,
        starts=starts,
        T=T,
        pop=pop,
        gens=gens,
        sigma=sigma,
        deadline=deadline,
    )
    mcr.search(ns)
    return last_cell(tag)


def cells(a):
    deltas = [float(x) for x in a.deltas.split(",")]
    prev = a.first_init.split(",") if a.first_init else []
    for D in deltas:
        if time.time() > a.deadline:
            print(f"deadline: cruise cell delta {D} dropped", flush=True)
            with open(f"{M2}/logs/dropped.txt", "a") as fo:
                fo.write(f"{time.ctime()}: cruise cell {a.tagp} delta {D} V {a.V} dropped (deadline)\n")
            continue
        tag = f"{a.tagp}_V{a.V:g}_d{D:g}"
        hold = a.hold
        inits = [f"{J}/cruise_A8_d0.01.json"] + prev
        agg = run_search(
            tag,
            D,
            a.V,
            inits + (a.extra_init.split(",") if a.extra_init else []),
            hold,
            a.gens,
            a.deadline,
            starts=a.starts,
            sigma=a.sigma,
        )
        print(
            f"CELL {tag}: tracks={tracks(agg)} held.5 {agg['held_0.5']}/8 ratio {agg.get('speed_ratio_min')}-{agg.get('speed_ratio_max')} "
            f"dz {agg['worst_dz']} tilt {agg['worst_tilt']}",
            flush=True,
        )
        prev = [f"{M2}/ctl/{tag}.json"] + [p for p in prev if p != f"{M2}/ctl/{tag}.json"][:1]


def evalc(a):
    j = json.load(open(a.ctl))
    delta = j["delta"] if a.delta is None else a.delta
    V = j["V"]
    m, ctx = mc.get_model(delta, a.fins, a.gains, True, a.timestep)
    rows = []
    for sd in FRESH:
        ep = mc.episode(m, ctx, "A8", j["theta"], sd, T=40.0, cruise_speed=V)
        s = mc.summarize(ep)
        s.update(
            label=a.label, delta=delta, V=V, seed=sd, ctl=a.ctl, timestep=m.opt.timestep, fins=a.fins, gains=a.gains
        )
        rows.append(s)
        with open(f"{M2}/raw/cruise_eval.jsonl", "a") as fo:
            fo.write(mc.jdump(s) + "\n")
    agg = mc.aggregate(rows)
    agg.update(
        label=a.label,
        delta=delta,
        V=V,
        T=40.0,
        ctl=a.ctl,
        timestep=m.opt.timestep,
        fins=a.fins,
        gains=a.gains,
        sat_share_mean=float(np.mean([r["sat_share"] for r in rows])),
    )
    with open(f"{M2}/raw/cruise_cells.jsonl", "a") as fo:
        fo.write(mc.jdump(agg) + "\n")
    print(
        f"EVALC {a.label}: tracks={tracks(agg)} held.5 {agg['held_0.5']}/8 ratio {agg.get('speed_ratio_min', float('nan')):.3f}-"
        f"{agg.get('speed_ratio_max', float('nan')):.3f} dz {agg.get('worst_dz_seen', agg['worst_dz']):.3f} "
        f"tilt {agg.get('worst_tilt_seen', agg['worst_tilt']):.1f} yaw {agg.get('worst_yaw_err', float('nan')):.1f} "
        f"sat max {agg['sat_share']:.2f} mean {agg['sat_share_mean']:.2f}",
        flush=True,
    )


def sens2(a):
    ctl = f"{M2}/ctl/A8_in_d0.0005.json"
    j = json.load(open(ctl))
    variants = [
        ("delta_0.03pct", dict(delta=0.0003)),
        ("delta_0.07pct", dict(delta=0.0007)),
        ("hard_starts", dict(seeds=list(range(8001, 8007)))),
        ("shipped_gains", dict(gains="shipped")),
    ]
    for name, kw in variants:
        delta = kw.get("delta", 0.0005)
        agg, rows = ms.confirm(
            "A8",
            delta,
            j["theta"],
            seeds=kw.get("seeds", FRESH),
            T=120.0,
            gains=kw.get("gains", "scaled"),
            label=f"sens:{name}",
            raw=f"{M2}/raw/sens.jsonl",
            extra=dict(ctl=ctl, check=name, design_delta=0.0005),
        )
        agg["sat_share_mean"] = float(np.mean([r["sat_share"] for r in rows]))
        with open(f"{M2}/raw/checks.jsonl", "a") as fo:
            fo.write(mc.jdump(agg) + "\n")
        print(name, mc.jdump({k: v for k, v in agg.items() if k != "seeds"}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--deltas", default="0")
    ap.add_argument("--tagp", default="crB")
    ap.add_argument("--V", type=float, default=0.27)
    ap.add_argument("--gens", type=int, default=8)
    ap.add_argument("--deadline", type=float, default=1e12)
    ap.add_argument("--first-init", default=None)
    ap.add_argument("--hold", default=None)
    ap.add_argument("--extra-init", default=None)
    ap.add_argument("--starts", default="7101,7102")
    ap.add_argument("--sigma", type=float, default=0.2)
    ap.add_argument("--ctl", default=None)
    ap.add_argument("--delta", type=float, default=None)
    ap.add_argument("--timestep", type=float, default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--fins", default="S7")
    ap.add_argument("--gains", default="scaled")
    a = ap.parse_args()
    {"cells": cells, "evalc": evalc, "sens2": sens2}[a.cmd](a)


if __name__ == "__main__" and sys.argv[1:2] != ["cwave"]:
    main()


def cwave_main():
    """python mcr2.py-cwave: waveform record of a cruise controller (mcheck.wave with cruise_speed = V)."""
    import functools

    import mcheck

    ap = argparse.ArgumentParser()
    ap.add_argument("--ctl", required=True)
    ap.add_argument("--seed", type=int, default=7001)
    ap.add_argument("--T", type=float, default=40.0)
    ap.add_argument("--timestep", type=float, default=None)
    a = ap.parse_args(sys.argv[2:])
    j = json.load(open(a.ctl))
    orig = mc.episode
    mc.episode = functools.partial(orig, cruise_speed=j["V"])
    ns = argparse.Namespace(ctl=a.ctl, design="A8", delta=j["delta"], seed=a.seed, T=a.T, fins="S7", gains="scaled")
    mcheck.wave(ns)
    mc.episode = orig


if __name__ == "__main__" and sys.argv[1:2] == ["cwave"]:
    cwave_main()
