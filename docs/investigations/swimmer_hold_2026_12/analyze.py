"""Aggregate the judge's episodes by label, fresh (9001-9008) and hard (8001-8006) separately.  -> out/summary.json"""

import collections
import glob
import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
IN_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else _HERE / "results"
OUT_JSON = Path(sys.argv[2]) if len(sys.argv) > 2 else IN_DIR / "summary.json"

rows = []
for f in sorted(glob.glob(str(IN_DIR / "r*.jsonl"))):
    rows += [json.loads(l) for l in open(f) if l.strip()]  # noqa: E741
by = collections.defaultdict(list)
for r in rows:
    by[r["label"]].append(r)


def agg(rs):
    if not rs:
        return None
    a = dict(
        n=len(rs),
        held_025=sum(r["held_0.25"] for r in rs),
        held_05=sum(r["held_0.5"] for r in rs),
        held_10=sum(r["held_1.0"] for r in rs),
        inplace=sum(r["inplace"] for r in rs),
        loiter=sum(r["loiter"] for r in rs),
        worst_dz=max(r["worst_dz"] for r in rs),
        worst_tilt=max(r["worst_tilt"] for r in rs),
        drift_max=max(r["drift_max"] for r in rs),
        drift_min=min(r["drift_max"] for r in rs),
        sat=[min(r["sat_share"] for r in rs), max(r["sat_share"] for r in rs)],
        fmax=max(r["fmax_frac"] for r in rs),
        exits_05=sorted(r["exit_0.5"] for r in rs if r["exit_0.5"] is not None),
        dz_end=[min(r["dz_end"] for r in rs), max(r["dz_end"] for r in rs)],
        path=[min(r["path_len"] for r in rs), max(r["path_len"] for r in rs)],
        nonfinite=sum(not r["ok"] for r in rs),
        warn=sum(r["warn"] for r in rs),
    )
    if any("flip_share" in r for r in rs):
        a["flip_share"] = [min(r.get("flip_share", 0) for r in rs), max(r.get("flip_share", 0) for r in rs)]
        a["mean_abs_a"] = float(np.mean([r.get("mean_abs_a", 0) for r in rs]))
    if any("vz_end_fit" in r for r in rs):
        v = [r["vz_end_fit"] for r in rs if "vz_end_fit" in r]
        a["sink_rate_last20"] = [min(v), max(v)]
    sr = [r["speed_ratio_10_T"] for r in rs if "speed_ratio_10_T" in r]
    if sr:
        a["speed_ratio"] = [min(sr), max(sr)]
        a["track"] = sum(1 for r in rs if r["held_0.5"] and 0.95 <= r.get("speed_ratio_10_T", 0) <= 1.05)
    sp = [r["speed_10_T"] for r in rs if "speed_10_T" in r]
    if sp and "const" in rs[0]["ctl"]:
        a["speed_10_T"] = [min(sp), max(sp)]
    # who failed and why
    a["fails"] = [
        dict(
            seed=r["seed"],
            dz=round(r["worst_dz"], 3),
            tilt=round(r["worst_tilt"], 1),
            drift=round(r["drift_max"], 2),
            exit=r["exit_0.5"],
        )
        for r in rs
        if not r["inplace"]
    ]
    return a


summ = {}
for lab, rs in sorted(by.items()):
    fr = [r for r in rs if 9001 <= r["seed"] <= 9008]
    hd = [r for r in rs if 8001 <= r["seed"] <= 8006]
    summ[lab] = dict(
        impl=rs[0]["impl"],
        delta=rs[0]["delta"],
        dt=rs[0]["dt"],
        T=rs[0]["T"],
        ctl=rs[0]["ctl"].split("/")[-1],
        fresh=agg(fr),
        hard=agg(hd),
    )
json.dump(summ, open(OUT_JSON, "w"), indent=1)


def line(lab, s, k):
    a = s[k]
    if a is None:
        return ""
    x = (
        f"{lab:26s} {k:5s} {s['impl']:6s} d={s['delta'] * 100:.3g}% dt={s['dt'] * 1000:g}ms n={a['n']:2d} "
        f"held.5={a['held_05']:2d} inpl={a['inplace']:2d} loit={a['loiter']:2d} dz={a['worst_dz']:.3f} "
        f"tilt={a['worst_tilt']:.1f} drift={a['drift_min']:.2f}-{a['drift_max']:.2f} sat={a['sat'][0]:.2f}-{a['sat'][1]:.2f}"
    )
    if "speed_ratio" in a:
        x += f" ratio={a['speed_ratio'][0]:.3f}-{a['speed_ratio'][1]:.3f} track={a['track']}"
    if "speed_10_T" in a:
        x += f" speed={a['speed_10_T'][0]:.3f}-{a['speed_10_T'][1]:.3f}"
    if a["exits_05"]:
        x += f" exits={[round(e, 1) for e in a['exits_05']]}"
    if a["nonfinite"]:
        x += f" NONFINITE={a['nonfinite']}"
    return x


for lab, s in summ.items():
    for k in ("fresh", "hard"):
        l = line(lab, s, k)  # noqa: E741
        if l:
            print(l)
