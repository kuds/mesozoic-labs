"""Cruise under the complete model (S7 fins, scaled gains).

python mcruise.py top                       open-loop straight speed, A8 amplitudes a = 1 and 0.8 (= published stroke)
python mcruise.py search --delta 0.003 --V 0.27 --tag cr_d0.003 [--init a.json,b.json] [--hold hold.json]
    study B's cruise.py procedure (cruise layout, CMA-ES, cruise_score) with every step full_am.step, then the
    40 s evaluation on the 8 fresh starts 7001-7008 (0.5 m band, 15 deg tilt, speed ratio from 10 s).
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hold_core as hb  # noqa: E402
import mcore as mc  # noqa: E402
from cma_es import CMA  # noqa: E402

M2 = mc.M2


def const_policy(a):
    a = np.asarray(a, float)
    return lambda feat, phase, k, d: a


def top(args):
    out = open(f"{M2}/raw/cruise_top.jsonl", "a")
    for delta in (0.0,):
        m, ctx = mc.get_model(delta)
        for amp in (1.0, 0.8):
            for sd in [None, 7001, 7002, 7003]:
                ep = mc.episode(m, ctx, "A8", None, sd, T=40.0, policy=const_policy([amp] * 4 + [0] * 4))
                s = mc.summarize(ep)
                al = ep["along"]
                v10 = (al[400] - al[100]) / 30.0
                v_last10 = (al[400] - al[300]) / 10.0
                r = dict(
                    kind="open_loop_top",
                    delta=delta,
                    amp=amp,
                    seed=sd,
                    speed_10_40=float(v10),
                    speed_30_40=float(v_last10),
                    dist_40=float(al[400]),
                    worst_dz=s["worst_dz"],
                    worst_tilt=s["worst_tilt"],
                    yaw_turned=s["yaw_turned_deg"],
                    fmax_frac=s["fmax_frac"],
                    sat_share=s["sat_share"],
                )
                print(mc.jdump(r), flush=True)
                out.write(mc.jdump(r) + "\n")
                out.flush()


def hold_to_cruise(theta_hold, design):
    """As study B's cruise.hold_to_cruise: hold gains + feed-forward amplitude 0.8 on flap and feather."""
    base = mc.BASE[design]
    names_h = hb.param_names(base)
    names_c = hb.param_names(base, cruise=True)
    d = dict(zip(names_h, theta_hold))
    th = np.array([d.get(n, 0.0) for n in names_c])
    th[names_c.index("common.flap.1.1")] += 0.8
    th[names_c.index("common.feather.1.1")] += 0.8
    return th


def ev(design, delta, theta, seeds, T, V, early=True):
    m, ctx = mc.get_model(delta)
    sc, sm = [], []
    for sd in seeds:
        ep = mc.episode(
            m,
            ctx,
            design,
            theta,
            sd,
            T=T,
            cruise_speed=V,
            stop_ez=1.5 if early else None,
            stop_tilt=45.0 if early else None,
        )
        sc.append(mc.cruise_score(ep))
        sm.append(mc.summarize(ep))
    return float(np.mean(sc)), sm


def search(a):
    fh = open(f"{M2}/logs/{a.tag}.log", "a")

    def log(s):
        print(s, flush=True)
        fh.write(s + "\n")
        fh.flush()

    design = "A8"
    seeds = [int(s) for s in a.starts.split(",")]
    inits = []
    for p in (a.init or "").split(","):
        if p:
            j = json.load(open(p))
            th = np.array(j["theta"], float)
            if len(th) != hb.n_params("A8", cruise=True):  # A4 cruise layout -> A8 cruise layout
                th = hb.embed(th, j["design"], "A8", cruise=True)
            inits.append((os.path.basename(p), th))
    if a.hold:
        j = json.load(open(a.hold))
        inits.append(
            (
                "hold2cruise_" + os.path.basename(a.hold),
                hold_to_cruise(mc.embed_any(j["theta"], j["design"], "A8"), "A8"),
            )
        )
    inits.append(("feedforward_only", hold_to_cruise(np.zeros(hb.n_params("A8")), "A8")))
    t0 = time.time()
    cands = []
    for lab, th in inits:
        s, sm = ev(design, a.delta, th, seeds, a.T, a.V)
        cands.append((s, lab, th, sm))
        log(
            f"  init {lab}: score {s:.2f} ratio {[round(x.get('speed_ratio_10_T', float('nan')), 3) for x in sm]} "
            f"dz {max(x.get('worst_dz_seen', x['worst_dz']) for x in sm):.3f} tilt {max(x.get('worst_tilt_seen', x['worst_tilt']) for x in sm):.1f}"
        )
    cands.sort(key=lambda c: -c[0])
    best = (cands[0][0], cands[0][2].copy(), cands[0][3], cands[0][1])
    es = CMA(best[1], a.sigma, popsize=a.pop, seed=7)
    for g in range(a.gens):
        if time.time() > a.deadline:
            log("  deadline: search stopped")
            break
        X = es.ask()
        res = [ev(design, a.delta, x, seeds, a.T, a.V) for x in X]
        f = [-r[0] for r in res]
        es.tell(X, f)
        i = int(np.argmin(f))
        if -f[i] > best[0]:
            best = (-f[i], X[i].copy(), res[i][1], f"gen{g + 1}")
        if (g + 1) % 4 == 0:
            sm_, mm = ev(design, a.delta, es.mean, seeds, a.T, a.V)
            if sm_ > best[0]:
                best = (sm_, es.mean.copy(), mm, f"mean{g + 1}")
        bm = best[2]
        log(
            f"  gen {g + 1:2d} t={time.time() - t0:5.0f}s sigma={es.sigma:.3f} gen_best={-f[i]:7.2f} best={best[0]:7.2f} "
            f"ratio {[round(x.get('speed_ratio_10_T', float('nan')), 3) for x in bm]} dz {max(x.get('worst_dz_seen', x['worst_dz']) for x in bm):.3f} "
            f"tilt {max(x.get('worst_tilt_seen', x['worst_tilt']) for x in bm):.1f}"
        )
        if best[0] > 90:
            log("  stop: good enough")
            break
    out = f"{M2}/ctl/{a.tag}.json"
    j = dict(
        design=design,
        delta=a.delta,
        V=a.V,
        cruise=True,
        theta=best[1].tolist(),
        score=best[0],
        origin=best[3],
        search_starts=seeds,
        T=a.T,
        gens_run=es.g,
        inits=[(c[1], c[0]) for c in cands],
        wall_s=time.time() - t0,
    )
    json.dump(j, open(out, "w"))
    # evaluation: 40 s, 8 fresh starts
    m, ctx = mc.get_model(a.delta)
    rows = []
    for sd in range(7001, 7009):
        ep = mc.episode(m, ctx, design, best[1], sd, T=40.0, cruise_speed=a.V)
        s = mc.summarize(ep)
        s.update(label=a.tag, delta=a.delta, V=a.V, seed=sd, ctl=out)
        rows.append(s)
        with open(f"{M2}/raw/cruise_eval.jsonl", "a") as fo:
            fo.write(mc.jdump(s) + "\n")
    agg = mc.aggregate(rows)
    agg.update(label=a.tag, delta=a.delta, V=a.V, T=40.0, ctl=out)
    with open(f"{M2}/raw/cruise_cells.jsonl", "a") as fo:
        fo.write(mc.jdump(agg) + "\n")
    log(
        f"EVAL {a.tag}: held.5 {agg['held_0.5']}/8 ratio {agg.get('speed_ratio_min', float('nan')):.3f}-{agg.get('speed_ratio_max', float('nan')):.3f} "
        f"dz {agg['worst_dz']:.3f} tilt {agg['worst_tilt']:.1f} yaw {agg.get('worst_yaw_err', float('nan')):.1f} sat {agg['sat_share']:.2f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--delta", type=float, default=0.0)
    ap.add_argument("--V", type=float, default=0.27)
    ap.add_argument("--tag", default="cr")
    ap.add_argument("--init", default=None)
    ap.add_argument("--hold", default=None)
    ap.add_argument("--starts", default="7101,7102")
    ap.add_argument("--T", type=float, default=25.0)
    ap.add_argument("--pop", type=int, default=10)
    ap.add_argument("--gens", type=int, default=10)
    ap.add_argument("--sigma", type=float, default=0.2)
    ap.add_argument("--deadline", type=float, default=1e12)
    a = ap.parse_args()
    if a.cmd == "top":
        top(a)
    else:
        search(a)


if __name__ == "__main__":
    main()
