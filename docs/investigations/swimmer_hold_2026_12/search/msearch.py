"""CMA-ES search (study B's cma_es.CMA, copied unchanged) of study B's phase-scheduled linear controller under the
complete added-mass model, and the deficit-grid chain.

python msearch.py chain --design A8 --mode inplace --deadline <unix time> --tag A8_in
  grid 0.1, 0.2, 0.3, 0.5, 0.75, 1.0 %; stop going up after two consecutive deficits fail; 0.05 % if 0.1 % fails.
  Each cell: candidates = [this chain's controller at the next-lower deficit, study B's S7 controller of the same
  base design at the same deficit, zero]; the best on the search starts seeds the CMA mean; search; then the
  120 s confirmation on the 8 fresh starts 7001-7008.  Single process (two chains run side by side).
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mcore as mc  # noqa: E402
from cma_es import CMA  # noqa: E402  (prior/ copy)

M2 = mc.M2
STUDYB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "controllers")
GRID = [0.001, 0.002, 0.003, 0.005, 0.0075, 0.01]
FRESH = list(range(7001, 7009))


def log(fh, s):
    print(s, flush=True)
    if fh:
        fh.write(s + "\n")
        fh.flush()


STOP = dict(ez=1.5, tilt=45.0)


def ev_score(design, delta, theta, seeds, T, drift_free, fins="S7", gains="scaled"):
    m, ctx = mc.get_model(delta, fins, gains)
    sc, sm = [], []
    for sd in seeds:
        ep = mc.episode(m, ctx, design, theta, sd, T=T, stop_ez=STOP["ez"], stop_tilt=STOP["tilt"])
        sc.append(mc.score(ep, 10.0, drift_free))
        sm.append(mc.summarize(ep))
    return float(np.mean(sc)), sm


def search(design, delta, inits, seeds, T, drift_free, pop, gens, sigma, out, fh, patience=3, cma_seed=1):
    t0 = time.time()
    cands = []
    for lab, th in inits:
        s, sm = ev_score(design, delta, th, seeds, T, drift_free)
        cands.append((s, lab, np.array(th, float), sm))
        log(
            fh,
            f"  init {lab}: score {s:.2f} dz {max(x['worst_dz_seen'] if 'worst_dz_seen' in x else x['worst_dz'] for x in sm):.3f} "
            f"tilt {max(x.get('worst_tilt_seen', x['worst_tilt']) for x in sm):.1f} drift {max(x['drift_max'] for x in sm):.2f} "
            f"exit.5 {[x['exit_0.5'] for x in sm]}",
        )
    cands.sort(key=lambda c: -c[0])
    best = (cands[0][0], cands[0][2].copy(), cands[0][3], cands[0][1])
    es = CMA(best[1], sigma, popsize=pop, seed=cma_seed)
    since = 0
    hist = []
    for g in range(gens):
        X = es.ask()
        res = [ev_score(design, delta, x, seeds, T, drift_free) for x in X]
        f = [-r[0] for r in res]
        es.tell(X, f)
        i = int(np.argmin(f))
        gain = 0.0
        if -f[i] > best[0]:
            gain = -f[i] - best[0]
            best = (-f[i], X[i].copy(), res[i][1], f"gen{g + 1}")
        if (g + 1) % 4 == 0 or g == gens - 1:
            sm_, smm = ev_score(design, delta, es.mean, seeds, T, drift_free)
            if sm_ > best[0]:
                gain = max(gain, sm_ - best[0])
                best = (sm_, es.mean.copy(), smm, f"mean{g + 1}")
        bs = best[2]
        hist.append(dict(gen=g + 1, gen_best=-f[i], gen_med=float(-np.median(f)), best=best[0], sigma=es.sigma))
        log(
            fh,
            f"  gen {g + 1:2d} t={time.time() - t0:5.0f}s sigma={es.sigma:.3f} gen_best={-f[i]:7.2f} med={-np.median(f):7.2f} "
            f"best={best[0]:7.2f} [dz {max(s.get('worst_dz_seen', s['worst_dz']) for s in bs):.3f} "
            f"tilt {max(s.get('worst_tilt_seen', s['worst_tilt']) for s in bs):.1f} drift {max(s['drift_max'] for s in bs):.2f} "
            f"|a| {np.mean([s['mean_abs_a'] for s in bs]):.2f} sat {max(s['sat_share'] for s in bs):.2f} "
            f"held.5 {sum(s['held_0.5'] for s in bs)}/{len(bs)}]",
        )
        if best[0] >= 95 and gain < 0.25:
            since += 1
        else:
            since = 0
        if since >= patience:
            log(fh, "  stop: patience")
            break
    j = dict(
        design=design,
        delta=delta,
        fins="S7",
        gains="scaled",
        added_mass=True,
        theta=best[1].tolist(),
        score=best[0],
        origin=best[3],
        search_starts=seeds,
        T=T,
        drift_free=drift_free,
        pop=pop,
        gens_run=es.g,
        sigma0=sigma,
        init_scores=[(c[1], c[0]) for c in cands],
        hist=hist,
        wall_s=time.time() - t0,
        summaries=best[2],
    )
    with open(out, "w") as fo:
        fo.write(mc.jdump(j))
    return j


def confirm(
    design, delta, theta, seeds=FRESH, T=120.0, fins="S7", gains="scaled", timestep=None, label="", raw=None, extra=None
):
    m, ctx = mc.get_model(delta, fins, gains, True, timestep)
    rows = []
    for sd in seeds:
        ep = mc.episode(m, ctx, design, theta, sd, T=T)
        s = mc.summarize(ep)
        s.update(
            label=label,
            design=design,
            delta=delta,
            seed=sd,
            T=T,
            fins=fins,
            gains=gains,
            timestep=timestep or m.opt.timestep,
        )
        if extra:
            s.update(extra)
        rows.append(s)
        if raw:
            with open(raw, "a") as fo:
                fo.write(mc.jdump(s) + "\n")
    agg = mc.aggregate(rows)
    agg.update(
        label=label,
        design=design,
        delta=delta,
        T=T,
        fins=fins,
        gains=gains,
        timestep=timestep or m.opt.timestep,
        seeds=list(seeds),
    )
    if extra:
        agg.update(extra)
    return agg, rows


def chain(a):
    tag = a.tag
    fh = open(f"{M2}/logs/{tag}.log", "a")
    base = mc.BASE[a.design]
    drift_free = 2.0 if a.mode == "inplace" else 5.0
    if a.drift_free is not None:
        drift_free = a.drift_free
    key = "inplace" if a.mode == "inplace" else "loiter"
    seeds = [int(s) for s in a.starts.split(",")]
    grid = [float(x) for x in a.grid.split(",")] if a.grid else list(GRID)
    prev = None
    if a.init_prev:
        prev = json.load(open(a.init_prev))["theta"]
    fails = 0
    tried_low = False
    i = 0
    results = []
    while i < len(grid):
        delta = grid[i]
        if time.time() > a.deadline:
            log(fh, f"DEADLINE reached before delta {delta}: dropped")
            break
        log(fh, f"=== {tag} {a.design} {a.mode} delta {delta} ===")
        inits = []
        if prev is not None:
            inits.append(("prev", mc.embed_any(prev, a.design, a.design)))
        bpath = f"{STUDYB}/{base}_d{delta:g}.json"
        if os.path.exists(bpath):
            jb = json.load(open(bpath))
            inits.append(("studyB_" + os.path.basename(bpath), mc.embed_any(jb["theta"], jb["design"], a.design)))
        elif prev is None:
            jb = json.load(open(f"{STUDYB}/{base}_d0.001.json"))
            inits.append(("studyB_" + base + "_d0.001", mc.embed_any(jb["theta"], jb["design"], a.design)))
        for extra_path in (a.extra_init or "").split(","):
            if extra_path:
                je = json.load(open(extra_path))
                inits.append(
                    ("extra_" + os.path.basename(extra_path), mc.embed_any(je["theta"], je["design"], a.design))
                )
        inits.append(("zero", np.zeros(mc.n_params(a.design))))
        out = f"{M2}/ctl/{tag}_d{delta:g}.json"
        log(
            fh,
            f"search: T {a.T} starts {seeds} pop {a.pop} gens {a.gens} sigma {a.sigma} stop {STOP} drift_free {drift_free}",
        )
        j = search(a.design, delta, inits, seeds, a.T, drift_free, a.pop, a.gens, a.sigma, out, fh)
        agg, rows = confirm(
            a.design,
            delta,
            j["theta"],
            label=f"{tag}_d{delta:g}",
            raw=f"{M2}/raw/confirm.jsonl",
            extra=dict(mode=a.mode, ctl=out),
        )
        with open(f"{M2}/raw/cells.jsonl", "a") as fo:
            fo.write(mc.jdump(agg) + "\n")
        held = agg[key] == 8
        log(
            fh,
            f"CONFIRM {tag} d={delta}: held .25/.5/1 {agg['held_0.25']}/{agg['held_0.5']}/{agg['held_1.0']} inplace {agg['inplace']} "
            f"loiter {agg['loiter']} dz {agg['worst_dz']:.3f} tilt {agg['worst_tilt']:.1f} driftmax {agg['drift_max']:.2f} "
            f"|a| {agg['mean_abs_a']:.2f} sat {agg['sat_share']:.2f} min_exit.5 {agg['min_exit_0.5']} -> {'HELD' if held else 'fail'}",
        )
        results.append((delta, held))
        if held:
            fails = 0
            prev = j["theta"]
        else:
            fails += 1
            if prev is None:
                prev = j["theta"]  # still warm-start the next cell from the best found
        if delta == grid[0] and not held and not tried_low and not a.no_low:
            tried_low = True
            grid = [0.0005] + grid  # go down once; continue with 0.05 % then stop going up
            i = 0
            # rule: 0.1 % failed -> try 0.05 %; going up from 0.1 % already counts one failure
            fails_before_low = fails  # noqa: F841
            log(fh, "0.1 % failed: trying 0.05 %")
            # run 0.05 % next, then stop (0.1 % already failed; a second failure above would end the chain anyway)
            grid = [0.0005]
            continue
        if fails >= 2:
            log(fh, "two consecutive failures: stop going up")
            break
        i += 1
    log(fh, f"chain done: {results}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--design", default="A8")
    ap.add_argument("--mode", default="inplace")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--T", type=float, default=30.0)
    ap.add_argument("--starts", default="7101,7102")
    ap.add_argument("--pop", type=int, default=12)
    ap.add_argument("--gens", type=int, default=14)
    ap.add_argument("--sigma", type=float, default=0.3)
    ap.add_argument("--deadline", type=float, default=1e12)
    ap.add_argument("--grid", default=None)
    ap.add_argument("--init-prev", default=None)
    ap.add_argument("--extra-init", default=None)
    ap.add_argument(
        "--drift-free", type=float, default=None, help="search score drift allowance (default 2 in place, 5 loiter)"
    )
    ap.add_argument("--no-low", action="store_true", help="do not go down to 0.05 % (already measured)")
    ap.add_argument("--stop-ez", type=float, default=1.5)
    ap.add_argument("--stop-tilt", type=float, default=45.0)
    a = ap.parse_args()
    STOP["ez"] = a.stop_ez
    STOP["tilt"] = a.stop_tilt
    if a.cmd == "chain":
        chain(a)


if __name__ == "__main__":
    main()
