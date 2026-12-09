"""CMA-ES search of hold controllers under the complete added-mass model (adapted from a copy of study B's search.py).

python searchf.py --design A4 --delta 0.001 --obj inplace|loiter [--latched] [--physics full|proxy]
                  --init a.json,b.json --gens 15 --pop 12 --T 40 --out OUT
Differences from study B's search.py (orig/search.py):
  - every physics step goes through mh.Plant (full_am.step for the complete model; mj_step for the proxy);
  - several warm starts: each --init (and the zero policy if --with-zero) is scored on the search starts and CMA-ES
    starts from the best one;
  - --latched: the policy is evaluated only at stroke boundaries (2 s) and its amplitudes held through the stroke;
    the parameters that multiply sin(phase) are inactive there (sin 0 = 0) and are left out of the search;
  - objective: study B's score (hold time in the 1.0/0.5/0.25 m bands with tilt <= 15 deg, shaping on mean |dz| and
    tilt, 2 x mean |a|) with a drift penalty of 10 points per metre beyond drift_free: 1.5 m (inplace) or 4.0 m
    (loiter), i.e. 0.5 m / 1 m inside the 2 m / 5 m bounds of the definitions.
Search starts: study B's seeds 101, 102 (hold_core.start_condition: roll/pitch U(+-3 deg), yaw 0, hinges U(+-0.05)),
disjoint from the confirmation starts 7001-7008.
"""

import argparse
import json
import os
import sys
import time
from math import pi
from multiprocessing import Pool
from pathlib import Path

import numpy as np

M1 = str(Path(__file__).resolve().parent)
sys.path.insert(0, M1)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hold_core as hb  # noqa: E402
import mh  # noqa: E402
import mujoco  # noqa: E402
from cma_es import CMA  # noqa: E402

DRIFT_FREE = {"inplace": 1.5, "loiter": 4.0}


def search_episode(P, design, theta, latched, seed, T, stop_ez=1.5, stop_tilt=45.0):
    """As hold_core.episode (metrics after each decision), on plant P, optional latching."""
    m = P.m
    d = mujoco.MjData(m)
    hb.apply_start(m, d, hb.start_condition(seed))
    root = m.body("mantle").id
    z0 = float(d.subtree_com[root][2])
    xy0 = d.subtree_com[root][:2].copy()
    yaw0 = hb.attitude(d, root)[0]
    pol = hb.Policy(design, theta)
    n = int(round(T / 0.1))
    ez = np.full(n, np.nan)
    tilt = np.full(n, np.nan)
    drift = np.full(n, np.nan)
    amag = np.full(n, np.nan)
    t_end = n
    a = None
    for k in range(n):
        phase = 2 * pi * d.time / hb.STROKE_PERIOD
        if a is None or not latched or k % mh.LATCH == 0:
            feat = hb.features(m, d, root, z0, xy0, 0.0, d.time, yaw0)[0]
            a = pol.act(feat, phase)
        d.ctrl[:] = hb.actions_to_ctrl(design, a, phase)
        for _ in range(P.nsub):
            P.step(d)
        if not np.isfinite(d.qpos).all():
            t_end = k
            break
        mujoco.mj_forward(m, d)
        yaw, pitch, roll, tl, R = hb.attitude(d, root)
        com = d.subtree_com[root]
        ez[k] = com[2] - z0
        tilt[k] = tl
        drift[k] = float(np.linalg.norm(com[:2] - xy0))
        amag[k] = float(np.mean(np.abs(a)))
        if abs(ez[k]) > stop_ez or tl > stop_tilt:
            t_end = k + 1
            break
    if t_end == 0:
        t_end = 1
        ez[0] = 1.5
        tilt[0] = 45.0
        drift[0] = 0.0
        amag[0] = 0.0
    return dict(
        ez=ez[:t_end],
        tilt=tilt[:t_end],
        drift=drift[:t_end],
        amag=amag[:t_end],
        amag4=amag[:t_end],
        n=n,
        t_end=t_end,
        dt=0.1,
        warn=int(d.warning.number.sum()),
    )


def score(ep, drift_free):
    return hb.score(ep, drift_w=10.0, drift_free=drift_free)


def _eval(task):
    design, delta, physics, theta, latched, seed, drift_free, T = task
    P = mh.plant(delta, physics)
    ep = search_episode(P, design, theta, latched, seed, T)
    s = hb.summarize(ep)
    return score(ep, drift_free), s


def active_mask(design, latched):
    names = hb.param_names(design)
    if not latched:
        return np.ones(len(names), bool)
    return np.array([".S." not in nm for nm in names])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="A4")
    ap.add_argument("--delta", type=float, required=True)
    ap.add_argument("--obj", choices=("inplace", "loiter"), required=True)
    ap.add_argument("--latched", action="store_true")
    ap.add_argument("--physics", default="full")
    ap.add_argument("--init", default="", help="comma-separated JSON controllers (any design; embedded)")
    ap.add_argument("--with-zero", action="store_true")
    ap.add_argument("--gens", type=int, default=15)
    ap.add_argument("--pop", type=int, default=12)
    ap.add_argument("--sigma", type=float, default=0.3)
    ap.add_argument("--starts", default="101,102")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--T", type=float, default=40.0)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--drift-free", type=float, default=None, help="override DRIFT_FREE[obj] (m)")
    a = ap.parse_args()
    seeds = [int(s) for s in a.starts.split(",")]
    df = DRIFT_FREE[a.obj] if a.drift_free is None else a.drift_free
    n = hb.n_params(a.design)
    act = active_mask(a.design, a.latched)
    cands = []
    for p in [s for s in a.init.split(",") if s]:
        j = json.load(open(p))
        cands.append((p, hb.embed(np.array(j["theta"]), j["design"], a.design)))
    if a.with_zero or not cands:
        cands.append(("zero", np.zeros(n)))
    t0 = time.time()

    def evaluate(pool, X):
        tasks = [(a.design, a.delta, a.physics, x, a.latched, sd, df, a.T) for x in X for sd in seeds]
        res = pool.map(_eval, tasks, chunksize=1)
        out = []
        for i in range(len(X)):
            r = res[i * len(seeds) : (i + 1) * len(seeds)]
            out.append((float(np.mean([q for q, _ in r])), [b for _, b in r]))
        return out

    def full_theta(xa, base):
        th = base.copy()
        th[act] = xa
        return th

    log_init = []
    with Pool(a.procs) as pool:
        res0 = evaluate(pool, [c[1] for c in cands])
        for (p, th), (s0, sm0) in zip(cands, res0):
            log_init.append(
                dict(
                    init=p,
                    score=s0,
                    worst_dz=max(s["worst_dz"] for s in sm0),
                    held_05=sum(s["held_0.5"] for s in sm0),
                    t_end=[s["t_end"] for s in sm0],
                )
            )
            print(
                f"init {os.path.basename(p)}: score {s0:.2f} worst_dz {max(s['worst_dz'] for s in sm0):.3f} "
                f"tilt {max(s['worst_tilt'] for s in sm0):.1f} t_end {[s['t_end'] for s in sm0]}",
                flush=True,
            )
        ib = int(np.argmax([r[0] for r in res0]))
        base = cands[ib][1].copy()
        if a.latched:
            base[~act] = 0.0
        best = (res0[ib][0], base.copy(), res0[ib][1])
        es = CMA(base[act], a.sigma, popsize=a.pop, seed=a.seed)
        since = 0
        for g in range(a.gens):
            Xa = es.ask()
            X = [full_theta(x, base) for x in Xa]
            res = evaluate(pool, X)
            f = [-r[0] for r in res]
            es.tell(Xa, f)
            i = int(np.argmin(f))
            gain = -f[i] - best[0]
            if -f[i] > best[0]:
                best = (-f[i], X[i].copy(), res[i][1])
            if (g + 1) % 5 == 0 or g == a.gens - 1:
                ((sm, smm),) = evaluate(pool, [full_theta(es.mean, base)])
                if sm > best[0]:
                    gain = max(gain, sm - best[0])
                    best = (sm, full_theta(es.mean, base), smm)
            bs = best[2]
            print(
                f"gen {g + 1:3d} t={time.time() - t0:6.0f}s sigma={es.sigma:.3f} gen_best={-f[i]:7.2f} gen_med={-np.median(f):7.2f} "
                f"best={best[0]:7.2f} [dz {max(s['worst_dz'] for s in bs):.3f} tilt {max(s['worst_tilt'] for s in bs):.1f} "
                f"drift {max(s['drift_max'] for s in bs):.2f} |a| {np.mean([s['mean_abs_a'] for s in bs]):.2f} "
                f"t_end {[round(s['t_end'], 1) for s in bs]} held.5 {sum(s['held_0.5'] for s in bs)}/{len(bs)}]",
                flush=True,
            )
            since = since + 1 if (best[0] >= 95 and gain < 0.25) else 0
            json.dump(
                dict(
                    design=a.design,
                    delta=a.delta,
                    latched=a.latched,
                    physics=a.physics,
                    obj=a.obj,
                    theta=best[1].tolist(),
                    score=best[0],
                    summaries=best[2],
                    gen=g + 1,
                ),
                open(a.out + ".partial.json", "w"),
            )
            if since >= a.patience:
                print("stop: patience", flush=True)
                break
    out = dict(
        design=a.design,
        delta=a.delta,
        latched=a.latched,
        physics=a.physics,
        obj=a.obj,
        drift_free=df,
        theta=best[1].tolist(),
        score=best[0],
        search_starts=seeds,
        summaries=best[2],
        names=hb.param_names(a.design),
        gens_run=es.g,
        pop=a.pop,
        sigma=a.sigma,
        T=a.T,
        init=log_init,
        chosen_init=cands[ib][0],
        wall_s=time.time() - t0,
    )
    json.dump(out, open(a.out + ".json", "w"), indent=1)
    print(f"done: best {best[0]:.2f} after {es.g} gens, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
