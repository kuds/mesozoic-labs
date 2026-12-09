"""Deficit-grid chain: search (searchf.py) then confirm at 120 s on the 8 fresh starts (seeds 7001-7008).

python chain.py --tag A4_inplace --obj inplace [--latched] [--physics full] --grid 0.001,0.002,... --down 0.0005
                [--extra-init-tag A4_inplace] [--gens 15] [--pop 12] [--T 40] [--procs 1] [--recheck1ms]
Rules (from the task): start at the lowest grid deficit; if it fails, also try --down; go up until two consecutive
deficits fail.  Warm starts: this chain's controller at the next-lower deficit, study B's S7 A4 controller at the same
deficit (search/results/final/A4_d*.json, plus long120_A4_d*.json where it exists), and for chains given
--extra-init-tag the controller that chain found at the same deficit (if it exists when the search starts).
Pass = criterion (inplace or loiter) met on 8/8 fresh starts for 120 s.  Raw episode lines -> confirm_<tag>.jsonl.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = str(Path(__file__).resolve().parent)
M1 = os.environ["SWIMMER_HOLD_OUT"]  # output folder (searches, confirm lines, chain summary)
sys.path.insert(0, HERE)
import mh  # noqa: E402

BR = str(Path(__file__).resolve().parents[1] / "controllers")


def dstr(d):
    return f"{d:g}"


def b_inits(d):
    out = []
    for p in (f"{BR}/A4_d{dstr(d)}.json", f"{BR}/long120_A4_d{dstr(d)}.json"):
        if os.path.exists(p):
            out.append(p)
    return out


def confirm(path, d, latched, physics, procs, tag, timestep=None):
    tasks = [
        dict(label=tag, ctl=path, latched=latched, delta=d, physics=physics, T=120.0, start=list(s), timestep=timestep)
        for s in mh.FRESH
    ]
    with Pool(procs) as pool:
        rows = pool.map(mh.run_one, tasks, chunksize=1)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--obj", required=True)
    ap.add_argument("--latched", action="store_true")
    ap.add_argument("--physics", default="full")
    ap.add_argument("--grid", required=True)
    ap.add_argument("--down", default="")
    ap.add_argument("--extra-init-tag", default="")
    ap.add_argument("--extra-init", default="", help="comma list of JSONs added to every search's warm starts")
    ap.add_argument("--gens", type=int, default=15)
    ap.add_argument("--pop", type=int, default=12)
    ap.add_argument("--T", type=float, default=40.0)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--recheck1ms", action="store_true")
    ap.add_argument("--starts", default="101,102", help="search starts (study B seeds)")
    ap.add_argument("--no-stop", action="store_true", help="run every grid deficit (no two-fail stop)")
    ap.add_argument("--drift-free", default="", help="passed to searchf.py (drift penalty starts here, m)")
    a = ap.parse_args()
    grid = [float(x) for x in a.grid.split(",")]
    down = [float(x) for x in a.down.split(",") if x]
    crit = "inplace" if a.obj == "inplace" else "loiter"
    summary_path = f"{M1}/chain_{a.tag}.json"
    summary = []
    found = {}
    env = dict(os.environ)

    def run_deficit(d):
        lower = [x for x in sorted(found) if x < d]
        higher = [x for x in sorted(found) if x > d]
        inits = ([found[lower[-1]]] if lower else ([found[higher[0]]] if higher else [])) + b_inits(d)
        if a.extra_init_tag:
            p = f"{M1}/s_{a.extra_init_tag}_d{dstr(d)}.json"
            if os.path.exists(p):
                inits.append(p)
        inits += [x for x in a.extra_init.split(",") if x]
        out = f"{M1}/s_{a.tag}_d{dstr(d)}"
        cmd = [
            sys.executable,
            f"{HERE}/searchf.py",
            "--design",
            "A4",
            "--delta",
            str(d),
            "--obj",
            a.obj,
            "--physics",
            a.physics,
            "--init",
            ",".join(inits),
            "--with-zero",
            "--gens",
            str(a.gens),
            "--pop",
            str(a.pop),
            "--T",
            str(a.T),
            "--procs",
            str(a.procs),
            "--starts",
            a.starts,
            "--out",
            out,
        ]
        if a.latched:
            cmd.append("--latched")
        if a.drift_free:
            cmd += ["--drift-free", a.drift_free]
        t0 = time.time()
        with open(out + ".log", "w") as lf:
            subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, check=True)
        ts = time.time() - t0
        found[d] = out + ".json"
        rows = confirm(out + ".json", d, a.latched, a.physics, a.procs, a.tag)
        with open(f"{M1}/confirm_{a.tag}.jsonl", "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        ag = mh.aggregate(rows)
        ok = ag[crit] == 8
        rec = dict(tag=a.tag, delta=d, controller=out + ".json", search_wall_s=ts, inits=inits, agg=ag, pass_=ok)
        if ok and a.recheck1ms:
            t1 = time.time()
            rows1 = confirm(out + ".json", d, a.latched, a.physics, a.procs, a.tag + "_1ms", timestep=0.001)
            with open(f"{M1}/confirm_{a.tag}.jsonl", "a") as f:
                for r in rows1:
                    f.write(json.dumps(r) + "\n")
            rec["agg_1ms"] = mh.aggregate(rows1)
            rec["pass_1ms"] = rec["agg_1ms"][crit] == 8
            rec["recheck_wall_s"] = time.time() - t1
        summary.append(rec)
        json.dump(summary, open(summary_path, "w"), indent=1)
        print(
            f"{a.tag} d={d * 100:.3f}% {crit} {ag[crit]}/8 held {ag['held_0.25']}/{ag['held_0.5']}/{ag['held_1.0']} "
            f"dz {ag['worst_dz']:.3f} tilt {ag['worst_tilt']:.1f} driftmax {ag['drift_max']:.2f} |a| {ag['mean_abs_a']:.2f} "
            f"sat {ag['sat_share']:.3f} exit.5 {ag['min_exit_0.5']:.1f} search {ts:.0f}s"
            + (f" 1ms {rec['agg_1ms'][crit]}/8" if "agg_1ms" in rec else ""),
            flush=True,
        )
        return ok

    fails = 0
    for i, d in enumerate(grid):
        ok = run_deficit(d)
        if i == 0 and not ok:
            for dd in down:
                run_deficit(dd)
        fails = 0 if ok else fails + 1
        if fails >= 2 and not a.no_stop:
            print(f"{a.tag}: stop after two consecutive failures (last {d * 100:.3f}%)", flush=True)
            break
    print(f"{a.tag}: chain done", flush=True)


if __name__ == "__main__":
    main()
