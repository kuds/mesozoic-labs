"""Build the judge's task queues (3 workers).  Order = priority: if time runs out the tail is dropped (reported)."""

import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_CTL = (_HERE / "controllers").relative_to(_HERE.parents[2]).as_posix() + "/"  # repo-root relative
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else _HERE / "results"
OUT.mkdir(parents=True, exist_ok=True)
M1 = _CTL
M2 = _CTL
PR = _CTL
FRESH = list(range(9001, 9009))
HARD = list(range(8001, 8007))
ALL = FRESH + HARD
T = []


def add(label, impl, delta, ctl, seeds, T_=120.0, dt=0.004, **kw):
    for s in seeds:
        T.append(dict(label=label, impl=impl, delta=delta, ctlpath=ctl, seed=s, T=T_, dt=dt, **kw))


# --- priority 1: hold-limit claims, implementation B, 4 ms, 120 s, 14 starts
add("H_A4_0.1", "B", 0.001, M1 + "s_A4_inplace_r_d0.001.json", ALL)
add("H_A8_in_0.05", "B", 0.0005, M2 + "A8_in_d0.0005.json", ALL)
add("H_A8L_0.1", "B", 0.001, M2 + "A8L_in_d0.001.json", ALL)
add("H_A4L_0.03", "B", 0.0003, M1 + "s_A4L_inplace_d0.0002.json", ALL)
add("H_A4lo_0.2", "B", 0.002, M1 + "s_A4_loiter_d0.002.json", ALL)
add("H_A4in_0.2", "B", 0.002, M1 + "s_A4_inplace_d0.002.json", ALL)
add("H_A8in_0.1", "B", 0.001, M2 + "A8_in_d0.001.json", ALL)
add("H_A8lo_0.1", "B", 0.001, M2 + "A8_lo_d0.001.json", ALL)
add("H_A8L_0.05", "B", 0.0005, M2 + "A8L_in_d0.0005.json", ALL)
add("H_A4L_0.05", "B", 0.0005, M1 + "s_A4L_inplace_d0.0005.json", ALL)
add("H_A4L_0.02", "B", 0.0002, M1 + "s_A4L_inplace_d0.0002.json", ALL)
add("H_A4_0.02", "B", 0.0002, M1 + "s_A4_inplace_r_d0.0002.json", ALL)
add("H_A4_0.03", "B", 0.0003, M1 + "s_A4_inplace_r_d0.0002.json", ALL)
add("H_A4_0.05", "B", 0.0005, M1 + "s_A4_loiter_r_d0.0005.json", ALL)
# statue (zero action), 8 fresh, 120 s; delta 0 also on hard starts
for dl in (0.0, 0.0002, 0.0003, 0.0005, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01):
    add(f"S_{dl * 100:g}", "B", dl, "zero", FRESH if dl > 0 else ALL)
# cruise claims, B, 4 ms, 40 s, 14 starts
for name, dl in (
    ("crC_V0.27_d0.001", 0.001),
    ("crC_V0.27_d0.005", 0.005),
    ("crC_V0.27_d0", 0.0),
    ("crC_V0.27_d0.0005", 0.0005),
    ("crC_V0.27_d0.003", 0.003),
    ("crC_V0.25_d0.003", 0.003),
):
    add(f"C_{name}", "B", dl, M2 + name + ".json", ALL, T_=40.0)
for amp in (1.0, 0.8):
    add(f"C_open_{amp}", "B", 0.0, f"const:{amp},{amp},{amp},{amp}", FRESH[:4], T_=40.0)
# --- priority 2: other implementation (A), 4 ms
add("X_A4_0.1", "A", 0.001, M1 + "s_A4_inplace_r_d0.001.json", ALL)
add("X_A8_in_0.05", "A", 0.0005, M2 + "A8_in_d0.0005.json", ALL)
add("X_A8L_0.1", "A", 0.001, M2 + "A8L_in_d0.001.json", ALL)
add("X_A4L_0.03", "A", 0.0003, M1 + "s_A4L_inplace_d0.0002.json", ALL)
for name, dl in (("crC_V0.27_d0.001", 0.001), ("crC_V0.27_d0.005", 0.005)):
    add(f"XC_{name}", "A", dl, M2 + name + ".json", ALL, T_=40.0)
for dl in (0.0, 0.0002, 0.001, 0.01):
    add(f"XS_{dl * 100:g}", "A", dl, "zero", FRESH)
# --- priority 3: 1 ms re-checks (implementation B)
add("D_A4_0.1", "B", 0.001, M1 + "s_A4_inplace_r_d0.001.json", ALL, dt=0.001)
add("D_A8_in_0.05", "B", 0.0005, M2 + "A8_in_d0.0005.json", ALL, dt=0.001)
add("D_A8L_0.1", "B", 0.001, M2 + "A8L_in_d0.001.json", ALL, dt=0.001)
add("D_A4L_0.03", "B", 0.0003, M1 + "s_A4L_inplace_d0.0002.json", FRESH, dt=0.001)
for name, dl in (("crC_V0.27_d0.001", 0.001), ("crC_V0.27_d0.005", 0.005)):
    add(f"DC_{name}", "B", dl, M2 + name + ".json", ALL, T_=40.0, dt=0.001)
# --- priority 4: prior study's controllers (today's model, shipped gains) vs complete model; margins
add("P_A4_0.5_today", "today_shipped", 0.005, PR + "long120_A4_d0.005.json", FRESH)
add("P_A4_0.5_full", "B", 0.005, PR + "long120_A4_d0.005.json", FRESH)
add("P_A8_1.0_today", "today_shipped", 0.01, PR + "A8_d0.01.json", FRESH)
add("P_A8_1.0_full", "B", 0.01, PR + "A8_d0.01.json", FRESH)
add("M_A4_0.15", "B", 0.0015, M1 + "s_A4_inplace_r_d0.001.json", ALL)
add("M_A8L_0.15", "B", 0.0015, M2 + "A8L_in_d0.001.json", ALL)
add("M_A8L_0.2", "B", 0.002, M2 + "A8L_in_d0.001.json", ALL)
add("C120_crC_V0.27_d0.005", "B", 0.005, M2 + "crC_V0.27_d0.005.json", FRESH, T_=120.0)
add("C120_crC_V0.27_d0.001", "B", 0.001, M2 + "crC_V0.27_d0.001.json", FRESH, T_=120.0)


def cost(t):
    return t["T"] * (0.004 / t["dt"])


q = [[], [], []]
load = [0.0, 0.0, 0.0]
for t in T:  # greedy in priority order: each task to the least-loaded queue
    i = load.index(min(load))
    q[i].append(t)
    load[i] += cost(t)
for i in range(3):
    with open(OUT / f"q{i}.jsonl", "w") as f:
        for t in q[i]:
            f.write(json.dumps(t) + "\n")
print(len(T), "tasks; est. sim-seconds per queue", load, "-> wall min ~", [round(l / 12 / 60, 1) for l in load])  # noqa: E741
