"""Which implementation is closer to the converged answer on the 40 s A8 chatter (S7, scaled, delta 0.5%)?
Same action sequence (seed 1, ctrl per 0.1 s decision held) at 4 ms and 1 ms, impl A and impl B."""

import json
from pathlib import Path

import numpy as np  # noqa: F401
import rc
from r4_compare import compare, episode, summary

OUT_DIR = Path(__file__).resolve().parent / "out"
E = {}
for dt in (0.004, 0.001):
    for impl in ("A", "B"):
        p = rc.Plant(impl, 0.005, "S7", "scaled", timestep=dt)
        # episode() holds 25 steps per decision; scale steps for 1 ms by stepping 4x per call
        if dt == 0.001:
            base_step = p._step
            p._step = lambda d, s=base_step: [s(d) for _ in range(4)]
        E[(impl, dt)] = episode(p, "chatter", 40.0)
        print(
            impl,
            dt,
            {k: round(v, 4) if isinstance(v, float) else v for k, v in summary(E[(impl, dt)]).items()},
            flush=True,
        )
res = {}
for a, b in (
    (("A", 0.004), ("B", 0.004)),
    (("A", 0.004), ("A", 0.001)),
    (("B", 0.004), ("B", 0.001)),
    (("A", 0.001), ("B", 0.001)),
    (("A", 0.004), ("B", 0.001)),
):
    c = compare(E[a], E[b])
    res[f"{a[0]}{a[1]}_vs_{b[0]}{b[1]}"] = c
    print(f"{a} vs {b}:", {k: round(v, 4) for k, v in c.items()}, flush=True)
json.dump(res, open(f"{OUT_DIR}/r7_chatter_dt.json", "w"), indent=1)
