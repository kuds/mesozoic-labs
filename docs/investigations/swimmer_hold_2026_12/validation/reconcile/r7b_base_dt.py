"""Today's model (no added mass) on the same 40 s A8 chatter, 4 ms vs 1 ms, for scale of r7's timestep error."""

import json
from pathlib import Path

import rc
from r4_compare import compare, episode, summary  # noqa: F401

OUT_DIR = Path(__file__).resolve().parent / "out"
E = {}
for dt in (0.004, 0.001):
    p = rc.Plant("base", 0.005, "S7", "scaled", timestep=dt)
    if dt == 0.001:
        s0 = p._step
        p._step = lambda d, s=s0: [s(d) for _ in range(4)]
    E[dt] = episode(p, "chatter", 40.0)
c = compare(E[0.004], E[0.001])
print("base 4ms vs 1ms:", {k: round(v, 4) for k, v in c.items()})
json.dump(c, open(f"{OUT_DIR}/r7b_base_dt.json", "w"), indent=1)
