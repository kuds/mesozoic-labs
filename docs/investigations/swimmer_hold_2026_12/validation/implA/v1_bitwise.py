"""Check 1: added_mass=False reproduces today's model bit-for-bit on the validator trials (4 ms and 0.5 ms)."""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from functools import partial

import added_mass_lagged as amA
import trials

from examples.nanaimoteuthis_haggarti.strokes import set_fin_controls
from examples.shared.open_water import sample_swimmer

OUT_DIR = Path(__file__).resolve().parent / "out"

ref_json = json.load(
    open(Path(__file__).resolve().parents[5] / "examples" / "nanaimoteuthis_haggarti" / "validation.json")
)
out = {}
for factor in (1.0, 0.125):
    res = {}
    for mode in ("locked", "straight", "left", "right", "fluid_off"):
        ref = mujoco.MjModel.from_xml_path(str(amA.MODEL_PATH))
        ref.opt.timestep *= factor
        m, ctx = amA.make(0.0, fins="shipped", gains="shipped", added_mass=False)
        m.opt.timestep *= factor
        if mode == "fluid_off":
            for mm in (ref, m):
                mm.opt.density = mm.opt.viscosity = 0
        mm_mode = "straight" if mode == "fluid_off" else mode
        tr_ref = sample_swimmer(ref, "mantle", partial(set_fin_controls, mode=mm_mode), 12.0)
        met = trials.run(m, ctx, trials.stroke(mm_mode), 12.0, com="subtree", keep=True)
        tr = met.pop("_trace")
        same_q = bool(np.array_equal(tr.qpos, tr_ref.qpos))
        same_com = bool(np.array_equal(tr.com, tr_ref.com))
        refm = tr_ref.metrics()
        same_met = all(refm[k] == met[k] for k in refm)
        row = dict(
            qpos_bitwise=same_q,
            com_bitwise=same_com,
            metrics_equal=same_met,
            forward_m=met["forward_m"],
            yaw_deg=met["yaw_deg"],
        )
        if factor == 1.0:
            row["equals_validation_json"] = all(ref_json["metrics"][mode][k] == met[k] for k in refm)
        res[mode] = row
        print(factor, mode, row, flush=True)
    out[f"timestep_factor_{factor}"] = res
json.dump(out, open(f"{OUT_DIR}/v1_bitwise.json", "w"), indent=1)
