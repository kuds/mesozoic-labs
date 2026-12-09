"""Basic checks: model identity for added_mass=False, what was added, velocity terms unchanged, step cost."""

import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import added_mass_lagged as amA

OUT_DIR = Path(__file__).resolve().parent / "out"

out = {}
# 1. added_mass=False model identical to the shipped model (all numeric model arrays)
ref = mujoco.MjModel.from_xml_path(str(amA.MODEL_PATH))
m0, c0 = amA.make(0.0, fins="shipped", gains="shipped", added_mass=False)
diff = []
for name in dir(ref):
    if name.startswith("_"):
        continue
    try:
        a, b = getattr(ref, name), getattr(m0, name)
    except Exception:
        continue
    if isinstance(a, np.ndarray):
        if a.shape != b.shape or not np.array_equal(a, b, equal_nan=True):
            diff.append(name)
for sub in ("opt",):
    for f in dir(getattr(ref, sub)):
        if f.startswith("_"):
            continue
        x, y = getattr(getattr(ref, sub), f), getattr(getattr(m0, sub), f)
        if isinstance(x, (int, float, np.ndarray)) and not np.array_equal(x, y):
            diff.append(sub + "." + f)
out["model_arrays_differing_added_mass_False"] = diff
print("arrays differing (added_mass=False):", diff)

# 2. what was added
m1, c1 = amA.make(0.0, fins="shipped", gains="shipped", added_mass=True)
desc = amA.describe(c1)
print("dry total", c1.dry_total, "water total", desc["total_water_kg"])
for k, v in c1.added.items():
    if (
        np.linalg.norm(v["com_shift_m"]) > 1e-12
        or not v["triangle_ok"]
        or k in ("mantle", "left_fin", "long_arm_section_1_0")
    ):
        print(
            f"  {k:28s} water {v['water_kg']:8.2f} kg  COM shift {np.round(v['com_shift_m'], 6)}  triangle_ok {v['triangle_ok']}"
        )
out["per_body"] = c1.added
out["total_water_kg"] = desc["total_water_kg"]
out["dry_total_kg"] = c1.dry_total
nshift = [k for k, v in c1.added.items() if np.linalg.norm(v["com_shift_m"]) > 1e-9]
out["bodies_with_com_shift"] = nshift
print("bodies with COM shift:", nshift)
print(
    "bodies without an ellipsoid-fluid geom but with geoms:",
    [
        m1.body(b).name
        for b in range(1, m1.nbody)
        if m1.body_geomnum[b] > 0
        and not any(m1.geom_fluid[g, 0] > 0 for g in range(m1.body_geomadr[b], m1.body_geomadr[b] + m1.body_geomnum[b]))
    ],
)
# dry COM of animal vs complete-model COM
d0 = mujoco.MjData(m0)
mujoco.mj_forward(m0, d0)
d1 = mujoco.MjData(m1)
mujoco.mj_forward(m1, d1)
out["animal_dry_com"] = d0.subtree_com[1].tolist()
out["animal_com_with_water"] = d1.subtree_com[1].tolist()
print(
    "animal dry COM",
    d0.subtree_com[1],
    " COM incl. water",
    d1.subtree_com[1],
    " dry_com() on complete:",
    amA.dry_com(d1, c1),
)

# 3. velocity terms unchanged (qfrc_fluid) at random states
rng = np.random.default_rng(1)
worst = 0.0
for fins in ("shipped", "S7"):
    ma, _ = amA.make(0.0, fins=fins, added_mass=False)
    mb, _ = amA.make(0.0, fins=fins, added_mass=True)
    for trial in range(20):
        da, db = mujoco.MjData(ma), mujoco.MjData(mb)
        q = ma.qpos0.copy()
        q[:3] = rng.normal(0, 1, 3)
        qq = rng.normal(0, 1, 4)
        q[3:7] = qq / np.linalg.norm(qq)
        q[7:] += rng.normal(0, 0.2, ma.nq - 7)
        v = rng.normal(0, 1.0, ma.nv)
        for dd in (da, db):
            dd.qpos[:] = q
            dd.qvel[:] = v
        mujoco.mj_forward(ma, da)
        mujoco.mj_forward(mb, db)
        rel = np.abs(da.qfrc_fluid - db.qfrc_fluid).max() / np.abs(da.qfrc_fluid).max()
        worst = max(worst, rel)
out["qfrc_fluid_max_rel_diff"] = worst
print("velocity terms: max |qfrc_fluid(base)-qfrc_fluid(complete)| / max|qfrc_fluid| =", worst)

# 4. step(added_mass=False) == mj_step bitwise; step1+step2 == step
ma, ca = amA.make(0.0, fins="shipped", gains="shipped", added_mass=False)
da, db = mujoco.MjData(ma), mujoco.MjData(ref)
for k in range(500):
    for dd in (da, db):
        dd.ctrl[:] = [0.5 * np.sin(k * 0.01), -0.3, 0.5 * np.sin(k * 0.01), 0.2]
    amA.step(ma, da, ca)
    mujoco.mj_step(ref, db)
out["step_false_bitwise_500"] = bool(np.array_equal(da.qpos, db.qpos) and np.array_equal(da.qvel, db.qvel))
dc = mujoco.MjData(ref)
for k in range(500):
    dc.ctrl[:] = [0.5 * np.sin(k * 0.01), -0.3, 0.5 * np.sin(k * 0.01), 0.2]
    mujoco.mj_step1(ref, dc)
    mujoco.mj_step2(ref, dc)
out["step1_step2_equals_step"] = bool(np.array_equal(dc.qpos, db.qpos))
print("step(False)==mj_step:", out["step_false_bitwise_500"], " step1+step2==step:", out["step1_step2_equals_step"])

# 5. cost per step at 4 ms
for am in (False, True):
    for dlt in (0.0, 0.005):
        mm, cc = amA.make(dlt, fins="S7", gains="scaled", added_mass=am)
        dd = mujoco.MjData(mm)
        n = 3000
        t0 = time.perf_counter()
        for k in range(n):
            dd.ctrl[:] = [0.76 * np.sin(k * 0.0126), -0.67, 0.76 * np.sin(k * 0.0126), 0.5]
            amA.step(mm, dd, cc)
        us = (time.perf_counter() - t0) / n * 1e6
        out[f"us_per_step_am{am}_delta{dlt}"] = us
        print(f"added_mass={am} delta={dlt}: {us:.1f} us/step")
json.dump(out, open(f"{OUT_DIR}/v0_checks.json", "w"), indent=1)
