"""Discrete separation checks. Only uses MJCF to obtain body transforms, not contact masks."""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from itertools import product
from pathlib import Path

import ankle
import hip
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
XML = ROOT / "rex75.xml"
BOX = mj.mjtGeom.mjGEOM_BOX
CYL = mj.mjtGeom.mjGEOM_CYLINDER
CAP = mj.mjtGeom.mjGEOM_CAPSULE


def projections(m, d, i, j):
    """Positive support-function gap proves separation. A negative gap can be inconclusive."""
    R = d.geom_xmat.reshape(-1, 3, 3)
    u, v = R[i].transpose(0, 2, 1), R[j].transpose(0, 2, 1)
    delta = d.geom_xpos[i] - d.geom_xpos[j]
    cross = np.cross(u[:, :, None, :], v[:, None, :, :]).reshape(-1, 9, 3)
    radial = []
    for A in [u, v]:
        z = A[:, 2]
        radial.append(delta - (delta * z).sum(1)[:, None] * z)
    a = np.concatenate([u, v, cross, np.stack([delta] + radial, axis=1)], axis=1)
    norm = np.linalg.norm(a, axis=2)
    valid = norm > 1e-8
    a /= np.where(valid, norm, 1)[:, :, None]
    gap = np.abs(np.einsum("ijk,ik->ij", a, delta))
    for col in [i, j]:
        size = m.geom_size[col]
        typ = m.geom_type[col, None]
        dirs = abs(a @ R[col])
        box = (dirs * size[:, None, :]).sum(-1)
        roundpart = dirs[:, :, 2] * size[:, 1, None] + size[:, 0, None] * np.where(
            typ == CYL, np.linalg.norm(dirs[:, :, :2], axis=2), 1.0
        )
        gap -= np.where(typ == BOX, box, roundpart)
    return np.max(np.where(valid, gap, -np.inf), axis=1) * 1000


class Check:
    def __init__(self):
        m = self.m = mj.MjModel.from_xml_path(str(XML))
        self.d = mj.MjData(m)
        self.home = m.key("home").qpos.copy()
        names = self.names = {i: m.geom(i).name[3:] for i in range(m.ngeom) if m.geom(i).name.startswith("hw_")}
        bodies = {i: m.body(m.geom_bodyid[i]).name for i in names}
        self.groups = {}
        for side, _ in hip.SIDES:

            def parts(segment):
                return [i for i in names if bodies[i] == side + "_" + segment]

            thigh, upper, shin, universal, foot = map(parts, ["thigh", "femur", "shank", "ankle", "foot"])

            def append(tag, pairs):
                self.groups.setdefault(tag, []).extend(pairs)

            append(
                "knee",
                [
                    (i, j)
                    for i, j in product(upper + thigh, shin)
                    if (names[i].split("_", 1)[1], names[j].split("_", 1)[1])
                    not in [("knee_motor", "knee_output"), ("femur_rear", "knee_idler")]
                ],
            )
            append("ankle", product([i for i in foot if "ankle_" in names[i]], shin + universal))
            append("ankle", product(universal, shin))
            for key in "ab":
                rod, crank, shaft = [
                    m.geom("hw_" + side + "_ankle_" + s + "_" + key).id for s in ("rod", "crank", "extension")
                ]
                append(
                    "linkage",
                    [
                        (i, j)
                        for i in [rod, crank]
                        for j in shin
                        if i != j and not (i == crank and j == shaft) and (j != rod or i != crank)
                    ],
                )
        legs = [[i for i in names if bodies[i].startswith(side + "_")] for side, _ in hip.SIDES]
        self.groups["between_legs"] = list(product(*legs))
        self.pairs = {k: np.array(v).T for k, v in self.groups.items()}
        self.limbs = [
            (s, [int(m.joint(s + "_ankle_" + k).qposadr[0]) for k in ("pitch", "roll")]) for s, _ in hip.SIDES
        ]
        self.lowparts = np.array(
            [i for i in names if any(x in names[i] for x in ("ankle_horn", "ankle_base", "ankle_rod"))]
        )

    def place(self, q, solutions, index):
        m, d = self.m, self.d
        d.qpos[:] = q
        mj.mj_fwdPosition(m, d)
        R = d.geom_xmat.reshape(-1, 3, 3)
        for side, s in solutions.items():
            assert np.all(s["feasible"][index])
            bid = m.body(side + "_shank").id
            mat = d.xmat[bid].reshape(3, 3)
            for col, key in enumerate("ab"):
                crank, rod = [m.geom("hw_" + side + "_ankle_" + part + "_" + key).id for part in ("crank", "rod")]
                M = Rotation.from_rotvec([0, s["theta"][index, col], 0]).as_matrix()
                center = ankle.MOTOR[col] / 1000
                d.geom_xpos[crank] = d.xpos[bid] + mat @ (center + M @ (m.geom_pos[crank] - center))
                R[crank] = mat @ M @ (mat.T @ R[crank])
                a, b = s["upper"][index, col], s["lower"][index, col]
                d.geom_xpos[rod] = d.xpos[bid] + mat @ ((a + b) / 2000)
                z = (b - a) / np.linalg.norm(b - a)
                x = np.cross([0, 1, 0], z)
                x /= np.linalg.norm(x)
                R[rod] = mat @ np.stack([x, np.cross(z, x), z], axis=1)

    def run(self, qs, frames, groups, dt=None):
        m, d = self.m, self.d
        solutions = {s: ankle.solve(qs[:, cols]) for s, cols in self.limbs}
        ii, jj = np.concatenate([self.pairs[k] for k in groups], axis=1)
        cut = m.geom_rbound[ii] + m.geom_rbound[jj] + 0.015
        mins = np.full(len(ii), 15.0)
        at = np.zeros(len(ii), dtype=int)
        height = 1e6
        low = self.lowparts
        for index, q in enumerate(qs):
            self.place(q, solutions, index)
            if dt:
                u = np.abs(d.geom_xmat[low, 6:])
                sizes = m.geom_size[low]
                z = d.geom_xpos[low, 2] - np.where(
                    m.geom_type[low] == CAP, sizes[:, 0] + u[:, 2] * sizes[:, 1], (sizes * u).sum(1)
                )
                height = min(height, float(np.min(z) * 1000))
            inds = np.flatnonzero(np.linalg.norm(d.geom_xpos[ii] - d.geom_xpos[jj], axis=1) < cut)
            i, j = ii[inds], jj[inds]
            gap = projections(m, d, i, j)
            # For pairs without a positive separation axis, use MuJoCo convex distance.
            # Parallel, separated boxes can cause GJK zeros. Box vs box SAT is exact for overlap.
            for loc in np.flatnonzero((gap < 0.0001) & ((m.geom_type[i] != BOX) | (m.geom_type[j] != BOX))):
                gap[loc] = mj.mj_geomDistance(m, d, int(i[loc]), int(j[loc]), 0.015, None) * 1000
            idx = gap < mins[inds]
            at[inds[idx]] = index
            mins[inds[idx]] = gap[idx]
        results = {}
        pos = 0
        for tag in groups:
            end = pos + len(self.groups[tag])
            worst = np.argmin(mins[pos:end]) + pos
            results[tag] = dict(
                gap_mm=round(float(mins[worst]), 4),
                pair=[self.names[i] for i in (ii[worst], jj[worst])],
                at=round(float(frames[at[worst]]), 5),
                flagged=[
                    (self.names[ii[k]], self.names[jj[k]], round(float(mins[k]), 4))
                    for k in range(pos, end)
                    if mins[k] < 0.01
                ],
            )
            pos = end
        report = dict(count=len(qs), groups=results)
        if dt:
            report["min_horn_base_or_rod_above_floor_mm"] = height
        return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("poses", nargs="*", type=Path)
    p.add_argument("--stride", type=int, default=10)
    p.add_argument("--output", type=Path, default=ROOT / "checks.json")
    args = p.parse_args()
    test = Check()
    digest = hashlib.sha256(XML.read_bytes()).hexdigest()
    k = np.linspace(-1.1, 1.1, 441)
    Q = np.tile(test.home, (len(k), 1))
    for side, _ in hip.SIDES:
        Q[:, test.m.joint(side + "_knee").qposadr[0]] = k
    results = dict(
        xml_sha256=digest,
        method="Home and knee sweep in radians with both knees at the same angle, other joints home. Traces use time in seconds. Dynamic rods and cranks repositioned from ankle.solve on both legs. Positive gaps indicate separation, capped at 15 mm. For boxes use separating axes, for round shapes use exact projections on sampled axes and MuJoCo distance for unresolved pairs. Gaps are conservative screens, not machining tolerances.",
        scope="Knee checks thigh and femur vs shank excluding driven and idler mating planes. Ankle checks U-joint vs shank and horn/base vs shank and U-joint. Linkage checks rotating crank and rods vs shank excluding crank shaft joint. Opposite legs compare all hw_ pairs, including feet. Floor heights include added foot hardware and rods. Hip checks use separately sampled poses with rods in neutral. No shell, cable, fastener, restitution or structural compliance checks.",
        stride=args.stride,
        knee=test.run(Q, k, ["knee"]),
        traces={},
    )
    print("Knee", results["knee"], flush=True)
    for path in args.poses:
        with np.load(path) as z:
            assert digest == str(z["xml_sha256"])
            q = z["qpos"][:: args.stride]
            dt = float(z["dt"])
        result = test.run(q, np.arange(len(q)) * args.stride * dt, list(test.groups), dt)
        results["traces"][path.stem] = result
        print(path.stem, result, flush=True)
    results["hips"] = hip.sweep(ET.parse(XML).getroot(), steps=41)
    p = args.output
    p.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
