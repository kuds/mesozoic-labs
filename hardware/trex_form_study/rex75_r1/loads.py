"""Ankle shaft and axial load sensitivity using the nonlinear kinematic Jacobian."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from ankle import TARGET, solve

ROOT = Path(__file__).resolve().parent


def rms5(t, dt):
    squared = np.r_[0, np.cumsum(t**2)]
    k = round(5 / dt)
    if k >= len(squared):
        return None
    return float(np.sqrt(max(squared[k:] - squared[:-k]) / k))


def loads(path):
    with np.load(path) as d:
        assert str(d["xml_sha256"]) == hashlib.sha256((ROOT / "rex75.xml").read_bytes()).hexdigest()
        dt = float(d["dt"])
        names = list(d["actuator"])
        for side, index in [("left", 13), ("right", 19)]:
            q = d["qpos"][:-1, index : index + 2]
            s = solve(q)
            assert s["feasible"].all()
            old = d["torque_nm"][:, [names.index(side + "_ankle_" + k + "_servo") for k in "ab"]]
            joint = old @ TARGET
            J = s["J"]
            shaft = np.linalg.solve(J.transpose(0, 2, 1), joint[..., None])[..., 0]
            assert np.allclose(np.einsum("nji,nj->ni", J, shaft), joint, atol=1e-9)
            for i, k in enumerate("ab"):
                r = shaft[:, i]
                force = abs(r * 1000 / s["lever"][:, i])
                # N, mm. Pin-ended ideal solid rod. Al E = 69 GPa.
                pcrit = np.pi**2 * 69000 * (np.pi * 6**4 / 64) / s["lengths"][i] ** 2
                # Conservative absolute axial magnitude regardless of sign.
                # Gross in-plane section 3 x 12 mm and assumed full 55 mm torque arm.
                yield dict(
                    run=path.stem,
                    side=side,
                    rod=k,
                    rod_mm=s["lengths"][i],
                    max_jacobian_condition=max(np.linalg.cond(J)),
                    reference_peak_nm=max(abs(old[:, i])),
                    corrected_peak_nm=max(abs(r)),
                    reference_5s_nm=rms5(old[:, i], dt),
                    corrected_5s_nm=rms5(r, dt),
                    absolute_axial_peak_N=max(force),
                    ideal_pinned_euler_N=pcrit,
                    gross_crank_bending_mpa=max(abs(r)) * 1000 / (3 * 12**2 / 6),
                    max_motor_speed_rad_s=max(abs(np.diff(s["theta"][:, i]) / dt)),
                )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("poses", type=Path, nargs="+")
    p.add_argument("--output", type=Path, default=ROOT / "ankle_loads.csv")
    args = p.parse_args()
    rows = [row for f in args.poses for row in loads(f)]
    with args.output.open("w", newline="") as fp:
        w = csv.DictWriter(fp, lineterminator="\n", fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
