"""Independent four-foot checks and loss of leg power. Table units are SI unless marked."""

import csv
import sys
from math import atan2, degrees, pi

import mujoco as mj
import numpy as np

if __package__:
    from .trials import CASES, CORNERS, GAITS, build
else:
    from trials import CASES, CORNERS, GAITS, build


def evaluate(case, diagonal_deg=0.0):
    m = build(case, GAITS["stand"])
    d = mj.MjData(m)
    dt = m.opt.timestep
    # Shorten LF and RH, lengthen RF and LH to stress diagonal load sharing.
    d.ctrl[[2, 5, 8, 11]] = diagonal_deg * pi / 180 * np.array([1, -1, -1, 1])
    mj.mj_step(m, d, nstep=round(10 / dt))
    mj.mj_forward(m, d)
    com = d.subtree_com[m.body("chassis").id].copy()
    feet = np.array([d.geom(c + "_sole").xpos for c in CORNERS])
    loads = np.array([d.sensor(c + "_normal_load").data[0] for c in CORNERS])
    gap = min(feet[::2, 1].min() - com[1], com[1] - feet[1::2, 1].max())
    row = dict(
        case=case.name,
        diagonal_deg=diagonal_deg,
        mass_kg=m.body_mass.sum(),
        crown_mm=1000 * d.site("frill_crown").xpos[2],
        com_x_mm=1000 * (com[0] - d.xpos[1, 0]),
        com_z_mm=1000 * com[2],
        side_gap_mm=gap * 1000,
        side_angle_deg=degrees(atan2(gap, com[2])),
        front_share=sum(loads[:2]) / loads.sum(),
        min_share=min(loads) / loads.sum(),
        normal_sum_BW=loads.sum() / (9.81 * m.body_mass.sum()),
        knee_Nm=max(abs(d.actuator_force[[8, 11]])),
        elbow_Nm=max(abs(d.actuator_force[[2, 5]])),
    )
    if not diagonal_deg:
        # Remove leg motor forces, retain gravity, joint limits, damping, dry
        # friction and passive armature. This is one possible unbraked coast.
        height = d.xpos[1, 2]
        m.actuator_gainprm[:12] = 0
        m.actuator_biasprm[:12] = 0
        bottom = height
        peak = 0.0
        for _ in range(round(2 / dt)):
            mj.mj_step(m, d)
            bottom = min(bottom, d.xpos[1, 2])
            peak = max(peak, abs(d.actuator_velocity[:12]).max())
        row.update(cut_max_drop_mm=(height - bottom) * 1000, cut_max_rpm=peak * 30 / pi)
    return {k: round(float(v), 6) if k != "case" else v for k, v in row.items()}


if __name__ == "__main__":
    rows = [
        evaluate(c, e)
        for c in CASES
        if c.name in {"as_drawn", "old_matched", "design", "hind_X6"}
        for e in (0, 0.5, 1, -0.5, -1)
    ]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
