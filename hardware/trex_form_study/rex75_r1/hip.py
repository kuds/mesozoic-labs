"""75-M-H-10 hip packaging concept. Millimetres in the plate table, SI in MJCF."""

import xml.etree.ElementTree as ET

import numpy as np

# Original study stage1/models/75-M-H-10/75-M-H-10.json ledger (per side)
OLD_ROLL = 0.08428142652764052
PELVIS = 0.2173156351970927
THIGH = 0.12213301500000005
RHO = 2700.0
SIDES = (("left", 1), ("right", -1))


def vec(x):
    return np.fromstring(x, sep=" ")


def fmt(a):
    return " ".join(f"{x:.12g}" for x in a)


def shift(v):
    return (v @ v) * np.eye(3) - np.outer(v, v)


def change(body, edits):
    """Combine signed masses and centroidal tensors by the parallel axis theorem."""
    i = body.find("inertial")
    old = float(i.get("mass"))
    p = vec(i.get("pos"))
    a, b, c, d, e, f = vec(i.get("fullinertia"))
    J = np.array([[a, d, e], [d, b, f], [e, f, c]]) + old * shift(p)
    first = old * p
    mass = old
    for dm, r, inertia in edits:
        mass += dm
        first += dm * r
        J += inertia + dm * shift(r)
    p = first / mass
    J -= mass * shift(p)
    assert np.linalg.eigvalsh(J).min() > 0
    i.attrib.update(pos=fmt(p), mass=str(mass), fullinertia=fmt(J[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]))
    return mass - old


def box_edit(m, p, sz):
    return m, p, m * shift(sz) / 12 * np.eye(3)


def replace(body, name, old_mass, plates):
    g = body.find(f"geom[@name='hw_{name}']")
    ops = [box_edit(-old_mass, vec(g.get("pos")), vec(g.get("size")) * 2)]
    k = list(body).index(g)
    body.remove(g)
    for label, x, y, z, dx, dy, dz in plates:
        p = np.array([x, y, z]) / 1000
        size = np.array([dx, dy, dz]) / 1000
        ops.append(box_edit(float(RHO * np.prod(size)), p, size))
        body.insert(
            k,
            ET.Element(
                "geom",
                name=f"hw_{name}_{label}",
                type="box",
                group="2",
                mass="0",
                rgba="0.32 0.59 0.63 1",
                pos=fmt(p),
                size=fmt(size / 2),
            ),
        )
    return change(body, ops)


def apply(root):
    trunk = root.find(".//body[@name='trunk']")
    changes = {}
    for side, s in SIDES:
        roll = trunk.find(f"body[@name='{side}_roll']")
        thigh = roll.find(f"body[@name='{side}_thigh']")
        # Machine the web and backplate from one stock. X4 output faces the central gap.
        y = 62.4331
        bracket = [
            ("flange", 5.5 * s, 2 * s, 0, 5, 42, 38),
            ("web", 5.5 * s, (23 + y - 4) / 2 * s, 0, 5, y - 4 - 23, 25),
            ("mount", 0, (y - 2) * s, -10.0371, 50, 4, 46),
        ]
        changes[side + "_roll"] = replace(roll, side + "_hip_bracket", OLD_ROLL, bracket)
        # Local pelvis coordinates. Leave a 30 mm slot through each 3 mm side plate.
        rail = [
            ("rear", -89.05135, 36.5 * s, 10.0371, 148.1027, 3, 72),
            ("front", 63.95865, 36.5 * s, 10.0371, 97.9173, 3, 72),
        ]
        for tag, j in [("upper", 1), ("lower", -1)]:
            rail.append((tag, 0, 36.5 * s, 10.0371 + 40 * j, 54, 3, 8))
        changes["pelvis_" + side] = replace(trunk, "pelvis_plate_" + side[0], PELVIS, rail)
        # Move pitch output to the outboard face. Translation leaves centroidal inertia unchanged.
        g = thigh.find(f"geom[@name='hw_{side}_thigh_bracket']")
        before = vec(g.get("pos"))
        after = before * [1, -1, 1]
        g.set("pos", fmt(after))
        changes[side + "_thigh"] = change(thigh, [(-THIGH, before, np.zeros((3, 3))), (THIGH, after, np.zeros((3, 3)))])
    return dict(
        delta_kg=sum(changes.values()),
        by_part_delta_kg=changes,
        material="6061-T6, 2700 kg/m^3. Gross volumes, before bores, fillets and attachment hardware.",
        dimensions_mm=dict(
            roll_face=[5, 42, 38],
            web=[5, 35.4331, 25],
            pitch_backplate=[50, 4, 46],
            central_gap_remaining=6,
            pelvis_window=[30, 72],
            window_bridges=[54, 3, 8],
        ),
        mass_method="Removed original ledger masses and box inertias. Added solid plates with parallel-axis shifts and recomputed roll, thigh and trunk COM and full inertia.",
        load_path="Inward X4 output to integral web through pelvis slot to X6 rear plate, thigh bracket on outboard X6 face.",
        caveats="Nominal interface planes only. Verify flange orientation, bolt circles, tool access, case support, cabling, bearing moments and fatigue in CAD and on a bench.",
    )


def sweep(root, steps=21):
    """Home and single-side hip roll x pitch grid. Distance checks bypass contact exclusions."""
    import mujoco as mj

    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, m.key("home").id)
    names = {i: m.geom(i).name[3:] for i in range(m.ngeom) if m.geom(i).name.startswith("hw_")}
    edited = [
        i
        for i, n in names.items()
        if any(
            k in n
            for k in (
                "hip_bracket",
                "thigh_bracket",
                "pelvis_plate",
                "hip_roll_motor",
                "hip_pitch_motor",
                "hip_roll_support",
                "pitch_spacer",
                "yaw_anchor",
            )
        )
    ]

    def interface(a, b):
        if "hip_roll_support" in a + b:
            return "hip_roll_motor" in a + b or "pelvis_plate_" in a + b
        if a.startswith("pelvis_plate_") and a[:14] == b[:14]:
            return True
        if a.split("_")[0] != b.split("_")[0]:
            return False
        a, b = a.split("_", 1)[1], b.split("_", 1)[1]
        if "hip_bracket" in a and "hip_bracket" in b:
            return True
        return frozenset((a, b)) in [
            frozenset(p)
            for p in [
                ("hip_bracket_flange", "hip_roll_motor"),
                ("hip_bracket_web", "hip_roll_motor"),
                ("hip_bracket_mount", "hip_pitch_motor"),
                ("thigh_bracket", "hip_pitch_motor"),
                ("thigh_bracket", "pitch_spacer"),
                ("pitch_spacer", "hip_pitch_motor"),
                ("thigh_bracket", "yaw_anchor"),
                ("yaw_anchor", "hip_yaw_motor"),
            ]
        ]

    pairs = [
        (i, j, interface(names[i], names[j])) for i in edited for j in names if i != j and (j not in edited or i < j)
    ]
    ii, jj, _ = map(np.array, zip(*pairs))
    reach = m.geom_rbound[ii] + m.geom_rbound[jj] + 0.012
    boxes = (m.geom_type[ii] == mj.mjtGeom.mjGEOM_BOX) & (m.geom_type[jj] == mj.mjtGeom.mjGEOM_BOX)

    def box_gaps(idx):
        # All 15 separating axes. Positive projections lower-bound Euclidean clearance.
        i, j = ii[idx], jj[idx]
        R = d.geom_xmat.reshape(-1, 3, 3)
        u, v = R[i].transpose(0, 2, 1), R[j].transpose(0, 2, 1)
        w = np.cross(u[:, :, None, :], v[:, None, :, :]).reshape(-1, 9, 3)
        axes = np.concatenate((u, v, w), axis=1)
        lengths = np.linalg.norm(axes, axis=2)
        valid = lengths > 1e-8
        axes /= np.where(valid, lengths, 1)[:, :, None]
        dist = np.abs(np.einsum("ijk,ik->ij", axes, d.geom_xpos[i] - d.geom_xpos[j]))
        for rows in (i, j):
            dist -= np.einsum("ijk,ik->ij", abs(axes @ R[rows]), m.geom_size[rows])
        return np.max(np.where(valid, dist, -np.inf), axis=1) * 1000

    def probe(best, pose):
        mj.mj_forward(m, d)
        flag = np.linalg.norm(d.geom_xpos[ii] - d.geom_xpos[jj], axis=1) < reach
        hits = np.flatnonzero(flag & boxes)
        gaps = dict(zip(hits, box_gaps(hits)))
        for k in np.flatnonzero(flag):
            i, j, mates = pairs[k]
            v = gaps[k] if boxes[k] else mj.mj_geomDistance(m, d, i, j, 0.012, None) * 1000
            key = names[i] + " / " + names[j]
            if key not in best or best[key][0] > v:
                best[key] = [round(float(v), 4), pose, mates]

    home, rom = {}, {}
    probe(home, ["home"])
    q = d.qpos.copy()
    for side, _ in SIDES:
        roll, pitch = (m.joint(side + "_hip_" + k) for k in ("roll", "pitch"))
        d.qpos[:] = q
        for a in np.linspace(*roll.range, steps):
            for b in np.linspace(*pitch.range, steps):
                d.qpos[roll.qposadr[0]] = a
                d.qpos[pitch.qposadr[0]] = b
                probe(rom, [side, round(float(a), 5), round(float(b), 5)])
        d.qpos[:] = q
        yaw = m.joint(side + "_hip_yaw")
        for a in np.linspace(*yaw.range, steps):
            d.qpos[yaw.qposadr[0]] = a
            probe(rom, [side, "yaw", round(float(a), 5)])

    def report(best):
        return {key: best[key] for key in sorted(best, key=lambda k: best[k][0]) if best[key][0] < 8}

    def stats(best):
        nonmating = {k: v[0] for k, v in best.items() if not v[2]}
        key = min(nonmating, key=nonmating.get)
        return dict(
            nearest=key,
            minimum_nonmating_mm=nonmating[key],
            overlaps_mm={k: v[0] for k, v in best.items() if v[0] < -0.01},
        )

    return dict(
        home=report(home),
        rom=report(rom),
        summary=dict(home=stats(home), rom=stats(rom)),
        method=dict(
            samples_per_axis=steps,
            poses=1 + 2 * (steps**2 + steps),
            scope="Per leg roll x pitch end-to-end grid and separate yaw sweep, other joints home. Only checks pairs involving hip plates, roll or pitch drives vs hw_ geoms.",
            algorithm="MuJoCo geomDistance except oriented boxes, where 15 separating axes give a conservative gap. Values below 8 mm shown as [mm, pose in radians, intended interface]. Contacts within 0.01 mm counted as touching.",
            caveats="No swept-volume proof, shell or cable checks. Plate pieces share edges. Roll web and flange meet output plane, pitch backplate meets rear plane. Outboard thigh bracket retains 1 mm to installed pitch envelope for an adapter.",
        ),
    )


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    path = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent / "input/archived.xml"
    model = ET.parse(path).getroot()
    result = apply(model)
    print(json.dumps(dict(design=result, checks=sweep(model)), indent=2))
