"""Revision R1 of 75-M-H-10. SI in the XML, mm in the fabrication-envelope tables."""

import csv
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import hip
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "input/archived.xml"
LEDGER = HERE / "input/archived.json"
SHA = "0517e4d3c00899bc49a044b0d89902c2b78b63dcf206e9ded8e0b9396e881c7c"
Y = np.array([0.0, 1.0, 0.0])
GREEN = "0.025 0.47 0.46 1"
GOLD = "0.88 0.43 0.08 1"
AL = 2700.0


def unit(a):
    return a / np.linalg.norm(a)


def body_mass(root):
    return sum(float(i.get("mass")) for i in root.iter("inertial"))


def old_entry(row, sign=-1):
    return sign * row["mass_kg"], np.array(row["com_body"]), sign * np.array(row["inertia_body"])


def add(body, ops, dims, label, center, size, axis, color=GREEN):
    # Local z is the length direction. x and y span each box section.
    z = unit(axis)
    x = unit(np.cross(Y, z)) if abs(z @ Y) < 0.95 else np.array([1.0, 0.0, 0.0])
    R = np.column_stack((x, np.cross(z, x), z))
    p = np.array(center) / 1000
    a = np.array(size) / 1000
    if len(a) == 3:
        shape = "box"
        m = AL * np.prod(a)
        inertia = np.diag((a @ a - a * a) * m / 12)
    else:
        shape = "cylinder"
        r, h = a[0] / 2, a[1]
        m = AL * np.pi * r * r * h
        inertia = np.diag([3 * r * r + h * h, 3 * r * r + h * h, 6 * r * r]) * m / 12
    q = Rotation.from_matrix(R).as_quat(scalar_first=True)
    name = "hw_" + body.get("name").split("_")[0] + "_" + label
    body.insert(
        2,
        ET.Element(
            "geom",
            name=name,
            type=shape,
            group="2",
            mass="0",
            rgba=color,
            pos=hip.fmt(p),
            size=hip.fmt(a / 2),
            quat=hip.fmt(q),
        ),
    )
    ops.append((float(m), p, R @ inertia @ R.T))
    dims.append(dict(name=name, shape=shape, dimensions_mm=hip.fmt(size), mass_g=round(m * 1000, 3)))


def linkage(rows, side, shin, h, dims):
    # Static packaging representation. ankle.py solves actual rigid-link closure separately.
    pins = {}
    distal = hip.vec(shin.find("body").get("pos")) * 1000
    foot = shin.find("body/body")
    foot_ops = []
    for key, j in [("a", 1), ("b", -1)]:
        row = rows[side + "_ankle_rod_" + key]
        a = 1000 * np.array(rows[side + "_ankle_motor_" + key]["com_body"]) + [-55, 56 * j, 0]
        b = distal + [-55, 56 * j, 14]
        center = a + [55, -56 * j, 0]
        add(shin, h, dims, "ankle_extension_" + key, center + 41.25 * j * Y, [18, 15.5], Y, GOLD)
        add(shin, h, dims, "ankle_crank_" + key, center + [-27.5, 50.5 * j, 0], [12, 3, 67], [-1.0, 0.0, 0.0], GOLD)
        add(foot, foot_ops, dims, "ankle_horn_" + key, [-34, 47.5 * j, 9], [20, 3, 56], [-1.0, 0.0, 0.0])
        add(foot, foot_ops, dims, "ankle_base_" + key, [-14, 34 * j, -0.5519], [14, 24, 14], [0.0, 0.0, 1.0])
        g = shin.find(f"geom[@name='hw_{side}_ankle_rod_{key}']")
        del g.attrib["pos"], g.attrib["quat"]
        g.set("fromto", hip.fmt(np.r_[a, b] / 1000))
        g.set("size", "0.003")
        g.set("rgba", GOLD)
        # Solid 6 mm rod section at the same linear density as the archived rod.
        L = np.linalg.norm(b - a) * 0.001
        z = unit(b - a)
        mass = row["mass_kg"] * L / (2 * row["size"][1])
        inertia = (np.eye(3) - np.outer(z, z)) * (L**2 + 3 * 0.003**2) / 12 + np.outer(z, z) * 0.003**2 / 2
        h.extend([old_entry(row), (mass, (a + b) / 2000, inertia * mass)])
        dims.append(
            dict(
                name=g.get("name"),
                shape="rod, centres",
                dimensions_mm=hip.fmt([6, L * 1000]),
                mass_g=round(mass * 1000, 3),
            )
        )
        pins[key] = dict(upper_mm=a.tolist(), lower_mm=b.tolist(), rod_mm=L * 1000)
    return pins, hip.change(foot, foot_ops)


def leg(root, rows, side, s, dims):
    fem = root.find(f".//body[@name='{side}_femur']")
    shin = fem.find(f"body[@name='{side}_shank']")

    def remove(body, names):
        ops = []
        for name in names:
            key = side + "_" + name
            body.remove(body.find(f"geom[@name='hw_{key}']"))
            ops.append(old_entry(rows[key]))
        return ops

    f = remove(fem, ["knee_rod", "femur_plate0", "femur_plate1"])
    h = remove(shin, ["tibia_plate0", "tibia_plate1"])
    thigh = root.find(f".//body[@name='{side}_thigh']")
    k = hip.vec(shin.get("pos")) * 1000
    u = unit(k)
    L = np.linalg.norm(k)
    g = fem.find(f"geom[@name='hw_{side}_knee_motor']")
    motor = rows[side + "_knee_motor"]
    f.extend([old_entry(motor), (motor["mass_kg"], k / 1000, np.array(motor["inertia_body"]))])
    travel = np.linalg.norm(k - hip.vec(g.get("pos")) * 1000)
    g.set("pos", hip.fmt(k / 1000))
    g.set("rgba", GOLD)

    # X4 centered on the knee, fixed to a medial plate. Outboard face drives the shank.
    # Opposite pivot represents a separately supported idler. It shares the hinge axis.
    def upper(*args):
        add(fem, f, dims, *args)

    def lower(*args):
        add(shin, h, dims, *args)

    thigh_ops = []
    add(thigh, thigh_ops, dims, "pitch_spacer", 18 * u + 37.25 * s * Y, [25, 1], Y)
    add(thigh, thigh_ops, dims, "yaw_anchor", 46.5 * u + 8.875 * s * Y, [38, 57.75, 4], u)
    upper("yaw_adapter", 119.5 * u, [32, 8], u)
    upper("femur_cap", 125.5 * u, [32, 79, 4], u)
    for j, end, width in [(-1, L + 21, 42), (1, L - 35, 30)]:
        label = "femur_rear" if j == -1 else "femur_outer"
        upper(label, (127.5 + end) / 2 * u + j * s * 37.5 * Y, [width, 4, end - 127.5], u)
    upper("femur_tie", (L - 44) * u, [10, 71], Y)
    upper("knee_case_seat", k - 34.5 * s * Y, [39, 2], Y)
    # Existing bearing allowance remains in the ledger. These cylinders are interface stock.
    lower("knee_output", 38.125 * s * Y, [32, 9.25], Y, GOLD)
    lower("knee_idler", -41.125 * s * Y, [24, 3.25], Y, GOLD)
    # Side plates clear the X4 and ankle rods. The rear ears support opposite motor faces.
    T = 2 * np.array(rows[side + "_tibia_plate0"]["com_body"]) * 1000
    T[1] = 0
    t = unit(T)
    back = unit(np.cross(Y, t))
    arm = np.linalg.norm(T)
    pins, foot_delta = linkage(rows, side, shin, h, dims)
    # Give each hock pin a land at both ends. Recess the lower end from the rotating joint.
    for idx in (0, 1):
        key = "metatarsus_plate" + str(idx)
        h.extend(remove(shin, [key]))
        old = rows[side + "_" + key]
        pos = np.array(old["com_body"]) * 1000
        direction = unit((pos - T) * [1, 0, 1])
        lower(key, pos - 6 * direction, [24, 3, old["size"][2] * 1e3 + 4], direction)
    for j in (1, -1):
        suffix = "pos" if j == 1 else "neg"
        lower("tibia_" + suffix, (arm - 12) / 2 * t + 45 * j * Y, [24, 4.5, arm + 28], t)
        lower("knee_lug_" + suffix, -1 * t + 45 * j * Y + 16 * back, [8, 4.5, 38], t)
        lower("knee_lug2_" + suffix, -1 * t + 45 * j * Y - 16 * back, [8, 4.5, 38], t)
        lower("hock_tie_" + suffix, T + j * 27.325 * Y, [12, 30.85], Y)
    lower("tibia_tie", 48 * t, [12, 85.5], Y)
    for key, j in [("a", -1), ("b", 1)]:
        pos = np.array(rows[side + "_ankle_motor_" + key]["com_body"]) * 1e3
        lower("ankle_ear_" + key, pos - 6 * back + 45 * j * Y, [44, 4.5, 32], t)
        lower("ankle_seat_" + key, pos + 38.125 * j * Y, [28, 9.25], Y)
    return dict(
        thigh_delta_kg=hip.change(thigh, thigh_ops),
        pins=pins,
        foot_delta_kg=foot_delta,
        femur_delta_kg=hip.change(fem, f),
        shank_delta_kg=hip.change(shin, h),
        motor_translation_mm=float(travel),
        motor_mass_kg=motor["mass_kg"],
    )


def build():
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == SHA
    root = ET.parse(SOURCE).getroot()
    rows = {r["name"]: r for r in json.loads(LEDGER.read_text())["rows"]}
    root.set("model", "trex_75-M-H-10_coaxial_R1")
    original = body_mass(root)
    hips = hip.apply(root)
    dims = []
    legs = {side: leg(root, rows, side, s, dims) for side, s in hip.SIDES}
    # Retain the non-volume part of the old empirical pelvis allowance for mounting hardware.
    trunk = root.find(".//body[@name='trunk']")
    fittings = []
    for key in "lr":
        row = rows["pelvis_plate_" + key]
        dm = row["mass_kg"] - AL * np.prod(row["size"])
        fittings.append((dm, np.array(row["com_body"]), np.array(row["inertia_body"]) * dm / row["mass_kg"]))
    # Rear case plates spanning both side rails, charged against that allowance.
    allowance = sum(edit[0] for edit in fittings)
    supports = []
    axis = np.array([np.cos(np.deg2rad(5)), 0, -np.sin(np.deg2rad(5))])
    for side, s in hip.SIDES:
        pos = hip.vec(trunk.find(f"geom[@name='hw_{side}_hip_roll_motor']").get("pos")) * 1e3
        add(trunk, supports, dims, "hip_roll_support_" + side, pos + 35 * s * axis, [42, 70, 3], axis)
    fraction = 1 - sum(op[0] for op in supports) / allowance
    assert 0 < fraction < 1
    hips["undrawn_mount_allowance_kg"] = fraction * allowance
    hips["support_and_mounts_kg"] = hip.change(
        trunk, supports + [(dm * fraction, r, inertia * fraction) for dm, r, inertia in fittings]
    )
    move = []
    for key in ("battery", "battery_cassette"):
        dm, location, inertia = old_entry(rows[key], 1)
        new = location + [-0.004, 0, 0]
        trunk.find(f"geom[@name='hw_{key}']").set("pos", hip.fmt(new))
        move.extend([(-dm, location, -inertia), (dm, new, inertia)])
    hip.change(trunk, move)
    hips["cassette_translation_mm"] = [-4, 0, 0]
    delta = body_mass(root) - original
    # Keep the study's 6% integration reserve, at the archived reserve position.
    r = old_entry(rows["integration_reserve"], 1)
    extra = delta * 0.06 / 0.94
    hip.change(root.find(".//body[@name='trunk']"), [(extra, r[1], r[2] * extra / r[0])])
    assert abs(body_mass(root) - original - delta / 0.94) < 1e-8
    ET.indent(root)
    xml = ET.tostring(root, encoding="unicode") + "\n"
    m = mj.MjModel.from_xml_string(xml)
    assert m.nu == 14 and m.nq == 21 and np.min(m.body_inertia[1:]) > 0
    (HERE / "rex75.xml").write_bytes(xml.encode())
    with (HERE / "leg_stock.csv").open("w", newline="") as file:
        w = csv.DictWriter(file, lineterminator="\n", fieldnames=list(dims[0]))
        w.writeheader()
        w.writerows(dims)
    manifest = dict(
        original_sha256=SHA,
        xml_sha256=hashlib.sha256(xml.encode()).hexdigest(),
        mass_before_kg=original,
        mass_kg=body_mass(root),
        integration_reserve_change_kg=extra,
        hips=hips,
        legs=legs,
        stock_density_kg_m3=AL,
    )
    (HERE / "revision.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return root


if __name__ == "__main__":
    build()
    print((HERE / "revision.json").read_text())
