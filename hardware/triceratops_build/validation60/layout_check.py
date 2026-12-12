"""Geometry review of the 60 cm build, using the existing moving-pushrod checker.

Run from this directory. No XML or study result is overwritten.
"""

import argparse
import itertools
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

if __package__:
    from .layout import MODEL, repack, upgrade_hind
else:
    from layout import MODEL, repack, upgrade_hind

sys.path.insert(0, str(MODEL.parents[1]))
import check_packaging60 as cp  # noqa: E402


def model(variant="repacked"):
    """In the two probe cases enlarge the housings only, without moving their mounts."""
    root = ET.parse(MODEL).getroot()
    if variant != "adopted":
        repack(root)
    if variant == "upgraded":
        upgrade_hind(root)
    elif variant in ("probe_hind", "probe_all"):
        for geom in root.iter("geom"):
            name = geom.get("name", "")
            if variant == "probe_hind" and "_hind_" not in name:
                continue
            if name.endswith(("x4_pitch_stator", "x4_flexion_stator")):
                # Keep the cylinder's centre and axis. Name identifies the original station.
                ends = np.fromstring(geom.get("fromto"), sep=" ").reshape(2, 3)
                ends[:, 1] = ends[:, 1].mean() + np.array([-0.03375, 0.03375])
                geom.set("fromto", " ".join(map(str, ends.ravel())))
                geom.set("size", ".040")
    elif variant not in ("adopted", "repacked"):
        raise ValueError(variant)
    return cp.with_probe_rods(MODEL, root)


def gap(m, d, a, b):
    """Signed gap in mm. Non-box queries are capped at 50 mm."""
    return 1000 * cp.measure(m, d, m.geom(a).id, m.geom(b).id)


def neutral(m):
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    solids = [m.geom(g).name for g in cp.solid_geoms(m) if "limb_cover" not in m.geom(g).name]
    drives = [g for g in solids if g.endswith("_stator")]
    hits = {}
    for a, b in itertools.product(drives, solids):
        if a != b and (mm := gap(m, d, a, b)) < -0.1:
            hits[a, b] = mm
    print(f"Mass {m.body_mass.sum():.6f} kg, COM {np.round(1000 * d.subtree_com[1], 2)} mm")
    print(f"Tail pitch gravity load {d.joint('tail_pitch').qfrc_bias[0]:.3f} N m")
    print(f"{len({a for a, _ in hits})} of {len(drives)} drive housings penetrated")
    for (a, b), mm in hits.items():
        print(f"  {mm:6.2f} mm  {a} / {b}")
    for a, b in (
        ("gtech_6s_3300_1", "gtech_6s_3300_2"),
        ("gtech_6s_3300_1", "removable_service_tray"),
        ("nvme_and_vibration_tray", "pilz_relay_contactor_watchdog_radio_rx"),
        ("teensy41_can_carriers_x2", "pilz_relay_contactor_watchdog_radio_rx"),
        ("trunk_imu", "drive_bay_blowers_and_ducts"),
    ):
        print(f"  {gap(m, d, a, b):6.2f} mm  {a} / {b}")
    for label, pairs in (
        ("drive-to-drive", itertools.combinations(drives, 2)),
        ("battery-to-drive", itertools.product(("gtech_6s_3300_1", "gtech_6s_3300_2"), drives)),
    ):
        mm, a, b = min((gap(m, d, a, b), a, b) for a, b in pairs)
        print(f"  {mm:6.2f} mm  {label} minimum, {a} / {b}")
    return hits


def battery_probe():
    """Fit both packs at the listed maximum dimensions, keeping the nominal centres."""
    root = ET.parse(MODEL).getroot()
    repack(root)
    for side in (1, 2):
        root.find(f".//geom[@name='gtech_6s_3300_{side}']").set("size", ".0715 .022 .0225")
    m = cp.with_probe_rods(MODEL, root)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    pack = "gtech_6s_3300_1"
    return sorted(
        (gap(m, d, pack, m.geom(g).name), m.geom(g).name) for g in cp.solid_geoms(m) if m.geom(g).name != pack
    )[:4]


def pilz_probe():
    """Clearance of relay plus local allowance, replacing the aggregate safety block."""
    root = ET.parse(MODEL).getroot()
    repack(root)
    name = "pilz_relay_contactor_watchdog_radio_rx"
    relay = root.find(f".//geom[@name='{name}']")
    relay.set("size", ".07 .055 .015")
    relay.set("pos", ".020 0 -.063")
    m = cp.with_probe_rods(MODEL, root)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return min((gap(m, d, name, m.geom(g).name), m.geom(g).name) for g in cp.solid_geoms(m) if m.geom(g).name != name)


def drive_sweep(m, steps):
    """Minimum distances from the moving drives to both packs and to their own hip housings."""
    d = mujoco.MjData(m)
    results = {"pack": 50.0, "drive": 50.0}
    for c in cp.CORNERS:
        joints = [m.joint(f"{c}_{axis}").id for axis in ("roll", "pitch")]
        drives = [
            m.geom(i).name
            for i in cp.solid_geoms(m)
            if m.geom(i).name.startswith(c) and m.geom(i).name.endswith("_stator")
        ]
        for q in itertools.product(*(np.linspace(*m.jnt_range[j], steps) for j in joints)):
            cp.set_pose(m, d, joints, q)
            for a, b in itertools.combinations(drives, 2):
                results["drive"] = min(results["drive"], gap(m, d, a, b))
            for a, b in itertools.product(drives, ("gtech_6s_3300_1", "gtech_6s_3300_2")):
                results["pack"] = min(results["pack"], gap(m, d, a, b))
    print(f"  Grid minimum within a leg {results['drive']:.2f} mm, pack-to-drive {results['pack']:.2f} mm")
    return results


def sweep(m, steps):
    """Retain raw penetrations, including mating parts, so intended joints can be inspected."""
    d = mujoco.MjData(m)
    solid = cp.solid_geoms(m)
    chassis = [g for g in solid if m.geom_bodyid[g] == m.body("chassis").id]
    legs = set().union(*(cp.leg_body_ids(m, c) for c in cp.CORNERS))
    rest = [g for g in solid if m.geom_bodyid[g] not in legs]
    pairs = cp.bay(m, d)
    pairs.extend(cp.body_sweep(m, d, ("tail",), ("tail_yaw", "tail_pitch"), chassis, steps))
    pairs.extend(cp.body_sweep(m, d, ("head", "head_yaw"), ("neck_pitch", "neck_yaw"), chassis, steps))
    for c in cp.CORNERS:
        own, linkage = cp.leg(m, d, c, rest, steps)
        pairs.extend(own)
        pairs.extend(linkage["moving_rod"])
    print("  Penetrations below -0.1 mm including new mounts, excluding declared joints and cover or sole proxies")
    for p in pairs:
        names = p["a"] + p["b"]
        if p["class"] == "joint" and "_stator" not in names:
            continue
        if p["min_mm"] < -0.1 and p["class"] != "foot shape" and "limb_cover" not in names:
            print(f"  {p['min_mm']:6.2f} mm  {p['a']} / {p['b']} at {p['at_deg']}")
    return pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=9, help="Grid points per joint, minimum 2")
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("Use at least two grid points")
    for variant in ("adopted", "repacked", "probe_hind", "probe_all", "upgraded"):
        print(variant)
        m = model(variant)
        neutral(m)
        drive_sweep(m, args.steps)
        if variant in ("repacked", "upgraded"):
            sweep(m, args.steps)
    for mm, part in battery_probe():
        print(f"Max-size pack clearance at neutral {mm:.2f} mm to {part}")
    mm, part = pilz_probe()
    print(f"Relay-only probe clearance at neutral {mm:.2f} mm to {part}")
