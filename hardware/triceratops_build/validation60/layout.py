"""Repack a copy of the 60 cm build. Envelope study only, dimensions in mm."""

import xml.etree.ElementTree as ET
from functools import partial
from pathlib import Path

MODEL = Path(__file__).resolve().parents[1] / "sim/generated/trike60_C_closed_capsule_fore128.xml"

# Keep the battery pair on the low shelf. Separate compute, radio, power and fan blocks.
BAY = {
    "orion_jr2": (40, 0, 37),
    "hall_and_tap_harness": (-47.25, 0, -27),
    "gtech_6s_3300_1": (-133, 26, -59),
    "gtech_6s_3300_2": (-133, -26, -59),
    "jetson_orin_nano_super_kit": (-130, 0, 0),
    "nvme_and_vibration_tray": (-130, 0, -20.5),
    "teensy41_can_carriers_x2": (35, 0, -4),
    "power_board_diode_or_precharge_clamp": (142, 0, -65),
    "dc_dc_rails_and_pack_monitor": (142, 0, -27),
    "io_and_sensor_carriers": (-151, 0, 42),
    "audio_and_servo_bus_adapter": (-83, 0, 42),
    "pilz_relay_contactor_watchdog_radio_rx": (30, 0, -58),
    "reserve_small_parts_est": (137, 0, 2),
    "drive_bay_blowers_and_ducts": (169, 0, 29),
}


def _set_mm(root, name, attr, *values, tag="geom"):
    part = root.find(f".//{tag}[@name='{name}']")
    if part is None:
        raise ValueError(f"Missing {name} in 60 cm XML")
    part.set(attr, " ".join(f"{v / 1000:.12g}" for v in values))


def repack(root: ET.Element) -> None:
    """Mutate the build's MJCF before compilation, keeping the leg joint frames and ranges unchanged."""

    set_mm = partial(_set_mm, root)
    if root.find(".//geom[@name='orion_jr2']") is not None:
        raise ValueError("Expected the original build XML before repacking")
    chassis = root.find(".//body[@name='chassis']")
    # Sizes are MJCF half-extents in metres, masses in kg. See LAYOUT.md
    # for the source of the Orion box and the assumed Hall/loom allowance.
    for name, size, mass in (
        ("orion_jr2", ".09068 .050925 .01905", ".21"),
        ("hall_and_tap_harness", ".012 .018 .010", ".09"),
    ):
        ET.SubElement(chassis, "geom", name=name, size=size, mass=mass, type="box", material="power")
    set_mm("trunk_imu", "pos", -36, 0, -5)
    set_mm("imu", "pos", -36, 0, -5, tag="site")
    # The rear mounts now occupy the old tail sweep. Keep the tip at -648 mm
    # by scaling the 485 mm source mesh to a 253 mm horizontal projection.
    root.find(".//mesh[@name='tail_fairing']").set("scale", "0.5216494845 0.8 0.8")
    set_mm("tail", "pos", -395, 0, 0, tag="body")
    set_mm("tail_tip", "pos", -253, 0, -72, tag="site")
    set_mm("xl430_w250_tail_yaw_case", "pos", -348, 0, 0)
    set_mm("neck_cradle", "fromto", 218, 0, 0, 302, 0, 65)
    for name, position in BAY.items():
        set_mm(name, "pos", *position)
    for name in ("removable_service_tray", "service_tray_contact"):
        set_mm(name, "pos", 0, 0, -88)
        set_mm(name, "size", 202, 60, 4)
    set_mm("oak_d_usb_c_lock_cable", "fromto", 186.6, 0, 65, 100, 0, 65)
    # Lift the lower rear hem clear of the inboard cranks.
    for rib in root.findall(".//geom[@name]"):
        if rib.get("name").startswith("PA11_rib_4_"):
            rib.set("fromto", rib.get("fromto").replace("0.204", "0.225"))
        if rib.get("name").startswith(("PA11_rib_1_", "PA11_rib_2_")):
            coords = [float(v) for v in rib.get("fromto").split()]
            for i in (2, 5):
                coords[i] = 0.037 + 0.051 * (coords[i] + 0.0314638) / 0.1194638
            rib.set("fromto", " ".join(str(v) for v in coords))
    set_mm("pelvic_crossmember", "fromto", -211, -75, 4, -211, 75, 4)
    set_mm("shoulder_crossmember", "fromto", 211, -75, 0, 211, 75, 0)
    set_mm("xl430_w250_tail_pitch_case", "pos", -40, 0, 0)
    for side, s in (("left", 1), ("right", -1)):
        set_mm(f"{side}_shell_seam", "fromto", -208, 96.8 * s, 37, 99, 96.8 * s, 37)
        set_mm(f"6061_{side}_rail", "fromto", -211, 75 * s, -12, 211, 75 * s, -12)
        set_mm(f"{side}_can_and_power_loom", "fromto", -184, 60 * s, 8, 184, 60 * s, 8)
        for stay, x in (("-0.255", -202), ("0.095", 180)):
            set_mm(f"tray_stay_{stay}_{s}", "fromto", x, 57 * s, -88, x, 71 * s, -12)
        set_mm(f"{side}_fore_drop_bracket", "fromto", 211, 31 * s, 0, 211, 31 * s, -40)
        for leg, direction, z in (("fore", 1, -40), ("hind", -1, 0)):
            prefix = f"{side}_{leg}_"
            # Paired booms and end plates from the ladder to each roll drive.
            for part, size, location, mass in (
                ("boom", ".078 .005 .010", (289 * direction, 31 * s, z), ".046"),
                ("plate", ".004 .031 .018", (366.5 * direction, 55 * s, z), ".042"),
            ):
                ET.SubElement(chassis, "geom", name=prefix + part, size=size, mass=mass, type="box", material="rail")
                set_mm(prefix + part, "pos", *location)
            for suffix in ("", "_collision"):
                set_mm(
                    prefix + "x4_roll_stator" + suffix,
                    "fromto",
                    332 * direction - 30.5,
                    76 * s,
                    z,
                    332 * direction + 30.5,
                    76 * s,
                    z,
                )
                set_mm(prefix + "x4_pitch_stator" + suffix, "fromto", 0, -12.5 * s, 0, 0, 48.5 * s, 0)
            set_mm(prefix + "shoulder_yoke", "fromto", 30.3 * direction, -23.7 * s, 0, 0, -23.7 * s, 0)
        set_mm(f"{side}_fore_elbow_axle", "fromto", 0, -4 * s, 0, 0, 51.75 * s, 0)
        # Place the hind plate on the opposite side to the linkage.
        set_mm(f"{side}_hind_upper_strut", "fromto", 0, 46 * s, 0, 120.121, 46 * s, -144.62)
        upper = root.find(f".//body[@name='{side}_hind_upper_link']")
        ET.SubElement(upper, "geom", name=f"{side}_hind_hub", size=".012", type="cylinder", material="cap", mass=".025")
        set_mm(f"{side}_hind_hub", "fromto", 0, -15.5 * s, 0, 0, 46 * s, 0)
        set_mm(f"{side}_hind_elbow_axle", "fromto", 0, 46 * s, 0, 0, -46.75 * s, 0)
        for name, tag in ((f"{side}_vl53l8cx", "geom"), (f"{side}_tof_ray", "site")):
            obj = root.find(f".//{tag}[@name='{name}']")
            x, y, z = (float(v) * 1000 for v in obj.get("pos").split())
            set_mm(name, "pos", x, y, z - 45, tag=tag)
        set_mm(f"{side}_tof_mount_root", "fromto", 215, 16 * s, -3, 318, 16 * s, -78)
        set_mm(f"{side}_tof_mount_arm", "fromto", 318, 16 * s, -78, 331.85, 73.12 * s, -90.76)


def upgrade_hind(root: ET.Element) -> None:
    """Apply after repack. Keep station names, change the boxes, cylinders and drive masses.

    This mutates geometry only, including mass distribution. Use trials.py for the
    matching armature and actuator settings before evaluating motion.
    """
    set_mm = partial(_set_mm, root)
    set_mm("pelvic_crossmember", "fromto", -197, -75, 4, -197, 75, 4)
    set_mm("pelvic_crossmember", "size", 12)
    for side, s in (("left", 1), ("right", -1)):
        set_mm(f"{side}_shell_seam", "fromto", -208, 96.8 * s, 43, 99, 96.8 * s, 43)
        p = f"{side}_hind_"
        set_mm(f"6061_{side}_rail", "fromto", -197, 75 * s, -12, 211, 75 * s, -12)
        set_mm(p + "boom", "pos", -283, 26.5 * s, 0)
        set_mm(p + "boom", "size", 86, 5, 10)
        set_mm(p + "plate", "pos", -368.5, 55 * s, 0)
        yoke = root.find(f".//geom[@name='{p}shoulder_yoke']")
        del yoke.attrib["fromto"]
        yoke.set("type", "box")
        set_mm(p + "shoulder_yoke", "size", 21.75, 9, 10)
        set_mm(p + "shoulder_yoke", "pos", -21.75, -28 * s, 0)
        for suf in ("", "_collision"):
            set_mm(p + "x4_roll_stator" + suf, "fromto", -364.5, 76 * s, 0, -303.5, 76 * s, 0)
            set_mm(p + "x4_pitch_stator" + suf, "fromto", 0, -19 * s, 0, 0, 48.5 * s, 0)
            set_mm(p + "x4_flexion_stator" + suf, "fromto", 57.5049, -33.75, -69.2329, 57.5049, 33.75, -69.2329)
            for joint in ("pitch", "flexion"):
                set_mm(p + "x4_" + joint + "_stator" + suf, "size", 40)
        set_mm(p + "upper_strut", "fromto", 0, 49 * s, 0, 120.121, 49 * s, -144.62)
        set_mm(p + "hub", "fromto", 0, -15.5 * s, 0, 0, 49 * s, 0)
        set_mm(p + "elbow_axle", "fromto", 0, 49 * s, 0, 0, -46.75 * s, 0)

        for joint in ("pitch", "flexion"):
            root.find(f".//geom[@name='{p}x4_{joint}_stator']").set("mass", ".82")
