"""Generate the life-size, fixed-base octopus and its three-tendon arm."""

from math import cos, pi, radians, sin, sqrt
from pathlib import Path
from xml.etree import ElementTree as ET

MODEL_PATH = Path(__file__).with_name("model.xml")
ARM_LENGTH = 0.202
ROOT_RADIUS = 0.005
LINKS = 10
LENGTH = ARM_LENGTH / LINKS
ACTIVE_LINKS = 8
# The resting fan is a display pose, not an inferred articulation of the fossil.
ARM_ANGLES = (0, 58, 86, 116, 150, -105, -65, -31)
CHANNELS = ("A", "B", "C")


def numbers(*values: float) -> str:
    return " ".join(f"{value:.8g}" for value in values)


def arm_radius(distance: float) -> float:
    return ROOT_RADIUS * (1.0 - 0.90 * distance / ARM_LENGTH)


def guide(body: ET.Element, arm_point: str, x: float, radius: float) -> None:
    for index, channel in enumerate(CHANNELS):
        angle = 2 * pi * index / 3
        ET.SubElement(
            body, "site", name=f"guide_{arm_point}_{channel}", pos=numbers(x, radius * cos(angle), radius * sin(angle))
        )


def add_arm(crown: ET.Element, arm: int, angle: int) -> None:
    theta = radians(angle)
    root = ET.SubElement(
        crown,
        "body",
        name=f"arm{arm}_root",
        pos=numbers(-0.014 * (1 - cos(theta)), 0.018 * sin(theta), 0),
        euler=numbers(0, 0, theta),
    )
    # Each path starts on the fixed fixture, upstream of the first bending joint.
    if arm == 0:
        guide(root, "root", -0.002, ROOT_RADIUS * 0.60)
    parent = root
    for i in range(LINKS):
        radius = arm_radius((i + 0.5) * LENGTH)
        # Passive arms have molded-in curls; arm 0 is molded straight.
        rest_yaw = 0 if arm == 0 or i == 0 else 0.065 * sin(i * 0.7 + arm) + (-1) ** arm * 0.125 * max(0, i - 4)
        link = ET.SubElement(
            parent, "body", name=f"arm{arm}_{i}", pos=numbers(LENGTH if i else 0, 0, 0), euler=numbers(0, 0, rest_yaw)
        )
        stiffness = 0.010 * (radius / ROOT_RADIUS) ** 3 + 0.00045
        for name, axis in (("yaw", "0 0 1"), ("pitch", "0 1 0")):
            ET.SubElement(
                link,
                "joint",
                name=f"arm{arm}_{i}_{name}",
                axis=axis,
                range="-.8 .8",
                stiffness=numbers(stiffness),
                damping=numbers(0.0004 * radius / ROOT_RADIUS + 0.00002),
            )
        # Mass is assigned per segment from a tapered cylinder approximation.
        mass = pi * radius**2 * LENGTH * 1050
        ET.SubElement(
            link,
            "geom",
            name=f"arm{arm}_{i}_skin",
            type="capsule",
            material="skin",
            mass=numbers(mass),
            size=numbers(radius),
            contype="2",
            conaffinity="3",
            fromto=numbers(radius * 0.6, 0, 0, LENGTH - radius * 0.6, 0, 0),
        )
        for side in (-1, 1):
            ET.SubElement(
                link,
                "geom",
                {"class": "visual"},
                type="ellipsoid",
                material="suckers",
                pos=numbers(LENGTH * 0.40, side * radius * 0.77, -radius * 0.36),
                size=numbers(radius * 0.42, radius * 0.27, radius * 0.34),
            )
        if arm == 0 and i < ACTIVE_LINKS:
            guide(link, str(i), LENGTH * 0.95, arm_radius((i + 0.95) * LENGTH) * 0.60)
        parent = link
    ET.SubElement(parent, "site", name=f"arm{arm}_tip", pos=numbers(LENGTH, 0, 0))


def build_model() -> ET.ElementTree:
    root = ET.Element("mujoco", model="Keuppia levante tabletop robot reference")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    ET.SubElement(root, "option", timestep=".002", integrator="implicitfast", cone="elliptic")
    ET.SubElement(root, "statistic", center=".015 0 .01", extent=".36")
    defaults = ET.SubElement(root, "default")
    ET.SubElement(defaults, "joint", armature=".00000006")
    ET.SubElement(defaults, "geom", friction=".5 .002 .0001", solref=".008 1", condim="3")
    ET.SubElement(defaults, "site", type="sphere", size=".0005", rgba="0 0 0 0", group="3")
    decoration = ET.SubElement(defaults, "default", {"class": "visual"})
    ET.SubElement(decoration, "geom", contype="0", conaffinity="0", mass="0")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", azimuth="120", elevation="-40", offwidth="960", offheight="720")
    ET.SubElement(visual, "map", znear=".002")
    ET.SubElement(visual, "headlight", ambient=".5 .5 .5", diffuse=".32 .32 .32", specular=".1 .1 .1")
    asset = ET.SubElement(root, "asset")
    for name, color in (
        ("skin", ".54 .22 .12 1"),
        ("suckers", ".87 .61 .40 1"),
        ("eye", ".77 .65 .35 1"),
        ("pupil", ".09 .08 .07 1"),
        ("rim", ".16 .22 .23 1"),
    ):
        ET.SubElement(asset, "material", name=name, rgba=color, specular=".20", shininess=".16")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="-.3 -.4 .8", dir=".2 .35 -1", directional="true", diffuse=".7 .68 .60")
    ET.SubElement(
        world,
        "geom",
        name="background",
        type="plane",
        size="1 1 .02",
        pos="0 0 -.035",
        rgba=".27 .31 .31 1",
        contype="0",
        conaffinity="0",
    )
    ET.SubElement(
        world,
        "geom",
        name="plinth",
        type="box",
        pos=".035 0 -.018",
        size=".209 .215 .017",
        material="rim",
        contype="0",
        conaffinity="0",
    )
    ET.SubElement(
        world,
        "geom",
        name="deck",
        type="box",
        pos=".035 0 -.002",
        size=".205 .211 .002",
        rgba=".70 .64 .54 1",
        contype="1",
        conaffinity="2",
    )
    ET.SubElement(world, "camera", name="exhibit", pos=".14 -.46 .41", xyaxes=".97 .24 0 -.16 .65 .74", fovy="39")
    ET.SubElement(world, "camera", name="overhead", pos=".025 0 .61", xyaxes="1 0 0 0 1 0", fovy="43")
    crown = ET.SubElement(world, "body", name="arm_crown", pos="0 0 .010")
    ET.SubElement(
        crown,
        "geom",
        {"class": "visual"},
        name="mantle",
        type="ellipsoid",
        pos="-.058 0 .019",
        size=".056 .0315 .025",
        material="skin",
    )
    ET.SubElement(crown, "site", name="mantle_rear", pos="-.114 0 .019")
    ET.SubElement(
        crown,
        "geom",
        {"class": "visual"},
        name="head",
        type="ellipsoid",
        pos="-.011 0 .008",
        size=".023 .025 .017",
        material="skin",
    )
    for i in range(28):
        length_fraction = (i * 0.618034 % 1) * 1.75 - 0.875
        phi = 0.25 + 2.64 * (i * 0.414214 % 1)
        circle = sqrt(1 - length_fraction**2)
        px = -0.058 + 0.056 * length_fraction
        py = 0.0315 * circle * cos(phi)
        pz = 0.019 + 0.025 * circle * sin(phi)
        ET.SubElement(
            crown,
            "geom",
            {"class": "visual"},
            type="ellipsoid",
            rgba=".62 .32 .20 1",
            pos=numbers(px, py, pz),
            size=".002 .001 .0008",
        )
    for side in (-1, 1):
        ET.SubElement(
            crown,
            "geom",
            {"class": "visual"},
            type="ellipsoid",
            material="eye",
            pos=numbers(-0.017, side * 0.022, 0.015),
            size=".007 .005 .005",
        )
        ET.SubElement(
            crown,
            "geom",
            {"class": "visual"},
            type="ellipsoid",
            material="pupil",
            pos=numbers(-0.015, side * 0.026, 0.015),
            size=".0045 .0016 .0018",
        )
    for arm, angle in enumerate(ARM_ANGLES):
        add_arm(crown, arm, angle)
    tendon = ET.SubElement(root, "tendon")
    actuator = ET.SubElement(root, "actuator")
    for channel in CHANNELS:
        path = ET.SubElement(tendon, "spatial", name=f"line_{channel}", width=".00015", rgba="0 0 0 0")
        for point in ("root", *map(str, range(ACTIVE_LINKS))):
            ET.SubElement(path, "site", site=f"guide_{point}_{channel}")
        # Negative gear maps a positive force command to a tensile force on the path.
        ET.SubElement(actuator, "motor", name=f"pull_{channel}", tendon=f"line_{channel}", gear="-1", ctrlrange="0 1.8")
    ET.indent(root)
    return ET.ElementTree(root)


def write_model(path: Path = MODEL_PATH) -> None:
    root = build_model().getroot()
    assert root is not None
    path.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n")


if __name__ == "__main__":
    write_model()
