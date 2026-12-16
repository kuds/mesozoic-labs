"""Free swimming with a bounded mantle jet and the original pull-only arm tendons."""

from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

ACTION_NAMES = ("jet_forward", "jet_lateral", "jet_vertical", "arm_bend")
JET_N = 0.015
TENDON_N = 0.16
# Weight in water over weight in air. An unsourced assumption, not a density: it gives
# the controller a sinking tendency well within the jet's hover ceiling, JET_N / (m g),
# about 0.64%. Independent of the fin swimmer's value. See OPEN_WATER.md.
NET_WEIGHT_FRACTION = 0.0005
_HERE = Path(__file__).parent


def load_swimmer() -> mujoco.MjModel:
    """Convert the animal geometry in place before compilation. No deck, mount or welded arm joints."""
    root = ET.parse(_HERE / "model.xml").getroot()
    assert root is not None
    root.set("model", "Keuppia levante in still seawater")
    root.append(ET.Element("include", file="still_seawater.xml"))
    opt = root.find("option")
    assert opt is not None
    # MuJoCo's semi-implicit Euler keeps the hinge damping implicit without
    # calculating the full fluid derivative at every one of the 160 hinges.
    opt.attrib.update(timestep="0.004", integrator="Euler")
    world = root.find("worldbody")
    assert world is not None
    for geom in world.findall("geom"):
        world.remove(geom)
    body = world.find("body[@name='arm_crown']")
    assert body is not None
    body.set("name", "mantle")
    for bone in root.findall(".//bone[@body='arm_crown']"):
        bone.set("body", "mantle")
    ET.SubElement(body, "freejoint", name="root")
    # The reference's massless mantle is a display surface. Give the ellipsoid
    # inertia at water density, keeping the original 80 segment masses.
    mantle = body.find("geom[@name='mantle']")
    assert mantle is not None
    del mantle.attrib["class"]
    mantle.set("density", "1025")
    for link in world.iter("body"):
        link.set("gravcomp", str(1 - NET_WEIGHT_FRACTION))
    for geom in body.iter("geom"):
        geom.attrib.update(contype="0", conaffinity="0", fluidshape="ellipsoid")

    ET.SubElement(body, "site", name="imu", pos="0 0 0")
    sensors = ET.SubElement(root, "sensor")
    ET.SubElement(sensors, "gyro", name="mantle_gyro", site="imu")
    ET.SubElement(sensors, "accelerometer", name="mantle_accel", site="imu")
    ET.SubElement(ET.SubElement(root, "keyframe"), "key", name="home")

    # Model a flexible funnel by three effective lines of action sharing
    # one force budget. Forward thrust acts between the centres of drag and mass. The
    # offset lateral component steers. The upward line passes through
    # the resting centre of mass so level trim is physically possible.
    jet_axes = (
        ("1 0 0", "-.018 .0047 .0125"),
        ("0 1 0", "-.005 0 .00747"),
        ("0 0 1", "-.046324 .001846 0"),
    )
    motors = root.find("actuator")
    assert motors is not None
    for motor in motors:
        motor.set("ctrlrange", f"0 {TENDON_N}")
    for name, (axis, pos) in zip(ACTION_NAMES[:3], jet_axes, strict=True):
        ET.SubElement(body, "site", name=name, pos=pos)
        ET.SubElement(motors, "motor", name=name, site=name, gear=f"{axis} 0 0 0", ctrlrange=f"{-JET_N} {JET_N}")
    return mujoco.MjModel.from_xml_string(
        ET.tostring(root, encoding="unicode"),
        assets={"still_seawater.xml": (_HERE.parent / "shared" / "still_seawater.xml").read_bytes()},
    )


#: The six torque motors in model order: the three pull-only arm tendons, then the three jet components.
MOTOR_NAMES = ("pull_A", "pull_B", "pull_C", *ACTION_NAMES[:3])


def normalized_motor_commands(actions) -> np.ndarray:
    """(T, 6) each motor's command as a fraction of its limit (``TENDON_N`` / ``JET_N``), from (T, 4) actions.

    Report only: the same map as :func:`apply_action` (which stays the plant's hashed control code), written
    for a recorded trace so its normalized-torque saturation can be read without the simulation.  A tendon
    reads 0 to 1 (pull only); a jet component -1 to 1, the three sharing one budget.
    """
    a = np.asarray(actions, dtype=float).reshape(-1, 4)
    bend = a[:, 3]
    tendons = np.stack([np.maximum(bend, 0), np.maximum(-bend, 0), np.maximum(-bend, 0)], axis=1)
    jets = a[:, :3] / np.maximum(1.0, np.linalg.norm(a[:, :3], axis=1))[:, None]
    return np.concatenate([tendons, jets], axis=1)


def apply_action(model: mujoco.MjModel, data: mujoco.MjData, action, step: int) -> None:
    """Set the three body-frame jet components and pull one side of the tendon fan."""
    a = np.asarray(action, dtype=float)
    if a.shape != (4,) or not np.isfinite(a).all() or np.any(np.abs(a) > 1):
        raise ValueError("Expected four finite jet and tendon commands within [-1, 1]")
    if data.model is not model:
        raise ValueError("Cannot control data from another model")
    bend = a[3]
    data.ctrl[:3] = TENDON_N * np.array([max(bend, 0), max(-bend, 0), max(-bend, 0)])
    data.ctrl[3:] = JET_N * a[:3] / max(1.0, float(np.linalg.norm(a[:3])))
