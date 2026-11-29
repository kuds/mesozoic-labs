"""Derive the 60 cm Triceratops robot's main-pipeline MJCF from the build's model (decisions D32, D36, D41).

The robot's physical design is not on ``main`` (decision D36): its model is
``hardware/triceratops_build/sim/generated/trike60_C_closed_capsule_fore128.xml`` at build commit
:data:`SOURCE_COMMIT` (the 128 mm upper foreleg of the build's decision D25), cited by commit, never imported or
copied.  This script turns that file, byte-checked against :data:`SOURCE_SHA256`, into
``environments/triceratops_horridus/robot/assets/triceratops_horridus_robot.xml`` and its provenance record
``environments/triceratops_horridus/data/robot_model_provenance.json``, with these edits and nothing else (every
number not named here is the build's):

1. ``<mujoco model="triceratops_horridus_robot">``, the asset-name convention (``model_id.py``).
2. Renames.  The leg prefixes ``left_fore_`` / ``right_fore_`` / ``left_hind_`` / ``right_hind_`` become ``fl_`` /
   ``fr_`` / ``rl_`` / ``rr_`` on every name and reference: the gait metrics label a quadruped limb by its foot
   site's first ``_`` token and need exactly ``fl, fr, rl, rr``.  :data:`PART_RENAMES` gives eight unsided parts,
   four left-right pairs, a side name.  The free root body ``chassis`` becomes ``torso``, the quadrupedal schema's
   root label (``heading_observation.py``), which the heading-free observation tests read as the free joint's body.
   No dynamics change.
3. The four head and tail servos the build holds at 0 (its environment drives the 12 leg servos and holds the neck
   and tail at their neutral target) become what holding them is: the servo's kp and kv folded into the joint's own
   spring and damper about the held target 0 (stiffness k0 + kp, springref k0 r0 / (k0 + kp), damping + kv), so the
   action space is the policy's 12 drives; the removed servos' effort sensors go with them (nu 16 -> 12, nsensor
   61 -> 57).  Not modelled: those servos' 1.05-1.33 N m force limit.
4. Each leg drive's ``ctrlrange`` becomes the build environment's action reach about neutral (roll 0.15 rad, pitch
   and flexion 0.40 rad), inside its joint range, so the shared ``home-keyframe-residual/v1`` mapping is exactly the
   build's ``neutral + action x scale``.
5. No mocap body: the source has none, and the plant contract refuses one (decision D-D59).
6. One keyframe, ``home``: the edited model released from ``qpos0`` at zero control for :data:`SETTLE_STEPS` physics
   steps of 1 ms, then the root moved to x = y = 0 with its yaw removed (roll and pitch kept), written to
   :data:`KEY_DECIMALS` decimals but for the root quaternion's w and z, written to full precision so that the home
   faces world +x exactly as the pipeline reads it (:func:`level_quaternion`).  The build's ``neutral`` and ``home``
   keys (both empty) go.

Run as a module from the repository root, with the source read from the build commit to a scratch file:

    git show f6deec9f9be1566e2c5de8e0932bc4d9d99ea2fd:hardware/triceratops_build/sim/generated/trike60_C_closed_capsule_fore128.xml \\
        > /tmp/fore128.xml
    python -m environments.triceratops_horridus.scripts.derive_robot_model --source /tmp/fore128.xml [--check]

``--check`` compares the derivation with the committed asset and provenance record byte for byte instead of writing
them; step 6 simulates, so it holds on the canonical MuJoCo of ``configs/plant_versions.toml`` (3.10.0).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from environments.shared.paths import REPOSITORY_ROOT

SOURCE_PATH = "hardware/triceratops_build/sim/generated/trike60_C_closed_capsule_fore128.xml"
#: The build commit that last wrote the source, and the source's blob there.
SOURCE_COMMIT = "f6deec9f9be1566e2c5de8e0932bc4d9d99ea2fd"
SOURCE_BLOB = "04d3078ceb545d72561e1f519e464e94276b1653"
SOURCE_SHA256 = "372ac07b14338c26ce2fa8dbd0a34952597080fafcc82149464b10b25a059eb1"
SOURCE_REPOSITORY = "https://github.com/kuds/mesozoic-labs"

ASSET_PATH = "environments/triceratops_horridus/robot/assets/triceratops_horridus_robot.xml"
PROVENANCE_PATH = "environments/triceratops_horridus/data/robot_model_provenance.json"
PROVENANCE_SCHEMA = "mesozoic.derived-model-provenance/v1"
GENERATOR = "environments/triceratops_horridus/scripts/derive_robot_model.py"
#: The MuJoCo the committed asset was derived on (step 6 simulates).
MUJOCO_VERSION = "3.10.0"

MODEL_NAME = "triceratops_horridus_robot"
LEG_PREFIXES = {"left_fore_": "fl_", "right_fore_": "fr_", "left_hind_": "rl_", "right_hind_": "rr_"}
#: Eight unsided parts of four left-right pairs, given a side name (y > 0 is left).
PART_RENAMES = {
    "6061_left_rail": "left_rail_6061",
    "6061_right_rail": "right_rail_6061",
    "tray_stay_-0.255_1": "left_tray_stay_rear",
    "tray_stay_-0.255_-1": "right_tray_stay_rear",
    "tray_stay_0.095_1": "left_tray_stay_front",
    "tray_stay_0.095_-1": "right_tray_stay_front",
    "gtech_6s_3300_1": "left_gtech_6s_3300",
    "gtech_6s_3300_2": "right_gtech_6s_3300",
}
#: The free root body, renamed to the quadrupedal schema's root label.
ROOT_RENAME = {"chassis": "torso"}
HELD_SERVOS = ("neck_pitch", "neck_yaw", "tail_yaw", "tail_pitch")
#: The build environment's action reach about neutral, rad (its action_scale_roll / _pitch / _flexion).
ACTION_REACH = {"roll": 0.15, "pitch": 0.40, "flexion": 0.40}
SETTLE_STEPS = 3000
#: Decimals written into the keyframe (1e-9 rad and 1e-9 m).
KEY_DECIMALS = 9
#: The attributes that hold a name or a reference to one.
NAME_ATTRIBUTES = ("name", "joint", "actuator", "site", "body", "objname", "geom", "mesh", "target")


def sha256_bytes(data: bytes) -> str:
    """The sha256 hex digest of *data*."""
    return hashlib.sha256(data).hexdigest()


def _rename(value: str, *, body: bool) -> str:
    if body and value in ROOT_RENAME:
        return ROOT_RENAME[value]
    if value in PART_RENAMES:
        return PART_RENAMES[value]
    for old, new in LEG_PREFIXES.items():
        if value.startswith(old):
            return new + value[len(old) :]
    return value


def _fmt(value: float) -> str:
    text = f"{value:.{KEY_DECIMALS}f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _rename_tree(root: ET.Element) -> None:
    bodies = {element.get("name") for element in root.iter("body")}
    if "torso" in bodies or "chassis" not in bodies:
        raise SystemExit("the source must have a free root body 'chassis' and no body 'torso'")
    for element in root.iter():
        for attribute in NAME_ATTRIBUTES:
            if attribute not in element.attrib:
                continue
            # Only a body's name, or an attribute that names a body, is the root's: the geom
            # class "chassis_collision" and the geom "torso_contact" keep their names.
            names_body = (
                (element.tag == "body" and attribute == "name")
                or attribute == "body"
                or (element.tag == "camera" and attribute == "target")
                or (attribute == "objname" and element.get("objtype") in ("body", "xbody"))
            )
            element.set(attribute, _rename(element.attrib[attribute], body=names_body))


def _fold_held_servos(root: ET.Element) -> None:
    actuators = root.find("actuator")
    sensors = root.find("sensor")
    compiler = root.find("compiler")
    if actuators is None or sensors is None or compiler is None:
        raise SystemExit("the source must have <compiler>, <actuator> and <sensor> sections")
    if (compiler.get("angle") or "degree") != "degree":
        raise SystemExit("the source must use compiler angle='degree' (the springref fold assumes it)")
    servos = {actuator.get("joint"): actuator for actuator in actuators if actuator.get("joint") in HELD_SERVOS}
    if set(servos) != set(HELD_SERVOS):
        raise SystemExit(f"the source's held servos are {sorted(map(str, servos))}, expected {sorted(HELD_SERVOS)}")
    for joint in root.iter("joint"):
        name = joint.get("name")
        if name not in servos:
            continue
        servo = servos[name]
        kp, kv = float(servo.get("kp", "nan")), float(servo.get("kv", "nan"))
        stiffness = float(joint.get("stiffness", "0"))
        springref = float(joint.get("springref", "0"))  # the compiler's angle unit, degrees
        damping = float(joint.get("damping", "0"))
        # k0 (q - r0) + kp (q - 0) = (k0 + kp) (q - r), r = k0 r0 / (k0 + kp): the held target is ctrl 0.
        total = stiffness + kp
        joint.set("stiffness", _fmt(total))
        joint.set("springref", _fmt(stiffness * springref / total))
        joint.set("damping", _fmt(damping + kv))
        actuators.remove(servo)
    for sensor in list(sensors):
        if sensor.tag == "actuatorfrc" and sensor.get("actuator") in HELD_SERVOS:
            sensors.remove(sensor)


def _set_reach(root: ET.Element) -> None:
    actuators = root.find("actuator")
    assert actuators is not None
    for actuator in actuators:
        axis = actuator.get("name", "").rsplit("_", 1)[-1]
        reach = ACTION_REACH[axis]
        low, high = (float(value) for value in actuator.get("ctrlrange", "").split())
        if not low <= -reach < reach <= high:
            raise SystemExit(f"{actuator.get('name')}: reach {reach} leaves its ctrlrange [{low}, {high}]")
        actuator.set("ctrlrange", f"{-reach:g} {reach:g}")


def edit_tree(root: ET.Element) -> None:
    """Steps 1-5, and step 6's single empty ``home`` keyframe, on the parsed source (in place)."""
    root.set("model", MODEL_NAME)
    _rename_tree(root)
    _fold_held_servos(root)
    _set_reach(root)
    if any(body.get("mocap") == "true" for body in root.iter("body")):
        raise SystemExit("the source has a mocap body; the plant contract refuses one")
    keyframe = root.find("keyframe")
    if keyframe is None:
        raise SystemExit("the source must have a <keyframe> section")
    for key in list(keyframe):
        keyframe.remove(key)
    ET.SubElement(keyframe, "key", {"name": "home"})


def level_quaternion(x: float, y: float) -> tuple[float, float, float, float]:
    """The unit root quaternion of roll and pitch components ``x`` and ``y`` and no yaw, exactly as read.

    Every model's home faces world +x: the forward axis's horizontal side component, ``2 (x y + w z)``
    (``reward_functions.quat_to_forward_2d``), is exactly 0.  With roll and pitch both kept that needs
    ``z = -x y / w``, about 2e-9 here, which :data:`KEY_DECIMALS` decimals cannot hold, so ``x`` and ``y`` are
    rounded to them and ``w`` and ``z`` are solved in float64: ``w`` unit to within MuJoCo's 1e-15 (so the compiler
    keeps the key's quaternion as written instead of renormalising it), ``z`` the nearest float that cancels ``x y``.
    """
    x, y = float(_fmt(x)), float(_fmt(y))
    w = float(np.sqrt(1.0 - x * x - y * y))
    z = -x * y / w
    for _ in range(8):
        if x * y + w * z == 0.0:
            break
        z = float(np.nextafter(z, np.inf if x * y + w * z < 0.0 else -np.inf))
    norm = np.sqrt(w * w + x * x + y * y + z * z)
    if x * y + w * z != 0.0 or abs(norm - 1.0) > 1e-15:
        raise SystemExit(f"no level home quaternion for roll and pitch components {x!r}, {y!r}")
    return w, x, y, z


def settle(xml: str) -> str:
    """Step 6: the settled ``home`` qpos, as the keyframe's ``qpos`` text.

    The edited model released from ``qpos0`` (every joint 0, the root 0.32 m up) at zero control for
    :data:`SETTLE_STEPS` steps, then the root moved to x = y = 0 and turned to yaw 0 (roll and pitch kept,
    :func:`level_quaternion`).  The pose is not symmetrised: the plant is not mirror-symmetric (the IMU sits 20 mm
    left of the midline and a 138 g parts reserve 55 mm right of it).
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.ctrl[:] = 0.0
    for _ in range(SETTLE_STEPS):
        mujoco.mj_step(model, data)
    qpos = data.qpos.copy()
    w, x, y, z = qpos[3:7]
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    unturn = np.array([np.cos(-yaw / 2.0), 0.0, 0.0, np.sin(-yaw / 2.0)])
    level = np.zeros(4)
    mujoco.mju_mulQuat(level, unturn, qpos[3:7])
    level /= np.linalg.norm(level) * np.sign(level[0])
    w, x, y, z = level_quaternion(float(level[1]), float(level[2]))
    qpos[0:2] = 0.0
    text = [_fmt(float(value)) for value in qpos]
    text[3:7] = [repr(w), _fmt(x), _fmt(y), repr(z)]
    return " ".join(text)


def header() -> str:
    """The asset's first comment: the script, the source by commit, path, blob and sha256, MuJoCo and the renames."""
    return (
        f"<!-- Derived by {GENERATOR} (run as python -m) from {SOURCE_PATH} at build commit {SOURCE_COMMIT} "
        f"(blob {SOURCE_BLOB}, sha256 {SOURCE_SHA256}) on MuJoCo {MUJOCO_VERSION}. Renames: the free root body "
        f"chassis -> torso; the leg prefixes left_fore_ -> fl_, right_fore_ -> fr_, left_hind_ -> rl_, "
        f"right_hind_ -> rr_; eight unsided parts given side names (the provenance record lists them). "
        f"Do not edit by hand. -->\n"
    )


def derive(source: bytes) -> str:
    """The derived asset's text from the source's bytes; refuses any source but the one of :data:`SOURCE_SHA256`."""
    digest = sha256_bytes(source)
    if digest != SOURCE_SHA256:
        raise SystemExit(f"the source's sha256 is {digest}, expected {SOURCE_SHA256} ({SOURCE_PATH})")
    root = ET.fromstring(source.decode("utf-8"))
    edit_tree(root)
    qpos = settle(ET.tostring(root, encoding="unicode"))
    key = root.find("keyframe/key")
    assert key is not None
    key.set("qpos", qpos)
    ET.indent(root, space="  ")
    return header() + ET.tostring(root, encoding="unicode") + "\n"


def provenance(asset_text: str) -> str:
    """The provenance record (``mesozoic.derived-model-provenance/v1``) of the derived asset's text."""
    record: dict[str, Any] = {
        "schema": PROVENANCE_SCHEMA,
        "model": {"species": "triceratops_horridus", "embodiment": "robot"},
        "asset": ASSET_PATH,
        "asset_sha256": sha256_bytes(asset_text.encode("utf-8")),
        "source": {
            "repository": SOURCE_REPOSITORY,
            "commit": SOURCE_COMMIT,
            "path": SOURCE_PATH,
            "blob": SOURCE_BLOB,
            "sha256": SOURCE_SHA256,
            "build_decision": "D25 (128 mm upper foreleg)",
        },
        "generator": GENERATOR,
        "mujoco": MUJOCO_VERSION,
        "renames": {
            "root_body": dict(ROOT_RENAME),
            "leg_prefixes": dict(LEG_PREFIXES),
            "parts": dict(PART_RENAMES),
        },
        "edits": [
            "model name triceratops_horridus_robot",
            "the renames above",
            "neck_pitch, neck_yaw, tail_yaw and tail_pitch servos folded into their joint springs about target 0 "
            "(stiffness + kp, springref k0 r0 / (k0 + kp), damping + kv); their actuators and effort sensors removed",
            "leg ctrlrange = the build environment's reach: roll +-0.15 rad, pitch and flexion +-0.40 rad",
            f"one keyframe home, settled from qpos0 at ctrl 0 for {SETTLE_STEPS} x 1 ms, root x = y = 0, yaw removed",
        ],
    }
    return json.dumps(record, indent=2) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--source", type=Path, required=True, help="the build's model, read from its build commit")
    parser.add_argument(
        "--check", action="store_true", help="compare with the committed asset and provenance instead of writing"
    )
    args = parser.parse_args(argv)
    asset = derive(args.source.read_bytes())
    record = provenance(asset)
    outputs = ((REPOSITORY_ROOT / ASSET_PATH, asset), (REPOSITORY_ROOT / PROVENANCE_PATH, record))
    if args.check:
        stale = [str(path) for path, text in outputs if not path.exists() or path.read_text(encoding="utf-8") != text]
        if stale:
            print("differs from a fresh derivation: " + ", ".join(stale), file=sys.stderr)
            return 1
        print(f"{ASSET_PATH} and {PROVENANCE_PATH} are current")
        return 0
    for path, text in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path.relative_to(REPOSITORY_ROOT)} (sha256 {sha256_bytes(text.encode('utf-8'))})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
