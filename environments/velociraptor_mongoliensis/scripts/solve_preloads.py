"""Solve the gravity preloads of the anatomical Velociraptor's home pose.

The statue rests with every joint at its home angle because each servo and each passive spring aims past that angle
by the torque it has to hold divided by its stiffness. This script finds those targets for the masses, the stance and
the stiffnesses in the model file. It also sets the height of the pelvis, so that the feet's supports stand 0.5 mm
in the floor. The home angles themselves come from the keyframe and stay as they are.

1. Every servo and spring aims at the home angle. The statue settles with servos 20 times and springs 5 times as
   stiff as the file's, which keeps it close to home. The torque that each joint holds is its first preload.
2. With the file's stiffnesses the statue settles for 8 s, the torques are read again and become the new preloads.
   This repeats until every joint rests within 0.00002 degrees of its home angle.

Run it after any change of a mass, a length, the stance, a foot, a spring or a gain:

    python -m environments.velociraptor_mongoliensis.scripts.solve_preloads            # compare file and solution
    python -m environments.velociraptor_mongoliensis.scripts.solve_preloads --write    # write the solution to the file
"""

import argparse
import re
from pathlib import Path
from typing import NamedTuple

import mujoco
import numpy as np

MODEL = Path(__file__).resolve().parents[1] / "anatomical/assets/velociraptor_mongoliensis_anatomical.xml"
SUPPORTS = tuple(f"{side}_{geom}" for side in "rl" for geom in ("mtp_pad", "toe_d3_geom", "toe_d4_geom"))
SUPPORT_DEPTH_M = 0.0005
#: The joints whose load a passive spring carries. The servos carry the load of the others.
SPRING_CARRIED = ("tail_1_pitch", "tail_2_pitch", "tail_3_pitch") + tuple(
    f"{side}_{digit}_joint" for side in "rl" for digit in ("toe_d2", "toe_d3", "toe_d4")
)


class Solution(NamedTuple):
    root_z: float  # meters
    ctrl: np.ndarray  # home target of every servo, radians
    springref: dict[str, float]  # rest angle of every load-carrying spring, degrees
    joint_error_deg: float  # largest distance of a settled joint from its home angle
    settled: mujoco.MjData


class _Statue:
    """The model without actions: it stands on its home targets and its springs."""

    def __init__(self, model: mujoco.MjModel):
        self.model, self.data = model, mujoco.MjData(model)
        self.home = model.key("home").qpos.copy()
        self.joints = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        self.servo = {int(model.actuator_trnid[a, 0]): a for a in range(model.nu)}
        self.qpos = {j: int(model.jnt_qposadr[j]) for j in self.joints}
        self.by_spring = {j for j in self.joints if model.joint(j).name in SPRING_CARRIED}
        self.ctrl = self.home[model.jnt_qposadr[model.actuator_trnid[:, 0]]].copy()
        for j in self.joints:
            model.qpos_spring[self.qpos[j]] = self.home[self.qpos[j]]
        self.home[2] -= self._lowest_support() + SUPPORT_DEPTH_M

    def _lowest_support(self) -> float:
        """Height of the lowest point of the level supports, which are all capsules."""
        model, data = self.model, self.data
        data.qpos[:] = self.home
        mujoco.mj_kinematics(model, data)
        ends = []
        for geom in (data.geom(name) for name in SUPPORTS):
            radius, half_length = model.geom_size[geom.id][:2]
            ends.append(geom.xpos[2] - abs(geom.xmat[8]) * half_length - radius)
        return float(min(ends))

    def settle(self, seconds: float) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.home
        self.data.ctrl[:] = self.ctrl
        for _ in range(round(seconds / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)
        if self.data.qpos[2] < 0.8 * self.home[2]:
            raise ValueError("The statue fell while it settled: its stance or its stiffnesses cannot hold it.")

    def torques(self) -> dict[int, float]:
        """What each joint's servo and spring hold together, in N.m."""
        model, data, held = self.model, self.data, {}
        for j in self.joints:
            held[j] = model.jnt_stiffness[j] * (model.qpos_spring[self.qpos[j]] - data.qpos[self.qpos[j]])
            if j in self.servo:
                held[j] += data.actuator_force[self.servo[j]]
        return held

    def aim(self, torques: dict[int, float]) -> None:
        """Give every joint's torque to the spring or the servo that carries it."""
        model = self.model
        for j, torque in torques.items():
            if j in self.by_spring:
                model.qpos_spring[self.qpos[j]] = self.home[self.qpos[j]] + torque / model.jnt_stiffness[j]
            elif j in self.servo:
                a = self.servo[j]
                self.ctrl[a] = self.home[self.qpos[j]] + torque / model.actuator_gainprm[a, 0]

    def stiffen(self, servos: float, springs: float) -> None:
        self.model.actuator_gainprm[:, 0] *= servos
        self.model.actuator_biasprm[:, 1] *= servos
        self.model.actuator_forcerange[:] *= servos
        self.model.jnt_stiffness[:] *= springs

    def joint_error_deg(self) -> float:
        at = list(self.qpos.values())
        return float(np.degrees(np.abs(self.data.qpos[at] - self.home[at]).max()))


def solve(model: mujoco.MjModel, *, tolerance_deg: float = 2e-5, max_rounds: int = 60) -> Solution:
    """Solve the preloads of ``model``, whose own preloads are ignored and overwritten in memory."""
    statue = _Statue(model)
    statue.stiffen(20.0, 5.0)
    statue.settle(4.0)
    torques = statue.torques()
    statue.stiffen(1 / 20.0, 1 / 5.0)
    for _ in range(max_rounds):
        statue.aim(torques)
        statue.settle(8.0)
        if statue.joint_error_deg() < tolerance_deg:
            break
        torques = statue.torques()
    else:
        raise ValueError(f"No solution after {max_rounds} rounds: a joint is {statue.joint_error_deg():.6f} deg off.")
    springref = {name: float(np.degrees(model.qpos_spring[model.joint(name).qposadr[0]])) for name in SPRING_CARRIED}
    return Solution(float(statue.home[2]), statue.ctrl, springref, statue.joint_error_deg(), statue.data)


def write_solution(xml: str, root_z: float, ctrl: np.ndarray, springref: dict[str, float]) -> str:
    """The model file's text with these preloads and this pelvis height in it. Nothing else changes."""

    def replace(pattern: str, value: str, text: str) -> str:
        text, count = re.subn(pattern, lambda found: found[1] + value + found[2], text)
        if count != 1:
            raise ValueError(f"Expected one match of {pattern!r} in the model file, found {count}.")
        return text

    for name, angle in springref.items():
        xml = replace(rf'(<joint name="{name}"[^>]*springref=")[^"]*(")', f"{angle:.6f}", xml)
    xml = replace(r'(<body name="pelvis" pos="0 0 )[^"]*(")', f"{root_z:.6f}", xml)
    xml = replace(r'(<key name="home"\s+qpos="0 0 )\S+( )', f"{root_z:.6f}", xml)
    values = ["0" if abs(value) < 5e-7 else f"{value:.6g}" for value in ctrl]
    rows = [values[:3], values[3:8], values[8:13], values[13:]]  # neck and head, right leg, left leg, tail
    return replace(r'(\n\s+ctrl=")[^"]*("/>\s*</keyframe>)', ("\n" + " " * 15).join(map(" ".join, rows)), xml)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--xml", type=Path, default=MODEL, help="model file (default: the anatomical model)")
    parser.add_argument("--write", action="store_true", help="write the solution into the model file")
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(args.xml))
    names = [model.actuator(a).name for a in range(model.nu)]
    old_z, old_ctrl = float(model.key("home").qpos[2]), np.degrees(model.key("home").ctrl)
    old_springref = {name: np.degrees(model.qpos_spring[model.joint(name).qposadr[0]]) for name in SPRING_CARRIED}
    found = solve(model)
    print(f"every joint rests within {found.joint_error_deg:.6f} deg of its home angle")
    print(f"pelvis height, m: {old_z:.6f} -> {found.root_z:.6f}")
    print("home targets of the servos, deg: file -> solution")
    for name, old, new in zip(names, old_ctrl, np.degrees(found.ctrl), strict=True):
        print(f"  {name:18s} {old:10.4f} -> {new:10.4f}")
    print("rest angles of the springs, deg: file -> solution")
    for name, new in found.springref.items():
        print(f"  {name:18s} {old_springref[name]:10.4f} -> {new:10.4f}")
    if args.write:
        xml = args.xml.read_text(encoding="utf-8")
        args.xml.write_text(write_solution(xml, found.root_z, found.ctrl, found.springref), encoding="utf-8")
        print(f"wrote {args.xml}")


if __name__ == "__main__":
    main()
