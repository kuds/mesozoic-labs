"""Scripted Triceratops attention, walking and turning in simulation only.

The extra joints use the mass already reserved in the head. No motor interface.
"""

import argparse
import csv
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from math import pi, sin
from pathlib import Path

import mujoco as mj
import numpy as np

if __package__:
    from .trials import GAITS, Case, Gait, model_xml, smooth, trial
else:
    from trials import GAITS, Case, Gait, model_xml, smooth, trial

AXES = ("neck_pitch", "neck_yaw", "tail_yaw", "tail_pitch", "jaw", "left_lid", "right_lid")
# XC430, XL430 at 11.1 V, XL330 at 5 V. Instantaneous stall and no-load endpoints.
STALL = np.array([1.7, 1.7, 1.4, 1.4, 1.7, 0.52, 0.52])
RPM = np.array([65, 65, 57, 57, 65, 103, 103])
NEUTRAL_DEG = np.array([-0.65, 0.0, 0.0, 1.05, -0.44, 0.0, 0.0])
NOMINAL = Case("design")
PURPOSEFUL = Gait(0.15, 0, 0.90, 0.74, 0.027, 0.033, 0, 0.008, 0.282, 210, kd=4.45)
MOVES = {
    "notice": (GAITS["stand"], 2),
    "amble": (GAITS["walk"], 4),
    "follow": (replace(GAITS["arc_left"], speed=0.055, yaw=0.12, sway=0.033), 4),
    "tight_arc": (GAITS["arc_left"], 4),
    "purposeful": (PURPOSEFUL, 6),
    "unshifted": (PURPOSEFUL, 6),
    "brisk": (GAITS["brisk"], 8),
}


@dataclass(frozen=True)
class Trim(Case):
    """Sensitivity to spending part of the trunk allowance far from a pivot."""

    face_kg: float = 0
    tail_kg: float = 0
    tail_arm_m: float = 0.2


def expressive_xml(case, g):
    if case.stock:
        raise ValueError("Use the repacked model with its neck spring")
    root = ET.fromstring(model_xml(case, g))
    skull = root.find('.//body[@name="head_yaw"]')
    shell = skull.find('geom[@name="hollow_skull_equivalent"]')
    shell.set("mass", str(float(shell.get("mass")) - 0.031))
    if isinstance(case, Trim):
        trunk = root.find('.//geom[@name="build_allowance"]')
        remaining = float(trunk.get("mass")) - case.face_kg - case.tail_kg
        if remaining < 0:
            raise ValueError("Trim exceeds trunk allowance")
        trunk.set("mass", str(remaining))
        for parent, pos, kg in (
            (skull, ".15 0 0", case.face_kg),
            (root.find('.//body[@name="tail"]'), f"-{case.tail_arm_m} 0 -.045", case.tail_kg),
        ):
            if kg:
                ET.SubElement(
                    parent,
                    "geom",
                    type="sphere",
                    pos=pos,
                    size=".015",
                    mass=str(kg),
                    contype="0",
                    conaffinity="0",
                    rgba="0 0 0 0",
                )
    for j, name in enumerate(AXES):
        if j < 4:
            drive = root.find(f'.//position[@name="{name}"]')
        else:
            jaw = j == 4
            side = 1 if j == 5 else -1
            body = ET.SubElement(
                skull, "body", name=name, pos=".00783 0 -.02305" if jaw else f".0683 {side * 0.059} .0203"
            )
            ET.SubElement(
                body,
                "joint",
                name=name,
                axis="0 1 0" if jaw else f"{-side} 0 0",
                range="-2 16" if jaw else "-3 50",
                damping=".01" if jaw else ".001",
                armature=".0003" if jaw else ".00002",
            )
            # Moving shell proxies are for dynamics only. The linkage still needs a CAD sweep.
            ET.SubElement(
                body,
                "geom",
                name=name + "_inertia",
                type="ellipsoid",
                mass=".028" if jaw else ".0015",
                pos=".085 0 -.009" if jaw else f"0 {side * 0.009} .010",
                size=".086 .035 .014" if jaw else ".010 .002 .005",
                contype="0",
                conaffinity="0",
                rgba="0 0 0 0",
            )
            drive = ET.SubElement(
                root.find("actuator"),
                "position",
                name=name,
                joint=name,
                kp="3" if jaw else ".20",
                kv=".08" if jaw else ".004",
                ctrlrange="-.01745 .24435" if jaw else "0 .80285",
            )
        cap = 0.7 * STALL[j]
        drive.set("forcerange", f"{-cap} {cap}")
    return ET.tostring(root, encoding="unicode")


def pulse(t, a, b, c, d):
    return smooth((t - a) / (b - a)) * smooth((d - t) / (d - c))


def blink(t, start):
    return 44 * pulse(t - start, 0, 0.21, 0.25, 0.5)


@dataclass(frozen=True)
class Performance:
    name: str
    animated: bool = True

    @property
    def advance(self):
        return 0.06 if self.name == "purposeful" else 0.0

    def model(self, case, g):
        m = mj.MjModel.from_xml_string(expressive_xml(case, g))
        if tuple(m.actuator(j).name for j in range(12, m.nu)) != AXES:
            raise ValueError("Unexpected servo order")
        return m

    def controls(self, t, blend):
        # Small static offsets against gravity. The same offsets apply to the control trial.
        q = NEUTRAL_DEG.copy()
        if self.animated:
            if self.name == "notice":
                look = pulse(t, 0.45, 1.54, 3.55, 4.90)
                pitch = (
                    -7 * pulse(t, 0.38, 1.24, 1.85, 2.95)
                    + 12 * pulse(t, 1.94, 3.12, 3.54, 4.54)
                    - 5 * pulse(t, 3.96, 4.85, 5.27, 6.9)
                )
                yaw = -21 * look + 8 * pulse(t, 4.02, 5.25, 5.56, 7.15)
                sway = -8 * pulse(t, 0.80, 2.1, 3.8, 5.28) + 4 * pulse(t, 4.5, 5.9, 6.12, 7.55)
                lift = 5 * pulse(t, 0.75, 1.75, 2.09, 3.37) + 3 * pulse(t, 3.56, 4.74, 5.25, 6.68)
                jaw = 11 * pulse(t, 3.13, 3.60, 3.8, 4.32) + 4 * pulse(t, 4.31, 4.61, 4.69, 5.08)
                lids = blink(t, 1.62) + blink(t, 5.18)
            else:
                g, cycles = MOVES[self.name]
                phase = 2 * pi * (t - 0.5 + self.advance) / g.period
                turn = self.name in ("follow", "tight_arc")
                # Begin turning the head before the feet take the first full step.
                end = 3 + g.period * cycles
                yaw = (
                    16 * pulse(t, 0.24, 1.37, end - 0.65, end + 1.05)
                    if turn
                    else -12 * pulse(t, 1.65, 3.55, 4.04, 6.27)
                )
                pace = min(1, g.period**2)
                pitch = (2.6 + 1.25 * pace * sin(2 * phase - 0.65)) * blend + 5 * pulse(t, 3.8, 5.16, 5.32, 6.6)
                sway = (5 * pace * sin(phase - 0.85)) * blend + 0.32 * yaw
                lift = (3 + 0.75 * pace * sin(phase - 0.22)) * blend
                jaw = 0
                lids = blink(t, 2.65) + blink(t, 6.95)
            q += [pitch, yaw, sway, lift, jaw, lids, lids]
        return np.deg2rad(q)


def measure(case, name, animated=True, frames=None):
    g, cycles = MOVES[name]
    curves = []
    loads = []
    sensors = []

    def capture(i, m, d):
        if not i:
            sensors.extend(
                m.sensor(f"{c}_normal_load").adr[0] for c in ("left_fore", "right_fore", "left_hind", "right_hind")
            )
        loads.append(d.sensordata[sensors])
        curves.append(np.concatenate((d.actuator_force[12:], d.actuator_velocity[12:], d.actuator_length[12:])))
        if frames is not None:
            if not i:
                frames.append(m.qpos0.copy())
            frames.append(d.qpos.copy())

    row = trial(case, name, g=g, cycles=cycles, capture=capture, performance=Performance(name, animated))
    row["animated"] = animated
    if row["fell"]:
        return row, []
    # The gait generator gives a target order. Measure the observed sequence
    # from loaded feet, rejecting brief unloading due to contact chatter.
    start = round(3 / case.dt)
    end = start + round(g.period * cycles / case.dt)
    events = []
    for foot, leg in zip(("LF", "RF", "LH", "RH"), np.asarray(loads).T, strict=True):
        edges = np.diff(np.r_[True, leg > 5, True].astype(int))
        for off, on in zip(np.flatnonzero(edges == -1), np.flatnonzero(edges == 1), strict=True):
            if start <= on < end and (on - off) * case.dt >= 0.03:
                events.append((on, foot))
    seq = [foot for _, foot in sorted(events)]
    order = ["LH", "LF", "RH", "RF"]
    row["landings"] = " ".join(seq)
    row["four_beat"] = len(seq) == cycles * 4 and all(
        order[(order.index(a) + 1) % 4] == b for a, b in zip(seq, seq[1:])
    )
    row["min_loaded_all"] = int(np.min(np.sum(np.array(loads) > 5, axis=1)))
    force, velocity, angle = np.split(np.asarray(curves), 3, axis=1)
    rpm = np.abs(velocity) * 30 / pi
    # Apply the linear speed/torque screen to motoring only, screen braking
    # separately against speed and moment. No bus or regen model is implied.
    load = np.abs(force) / STALL
    effort = np.where(force * velocity > 0, load + rpm / RPM, np.maximum(load, rpm / RPM))
    rms = np.sqrt(np.mean(force**2, axis=0))
    thermal = rms / (0.2 * STALL)
    row.update(
        servo_util=round(float(effort.max()), 5),
        servo_rms_ratio=round(float(thermal.max()), 5),
        servo_peak_axis=AXES[effort.max(0).argmax()],
        servo_rms_axis=AXES[thermal.argmax()],
    )
    axes = []
    for j, axis in enumerate(AXES):
        values = [
            rms[j],
            abs(force[:, j]).max(),
            rpm[:, j].max(),
            effort[:, j].max(),
            thermal[j],
            np.rad2deg(angle[:, j].min()),
            np.rad2deg(angle[:, j].max()),
        ]
        axes.append(
            dict(
                case=case.name,
                motion=name,
                animated=animated,
                axis=axis,
                **dict(
                    zip(
                        ("rms_Nm", "peak_Nm", "peak_rpm", "util", "rms_ratio", "min_deg", "max_deg"),
                        np.round(values, 6),
                        strict=True,
                    )
                ),
            )
        )
    return row, axes


def run(args):
    return measure(*args)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sensitivity", action="store_true", help="Test new zeros, integration, contact and skin placement")
    args = p.parse_args()
    cases = [
        NOMINAL,
        *[replace(NOMINAL, name=f"zero_{seed}", seed=seed) for seed in (27, 201, 202, 203, 204)],
        Case("heavy", kg=16.5, mu=1.1, seed=22, inertia=32.8, delay=0.03),
        Case("smooth", mu=0.4, grip=1, seed=101, delay=0.01),
    ]
    work = [(c, n, a) for c in cases for n in MOVES for a in (False, True)]
    if args.sensitivity:
        work = [(replace(NOMINAL, seed=i, name=f"zero_{i}"), "purposeful", True) for i in range(301, 311)]
        for c in (
            replace(NOMINAL, name="half_step", dt=0.0005),
            replace(NOMINAL, name="softer_contact", contact_s=0.016),
            Trim("light_trim", face_kg=0.05, tail_kg=0.025),
            Trim("heavy_trim", face_kg=0.10, tail_kg=0.075),
            Trim("inboard_trim", face_kg=0.10, tail_kg=0.075, tail_arm_m=0.06),
        ):
            work.extend((c, n, True) for n in ("notice", "amble", "follow", "purposeful"))
    with ProcessPoolExecutor(args.jobs) as workers:
        results = list(workers.map(run, work))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in [
        ("expression", [r for r, _ in results]),
        ("servos", [axis for _, axes in results for axis in axes]),
    ]:
        if args.sensitivity:
            name += "_sensitivity"
        with (args.out / (name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"{len(work)} simulations, {sum(r['fell'] for r, _ in results)} falls")


if __name__ == "__main__":
    main()
