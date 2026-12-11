"""Reproducible motion screens on the hardware branch. No real-robot interface."""

import argparse
import csv
import hashlib
import json
import xml.etree.ElementTree as ET
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from math import pi
from pathlib import Path

import mujoco as mj
import numpy as np

if __package__:
    from .gait import CORNERS, LEGS, Gait, smooth, targets
    from .layout import MODEL, repack, upgrade_hind
else:
    from gait import CORNERS, LEGS, Gait, smooth, targets
    from layout import MODEL, repack, upgrade_hind


# The two fore flexion joints are X6s. Flexion uses the build's 1:1 pushrods.
def motors(case):
    return np.array(["fore_flexion" in leg or (case.upgrade and "hind" in leg and "roll" not in leg) for leg in LEGS])


EFF = np.array([0.9 if "flexion" in leg else 1.0 for leg in LEGS])

GAITS = {
    "stand": Gait(0, 0, 1, 0.8, 0, kp=150),
    "walk": Gait(0.09, 0, 1.4, 0.78, 0.026, 0.027, 0, 0.012),
    "brisk": Gait(0.25, 0, 0.72, 0.72, 0.033, 0.018, 0, 0.010, 0.284, 175),
    "left": Gait(0, 0.2, 1.4, 0.78, 0.026, 0.027, 0, 0.012),
    "right": Gait(0, -0.2, 1.4, 0.78, 0.026, 0.027, 0, 0.012),
    "arc_left": Gait(0.07, 0.15, 1.4, 0.78, 0.026, 0.027, 0, 0.012),
    "arc_right": Gait(0.07, -0.15, 1.4, 0.78, 0.026, 0.027, 0, 0.012),
    "trot": Gait(0.25, 0, 0.80, 0.66, 0.037, 0, 0.02, 0.015, 0.284, 200),
    "fast": Gait(0.50, 0, 0.62, 0.44, 0.048, 0, 0.002, 0.020, 0.290, 210, 0.003),
    "run": Gait(0.50, 0, 0.32, 0, 0.015, drop=0.290, kp=164, kd=2.76, harmonic=True),
}


@dataclass(frozen=True)
class Case:
    name: str
    repacked: bool = True
    kg: float | None = 15.5
    inertia: float = 12.0
    mu: float = 0.85
    grip: float = 10.0
    seed: int | None = None
    dt: float = 0.001
    delay: float = 0.02
    friction: float = 0.6
    contact_s: float | None = None
    upgrade: bool = False
    stock: bool = False
    steer: bool = False


def model_xml(case, g):
    """Compile after specifying inertia so MuJoCo derives consistent contact weights."""

    x6 = motors(case)
    root = ET.parse(MODEL).getroot()
    if case.repacked:
        repack(root)
    if case.upgrade:
        upgrade_hind(root)
        for i, leg in enumerate(LEGS):
            if x6[i] and "hind" in leg:
                root.find(f".//joint[@name='{leg}']").set("armature", ".004304")
                limit = 42 * EFF[i]
                root.find(f".//position[@name='{leg}']").set("forcerange", f"{-limit} {limit}")

    if case.stock:
        return MODEL.read_text()
    if case.kg is not None:
        m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        # Distributed extra trunk mass, no new contact or load path implied.
        mass = case.kg - m.body_mass.sum()
        if mass < 0:
            raise ValueError("Allowance cannot subtract parts")
        ET.SubElement(
            root.find('.//body[@name="chassis"]'),
            "geom",
            name="build_allowance",
            type="box",
            size=".19 .08 .07",
            mass=str(mass),
            rgba="0 0 0 0",
            contype="0",
            conaffinity="0",
        )
    option = root.find("option")
    option.set("impratio", str(case.grip))
    option.set("timestep", str(case.dt))
    for i, leg in enumerate(LEGS):
        joint = root.find(f".//joint[@name='{leg}']")
        inertia = float(joint.get("armature")) * (5.9 if x6[i] else case.inertia)
        joint.set("armature", str(inertia))
        joint.set("frictionloss", str(case.friction))
        servo = root.find(f".//position[@name='{leg}']")
        servo.set("kp", str(g.kp))
        servo.set("kv", str(g.kd))
    for name in ["floor"] + [f"{c}_sole" for c in CORNERS]:
        geom = root.find(f".//geom[@name='{name}']")
        twist = ".012" if name == "floor" else ".018"
        geom.set("friction", f"{case.mu} {twist} .001")
        if case.contact_s:
            geom.set("solref", f"{case.contact_s} 1")
    ET.indent(root)
    return ET.tostring(root, encoding="unicode")


def build(case, g):
    x6 = motors(case)
    m = mj.MjModel.from_xml_string(model_xml(case, g))
    if tuple(m.actuator(i).name for i in range(12)) != LEGS or not np.allclose(
        m.actuator_forcerange[:12, 1], 0.7 * np.where(x6, 60.0, 30.0) * EFF
    ):
        raise ValueError("Actuation changed; check the drive map")
    return m


def flight_times(flying, dt):
    """Durations of contiguous samples with no contacts anywhere."""
    edges = np.diff(np.r_[0, flying, 0].astype(int))
    return (np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)) * dt


def trial(case, name, g=None, cycles=None, capture=None, *, burst_ramp=None, performance=None):
    g = g or GAITS[name]
    x6 = motors(case)
    cont = np.where(x6, 12.0, 7.5) * EFF
    peak = np.where(x6, 60.0, 30.0) * EFF
    m = build(case, g) if performance is None else performance.model(case, g)
    d = mj.MjData(m)
    dt = m.opt.timestep
    # A fixed target delay shifts this clocked trajectory uniformly.
    skip = round(0.01 / dt)
    if cycles is None:
        cycles = round(14 / g.period)
    steady = cycles * g.period
    # A burst measures the entire full-amplitude interval, including the first
    # stride. Keep the longer warm-up of the sustained study unchanged.
    if burst_ramp is None:
        ramp = 1.5
        start = round(3.0 / dt)
    else:
        if burst_ramp <= 0 or not np.isclose(burst_ramp * 100, round(burst_ramp * 100)):
            raise ValueError("Burst ramp must be positive and aligned to the 100 Hz clock")
        ramp = burst_ramp
        start = round((0.5 + ramp + case.delay) / dt)
    end = start + round(steady / dt)
    n = end + round((3.0 if burst_ramp is None else ramp + 1.5) / dt)
    brake = end * dt if burst_ramp is None else 0.5 + ramp + steady
    dofs = m.jnt_dofadr[m.actuator_trnid[:12, 0]]
    loads = [m.sensor(c + "_normal_load").adr[0] for c in CORNERS]
    soles = [m.geom(c + "_sole").id for c in CORNERS]
    floor = m.geom("floor").id
    only_sole = np.zeros(m.ngeom, bool)
    only_sole[soles] = True
    chassis = m.body("chassis").id
    rng = np.random.default_rng(case.seed)
    zero = np.zeros(12) if case.seed is None else rng.choice([-1.0, 1.0], 12) * pi / 360
    pose = np.zeros((n, 6))
    torque = np.zeros((n, m.nu))
    vel, acc = np.zeros((2, n, 12))
    force = np.zeros((n, 4))
    air = np.zeros(n, bool)
    slip = np.zeros((n // skip + 1, 4))
    twist = np.zeros(6)
    travel_limit = 0.0
    bad_ground = False
    body_hit = False
    fell = False
    # Optional feedback experiment for straight commands. No ground truth
    # heading, body velocity or foot loads enter the trajectory.
    if case.steer and g.yaw:
        raise ValueError("Steering correction is for straight commands")
    gyro = m.sensor("imu_angular_velocity").adr[0] + 2
    estimate = 0.0
    queue = deque([0.0] * round(case.delay / 0.01))
    for i in range(n):
        if i % skip == 0:
            t = i * dt - case.delay
            blend = smooth((t - 0.5) / ramp) * smooth((brake + ramp - t) / ramp)
            command = g
            if case.steer:
                estimate += 0.01 * (d.sensordata[gyro] + 0.001 + rng.normal(0, 0.02))
                queue.append(np.clip(-1.5 * estimate, -0.15, 0.15))
                command = replace(g, yaw=queue.popleft())
            phase_time = t - 0.5 + (performance.advance if performance is not None else 0.0)
            cmd = targets(command, phase_time, blend) + zero
            d.ctrl[:12] = cmd
            if performance is not None:
                d.ctrl[12:] = performance.controls(t, blend)
            if not case.stock:
                # Lower position gain at rest to reduce diagonal preload.
                kp = 150 + (g.kp - 150) * blend
                m.actuator_gainprm[:12, 0] = kp
                m.actuator_biasprm[:12, 1] = -kp
            travel_limit = max(
                travel_limit, (cmd - m.actuator_ctrlrange[:12, 1]).max(), (m.actuator_ctrlrange[:12, 0] - cmd).max()
            )
        mj.mj_step(m, d)
        if capture is not None:
            capture(i, m, d)
        R = d.xmat[chassis]
        pose[i, :3] = d.xpos[chassis]
        pose[i, 3:] = np.arctan2(R[7], R[8]), np.arcsin(np.clip(-R[6], -1, 1)), np.arctan2(R[3], R[0])
        torque[i] = d.actuator_force
        vel[i] = d.actuator_velocity[:12]
        acc[i] = (d.qvel[dofs] - vel[i]) / dt
        force[i] = d.sensordata[loads]
        air[i] = d.ncon == 0
        if pose[i, 2] < 0.20 or R[8] < 0.707 or not np.isfinite(pose[i]).all() or d.time < (i + 0.5) * dt:
            fell = True
            break
        if d.ncon:
            contacts = d.contact.geom
            if not only_sole[contacts[:, 1]].all() or np.any(contacts[:, 0] != floor):
                for a, b in contacts:
                    if floor not in (a, b):
                        body_hit = True
                    elif a + b - floor not in soles:
                        bad_ground = True
        if i % skip == 0:
            # Same contact-point definition as rl/gait_metrics.py, sampled at 100 Hz.
            contacts = d.contact.geom
            for j, sole in enumerate(soles):
                if force[i, j] <= 5:
                    continue
                hit = (contacts[:, 0] == sole) | (contacts[:, 1] == sole)
                if not hit.any():
                    continue
                mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_GEOM, sole, twist, 0)
                x, y, z = d.contact.pos[hit].mean(axis=0) - d.geom_xpos[sole]
                slip[i // skip, j] = np.hypot(
                    twist[3] + twist[1] * z - twist[2] * y, twist[4] + twist[2] * x - twist[0] * z
                )
    result = dict(case=case.name, motion=name, mass_kg=m.body_mass.sum(), fell=fell)
    if fell:
        result["failed_at_s"] = i * dt
        return result
    pose[:, 5] = np.unwrap(pose[:, 5])
    window = slice(start, end)
    last = slice(-round(0.75 / dt), None)
    yaw = pose[window, 5]
    dx, dy = np.diff(pose[start : end + 1, :2], axis=0).T
    fwd = np.sum(dx * np.cos(yaw) + dy * np.sin(yaw))
    rms = np.sqrt((torque[window, :12] ** 2).mean(0))
    worst = np.argmax(rms / cont)
    rpm = abs(vel).max(0) * 30 / pi
    gear = abs(torque[:, :12] - m.dof_armature[dofs] * acc).max(0)
    worst_gear = np.argmax(gear / peak)
    flights = flight_times(air[window], dt)
    loaded = force[window] > 5
    stop = np.linalg.norm(np.ptp(pose[last, :2], axis=0))
    result.update(
        mps=fwd / steady,
        yaw_rad_s=(pose[end, 5] - pose[start, 5]) / steady,
        net_xy_m=np.linalg.norm(pose[end, :2] - pose[start, :2]),
        side_m=pose[end, 1] - pose[start, 1],
        tilt_deg=np.rad2deg(np.max(abs(pose[:, 3:5]))),
        min_height_m=pose[:, 2].min(),
        body_contact=bad_ground,
        self_contact=body_hit,
        max_offset_m=np.linalg.norm(pose[window, :2] - pose[start, :2], axis=1).max(),
        stop_mean_min_N=force[last].mean(axis=0).min(),
        least_duty=loaded.mean(axis=0).min(),
        most_duty=loaded.mean(axis=0).max(),
        min_swings=int(np.min(np.sum(loaded[:-1] & ~loaded[1:], axis=0))),
        lightest_foot_N=force[window].mean(axis=0).min(),
        peak_foot_N=force.max(),
        slip_mps=slip[start // skip : end // skip].mean(0).max(),
        stop_drift_mm=stop * 1000,
        stop_min_N=force[last].min(),
        stop_turn_deg=np.rad2deg(np.ptp(pose[last, 5])),
        flight_ms=1000 * flights.max(initial=0),
        flights_20ms=int(np.sum(flights >= 0.020)),
        cycles=cycles,
        flight_share=air[window].mean(),
        rms_joint=LEGS[worst],
        rms_Nm=rms[worst],
        rms_fraction=(rms / cont).max(),
        x4_rpm=rpm[~x6].max(),
        x6_rpm=rpm[x6].max(),
        clamp_share=(abs(torque[:, :12]) >= 0.99 * 0.7 * peak).mean(0).max(),
        gear_joint=LEGS[worst_gear],
        gear_Nm=gear[worst_gear],
        gear_fraction=(gear / peak).max(),
        overtravel_deg=np.rad2deg(travel_limit),
        x4_rms_Nm=(rms / EFF)[~x6].max(),
        x6_rms_Nm=(rms / EFF)[x6].max(),
        x4_peak_Nm=(abs(torque[:, :12]) / EFF)[:, ~x6].max(),
        x6_peak_Nm=(abs(torque[:, :12]) / EFF)[:, x6].max(),
        accessory_peak_Nm=abs(torque[:, 12:]).max(),
        peak_positive_W=np.maximum(0, torque[:, :12] * vel / EFF).sum(1).max(),
        mean_positive_W=np.maximum(0, torque[window, :12] * vel[window] / EFF).sum(1).mean(),
        cold_copper_W=sum(3 * np.where(x6, 0.205, 0.2) * (rms / EFF / np.where(x6, 2.1, 1.8)) ** 2),
        accessory_rms_Nm=np.max(np.sqrt(np.mean(torque[window, 12:] ** 2, axis=0))),
        steady_peak_foot_N=force[window].max(),
        steady_gear_fraction=(abs(torque[window, :12] - m.dof_armature[dofs] * acc[window]) / peak).max(),
        gear_time_s=np.argmax(abs(torque[:, worst_gear] - m.dof_armature[dofs[worst_gear]] * acc[:, worst_gear])) * dt,
        min_contact_legs=int(np.sum(loaded, axis=1).min()),
        three_support_share=np.mean(np.sum(loaded, axis=1) >= 3),
        any_air_ms=1000 * flight_times(air, dt).max(initial=0),
        x4_high_rpm_Nm=np.where(abs(vel[:, ~x6]) * 30 / pi >= 71, abs(torque[:, :12][:, ~x6] / EFF[~x6]), 0).max(),
    )
    if burst_ramp is not None:
        # Include the ramps and 1.5 s settling tail. Then continue the powered
        # stance to 30 s for a separate duty-cycle estimate. No repeated launch.
        launch = round((0.5 + case.delay) / dt)
        elapsed = (n - launch) * dt
        if elapsed > 30:
            raise ValueError("Burst and settle must fit in the illustrative 30 s cycle")
        drive = torque[launch:, :12] / EFF
        q2 = np.sum(drive**2, axis=0) * dt
        ratings = cont / EFF
        equivalent = q2 / ratings**2
        # Targets are constant after settling. Allow the four feet to redistribute
        # loads throughout the hold instead of extrapolating a single sample.
        holding = np.empty((round((30 - elapsed) / dt), 12))
        for j in range(len(holding)):
            mj.mj_step(m, d)
            holding[j] = d.actuator_force[:12]
        if d.time < launch * dt + 30 - dt or not np.isfinite(holding).all():
            raise RuntimeError("Simulation reset or nonfinite torque in extended hold")
        cycle = np.sqrt((equivalent + np.sum(holding**2, axis=0) * dt / cont**2) / 30)
        copper = 3 * np.where(x6, 0.205, 0.2) * q2 / np.where(x6, 2.1, 1.8) ** 2
        # Use the initial floor frame. Braking travel starts when the stop
        # ramp is issued, including the bus delay before it reaches the robot.
        stop_request = round(brake / dt)
        result.update(
            ramp_s=ramp,
            full_s=steady,
            command_s=2 * ramp + steady,
            launch_to_settle_s=elapsed,
            travel_x_m=pose[-1, 0] - pose[launch, 0],
            full_x_m=pose[end, 0] - pose[start, 0],
            braking_x_m=pose[stop_request:, 0].max() - pose[stop_request, 0],
            max_abs_y_m=abs(pose[launch:, 1] - pose[launch, 1]).max(),
            final_yaw_deg=np.rad2deg(pose[-1, 5] - pose[launch, 5]),
            settled=bool(force[last].min() > 5 and stop < 0.001),
            peak_load_phase="entry"
            if result["gear_time_s"] < start * dt
            else ("full" if result["gear_time_s"] < end * dt else "exit"),
            equiv_s=equivalent.max(),
            equiv_joint=LEGS[np.argmax(equivalent)],
            pulse_rms_fraction=np.sqrt(equivalent.max() / elapsed),
            cycle30_fraction=cycle.max(),
            cycle30_joint=LEGS[np.argmax(cycle)],
            hold_shift_mm=1000 * np.linalg.norm(d.xpos[chassis, :2] - pose[-1, :2]),
            leg_copper_J=copper.sum(),
            max_drive_copper_J=copper.max(),
            clip_ms=1000 * dt * np.count_nonzero((abs(torque[:, :12]) >= 0.7 * peak - 1e-7).any(axis=1)),
        )
    return {k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v for k, v in result.items()}


CASES = (
    Case("as_drawn", repacked=False, kg=None, stock=True, delay=0, grip=1, friction=0, inertia=1),
    Case("old_matched", repacked=False),
    Case("parts", kg=None),
    Case("design"),
    Case("design_pad", contact_s=0.016),
    Case("half_step", dt=0.0005),
    Case("zeros", seed=27),
    Case("low_J", inertia=3.28, seed=41),
    Case("high_J_clean", inertia=32.8),
    Case("high_J", inertia=32.8, seed=44),
    Case("smooth", mu=0.4, seed=101, grip=1.0, delay=0.01),
    Case("heavy", kg=16.5, mu=1.1, seed=22, inertia=32.8, delay=0.03),
    Case("heavy_pad", kg=16.5, mu=1.1, seed=22, inertia=32.8, delay=0.03, contact_s=0.016),
    Case("hind_X6", kg=17.34, upgrade=True),
    Case("hind_X6_fine", kg=17.34, upgrade=True, dt=0.0005),
    Case("hind_X6_zeros", kg=17.34, upgrade=True, seed=27),
    Case("hind_X6_low", kg=17.34, upgrade=True, inertia=3.28, seed=41),
    Case("hind_X6_heavy", kg=18.34, mu=1.1, seed=22, upgrade=True, inertia=32.8, delay=0.03),
    Case("hind_X6_high", kg=17.34, upgrade=True, inertia=32.8, seed=44),
)


def run_one(pair):
    row = trial(*pair)
    print(
        pair[0].name,
        pair[1],
        *[row.get(k) for k in ("mps", "yaw_rad_s", "rms_fraction", "gear_fraction", "flights_20ms")],
        flush=True,
    )
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--cases", nargs="+", choices=[c.name for c in CASES])
    p.add_argument("--motions", nargs="+", choices=list(GAITS))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--calibration",
        action="store_true",
        help="Pair the selected builds on 10 signed encoder offset patterns (seeds 201 to 210)",
    )
    p.add_argument("--xml", action="store_true", help="Also export the stand model for each selected case")
    p.add_argument("--steer", action="store_true", help="Use gyro heading correction on straight commands")
    args = p.parse_args()
    cases = [c for c in CASES if not args.cases or c.name in args.cases]
    if args.steer:
        if not args.motions or any(name not in ("walk", "brisk", "trot", "run") for name in args.motions):
            p.error("--steer needs --motions with only walk, brisk, trot or run")
        if any(c.seed is None for c in cases) and not args.calibration:
            p.error("Select seeded cases or --calibration for repeatable gyro noise")
        cases = [replace(c, steer=True) for c in cases]
    if args.calibration:
        cases = [replace(c, name=f"{c.name}_{seed}", seed=seed) for c in cases for seed in range(201, 211)]
    motions = args.motions or list(GAITS)
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(run_one, [(c, name) for c in cases for name in motions]))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "trials.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if args.xml:
        for c in cases:
            (args.out / f"{c.name}.xml").write_text(model_xml(c, GAITS["stand"]))
    settings = dict(
        mujoco=mj.__version__,
        numpy=np.__version__,
        source_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),
        cases=[asdict(c) for c in cases],
        gaits={name: asdict(GAITS[name]) for name in motions},
        absolute_target_max_rad={
            name: np.abs([targets(GAITS[name], i * 0.01) for i in range(round(100 * GAITS[name].period))])
            .reshape(-1, 3)
            .max(axis=0)
            .tolist()
            for name in motions
        },
    )
    (args.out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"{len(rows)} motion trials, {sum(r['fell'] for r in rows)} falls. Results in {args.out}")


if __name__ == "__main__":
    main()
