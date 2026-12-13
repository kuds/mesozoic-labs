"""Offline ankle closed-chain kinematics, in shank coordinates (mm, rad).
The rod lengths are fixed at the zero-angle design pose. Pin joints are ideal
spherical joints. A and B use lateral offsets in shank coordinates on both legs.
"""

import argparse
import json
from pathlib import Path

import numpy as np

# 75-M-H-10 shank XML. Axis of rotation y for both outputs, x for foot roll.
MOTOR = np.array([[-62.3435, 0, -32.0489], [-93.3286, 0, -90.3234]])
ANKLE = np.array([-60.6896, 0, -279.132])
TARGET = np.array([[1.0, 1.0], [1.0, -1.0]])

# Motors and ankle pivot share the XML shank frame. Coordinates mm at q=(0,0).
# XZ crank values follow the study's motor offset along the tibia, 24 mm radius.
ORIGINAL = dict(crank=(11.2673, 21.1907), foot=(-30.1112, 17.565), upper_y=37.5, lower_y=30.0)
FLAT = dict(crank=(-55.0, 0.0), foot=(-55.0, 14.0), upper_y=56.0, lower_y=56.0)
BIASED = dict(crank=(-58.0, 5.0), foot=(-55.0, 14.0), upper_y=56.0, lower_y=56.0)
CHOICES = {"original": ORIGINAL, "flat": FLAT, "biased": BIASED}


def solve(q, crank=(-55.0, 0.0), foot=(-55.0, 14.0), upper_y=56.0, lower_y=56.0):
    """Return N x 2 crank angles (theta), N x 2 x 3 shank pins and N x 2 x 2 Jacobians.

    q has one [pitch,roll] pair per row. Angles in radians use the right hand
    rule about +Y. A is on the positive local Y side for BOTH legs, B negative.
    Invalid samples use the nearest angular extremum and must be rejected via
    feasible before using the points. J maps joint rates to motor rates.
    """

    pitch, roll = np.asarray(q).T
    origins = MOTOR.copy()
    origins[:, 1] = [upper_y, -upper_y]
    X, Z = foot
    y = np.array([lower_y, -lower_y])
    foot0 = np.stack((np.full(2, X), y, np.full(2, Z)), axis=-1)
    C = np.broadcast_to(np.array(crank), (2, 2))
    crank0 = np.column_stack((C[:, 0], np.zeros(2), C[:, 1]))
    L = np.linalg.norm(ANKLE + foot0 - origins - crank0, axis=1)
    cp, sp, cr, sr = [x[:, None] for x in (np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll))]
    z = sr * y + cr * Z
    w = cr * y - sr * Z
    toe = np.stack((cp * X + sp * z, w, -sp * X + cp * z), axis=-1)
    foot_pin = ANKLE + toe
    D = foot_pin - origins
    r = np.linalg.norm(C, axis=-1)
    rho = np.hypot(D[:, :, 0], D[:, :, 2])
    cosang = ((D * D).sum(-1) + r * r - L * L) / (2 * r * rho)
    valid = np.abs(cosang) <= 1.0
    a = np.arctan2(C[:, 1], C[:, 0])
    # In each motor plane the two circles meet at polar angles b +/- acos.
    # Follow the assembly branch containing the specified neutral crank.
    b = np.arctan2(D[:, :, 2], D[:, :, 0])
    nominal = ANKLE + foot0 - origins
    sign = np.sign(np.sin(a - np.arctan2(nominal[:, 2], nominal[:, 0])))
    phi = b + sign * np.arccos(np.clip(cosang, -1, 1))
    angle = np.arctan2(np.sin(a - phi), np.cos(a - phi))
    arm = np.stack((r * np.cos(phi), np.zeros_like(phi), r * np.sin(phi)), axis=-1)
    rod = D - arm
    unit = rod / L[None, :, None]

    # Differentiate ||P_foot(q) - P_crank(theta)||=L for both axes.
    def axial(x):
        return np.sum(x * unit, axis=-1)

    lever = axial(np.cross([0, 1, 0], arm))
    joint = np.stack(
        (axial(np.cross([0, 1, 0], toe)), axial(np.cross(np.stack((cp, np.zeros_like(cp), -sp), axis=-1), toe))),
        axis=-1,
    )
    J = joint / np.where(valid & (abs(lever) > 1e-9), lever, np.nan)[:, :, None]
    delta = np.sqrt((rho - r) ** 2 + D[:, :, 1] ** 2) - L
    delta2 = L - np.sqrt((rho + r) ** 2 + D[:, :, 1] ** 2)
    deficit = np.maximum(delta, delta2)
    return dict(
        feasible=valid, deficit=deficit, theta=angle, J=J, lever=lever, lengths=L, upper=origins + arm, lower=foot_pin
    )


def report(q, dt, **geometry):
    s = solve(q, **geometry)
    ok = s["feasible"].all(1)
    result = dict(
        samples=len(q),
        failed=int((~ok).sum()),
        max_rod_mismatch_mm=max(0, float(s["deficit"].max())),
        length_mm=s["lengths"].tolist(),
        home_J=solve(np.zeros((1, 2)), **geometry)["J"][0].tolist(),
    )
    if ok.all() and np.isfinite(s["J"]).all():
        J = s["J"]
        rates = np.diff(np.unwrap(s["theta"], axis=0), axis=0) / dt
        ideal = np.diff(q, axis=0) @ TARGET.T / dt
        # At fixed joint torque, theta_dot=J q_dot implies tau_joint=J.T tau_motor.
        # The ratio bounds the vector norm, not an individual shaft torque.
        err = np.abs(np.linalg.norm(s["upper"] - s["lower"], axis=-1) - s["lengths"])
        assert err.max() < 1e-7
        result.update(
            min_angle_deg=np.degrees(s["theta"].min(axis=0)).tolist(),
            max_angle_deg=np.degrees(s["theta"].max(axis=0)).tolist(),
            max_angle_error_deg=float(np.degrees(abs(s["theta"] - q @ TARGET.T).max())),
            min_motor_lever_mm=float(abs(s["lever"]).min()),
            max_speed_rad_s=float(abs(rates).max()),
            ideal_speed_rad_s=float(abs(ideal).max()),
            max_absolute_J_error=float(abs(J - TARGET).max()),
            worst_torque_multiplier=float(
                np.linalg.svd(
                    np.linalg.solve(J.transpose(0, 2, 1), np.broadcast_to(TARGET.T, J.shape)), compute_uv=False
                ).max()
            ),
            max_condition=float(np.linalg.cond(J).max()),
        )
    return result


def grid(geometry, P=0.8, R=0.4, step=0.01):
    q = np.stack(
        np.meshgrid(np.linspace(-P, P, round(2 * P / step) + 1), np.linspace(-R, R, round(2 * R / step) + 1)), -1
    ).reshape(-1, 2)
    s = solve(q, **geometry)
    ok = s["feasible"].all(1)
    stable = (abs(s["lever"]).min(axis=1) > 5) & ok
    # Numerical derivative check away from toggle singularities.
    check = q[stable][::101]
    deriv = []
    for offset in 1e-6 * np.eye(2):
        up = solve(check + offset, **geometry)["theta"]
        down = solve(check - offset, **geometry)["theta"]
        deriv.append(np.angle(np.exp(1j * (up - down))) / 2e-6)
    error = abs(np.stack(deriv, -1) - solve(check, **geometry)["J"]).max()
    assert error < 1e-5
    return dict(
        parameters_mm=geometry,
        abs_pitch_rad=P,
        abs_roll_rad=R,
        step_rad=step,
        poses=len(q),
        infeasible=int((~ok).sum()),
        min_reach_margin_mm=float(-s["deficit"].max()),
        max_valid_crank_deg=float(np.degrees(abs(s["theta"][ok]).max())),
        neutral_J=solve(np.zeros((1, 2)), **geometry)["J"][0].tolist(),
        lengths_mm=s["lengths"].tolist(),
        max_deficit_mm=float(max(0, s["deficit"].max())),
        min_valid_lever_mm=float(abs(s["lever"][ok]).min()),
        max_valid_condition=float(np.linalg.cond(s["J"][ok]).max()),
        centered_difference_max_error=float(error),
    )


def run(paths, model, choice):
    import mujoco as mj

    m = mj.MjModel.from_xml_path(str(model))
    d = mj.MjData(m)
    sides = ["left", "right"]
    bodies = [m.body(side + "_foot").id for side in sides]
    out = []
    for path in paths:
        with np.load(path) as data:
            x, dt = data["qpos"], float(data["dt"])
            source = str(data["xml_sha256"])
        frames = np.empty((len(x), 2, 4))
        for i, q in enumerate(x):
            d.qpos[:] = q
            mj.mj_kinematics(m, d)
            frames[i, :, :3] = d.xmat[bodies, 6:]
            frames[i, :, 3] = 1000 * d.xpos[bodies, 2]
        for leg, side in enumerate(sides):
            cols = [int(m.joint(side + "_ankle_" + k).qposadr[0]) for k in ("pitch", "roll")]
            q = x[:, cols]
            row = dict(
                run=path.stem,
                side=side,
                trace_model_sha256=source,
                min_pitch_roll_rad=q.min(axis=0).tolist(),
                max_pitch_roll_rad=q.max(axis=0).tolist(),
                outside_proposed_box=int(np.any(abs(q) > [0.5, 0.25], axis=1).sum()),
            )
            for name in ("original", choice):
                geo = CHOICES[name]
                info = report(q, dt, **geo)
                fx, fz = geo["foot"]
                info["min_pin_height_mm"] = float(
                    min(np.min(frames[:, leg] @ [fx, sign * geo["lower_y"], fz, 1]) for sign in (-1, 1))
                )
                row[name] = info
            out.append(row)
    return dict(
        selected=choice,
        per_leg=out,
        method="Both rods must close on the branch containing neutral. Box sweep is +/-0.8 pitch, +/-0.4 roll in 0.01 rad steps. Jacobian rows A/B and columns pitch/roll. Speed by 2-ms first differences for 500 Hz logs.",
        interpretation="Worst torque multiplier is the largest singular value of inv(J.T) times the original tendon map transpose. This bounds two-motor torque vector norm for identical joint torque in the ideal lossless linkage.",
        limits="Offline inverse kinematics of replay poses. The original layout is an inference from static capsule endpoints. No rod collisions, bearing limits, elasticity, cable routing, friction, anchor support or closed-loop dynamics tested here. Height is pin center above z=0, excluding ball radius.",
        grid={k: grid(v) for k, v in CHOICES.items()},
        proposed_box=grid(CHOICES[choice], 0.50, 0.25, 0.005),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("poses", type=Path, nargs="*", help="500 Hz qpos NPZ captures")
    parser.add_argument("--model", type=Path, default=Path(__file__).with_name("rex75.xml"))
    parser.add_argument("--choice", choices=["flat", "biased"], default="flat")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summary = json.dumps(run(args.poses, args.model, args.choice), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(summary + "\n")
    else:
        print(summary)
