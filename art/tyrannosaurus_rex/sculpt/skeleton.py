"""The adult's skeleton for MuJoCo: a display model, a sweep of every joint and a walk.

Bodies that the training model in mesozoic-labs also has keep its names. The positions come from adult.json. This model is for
looking at. It has no gravity, contacts or motors, and its joint limits are only there to test the skin.
"""

import json

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

import adult

FPS, SWEEP_FRAMES = 24, 12
J, FOOT = adult.JOINTS, adult.SPEC["foot"]
PELVIS = np.array([0, 0, J["hip"][2]])
#: Steady slow walk: 1.28 m/s (van Bijlert et al. 2021) with 3.6 m strides, at the short end of what tracks show.
SPEED, STRIDE_FRAMES = 1.28, 68
STRIDE = SPEED * STRIDE_FRAMES / FPS
#: Share of the stride that a foot stays on the ground. Ostriches at the same relative speed keep it down for about 0.74.
GROUNDED = 0.67
#: How far the middle of a walking foot lands from the midline, and how far it turns inward in degrees.
TRACK, INWARD = float(np.mean(FOOT["walking_foot_centre_from_midline"])), 5.0

#: Mass in kg and its middle, from the joint, of the flesh that moves with each body: measured on the finished skin.
FLESH = {
    "pelvis": (3800, (0.97, 0, -0.13)), "neck": (640, (0.52, 0, 0.21)), "skull": (460, (0.36, 0, -0.185)),
    "tail_1": (1080, (-0.41, 0, -0.24)), "tail_2": (480, (-0.48, 0, -0.145)), "tail_3": (240, (-0.52, 0, -0.07)),
    "tail_4": (80, (-0.51, 0, -0.03)), "tail_5": (22, (-0.38, 0, 0)), "thigh": (900, (0.03, 0.045, -0.505)),
    "tibia": (168, (-0.22, -0.025, -0.395)), "metatarsus": (50, (0.074, -0.018, -0.375)), "toe": (9, (0.1, 0, -0.1)),
    "tip": (4, (0.15, 0, -0.04)), "arm": (6, (-0.1, 0.13, -0.1)), "forearm": (4, (0.05, 0, -0.2)),
}  # fmt: skip


def bodies():
    """Name: (parent, world position, joints as (suffix, axis, low, high in degrees), box size)."""
    made = {
        "pelvis": (None, PELVIS, (), (3.4, 1.2, 1.7)),
        "neck": ("pelvis", J["neck_base"], (("pitch", "y", -25, 25), ("yaw", "z", -20, 20)), (1.2, 0.75, 1.0)),
        "skull": ("neck", J["head_joint"], (("pitch", "y", -25, 30),), (1.3, 0.8, 0.8)),
    }
    parent = "pelvis"
    for i, name in enumerate(("tail_base", "tail_a", "tail_b", "tail_c", "tail_d")):
        joints = (("pitch", "y", -12, 12), ("yaw", "z", -10, 10)) if i < 3 else ()
        made[f"tail_{i + 1}"] = (parent, J[name], joints, (1.2, 0.7 - 0.13 * i, 1.0 - 0.2 * i))
        parent = f"tail_{i + 1}"
    for side, sign in (("r", -1), ("l", 1)):
        flip = np.array([1, sign, 1])
        out = (-12, 15) if sign > 0 else (-15, 12)  # Farther outward than inward.
        leg = [
            ("thigh", "pelvis", J["hip"], (("hip_pitch", "y", -45, 30), ("hip_roll", "x", *out), ("hip_yaw", "z", -15, 15)), (0.7, 0.45, 1.1)),
            ("tibia", f"{side}_thigh", J["knee"], (("knee", "y", -20, 50),), (0.5, 0.4, 1.1)),
            ("metatarsus", f"{side}_tibia", J["ankle"], (("ankle", "y", -60, 28), ("ankle_roll", "x", -12, 12)), (0.3, 0.35, 0.6)),
        ]  # fmt: skip
        for d in (2, 3, 4):
            toe = ((f"toe_d{d}_joint", "y", -60, 35), (f"toe_d{d}_spread", "z", -12, 12))[: 1 if d == 3 else 2]
            leg.append((f"toe_d{d}", f"{side}_metatarsus", J[f"toe_base_{d}"], toe, (0.3, 0.15, 0.15)))
            leg.append(
                (
                    f"tip_d{d}",
                    f"{side}_toe_d{d}",
                    np.array(FOOT["toe_bend"][f"toe_{d}"]),
                    ((f"tip_d{d}_joint", "y", -55, 25),),
                    (0.4, 0.12, 0.1),
                )
            )
        for name, parent, at, joints, size in leg:
            made[f"{side}_{name}"] = (parent, at * flip, joints, size)
        made[f"{side}_arm"] = ("pelvis", J["shoulder"] * flip, (), (0.15, 0.15, 0.4))
        made[f"{side}_forearm"] = (f"{side}_arm", J["elbow"] * flip, (), (0.1, 0.1, 0.5))
    return made


HEADER = """<!-- A display model of an adult Tyrannosaurus rex the size of Sue (FMNH PR 2081), written by sculpt/skeleton.py.
     It shows the realistic skin and moves its joints. It is not a physics model: it has no gravity, contacts or motors. -->
<mujoco model="tyrannosaurus_rex_adult">
  <compiler angle="degree" autolimits="true"/>
  <option gravity="0 0 0"/>
  <statistic center="-1 0 1.9" extent="6"/>
  <visual>
    <global fovy="38" offwidth="1920" offheight="1080" azimuth="-125" elevation="-8"/>
    <quality shadowsize="8192" offsamples="8"/>
    <map znear="0.02" zfar="60" shadowclip="2.5"/>
    <rgba haze=".62 .70 .78 1"/>
    <headlight ambient=".34 .34 .35" diffuse=".28 .28 .28" specular=".04 .04 .04"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1=".78 .84 .88" rgb2=".45 .56 .66" width="64" height="512"/>
    <texture name="earth" type="2d" builtin="checker" rgb1=".40 .36 .30" rgb2=".44 .40 .335" width="512" height="512"/>
    <material name="earth" texture="earth" texrepeat=".5 .5" texuniform="true" specular="0" shininess="0"/>
"""


def write_model(path, pack="", skins=None, keys=()):
    """Save the display model. pack is the skin pack's folder beside it and skins the entries of its skin.json."""
    out, table = [HEADER], bodies()
    for e in skins or ():
        out.append(f'    <texture name="{e["name"]}" type="2d" colorspace="linear" file="{pack}/{e["texture"]}"/>\n')
        out.append(
            f'    <material name="{e["name"]}" texture="{e["name"]}" specular="{e["specular"]:.3g}" shininess="{e["shininess"]:.3g}"/>\n'
        )
    out.append(
        '  </asset>\n  <worldbody>\n    <geom name="ground" type="plane" size="0 0 1" material="earth" contype="0" conaffinity="0"/>\n'
    )

    def add(name, depth):
        parent, at, joints, size = table[name]
        pad = "  " * depth
        offset = at - (table[parent][1] if parent else 0)
        out.append(f'{pad}<body name="{name}" pos="{" ".join(f"{v:.6g}" for v in offset)}">\n')
        if parent is None:
            out.append(f'{pad}  <freejoint name="root"/>\n')
            out.append(
                f'{pad}  <light name="sun" mode="track" type="directional" pos="1.2 1.8 3" dir="-.33 -.48 -.81" diffuse=".75 .70 .62" specular=".2 .2 .2" castshadow="true"/>\n'
            )
            out.append(
                f'{pad}  <light name="sky" mode="track" type="directional" pos="-3 -5 8" dir=".3 .5 -.8" diffuse=".16 .18 .21" specular="0 0 0" castshadow="false"/>\n'
            )
            out.append(f'{pad}  <camera name="beside" mode="track" pos="-1.1 10.4 -.85" xyaxes="-1 0 0 0 .02 1"/>\n')
            out.append(
                f'{pad}  <camera name="ahead" mode="track" pos="7.8 6.3 -1.0" xyaxes="-.625 .78 0 .02 .02 1"/>\n'
            )
        for suffix, axis, low, high in joints:
            joint = (
                f"{name}_{suffix}"
                if name in ("neck",) or name.startswith("tail")
                else "head_pitch"
                if name == "skull"
                else f"{name[0]}_{suffix}"
            )
            out.append(
                f'{pad}  <joint name="{joint}" axis="{" ".join(str(int(axis == a)) for a in "xyz")}" range="{low} {high}" damping="1"/>\n'
            )
        a, b, c = np.square(size)
        part = name if name in FLESH else name[2:].split("_")[0]
        mass, middle = FLESH[part][0], np.array(FLESH[part][1]) * (1, -1 if name[:2] == "r_" else 1, 1)
        inertia = mass / 12 * np.array([b + c, a + c, a + b])
        out.append(
            f'{pad}  <inertial pos="{" ".join(f"{v:.4g}" for v in middle)}" mass="{mass:.4g}" diaginertia="{" ".join(f"{v:.4g}" for v in inertia)}"/>\n'
        )
        for child in table:
            if table[child][0] == name:
                add(child, depth + 1)
        out.append(f"{pad}</body>\n")

    add("pelvis", 2)
    out.append("  </worldbody>\n")
    if skins:
        out.append("  <deformable>\n")
        out += [
            f'    <skin name="{e["name"]}" file="{pack}/{e["file"]}" material="{e["name"]}" group="1"/>\n'
            for e in skins
        ]
        out.append("  </deformable>\n")
    if keys:
        out.append("  <keyframe>\n")
        out += [f'    <key name="{name}" qpos="{" ".join(f"{v:.5g}" for v in q)}"/>\n' for name, q in keys]
        out.append("  </keyframe>\n")
    path.write_text("".join(out) + "</mujoco>\n", encoding="utf-8")


def _x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _reach(at, turn, sign, ball, tilt, heading, guess, air=0.0):
    """Leg joints that put the ball of the foot in place, tilt the metatarsus and turn the foot. Radians.

    air is 0 for a foot that must lie flat on the ground and 1 for one that swings free.
    """
    flip = np.array([1, sign, 1])
    hip, knee, ankle, base = (J[n] * flip for n in ("hip", "knee", "ankle", "toe_base_3"))
    start = at + turn @ (hip - PELVIS)

    def miss(q):
        thigh = turn @ _y(q[0]) @ _x(q[1]) @ _z(q[2])
        shank = thigh @ _y(q[3])
        foot = shank @ _y(q[4]) @ _x(q[5])
        there = start + thigh @ (knee - hip) + shank @ (ankle - knee) + foot @ (base - ankle)
        across = foot[:, 1]  # The hinge line of the toes.
        front = np.cross(across, (0, 0, 1))
        pitch = np.arctan2(foot[:, 2] @ front, foot[2, 2])
        return np.r_[
            (there - ball) * 5,
            pitch - tilt,
            (1 - air) * across[2] + air * q[5],
            np.arctan2(-across[0], across[1]) - heading,
        ]

    found = least_squares(miss, guess, method="lm")
    if np.abs(found.fun).max() > 0.02:
        raise ValueError(f"The leg cannot reach {np.round(ball, 2)}: missed by {np.round(found.fun, 3)}")
    return found.x


#: The ball of the foot, the bend within the middle toe and the tip of its claw, along the foot from the ball.
BALL = J["toe_base_3"] * (0, 0, 1)
BEND = np.array(FOOT["toe_bend"]["toe_3"]) - J["toe_base_3"] * (1, 1, 0)
TIP = (J["toe_tip_3"] - J["toe_base_3"]) * (1, 0, 0) + (0, 0, 0.01)

#: Degrees at phases of the stride, from the landing of the foot. The foot leaves the ground at GROUNDED. The rear part
#: of the toes lifts first, then the front part rolls off over the claws.
PATTERN = {
    "tilt": [(0, -15), (0.10, -8), (0.30, 7), (0.44, 20), (0.56, 34), (0.67, 44), (0.75, 33), (0.84, 7), (0.93, -11)],
    "toe": [(0, 0), (0.06, 0), (0.40, 0), (0.54, 19), (0.67, 44), (0.75, 43), (0.84, 20), (0.92, 1), (0.985, 0)],
    "tip": [(0, 0), (0.06, 0), (0.55, 0), (0.67, 14), (0.75, 36), (0.84, 23), (0.92, 2), (0.985, 0)],
}
#: Where the ball of the foot lands ahead of the hips, how far it lifts and how far it swings outward past the other leg.
LAND, LIFT, ARC = 1.09, 0.15, 0.42


def _periodic(rows):
    phase, value = np.array(rows, float).T
    phase, value = np.concatenate([phase - 1, phase, phase + 1]), np.deg2rad(np.tile(value, 3))
    fine = np.arange(-1, 2, 0.001)
    return CubicSpline(fine, gaussian_filter1d(PchipInterpolator(phase, value, extrapolate=True)(fine), 12))


CURVES = {name: _periodic(rows) for name, rows in PATTERN.items()}


def _planted(phase):
    """The ball of the foot on the ground, from the hips along the foot. The toes roll it forward and up."""
    toe, tip = CURVES["toe"](phase), CURVES["tip"](phase)
    return (LAND - phase * STRIDE, 0, 0) + TIP + _y(tip) @ (BEND - TIP) + _y(toe) @ (BALL - BEND)


def foot_path(phase):
    """Ball of the foot from the hips, metatarsus tilt, pitch of the toes and of their front part, and how free it swings."""
    phase %= 1.0
    angles = [float(CURVES[name](phase)) for name in ("tilt", "toe", "tip")]
    if phase <= GROUNDED:
        return _planted(phase), *angles, 0.0
    u, h, span = (phase - GROUNDED) / (1 - GROUNDED), 1e-3, 1 - GROUNDED
    a, b, before, after = (_planted(t) for t in (GROUNDED, 0.0, GROUNDED - h, h))
    c = u * u * u * (u * (6 * u - 15) + 10)
    leave, meet = u * (1 - u) ** 3 * (1 + 3 * u), -((1 - u) * u**3 * (1 + 3 * (1 - u)))
    ball = a + (b - a) * c + leave * span * (a - before) / h + meet * span * (after - b) / h
    ball[2] += LIFT * np.sin(np.pi * u**0.9) ** 2
    return ball, *angles, np.sin(np.pi * u) ** 2


def _pose(model, root, turn, legs, others):
    q = np.zeros(model.nq)
    q[:3] = root
    mujoco.mju_mat2Quat(q[3:7], turn.ravel())
    for side, (angles, toe, tip, spread) in legs.items():
        values = dict(zip(("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle", "ankle_roll"), angles))
        values |= {f"toe_d{d}_joint": toe for d in (2, 3, 4)} | {f"tip_d{d}_joint": tip for d in (2, 3, 4)}
        values |= {"toe_d2_spread": spread, "toe_d4_spread": -spread}
        for name, value in values.items():
            q[model.joint(f"{side}_{name}").qposadr[0]] = value
    for name, value in others.items():
        q[model.joint(name).qposadr[0]] = value
    return q


def standing(model, apart=0.24, stagger=0.65):
    """At rest with the feet under the body. One foot is a third of a step ahead, so that the inner toes have room."""
    root, legs = PELVIS - (0, 0, 0.04), {}
    for side, sign, ahead in (("l", 1, 0.5 * stagger), ("r", -1, -0.5 * stagger)):
        ball = BALL + (J["toe_base_3"][0] + ahead, sign * apart, 0)
        legs[side] = _reach(root, np.eye(3), sign, ball, 0.0, 0.0, np.zeros(6)), 0.0, 0.0, 0.0
    return _pose(
        model, root, np.eye(3), legs, {"tail_1_yaw": 0.05, "tail_2_yaw": 0.05, "neck_yaw": 0.06, "head_pitch": 0.03}
    )


def walk(model, strides=3):
    """Joint positions at FPS. The feet follow the tracks; the sway of body, neck and tail is drawn by eye."""
    rows, guess = [], {"l": np.zeros(6), "r": np.zeros(6)}
    for frame in range(-STRIDE_FRAMES, strides * STRIDE_FRAMES):
        t = frame / STRIDE_FRAMES
        w = 2 * np.pi * t
        # The left foot lands at t = 0. The body is highest over each planted foot and leans toward it.
        over = np.sin(w - 0.45)
        rise, pitch = -0.028 * np.cos(2 * w - 0.3), np.deg2rad(0.6) * np.sin(2 * w)
        root = np.array([STRIDE * t, 0.055 * over, PELVIS[2] - 0.115 + rise])
        turn = _z(np.deg2rad(2.6) * np.cos(w)) @ _y(pitch) @ _x(np.deg2rad(1.6) * over)
        legs = {}
        for side, sign, shift in (("l", 1, 0.0), ("r", -1, 0.5)):
            ball, tilt, toe, tip, air = foot_path(t + shift)
            heading = -sign * np.deg2rad(INWARD)
            ball = _z(heading) @ (ball * (0, 1, 1)) + (root[0] + ball[0], sign * (TRACK + ARC * air), 0)
            guess[side] = _reach(root, turn, sign, ball, tilt, heading, guess[side], air)
            legs[side] = guess[side], toe - tilt, tip - toe, sign * np.deg2rad(11) * air
        # The neck takes out the body's pitch and half its bounce, so that the eyes stay level.
        yaw = np.deg2rad(2.6) * np.cos(w)
        neck = (0.5 * rise - 2.5 * pitch) / 1.2
        others = {
            "neck_yaw": -0.9 * yaw, "neck_pitch": 0.6 * neck, "head_pitch": -pitch - 0.6 * neck,
            "tail_1_yaw": np.deg2rad(3.6) * np.cos(w - 0.5), "tail_2_yaw": np.deg2rad(4.2) * np.cos(w - 1.2),
            "tail_3_yaw": np.deg2rad(4.8) * np.cos(w - 1.9), "tail_1_pitch": np.deg2rad(0.8) * np.cos(2 * w - 0.6),
            "tail_2_pitch": np.deg2rad(1.1) * np.cos(2 * w - 1.3), "tail_3_pitch": np.deg2rad(1.4) * np.cos(2 * w - 2.0),
        }  # fmt: skip
        if frame >= 0:
            rows.append(_pose(model, root, turn, legs, others))
    return np.array(rows)


def sweep(model):
    """Every joint in turn from rest to both limits and back. The other leg steps back where the feet would meet."""
    poses, names = [model.qpos0.copy()], []
    for joint in np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE):
        names.append(model.joint(joint).name)
        side, _, part = names[-1].partition("_")
        meets = part in ("hip_roll", "hip_yaw", "ankle_roll", "toe_d2_spread")
        low, high = model.jnt_range[joint]
        for phase in np.arange(1, SWEEP_FRAMES + 1) * 2 * np.pi / SWEEP_FRAMES:
            poses.append(model.qpos0.copy())
            poses[-1][model.jnt_qposadr[joint]] += np.sin(phase) * (high if np.sin(phase) > 0 else -low)
            if meets:
                other = model.joint({"l": "r", "r": "l"}[side] + "_hip_pitch")
                poses[-1][other.qposadr[0]] = np.deg2rad(28) * np.sqrt(np.abs(np.sin(phase)))
    return np.array(poses), names


def frames(model, poses):
    """World position and rotation of every body in each pose."""
    data = mujoco.MjData(model)
    at, turned = np.empty((len(poses), model.nbody - 1, 3)), np.empty((len(poses), model.nbody - 1, 4))
    for i, q in enumerate(poses):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        at[i], turned[i] = data.xpos[1:], data.xquat[1:]
    return at, turned


def load(folder):
    """The display model without a skin."""
    path = folder / "skeleton.xml"
    write_model(path)
    return mujoco.MjModel.from_xml_path(str(path))


def write_rig(folder):
    """Save walk.npz for MuJoCo and rig.npz for Blender."""
    model = load(folder)
    stride = walk(model)
    np.savez_compressed(folder / "walk.npz", qpos=stride, times=np.arange(len(stride)) / FPS)
    poses, joints = sweep(model)
    clip_pos, clip_quat = frames(model, poses)
    motion_pos, motion_quat = frames(model, stride)
    meta = {
        "schema": "mesozoic.skin-rig/v1", "species": "tyrannosaurus_rex", "embodiment": "anatomical", "size": "adult, FMNH PR 2081",
        "bodies": [model.body(i).name for i in range(1, model.nbody)], "parents": (model.body_parentid[1:] - 1).tolist(),
        "materials": [], "clip_joints": joints, "clip_frames_per_joint": SWEEP_FRAMES,
    }  # fmt: skip
    np.savez_compressed(
        folder / "rig.npz", meta=json.dumps(meta), body_pos=clip_pos[0], body_quat=clip_quat[0],
        clip_pos=clip_pos, clip_quat=clip_quat, motion_pos=motion_pos, motion_quat=motion_quat,
    )  # fmt: skip
    return model, stride
