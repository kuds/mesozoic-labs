"""Reshape the sculpt to the evidence-based proportions of an adult T. rex.

The anatomy modules place every muscle and fold on the skeleton that the MuJoCo training model had up to physics r12,
whose legs were too long and whose head was too big for an adult. This module moves each part to where adult.json puts
it: the measured specification for "Sue" (FMNH PR 2081), in metres, with the ground below the hips as origin.
"""

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import identity
from scipy.sparse.linalg import bicgstab

import arms
import head
import legs
import mesh
from rigging import step

SPEC = json.loads((Path(__file__).parent / "adult.json").read_text())
JOINTS = {name: np.array(p) for name, p in SPEC["joints"].items() if name not in ("sources", "confidence", "notes")}
#: Metres in the adult for 1 mm of the sculpt, on a typical stretch of skin.
TYPICAL = 0.0036
EYE, EYE_RADIUS = np.array(SPEC["eye"]["eyeball_centre"]), SPEC["eye"]["eyeball_diameter"] / 2

#: Places along the body: the sculpt's x in mm and the adult's in metres.
ALONG = [
    (-1639, -7.21), (-1350, -5.985), (-1100, -4.697), (-800, -3.346), (-500, -2.177), (-200, -0.92), (-50, 0.0),
    (220, 1.16), (465, 2.22), (550, 2.56), (700, 3.27), (806, 3.698), (931, 4.071), (1060, 4.47), (1196, 4.960),
]  # fmt: skip
#: Joints of the sculpt.
HIP, KNEE, ANKLE, BALL = (
    np.array(p, float) for p in ((-50, 140, 930), (-26, 140, 563), (-61, 140, 230), (-1, 140, 80))
)
#: How much the front of the muzzle widens, in metres per mm of the sculpt. Slices cannot measure a blunt end.
MUZZLE = np.array([(1138, 0.00352), (1154, 0.00338), (1171, 0.00302), (1192, 0.0025)])
FINGER_TIP = arms.FINGERS[1][1][-1]


def head_frame(back, up):
    """World x and z of a place in the skull's own frame: metres back from the snout and up from the tooth line."""
    a = np.deg2rad(SPEC["head_stations"]["pitch_nose_down"])
    back, up = np.asarray(back, float), np.asarray(up, float)
    return 4.934 - back * np.cos(a) + up * np.sin(a), 2.981 + back * np.sin(a) + up * np.cos(a)


def outline(name, x):
    """The measured height or width of the body at x. Where head and neck overlap, the larger one counts."""
    rows = []
    for part in ("body_stations", "head_stations"):
        table = sorted(SPEC[part]["stations"], key=lambda s: s["x"])
        at = np.array([s["x"] for s in table])
        value = PchipInterpolator(at, [s[name] for s in table])(np.clip(x, at[0], at[-1]))
        rows.append(-value if name == "bottom_z" else value)
    body, face = rows
    share = step(x, 3.60, 3.98)
    larger = np.maximum(body, face)
    # The skull is at its widest over the jaw joint, so its width counts from there on.
    joint = (3.45, 3.57) if name == "width" else (3.55, 3.79)
    out = np.where(
        share < 0.5, body + (larger - body) * step(x, *joint), face + (larger - face) * (1 - step(x, 3.79, 3.97))
    )
    out = gaussian_filter1d(out, 1.5, mode="nearest")
    return -out if name == "bottom_z" else out


def soften(row, x):
    """Smooth a correction along the body: broadly on the trunk and tail, finely on the head."""
    fine = step(x, 780, 850)
    return gaussian_filter1d(row, 4, mode="nearest") * (1 - fine) + gaussian_filter1d(row, 2, mode="nearest") * fine


class Body:
    """Head, neck, trunk and tail: slices moved along the body and refitted to the measured outline."""

    def __init__(self, v, limb):
        self.x = x = np.arange(-1636, 1194, 4.0)
        top, bottom, half = np.full((3, len(x)), np.nan)
        middle, flank = v[np.abs(v[:, 1]) < 14], v[limb < 0.02]
        for i, at in enumerate(x):
            near = middle[np.abs(middle[:, 0] - at) < 6]
            if len(near) > 3:
                top[i], bottom[i] = near[:, 2].max(), near[:, 2].min()
            near = flank[np.abs(flank[:, 0] - at) < 6]
            if len(near) > 3 and not -330 < at < 205:  # The thighs cover the flank there.
                half[i] = np.abs(near[:, 1]).max()
        for row in (top, bottom, half):
            good = np.isfinite(row)
            row[:] = np.interp(x, x[good], row[good])
        self.place = PchipInterpolator(*np.array(ALONG, float).T, extrapolate=True)
        to = self.place(x)
        self.old = {"top": gaussian_filter1d(top, 2), "bottom": gaussian_filter1d(bottom, 2)}
        self.new = {"top": outline("top_z", to), "bottom": outline("bottom_z", to)}
        # The tips close to a point, so take the ratio from where there is still some width.
        solid = half > 9
        self.wide = soften(np.interp(x, x[solid], (outline("width", to) / 2 / half)[solid]), x)
        # One more height is fixed besides the top and bottom: the hip sockets, and in the head the closed lips.
        self.old["fixed"] = (self.old["top"] + self.old["bottom"]) / 2
        self.new["fixed"] = (self.new["top"] + self.new["bottom"]) / 2
        hips = np.exp(-(((x + 50) / 190) ** 2))
        face = step(x, 800, 890)
        lip = head.LIP[np.argsort(head.LIP[:, 0])]
        edge = np.array(SPEC["mouth_corner"]["lip_edge_head_frame"])
        lip_x, lip_z = head_frame(edge[:, 0], edge[:, 1])
        for share, old, new in (
            (hips, HIP[2], JOINTS["hip"][2]),
            (face, np.interp(x, lip[:, 0], lip[:, 2]), np.interp(to, lip_x[::-1], lip_z[::-1])),
        ):
            self.old["fixed"] += (old - self.old["fixed"]) * share
            self.new["fixed"] += (new - self.new["fixed"]) * share
        self.soft = 22 - 14 * face
        self.half = half
        self.refit()

    def refit(self):
        """How much each half of a slice stretches, from the outlines before and after."""
        x, self.slope = self.x, {}
        for side in ("top", "bottom"):
            span = np.abs(self.old[side] - self.old["fixed"])
            ratio = np.abs(self.new[side] - self.new["fixed"]) / np.maximum(span, 1)
            solid = (span > 9) & (x < 1186)  # Where the body tapers to a point, both halves close together.
            self.slope[side] = soften(np.interp(x, x[solid], ratio[solid]), x)

    def __call__(self, p):
        def at(row):
            return np.interp(p[:, 0], self.x, row)

        s, soft = p[:, 2] - at(self.old["fixed"]), at(self.soft)
        above, below = at(self.slope["top"]), at(self.slope["bottom"])
        rise = below * s + (above - below) * soft * (np.logaddexp(0, s / soft) - np.log(2) * np.exp(-((s / soft) ** 2)))
        return np.column_stack([self.place(p[:, 0]), p[:, 1] * at(self.wide), at(self.new["fixed"]) + rise])


class Bone:
    """A limb segment, moved from one pair of joints to another.

    ahead and out are the lines across the segment that face forward and outward: metres per mm at even steps along
    it. shift moves the flesh off the line between the joints, in metres forward and outward.
    """

    def __init__(self, old, new, ahead, out, shift=((0,), (0,)), facing=((1, 0, 0), (1, 0, 0))):
        self.old, self.new = [np.asarray(p, float) for p in old], [np.asarray(p, float) for p in new]
        self.ahead, self.out, self.shift = ahead, out, shift
        self.axes = []
        for (a, b), front in zip((self.old, self.new), facing):
            along = (b - a) / np.linalg.norm(b - a)
            across = np.asarray(front, float) - along * (along @ np.asarray(front, float))
            across /= np.linalg.norm(across)
            self.axes.append((along, across, np.cross(across, along)))

    def __call__(self, p):
        (a, b), (c, d) = self.old, self.new
        along, ahead, out = ((p - a) @ axis for axis in self.axes[0])
        t = along / np.linalg.norm(b - a)

        def at(values):
            fine = np.arange(-0.3, 1.3, 0.01)
            smooth = gaussian_filter1d(np.interp(fine, np.linspace(0, 1, len(values)), values), 6)
            return np.interp(t, fine, smooth)

        ahead, out = ahead * at(self.ahead) + at(self.shift[0]), out * at(self.out) + at(self.shift[1])
        x, y, z = self.axes[1]
        return c + (t * np.linalg.norm(d - c))[:, None] * x + ahead[:, None] * y + out[:, None] * z


THIGH = Bone(
    (HIP, KNEE), (JOINTS["hip"], JOINTS["knee"]),
    (0.0029, 0.0029, 0.0030, 0.0040, 0.0040), (0.0029, 0.0030, 0.0027, 0.0031, 0.0035),
    ((-0.05, -0.06, -0.18, -0.14, -0.10), (0.0, 0.0, 0.027, -0.004, -0.007)),
)  # fmt: skip
SHANK = Bone(
    (KNEE, ANKLE), (JOINTS["knee"], JOINTS["ankle"]),
    (0.0040, 0.0039, 0.0034, 0.0037, 0.0034), (0.0035, 0.0034, 0.0041, 0.0054, 0.0046),
    ((-0.076, -0.08, -0.019, 0.039, 0.024), (-0.009, 0.0, -0.006, -0.018, 0.0)),
)  # fmt: skip
FOOT = Bone(
    (ANKLE, BALL), (JOINTS["ankle"], JOINTS["toe_base_3"]),
    (0.0035, 0.0034, 0.0033, 0.0033, 0.0034), (0.0046, 0.0048, 0.0047, 0.0046, 0.0042),
    ((0.014, 0.025, 0.025, 0.028, 0.020), (0.0,)),
)  # fmt: skip
HALLUX = Bone(
    (legs.HALLUX[0], legs.HALLUX_CLAW[-1]),
    (SPEC["foot"]["hallux"]["base"], SPEC["foot"]["hallux"]["tip"]),
    (0.0034,),
    (0.0034,),
)
UPPER_ARM = Bone((arms.SHOULDER, arms.ELBOW), (JOINTS["shoulder"], JOINTS["elbow"]), (0.0036,), (0.0036,))
FOREARM = Bone((arms.ELBOW, arms.WRIST), (JOINTS["elbow"], JOINTS["wrist"]), (0.0036,), (0.0036,))
HAND = Bone(
    (arms.WRIST, FINGER_TIP), (JOINTS["wrist"], SPEC["joints_extra"]["finger_2_tip"]), (0.0036,), (0.0036,),
    facing=(-arms.PALM, (0.10, 1, 0)),
)  # fmt: skip


def sole(p):
    """The heel and ball of the foot, flat on the ground."""
    return np.column_stack([0.012 + 0.0027 * (p[:, 0] + 37), 0.38 + 0.0036 * (p[:, 1] - 140), 0.0035 * p[:, 2]])


def toe(digit, p):
    """One digit, turned outward to its measured heading, each bone stretched to its measured length."""
    old, joints = legs.TOES[digit], np.array(SPEC["foot"]["toe_joints"][f"toe_{digit}"])[:, :2]
    a = np.deg2rad(old["heading"])
    q = p[:, :2] - old["hinge"]
    s, out = q @ [np.cos(a), np.sin(a)], q @ [-np.sin(a), np.cos(a)]
    out = out - old["bend"] * np.clip(s / old["length"], 0, None) ** 2
    tip = old["length"] + legs.CLAWS[digit][0]
    ahead = (joints[-1] - joints[0]) / np.linalg.norm(joints[-1] - joints[0])
    reach = np.append(np.linalg.norm(joints[1:] - joints[0], axis=1), 0)[:-1]
    place = PchipInterpolator([-60, 0, *old["joints"], tip], [-0.16, 0, *reach], extrapolate=True)
    wide = np.interp(
        s, [0, 60, 200], {2: (0.0034, 0.0034, 0.0034), 3: (0.0036, 0.0036, 0.0033), 4: (0.0033, 0.0032, 0.0033)}[digit]
    )
    at = joints[0] + place(s)[:, None] * ahead + (out * wide)[:, None] * [-ahead[1], ahead[0]]
    return np.column_stack([at, np.interp(s, [0, 60, 200], (0.0035, 0.0037, 0.0036)) * p[:, 2]])


def eye_socket(p):
    """The eye and its lids keep their shape, so that the eyeball still fits."""
    old, new = np.arctan2(head.EYE_AXIS[1], head.EYE_AXIS[0]), np.deg2rad(SPEC["eye"]["direction_off_straight_ahead"])
    c, s = np.cos(new - old), np.sin(new - old)
    return EYE + (p - head.EYE) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) * EYE_RADIUS / head.EYE_RADIUS


def spread(graph, share, amount):
    """Let a share of 0 to 1 flow over the surface, so that one shape passes gently into the next."""
    n = len(share)
    amount = np.broadcast_to(amount, n)
    system = identity(n, format="csr").multiply((1 + amount)[:, None]).tocsr() - graph.multiply(amount[:, None]).tocsr()
    return np.clip(bicgstab(system, share, x0=share, rtol=1e-5, maxiter=400)[0], 0, 1)


class Adult:
    """Moves points of the finished sculpt to the adult. Left and right are mirrored."""

    def __init__(self, v, f, weights, bodies):
        self.graph, self.faces = mesh.neighbors(f, len(v)), f
        column = {name: i for i, name in enumerate(bodies)}

        def both(*names):
            return sum(weights[:, column[f"{side}_{name}"]] for side in "lr" for name in names)

        toes = both("toe_d2", "toe_d3", "toe_d4", "tip_d2", "tip_d3", "tip_d4")
        q = np.abs(v * (0, 1, 0)) + v * (1, 0, 1)
        x, y, z = q.T
        self.q, self.sign = q, np.where(v[:, 1] < 0, -1.0, 1.0)
        arm = spread(self.graph, arms.mask(q), 18.0)
        leg = both("thigh", "tibia", "metatarsus") + toes
        self.body, self.moves = Body(v, np.maximum(leg, arm)), {}
        self.share = {
            "leg": leg, "arm": arm,
            "shank": both("tibia", "metatarsus") + toes, "foot": both("metatarsus") + toes, "toes": toes,
            "digit": np.column_stack([both(f"toe_d{d}", f"tip_d{d}") for d in (2, 3, 4)]) / np.maximum(toes, 1e-9)[:, None],
        }  # fmt: skip

    def __call__(self):
        """The adult's surface in metres."""
        q, share = self.q, self.share
        z = q[:, 2]

        def mix(a, b, t):
            return a + (b - a) * t[:, None]

        out = self.body(q)
        # Slide the ear, the nostril and the eye to their measured places, taking the skin around along.
        for name, old, new, reach in (
            ("ear", head.EAR, np.array(SPEC["ear"]["position"]) + (0, 0, 0.05), 80),
            ("nostril", head.NARIS, np.array(SPEC["nostril"]["position"]), 30),
            ("eye", head.EYE, EYE, 75),
            ("shoulder", arms.SHOULDER, JOINTS["shoulder"], 95),
        ):
            move = new - self.body(old[None])[0]
            if name in ("ear", "nostril"):
                move[1] = 0  # They stay on the surface.
            self.moves[name] = move
            near = np.exp(-np.square(np.linalg.norm(q - old, axis=1) / reach))
            out += np.column_stack([near, near * step(q[:, 1], 0, 0.6 * old[1]), near]) * move  # The midline stays put.
        near = np.linalg.norm(q - head.EYE, axis=1)
        out = mix(out, eye_socket(q), 1 - step(near, 19, 60))
        low = share["foot"] > 0
        digits = sole(q)
        front = spread(self.graph, step(q[:, 0] + 0.2 * z, 0, 60) * (z < 100) * low, 3.0)
        pointed = np.zeros_like(q)
        total = np.zeros(len(q))
        for i, digit in enumerate((2, 3, 4)):
            part = share["digit"][:, i] + 1e-6 * np.exp(-(((q[:, 1] - legs.TOES[digit]["hinge"][1]) / 12) ** 2))
            pointed += part[:, None] * toe(digit, q)
            total += part
        digits = mix(digits, pointed / np.maximum(total, 1e-12)[:, None], front)
        foot = mix(FOOT(q), digits, 1 - step(z, 50, 125))
        line = np.array(legs.HALLUX, float)  # Its claw hangs beside the heel pad, which must not follow it.
        thumb = np.min(
            [np.linalg.norm(q - (a + (b - a) * t), axis=1) for a, b in zip(line[:-1], line[1:]) for t in (0, 0.5, 1)],
            axis=0,
        )
        foot = mix(foot, HALLUX(q), spread(self.graph, 1 - step(thumb, 13, 24), 4.0))
        limb = mix(THIGH(q), SHANK(q), share["shank"] / np.maximum(share["leg"], 1e-9))
        # The adult's knee bends more than the sculpt's, which pinches the flesh behind it. The hamstrings fill that corner.
        limb[:, 0] -= 0.088 * np.exp(-np.square((z - 570) / 54)) * step(-q[:, 0], 40, 112)
        limb = mix(limb, foot, share["foot"] / np.maximum(share["leg"], 1e-9))
        # The belly and the root of the tail pass between the thighs, so they stay with the body.
        between = spread(self.graph, 1 - step(q[:, 1], 45, 100), 12.0) * step(z, 600, 690)
        out = mix(out, limb, share["leg"] * (1 - between))
        out = mix(out, self.arm(q), share["arm"])
        return out * np.column_stack([np.ones(len(q)), self.sign, np.ones(len(q))])

    def fit(self, rounds=4):
        """Correct the outline for what the muscles, folds and limbs changed, and return the surface."""
        body = self.body
        to = body.place(body.x)
        want = {side: outline(f"{side}_z", to) for side in ("top", "bottom")}
        wide = outline("width", to) / 2
        thin = 0.03 - 0.016 * step(to, 3.45, 3.65)  # The head changes width quickly, so measure thin slices there.
        for _ in range(rounds):
            out = self()
            middle = out[self.q[:, 1] < 14]
            flank = out[np.maximum(self.share["leg"], self.share["arm"]) < 0.02]
            for name, points in (("top", middle), ("bottom", middle), ("wide", flank)):
                got = np.full(len(to), np.nan)
                for i in range(len(to)):
                    near = points[np.abs(points[:, 0] - to[i]) < thin[i]]
                    if len(near) > 3:
                        got[i] = {"top": near[:, 2].max, "bottom": near[:, 2].min, "wide": np.abs(near[:, 1]).max}[
                            name
                        ]()
                if name == "wide":
                    ratio = np.where(
                        (body.half > 15) & ((body.x < -330) | (body.x > 205)) & (body.x < 1187), wide / got, np.nan
                    )
                    good = np.isfinite(ratio)
                    body.wide = body.wide * soften(np.interp(body.x, body.x[good], ratio[good]), body.x)
                else:
                    miss = np.where(np.isfinite(got), want[name] - got, 0) * step(body.x, -1610, -1560)
                    miss *= 1 - step(body.x, *((1150, 1180) if name == "top" else (1140, 1172)))
                    body.new[name] = body.new[name] + soften(miss, body.x)
            body.refit()
        front = body.x > 1112
        x, y = np.r_[body.x[~front][-3:], MUZZLE[:, 0]], np.r_[body.wide[~front][-3:], MUZZLE[:, 1]]
        body.wide[front] = PchipInterpolator(x, y)(np.minimum(body.x[front], MUZZLE[-1, 0]))
        return self.unfold(self.ease(self.finish(self())))

    def finish(self, v):
        """Two places that the slices of the body leave out: the flank in front of the thigh, and the tip of the tail."""
        # The front edge of the thigh muscles bulges over the flank. Hold the full width there to the outline.
        rows = [s for s in SPEC["body_stations"]["stations"] if "width_over_thighs" in s][::-1]
        x = np.arange(0.40, 1.60, 0.02)
        thighs = np.interp(x, [s["x"] for s in rows], [s["width_over_thighs"] for s in rows], right=0)
        want = (
            np.maximum(
                PchipInterpolator(*np.array([(s["x"], s["width"]) for s in SPEC["body_stations"]["stations"]][::-1]).T)(
                    x
                ),
                thighs,
            )
            / 2
        )
        flank = np.abs(v[(self.share["arm"] < 0.02) & (v[:, 2] > 2.1)])
        got = np.array([flank[np.abs(flank[:, 0] - at) < 0.015, 1].max() for at in x])
        ratio = 1 + (np.minimum(want / got, 1) - 1) * step(x, 0.55, 0.75) * (1 - step(x, 1.35, 1.55))
        ratio = np.interp(v[:, 0], x, gaussian_filter1d(ratio, 2, mode="nearest"))
        v[:, 1] *= 1 + (ratio - 1) * step(v[:, 2], 1.7, 2.1)
        # The sculpt's tail ends in a small flat face. Close it with a round tip.
        t = np.clip(1 - (v[:, 0] - v[:, 0].min()) / 0.06, 0, 1)
        v[:, 1:] = (0, JOINTS["tail_tip"][2]) + (v[:, 1:] - (0, JOINTS["tail_tip"][2])) * np.sqrt(1 - 0.98 * t**2)[
            :, None
        ]
        return v

    def ease(self, v, rounds=90):
        """Even out the skin behind the knee. The adult's bent knee crowds the sculpt's folds there into one hard line."""
        x, z = self.q[:, 0], self.q[:, 2]
        near = step(-x, 30, 75) * step(z, 500, 560) * (1 - step(z, 660, 740)) * (self.share["leg"] > 0.5)
        near = 0.9 * spread(self.graph, near, 6.0)[:, None]
        for _ in range(rounds):
            v = v + near * (self.graph @ v - v)
        return v

    def unfold(self, v, rounds=20):
        """Smooth the few triangles in the groin and between the lips that the reshaping turned inside out."""
        f = self.faces
        for _ in range(rounds):
            way = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
            folded = (way * mesh.normals(v, f)[f].sum(1)).sum(1) < 0
            if not folded.any():
                break
            near = np.zeros(len(v))
            near[f[folded]] = 1
            near = self.graph @ near + near > 0
            for _ in range(6):
                v[near] = (self.graph @ v)[near]
        return v

    @staticmethod
    def arm(q):
        out = UPPER_ARM(q)
        out += (FOREARM(q) - out) * arms.beyond_elbow(q)[:, None]
        return out + (HAND(q) - out) * step((q - arms.WRIST) @ HAND.axes[0][0], -9, 9)[:, None]


def claws(v, pieces):
    """Each claw goes with its own digit. pieces numbers the claw that each vertex belongs to."""
    out = np.empty_like(v)
    fingers = arms.LANDMARKS["claw_bases"]
    roots = {2: legs.LANDMARKS["claw_bases"][0], 3: legs.LANDMARKS["claw_bases"][1], 4: legs.LANDMARKS["claw_bases"][2]}
    roots = {**roots, "hallux": legs.LANDMARKS["claw_bases"][3], "finger1": fingers[0], "finger2": fingers[1]}
    for piece in np.unique(pieces):
        own = pieces == piece
        p = v[own]
        sign = np.sign(p[:, 1].mean())
        p = p * (1, sign, 1)
        name = min(roots, key=lambda r: np.linalg.norm(p.mean(0) - roots[r]))
        moved = toe(name, p) if name in (2, 3, 4) else HALLUX(p) if name == "hallux" else HAND(p)
        out[own] = moved * (1, sign, 1)
    return out
