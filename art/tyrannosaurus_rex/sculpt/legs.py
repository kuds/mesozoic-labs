"""Hind limbs. The joints sit at hip (-50, 140, 930), knee (-26, 140, 563), ankle (-61, 140, 230)."""

import numpy as np

from field import Field

#: Per digit: hinge at the metatarsus, heading in degrees (positive is outward), capsule length, outward bend
#: of the tip in mm, joints and pads as distances from the hinge, half width at the base and at the claw.
TOES = {
    2: dict(hinge=(19, 115), heading=-12.3, length=123, bend=-5, joints=(58, 102), pads=(50, 106), width=(24, 17)),
    3: dict(
        hinge=(19, 140), heading=0.0, length=190, bend=0, joints=(64, 116, 158), pads=(54, 110, 162), width=(26, 18)
    ),
    4: dict(
        hinge=(19, 165),
        heading=13.4,
        length=154,
        bend=6,
        joints=(44, 78, 105, 128),
        pads=(34, 70, 101, 130),
        width=(24, 16),
    ),
}
#: Claw length beyond the capsule end, half height and half width at the base.
CLAWS = {2: (58, 12, 10), 3: (53, 12, 10.5), 4: (42, 10.3, 8.4)}
#: The first digit hangs on the inner rear side, clear of the ground.
HALLUX = [(-8, 114, 90), (-20, 102, 75), (-27, 96, 61), (-29, 93, 52)]
HALLUX_CLAW = [(-27, 96, 61), (-29, 92, 49), (-27, 88, 37), (-22, 85, 27), (-18, 84, 22)]


def _toe(digit, s, across=0.0, z=0.0):
    """A point at distance s along a digit, offset outward by across, at height z."""
    toe = TOES[digit]
    a = np.deg2rad(toe["heading"])
    out = across + toe["bend"] * max(s / toe["length"], 0) ** 2
    x, y = toe["hinge"]
    return x + s * np.cos(a) - out * np.sin(a), y + s * np.sin(a) + out * np.cos(a), z


def _top(digit, s):
    """Height of the top of a digit: falling to the claw and slightly raised at each joint."""
    toe = TOES[digit]
    high = 62 if digit == 3 else 57
    drop = np.interp(s / toe["length"], [-0.1, 0.0, 0.25, 0.6, 1.0, 1.1], [-2, 0, 11, 18, 26, 34])
    return high - drop + sum(5.0 * np.exp(-(((s - j) / 11) ** 2)) for j in toe["joints"])


def _half_width(digit, s):
    toe = TOES[digit]
    base, tip = toe["width"]
    return base + (tip - base) * np.clip(s / toe["length"], 0, 1)


def _claw_path(digit):
    """Center line and radii: out of the toe tip, then curving down to just above the ground."""
    length, high, wide = CLAWS[digit]
    end = TOES[digit]["length"]
    rows = [
        (-22, 26, 0.95),
        (0, 27, 1.0),
        (0.35, 24.5, 0.94),
        (0.65, 18.5, 0.78),
        (0.86, 10.5, 0.55),
        (0.95, 5.2, 0.36),
    ]
    points = [_toe(digit, end + (u if u < 0 else u * length), 0, z) for u, z, _ in rows]
    return points, [high * k for *_, k in rows], [wide * k for *_, k in rows]


LANDMARKS = {
    "toes": {d: [_toe(d, s, 0, _top(d, s)) for s in np.linspace(-15, t["length"] + 16, 11)] for d, t in TOES.items()},
    "claw_bases": [_claw_path(d)[0][1] for d in TOES] + [HALLUX_CLAW[1]],
}


def fold(
    f, rng, center, middle, span, width, depth, slope=0.0, sag=0.0, reach=110.0, axis=(0, 0, 1), front=(1, 0, 0), side=0
):
    """A wavering skin fold round a limb, deepest near its middle and fading out at both ends.

    Angles in degrees round the limb's axis: 0 is the front, 90 the outside, 180 the back, 270 the inside.
    slope is the rise in mm from one end to the other, sag how far the middle hangs below the ends.
    """
    axis = np.asarray(axis, float)
    front = np.asarray(front, float) - np.dot(front, axis) * axis
    front /= np.linalg.norm(front)
    outside = np.cross(axis, front)
    middle, span = middle + rng.normal(0, 0.1 * span), span * rng.uniform(0.7, 1.2)
    turn = np.linspace(-0.5, 0.5, 6)
    heights = slope * turn + sag * (4 * turn**2 - 1) + rng.normal(0, 0.35 * width, 6)
    points = [
        f.edge(center + h * axis, np.cos(a) * front + np.sin(a) * outside, reach)
        for a, h in zip(np.deg2rad(middle + span * turn), heights)
    ]
    fade = np.array([0, 0.7, 1, 0.9, 0.65, 0]) if rng.random() < 0.5 else np.array([0, 0.55, 0.85, 1, 0.75, 0])
    f.crease(
        points,
        width * rng.uniform(0.85, 1.2) * np.array([0.7, 0.95, 1, 1, 0.9, 0.7]),
        depth * rng.uniform(0.65, 1.1) * fade,
        side=side,
    )


def _thigh(f):
    # Femur with the deep adductor mass, flattened from side to side.
    f.tube(
        [(-61, 107, 1060), (-59, 113, 1030), (-48, 139, 900), (-34, 143, 780), (-28, 142, 680), (-26, 141, 580)],
        [118, 118, 136, 110, 86, 64],
        blend=60,
        flat=[65, 65, 82, 74, 61, 50],
    )
    f.ellipsoid((-50, 98, 850), (100, 46, 130), blend=50)
    # Caudofemoralis runs from the tail to the back of the femur.
    f.tube(
        [(-400, 70, 905), (-300, 92, 893), (-200, 114, 872), (-110, 122, 830), (-60, 130, 770)],
        [50, 70, 72, 56, 34],
        blend=60,
    )
    # Iliotibialis: one broad sheet from the whole edge of the ilium, thickest along its front border.
    f.ellipsoid((-36, 134, 945), (178, 70, 164), blend=90, pitch=-6, roll=17)
    f.tube(
        [(80, 84, 1060), (94, 122, 950), (86, 143, 850), (71, 148, 750), (48, 147, 665), (22, 144, 590)],
        [26, 44, 46, 42, 35, 27],
        blend=50,
        flat=[20, 46, 52, 50, 42, 31],
    )
    f.tube(
        [(-44, 158, 870), (-34, 172, 790), (-24, 172, 710), (-14, 160, 630)],
        [56, 54, 42, 26],
        blend=45,
        flat=[40, 36, 29, 21],
    )
    # Femorotibialis fills the lower outer front above the knee, with its inner partner.
    f.tube(
        [(22, 172, 850), (24, 184, 760), (18, 180, 680), (18, 164, 615), (26, 150, 565)],
        [18, 36, 33, 21, 13],
        blend=30,
        flat=[14, 27, 25, 18, 12],
    )
    f.ellipsoid((8, 108, 690), (38, 28, 95), blend=34, pitch=-8, roll=-4)
    # Iliofibularis down the outer rear, flexor tibialis along the rear edge.
    f.tube(
        [(-140, 120, 1040), (-138, 172, 930), (-112, 192, 810), (-80, 190, 690), (-60, 182, 590), (-48, 176, 510)],
        [24, 46, 42, 29, 17, 9],
        blend=32,
    )
    f.tube(
        [(-200, 80, 1010), (-186, 128, 900), (-146, 146, 780), (-106, 143, 670), (-84, 124, 580), (-60, 110, 510)],
        [24, 52, 48, 34, 21, 10],
        blend=34,
    )
    # Both run on over the head of the calf, so the back of the thigh flows into the shank without a notch.
    f.tube(
        [(-134, 148, 740), (-122, 146, 680), (-104, 144, 620), (-94, 142, 565), (-92, 141, 510), (-92, 141, 455)],
        [30, 32, 32, 31, 30, 26],
        blend=34,
        flat=[34, 38, 39, 38, 37, 32],
    )
    # Seams between the muscle groups.
    seam = [(-112, 200, 970), (-90, 200, 880), (-58, 200, 780), (-42, 200, 690), (-44, 200, 600)]
    f.crease(f.trace(seam, (0, 1, 0)), [24, 21, 18, 14, 10], [0, 4, 6, 5, 0])
    seam = [(-8, 200, 850), (-16, 200, 770), (-18, 200, 700), (-17, 200, 640), (-14, 200, 590)]
    f.crease(f.trace(seam, (0, 1, 0)), [18, 16, 14, 12, 10], [0, 2, 4, 2, 0])


def _knee(f):
    # Femoral condyles with the extensor tendon over them, pulling on the tibial (cnemial) crest.
    f.ellipsoid((-28, 167, 574), (42, 25, 38), blend=26)
    f.ellipsoid((-28, 114, 574), (42, 25, 38), blend=26)
    f.ellipsoid((29, 143, 580), (27, 27, 32), blend=22)
    f.ellipsoid((6, 165, 594), (30, 21, 30), blend=30)
    f.ellipsoid((6, 121, 594), (30, 21, 30), blend=30)
    f.tube([(34, 143, 582), (41, 143, 546), (39, 143, 508)], [16, 12, 12], blend=12, flat=[20, 14, 12])
    f.tube(
        [(14, 143, 540), (30, 145, 508), (19, 146, 450), (-14, 143, 390), (-36, 141, 335)],
        [22, 19, 18, 17, 14],
        blend=24,
    )
    # Head of the fibula, and the skin that bridges the back of the joint.
    f.ellipsoid((-42, 183, 520), (17, 11, 24), blend=12)
    f.tube([(-86, 140, 640), (-76, 141, 578), (-82, 141, 510)], [22, 23, 23], blend=30, flat=[28, 28, 28])
    # Hamstring tendons: the cords on either side of the hollow.
    f.tube([(-104, 168, 720), (-80, 180, 620), (-60, 181, 555), (-46, 180, 505)], [12, 13, 9, 7], blend=20)
    f.tube([(-116, 134, 700), (-88, 113, 600), (-62, 103, 540), (-44, 102, 495)], [12, 14, 9, 7], blend=20)
    # Shallow hollows beside the extensor tendon.
    f.bump((26, 172, 536), (24, 20, 30), -4)
    f.bump((26, 114, 536), (24, 20, 30), -2)


def _shank(f):
    f.tube(
        [(-28, 141, 555), (-40, 141, 470), (-52, 141, 390), (-56, 140, 310), (-60, 140, 238)],
        [44, 50, 42, 28, 28],
        blend=24,
        flat=[46, 48, 38, 27, 28],
    )
    # Inner face of the tibia, bone close under the skin.
    f.tube(
        [(4, 124, 600), (6, 120, 545), (-2, 119, 480), (-24, 124, 400)],
        [18, 22, 24, 18],
        blend=28,
        flat=[14, 16, 17, 14],
    )
    # Tibialis cranialis on the outer front, fibularis on the outside.
    f.tube(
        [
            (2, 156, 610),
            (8, 163, 560),
            (6, 164, 515),
            (-2, 166, 465),
            (-22, 160, 385),
            (-38, 149, 305),
            (-37, 144, 250),
            (-30, 141, 212),
            (-13, 140, 172),
        ],
        [15, 22, 25, 26, 21, 11, 7, 6, 4],
        blend=24,
    )
    f.tube(
        [(-46, 180, 505), (-56, 178, 440), (-66, 168, 360), (-73, 162, 290), (-70, 163, 236)],
        [10, 15, 12, 7, 6],
        blend=20,
    )
    # Gastrocnemius: outer and inner heads joining into the Achilles tendon.
    f.tube(
        [(-46, 160, 600), (-58, 166, 565), (-78, 166, 515), (-90, 162, 450), (-96, 151, 375), (-101, 143, 320)],
        [14, 22, 36, 33, 17, 9],
        blend=22,
    )
    f.tube(
        [(-40, 120, 595), (-48, 114, 558), (-70, 114, 505), (-84, 118, 435), (-94, 131, 365), (-101, 139, 320)],
        [14, 22, 37, 34, 18, 9],
        blend=22,
    )
    f.tube(
        [(-94, 141, 390), (-103, 140, 320), (-107, 140, 268), (-101, 140, 232)],
        [14, 8, 8, 13],
        blend=12,
        flat=[24, 11, 10, 16],
    )
    f.tube([(-82, 140, 360), (-87, 140, 290), (-84, 140, 236)], [13, 10, 13], blend=14)
    for y in (118, 162):
        f.bump((-85, y, 300), (12, 16, 48), -4)


def _ankle(f):
    f.ellipsoid((-65, 140, 234), (28, 27, 42), blend=28)
    f.ellipsoid((-59, 159, 237), (16, 8, 24), blend=16, pitch=8)
    f.ellipsoid((-59, 121, 237), (16, 8, 24), blend=16, pitch=8)


def _metatarsus(f):
    f.tube(
        [(-60, 140, 226), (-41, 140, 178), (-18, 140, 120), (2, 140, 76), (12, 140, 50)],
        [29, 26, 24, 26, 28],
        blend=26,
        flat=[29, 27, 27, 34, 43],
    )
    # Metatarsals II, III and IV: three columns, the middle one proud in front lower down.
    f.tube([(-42, 120, 186), (-17, 117, 118), (4, 113, 72), (18, 114, 46)], [10, 13, 16, 18], blend=22)
    f.tube([(-30, 140, 186), (2, 140, 118), (20, 140, 74), (26, 140, 48)], [9, 12, 17, 19], blend=22)
    f.tube([(-42, 160, 186), (-17, 163, 118), (4, 167, 72), (18, 166, 46)], [10, 13, 16, 18], blend=22)
    # Flexor tendons carry the Achilles line down the back, standing off the bone.
    f.tube(
        [(-100, 140, 234), (-88, 140, 190), (-62, 140, 122), (-40, 140, 72), (-12, 140, 34)],
        [12, 9, 9, 13, 16],
        blend=17,
        flat=[15, 12, 13, 22, 30],
    )


def _foot(f):
    # Heel pad under the metatarsal heads, and webs between the toe bases.
    f.ellipsoid((2, 140, 23), (41, 44, 31), blend=26)
    for y, yaw in ((113, -12), (140, 0), (167, 13)):
        f.ellipsoid((30, y, 16), (32, 19, 22), blend=14, yaw=yaw)
    f.ellipsoid((66, 121, 24), (30, 14, 17), blend=14)
    f.ellipsoid((66, 160, 24), (30, 14, 17), blend=14)
    for digit, toe in TOES.items():
        end = toe["length"]
        a = np.deg2rad(toe["heading"])
        across = np.array([-np.sin(a), np.cos(a), 0])
        # Bones and tendons: a rounded ridge, a little higher at each joint.
        middles = np.array(toe["joints"][:-1]) + np.diff(toe["joints"]) / 2
        s = np.array(sorted([-6, 20, *toe["joints"], *middles, end - 8, end]))
        top = np.array([_top(digit, u) for u in s])
        wide = _half_width(digit, s) * np.interp(s, [end - 8, end], [1, 0.85])
        f.tube(
            [_toe(digit, u, 0, (t + 6) / 2) for u, t in zip(s, top)],
            (top - 6) / 2,
            blend=10,
            flat=wide - 4,
            flat_axis=across,
        )
        # Pads, wider than the bones above them and flattened later by the floor.
        gaps = np.diff([-12, *toe["pads"], end + 22])
        for i, pad in enumerate(toe["pads"]):
            radii = (0.66 * max(gaps[i : i + 2]), _half_width(digit, pad) + 1, 18)
            f.ellipsoid(_toe(digit, pad, 0, 14), radii, blend=9, yaw=toe["heading"])
        # Fleshy cuticle hooding the claw, and the toe pulp under it.
        _, high, thick = _claw_path(digit)
        f.tube(
            [_toe(digit, end - 16, 0, 28), _toe(digit, end + 2, 0, 28)],
            [high[0] + 4.5, high[1] + 1.5],
            blend=8,
            flat=[thick[0] + 4.5, thick[1] + 1.5],
            flat_axis=across,
        )
        f.ellipsoid(_toe(digit, end + 2, 0, 12), (17, thick[1] + 2.5, 12), blend=7, yaw=toe["heading"])
    # Hallux, held clear of the ground on the inner rear side.
    f.tube(HALLUX, [18, 14, 11, 9], blend=16)


def _foot_details(f, rng):
    # Extensor tendons fan out from the front of the ankle to the toes.
    for side in (-1, 0, 1):
        line = [
            f.edge((x, 140 + side * y, z), (1, 0, 0.4), 80)
            for x, y, z in ((-52, 5, 205), (-38, 7, 170), (-22, 10, 132), (-6, 15, 98), (8, 21, 72))
        ]
        f.crease(line, [5, 5, 5, 5.5, 6], np.array([0, -1.2, -1.7, -1.7, -0.9]) * (1.2 if side == 0 else 0.9))
    for digit, toe in TOES.items():
        end = toe["length"]
        a = np.deg2rad(toe["heading"])
        across = np.array([-np.sin(a), np.cos(a), 0])
        # Extensor tendon along the top.
        s = np.linspace(4, end - 26, 6)
        line = [f.edge(_toe(digit, u, 0, 20), (0, 0, 1), 70) for u in s]
        f.crease(line, [6, 5, 5, 4.5, 4, 3.5], [0, -2.2, -2.0, -1.8, -1.4, 0])
        # Wrinkles across each joint.
        for joint in toe["joints"]:
            for shift in np.array([-6.5, 0, 6.5]) + rng.normal(0, 0.9, 3):
                half = _half_width(digit, joint) * rng.uniform(0.62, 0.95)
                points = []
                for t in np.linspace(-1, 1, 5) * half / 16:
                    center = _toe(digit, joint + shift + rng.normal(0, 0.7), 0, 22)
                    points.append(f.edge(center, across * np.sin(t) + (0, 0, np.cos(t)), 60))
                f.crease(points, 3.0 * rng.uniform(0.9, 1.2), rng.uniform(0.8, 1.5) * np.array([0, 0.8, 1, 0.8, 0]))
        for sign in (-1, 1):
            # The outer flank of the outer toes is free from its base, the others only beyond the webs.
            free = 0 if (digit, sign) in ((2, -1), (4, 1)) else 78
            s = np.linspace(free, end + 4, 9)
            line = [f.edge(_toe(digit, u, 0, 20 + rng.normal(0, 2)), sign * across, 34) for u in s]
            f.crease(line, 3.4, 1.5 * np.array([0, *rng.uniform(0.3, 1.1, 7), 0]))
            # Creases between the pads, rising up the side.
            for before, after in zip(toe["pads"][:-1], toe["pads"][1:]):
                gap = (before + after) / 2 + rng.normal(0, 2)
                if gap < free:
                    continue
                lean, rise = rng.uniform(-6, 9), rng.uniform(20, 32)
                line = [
                    f.edge(_toe(digit, gap + lean * u * u, 0, 3 + rise * u), sign * across, 34)
                    for u in (0, 0.35, 0.7, 1)
                ]
                f.crease(line, [4.6, 4.2, 3.6, 3], rng.uniform(0.7, 1.1) * np.array([2.6, 2.4, 1.5, 0]))
        # Raised rim of the cuticle and the groove behind it.
        for back, width, depth in ((-1, 3.0, -1.0), (-7, 3.2, 1.3)):
            line = [
                f.edge(_toe(digit, end + back, 0, 28), across * np.sin(t) + (0, 0, np.cos(t)), 40)
                for t in np.linspace(-1.9, 1.9, 7)
            ]
            f.crease(line, width, depth * np.array([0, 0.8, 1, 1, 1, 0.8, 0]))


def _folds(f, rng):
    # Front of the ankle, above the toes, and above the heel pad.
    for z in (258, 248, 240, 231, 223, 213):
        fold(f, rng, (-60 + 0.25 * (232 - z), 140, z), rng.normal(0, 12), 110, 3.6, 1.6, sag=3)
    for z, x in ((99, -8), (89, -3), (79, 1), (70, 4)):
        fold(f, rng, (x, 140, z), rng.normal(0, 10), 130, 4.2, 1.6, sag=4)
    for z, x in ((60, 0), (49, 2), (39, 4)):
        fold(f, rng, (x, 140, z), 180, 150, 4.0, 2.0)
    # Knee: hanging loosely above the kneecap, crossed behind.
    for z, depth in ((634, 1.8), (617, 2.6), (602, 2.2), (586, 1.0), (566, 1.4)):
        fold(f, rng, (-26, 143, z), rng.normal(8, 12), 105, 7.0, depth, sag=rng.uniform(4, 12))
    for z, slope in ((624, 22), (607, -14), (591, 20), (574, -18)):
        fold(f, rng, (-26, 143, z), rng.normal(180, 10), 110, 7.0, 0.9, slope=slope)
    # One extra fold on each knee and ankle, so the two legs differ.
    for side, knee, ankle in ((1, 648, 267), (-1, 544, 204)):
        fold(f, rng, (-26, 143, knee), rng.normal(-12, 6), 55, 6.5, 1.5, sag=7, side=side)
        fold(f, rng, (-60 + 0.25 * (232 - ankle), 140, ankle), 15 * side, 90, 3.6, 1.4, sag=3, side=side)
    # Cracks in the callus of the heel.
    for y, z, lean in ((124, 22, 6), (139, 15, -5), (156, 24, -7)):
        line = [f.edge((0, y + lean * u, z + 13 * u), (-1, 0, 0), 60) for u in (-1, -0.3, 0.4, 1)]
        f.crease(line, 3.2, [0, 1.4, 1.2, 0])
    # Front of the hip: skin gathered between the thigh and the flank, from the groin upward.
    gathers = ((116, 780, 915, 0.9), (140, 765, 1000, 1.3), (170, 800, 950, 0.7))
    for x, low, high, depth in gathers:
        line = [
            (x - 20 + rng.normal(0, 3), 0, low),
            (x + rng.normal(0, 3), 0, 0.6 * low + 0.4 * high),
            (x + 6, 0, 0.3 * low + 0.7 * high),
            (x - 4, 0, high),
        ]
        f.crease(f.trace(line, (0, 1, 0)), [8, 10, 10, 8], [0, depth, 0.8 * depth, 0])


def _irregular(f, rng):
    """Low swells and dips under the skin of the thigh and calf, so that no surface is a perfect curve."""
    for _ in range(26):
        z = rng.uniform(360, 1000)
        middle = np.interp(z, [330, 563, 930], [-50, -30, -45])
        a = np.deg2rad(rng.uniform(20, 160))
        point = f.edge((middle, 145, z), (np.cos(a), np.sin(a), 0), 180)
        wide, long = rng.uniform(22, 38) * np.interp(z, [360, 700], [0.6, 1]), rng.uniform(34, 66)
        f.bump(
            point,
            (wide, wide, long),
            rng.choice([-1, 1]) * rng.uniform(0.8, 1.9),
            pitch=rng.normal(-5, 14),
            side=int(rng.integers(-1, 2)),
        )


def add(f):
    rng = np.random.default_rng(65)
    _thigh(f)
    _knee(f)
    _shank(f)
    _irregular(f, rng)
    _ankle(f)
    _metatarsus(f)
    _foot(f)
    _foot_details(f, rng)
    _folds(f, rng)


def _claw(path, high, wide, across, hollow=0.8):
    """A keratin sheath with a shallow groove along each side."""
    f = Field()
    f.tube(path, high, blend=0, flat=wide, flat_axis=across, step=2.0)
    path, across = np.array(path), np.array(across)
    for sign in (-1, 1):
        line = [f.edge(p, sign * across, 20) for p in path[1:]]
        f.crease(line, 1.9, hollow * np.linspace(1, 0.2, len(line)), step=2.0)
    return f


def both_sides(claw, low, top, voxel=1.2):
    """Boxes to mesh for the left claw and its mirror image."""
    return [(claw, low, top, voxel), (claw, (low[0], -top[1], low[2]), (top[0], -low[1], top[2]), voxel)]


def extras():
    """Toe claws, both sides."""
    items = []
    for digit, toe in TOES.items():
        points, high, wide = _claw_path(digit)
        a = np.deg2rad(toe["heading"])
        claw = _claw(points, high, wide, (-np.sin(a), np.cos(a), 0))
        low, top = np.min(points, axis=0) - 16, np.max(points, axis=0) + 16
        items += both_sides(claw, low, top)
    hallux = _claw(HALLUX_CLAW, [7.5, 7.5, 6.2, 4, 2.4], [6.5, 6.5, 5.4, 3.5, 2.2], (0, 1, 0))
    return {"claw": items + both_sides(hallux, np.min(HALLUX_CLAW, axis=0) - 10, np.max(HALLUX_CLAW, axis=0) + 10)}
