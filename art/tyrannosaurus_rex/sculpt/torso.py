"""Trunk, tail and neck.

Proportions follow brief.md. Masses, muscles and bones come first (add). The skin folds (add_folds) are
applied last by animal.form(), so that they run across the joins with the thighs, arms and head.
"""

import numpy as np

SIDE, UP, DOWN = (0, 1, 0), (0, 0, 1), (0, 0, -1)

# x, half width, belly line, back line, height of greatest width, squareness.
TRUNK = [
    (-1648, 3, 947, 953, 950, 2.0),
    (-1580, 9, 940, 961, 950, 2.0),
    (-1450, 18, 926, 971, 948, 2.0),
    (-1350, 25, 914, 979, 946, 2.0),
    (-1100, 41, 885, 998, 940, 2.1),
    (-800, 66, 852, 1031, 938, 2.2),
    (-650, 85, 835, 1055, 938, 2.3),
    (-500, 104, 820, 1086, 936, 2.4),
    (-350, 120, 815, 1123, 938, 2.4),
    (-240, 128, 822, 1153, 944, 2.3),
    (-170, 132, 806, 1169, 948, 2.2),
    (-100, 135, 762, 1183, 950, 2.1),
    (-30, 142, 716, 1195, 950, 2.1),
    (40, 158, 700, 1208, 945, 2.1),
    (130, 184, 703, 1224, 935, 2.1),
    (220, 198, 716, 1241, 935, 2.1),
    (320, 194, 739, 1251, 945, 2.1),
    (410, 174, 775, 1253, 960, 2.1),
    (490, 147, 826, 1251, 990, 2.0),
    (560, 118, 894, 1253, 1045, 2.0),
    (620, 82, 990, 1240, 1110, 2.0),
    (670, 50, 1085, 1230, 1150, 2.0),
]

NECK = np.array([(470, 0, 1090), (560, 0, 1135), (650, 0, 1203), (740, 0, 1259), (820, 0, 1284), (880, 0, 1288)], float)


#: Top midline from the tail tip to the back of the head, on the skin.
LANDMARKS = {
    "spine": [
        (-1645, 0, 953),
        (-1500, 0, 967),
        (-1300, 0, 985),
        (-1100, 0, 1012),
        (-900, 0, 1035),
        (-700, 0, 1063),
        (-500, 0, 1100),
        (-350, 0, 1136),
        (-200, 0, 1174),
        (-50, 0, 1204),
        (100, 0, 1233),
        (250, 0, 1258),
        (400, 0, 1265),
        (500, 0, 1276),
        (560, 0, 1298),
        (620, 0, 1332),
        (680, 0, 1359),
        (740, 0, 1376),
        (800, 0, 1385),
    ]
}


def _from_side(f, x, z):
    """Skin points on the left side, given as they appear in side view."""
    return f.trace(np.column_stack([x, np.zeros(len(z)), z]), SIDE)


def add(f):
    f.loft(TRUNK)
    f.tube(NECK, [138, 136, 126, 114, 101, 90], blend=60, flat=[116, 108, 101, 98, 96, 88], step=8)
    _back(f)
    _hips_and_tail(f)
    _belly(f)
    _shoulder(f)
    _neck(f)
    _chest(f)
    _ribs(f)


def _back(f):
    """Epaxial columns beside the spines: one cord from the tail over the hips to the back of the skull."""
    f.tube(
        [
            (-1360, 6, 948),
            (-1200, 11, 965),
            (-1000, 18, 983),
            (-700, 32, 1003),
            (-400, 46, 1050),
            (-150, 52, 1115),
            (50, 56, 1145),
            (250, 60, 1178),
            (400, 60, 1190),
            (500, 56, 1206),
            (590, 52, 1256),
            (690, 52, 1318),
            (780, 55, 1328),
            (860, 58, 1328),
        ],
        [4, 12, 22, 34, 48, 52, 54, 56, 54, 49, 45, 41, 38, 34],
        blend=34,
        step=12,
    )
    # The outer (iliocostal) strip lies on the shoulders of the ribs.
    f.tube([(60, 80, 1100), (200, 110, 1130), (320, 108, 1142), (450, 80, 1140)], [28, 38, 38, 28], blend=30, step=10)
    # Tips of the neural spines: a low ridge, uneven from one vertebra to the next.
    f.tube(
        [
            (-1250, 0, 962),
            (-800, 0, 1020),
            (-400, 0, 1096),
            (-100, 0, 1170),
            (200, 0, 1226),
            (350, 0, 1239),
            (450, 0, 1233),
            (560, 0, 1230),
        ],
        [5, 9, 10, 10, 11, 10, 10, 7],
        blend=42,
        step=20,
    )
    rng = np.random.default_rng(3)
    x = np.arange(-1150, 480, 44) + rng.uniform(-8, 8, 38)
    for tip in f.trace([(a, 0, 1000) for a in x], UP):
        f.bump(tip, (rng.uniform(20, 32), rng.uniform(12, 17), 16), rng.uniform(0.5, 6.0))


def _hips_and_tail(f):
    # Hip muscles slope from the ilium, whose edge nearly meets the spines, down to the thigh.
    f.ellipsoid((-50, 92, 1035), (195, 62, 125), blend=55, roll=14)
    # Upper edge of the ilium: a long arch under the skin, with the hollow of the hip muscles below it.
    lean = np.deg2rad([54, 42, 31, 27, 29, 36, 46, 56])
    rim = np.column_stack([np.linspace(140, -235, 8), np.zeros(8), np.full(8, 1010)])
    rim = f.trace(rim, np.column_stack([np.zeros(8), np.sin(lean), np.cos(lean)]))
    f.crease(rim, 15, [0, -4, -6, -5, -6, -5, -4, 0], step=12)
    f.crease(rim + (0, 26, -30), 24, [0, 4, 5, 4, 5, 5, 3, 0], step=16)
    # Caudofemoralis fills the tail base below the transverse processes.
    f.tube(
        [(-90, 86, 905), (-250, 80, 900), (-420, 62, 897), (-600, 42, 900), (-800, 20, 906)],
        [80, 78, 68, 52, 24],
        blend=45,
        flat=[78, 64, 50, 40, 20],
        step=15,
    )
    # Its head meets the hip muscles without a gap.
    f.ellipsoid((-225, 84, 985), (110, 56, 62), blend=50, pitch=-8)
    # Its upper border: the uneven line of the transverse processes between the upper and lower muscles.
    rng = np.random.default_rng(5)
    x = np.linspace(-230, -1280, 15)
    z = np.interp(x, [-1250, -900, -560, -230], [951, 958, 974, 996]) + rng.uniform(-3, 3, 15)
    depth = np.interp(x, [-1280, -1000, -520, -380, -290], [0, 2, 4, 2.8, 0]) * rng.uniform(0.3, 1.25, 15)
    f.crease(_from_side(f, x, z), np.interp(x, [-1280, -230], [11, 28]), depth, step=20)
    # Line under the caudofemoralis, beside the chevrons.
    x = np.linspace(-300, -900, 9)
    path = f.trace(np.column_stack([x, 0 * x, np.full(9, 930)]), (0, 0.62, -1))
    f.crease(path, 17, 4 * rng.uniform(0.6, 1.2, 9) * np.sin(np.linspace(0, np.pi, 9)), step=20)
    # Chevron tips along the underside of the tail.
    x = np.arange(-1150, -380, 52) + rng.uniform(-6, 6, 15)
    for tip in f.trace([(a, 0, 940) for a in x], DOWN):
        f.bump(tip, (rng.uniform(18, 28), 12, 14), rng.uniform(1.5, 5))


def _belly(f):
    # Pubic boot and ischium, under the skin between the thighs.
    f.ellipsoid((48, 0, 742), (88, 46, 44), blend=40)
    f.tube([(-60, 0, 800), (-160, 0, 838)], [40, 30], blend=40)
    # Soft hollow of the flank between the last rib, the ilium and the thigh.
    f.bump((112, 172, 1040), (46, 40, 78), -9, pitch=-10)


def _lower(points):
    """The shoulder sits lower than on the skeleton: all of it at the joint, less toward the back."""
    points = np.array(points, float)
    points[:, 2] -= np.interp(points[:, 2], [860, 985, 1170], [60, 78, 34])
    points[:, 0] += 6
    return points


def _shoulder(f):
    # Pectoral muscle from the breastbone to the arm.
    f.ellipsoid((482, 66, 868), (92, 58, 50), blend=55, pitch=40)
    # Shoulder blade with its muscles, leaning back from the joint; it broadens at the top.
    drawn = _lower([(470, 0, 975), (440, 0, 1020), (400, 0, 1070), (355, 0, 1122), (305, 0, 1168)])
    blade = _from_side(f, drawn[:, 0], drawn[:, 2])
    blade[:, 1] -= [24, 21, 19, 19, 30]
    f.tube(blade, [32, 29, 26, 28, 30], blend=26, flat=[34, 29, 23, 21, 20], step=12)
    # Deltoid and the muscles that wrap the joint.
    f.ellipsoid((466, 110, 910), (52, 33, 50), blend=36, pitch=-25)
    # Latissimus: a thin sheet from the back of the arm up toward the spines.
    f.tube(
        [(424, 116, 905), (375, 150, 965), (310, 152, 1042), (250, 112, 1110)],
        [24, 30, 34, 34],
        blend=32,
        flat=[20, 18, 16, 12],
        step=12,
    )


def _neck(f):
    # Side column, from the shoulder to the back of the skull.
    f.tube(
        [(430, 84, 1120), (540, 88, 1165), (640, 74, 1222), (740, 68, 1270), (830, 74, 1290)],
        [40, 46, 44, 44, 42],
        blend=46,
        step=10,
    )
    # Strap from the breastbone and shoulder to the back of the jaw.
    f.tube(
        [(500, 70, 930), (585, 74, 1025), (670, 66, 1112), (750, 64, 1182), (815, 72, 1225)],
        [24, 28, 28, 29, 27],
        blend=44,
        step=10,
    )
    # Windpipe and tongue muscles down the front of the throat, in a sleeve of loose skin.
    f.tube(
        [(550, 0, 938), (640, 0, 1054), (720, 0, 1138), (800, 0, 1200)],
        [38, 33, 31, 33],
        blend=45,
        flat=[52, 54, 54, 56],
        step=10,
    )


def _chest(f):
    # Wishbone and coracoids: a faint V from the shoulders to the front of the breastbone.
    wishbone = f.trace([(498, 128, 925), (528, 100, 915), (556, 60, 910), (572, 0, 902)], (1, 0.35, -0.2))
    f.crease(wishbone, 17, [0, -3, -4.5, -3], step=12)
    # Keel line between the pectoral muscles, over the breastbone.
    keel = f.trace([(x, 0, 1000) for x in (560, 520, 470, 410, 340)], (0.35, 0, -1))
    f.crease(keel, 20, [0, 4, 5, 3, 0], step=14)


def _ribs(f):
    """Rib shafts, barely showing where the skin is taut over the flank."""
    rng = np.random.default_rng(8)
    for x in (338, 290, 252, 204, 163):
        z = np.linspace(rng.uniform(1060, 1110), rng.uniform(840, 930), 5)
        sweep = -60 * np.sin(np.clip((1130 - z) / 290, 0, 1) * 2.0)
        path = _from_side(f, x + sweep + rng.uniform(-3, 3, 5), z)
        f.crease(path, rng.uniform(13, 17), -rng.uniform(1.8, 3.4) * np.array([0, 0.9, 1, 0.8, 0]), step=16)


def _fold(f, rng, path, width, depth, roll=None, side=0, ends=(0, 0)):
    """One skin fold: an uneven groove, fading out toward its ends down to the given shares of its depth.

    roll is the direction in which the slack skin swells beside the groove.
    """
    s = np.linspace(0, 1, len(path))
    fade = np.ones(len(path))
    for t, end in zip((s, 1 - s), ends):
        fade *= end + (1 - end) * np.sin(np.pi / 2 * np.clip(t / rng.uniform(0.3, 0.6), 0, 1)) ** 1.5
    fade *= rng.uniform(0.75, 1.2, len(path))
    f.crease(path, width * (0.8 + 0.3 * fade), depth * fade, side=side, step=width)
    if roll is not None:
        away = 1.7 * width * np.asarray(roll, float) / np.linalg.norm(roll)
        f.crease(path + away, 1.6 * width, -0.4 * depth * fade, side=side, step=1.5 * width)


def _ring(f, x, angles):
    """Skin points round the neck above centerline stations x. 0 is the nape, 90 the side, 180 the throat."""
    x = np.broadcast_to(x, len(angles))
    center = np.column_stack([np.interp(x, NECK[:, 0], NECK[:, i]) for i in range(3)])
    ahead = np.column_stack([np.interp(x + 60, NECK[:, 0], NECK[:, i]) for i in range(3)]) - center
    pitch = np.arctan2(ahead[:, 2], ahead[:, 0])
    a = np.deg2rad(angles)
    outward = np.column_stack([-np.cos(a) * np.sin(pitch), np.sin(a), np.cos(a) * np.cos(pitch)])
    return f.trace(center, outward, reach=260)


def _irregular(f):
    """Low swellings and hollows, different on each side, so that no surface is a perfect curve."""
    rng = np.random.default_rng(17)
    for x in np.linspace(-1150, 700, 34):
        middle = np.interp(x, [-1150, -200, 200, 470, 700], [940, 960, 980, 1080, 1235])
        a, side = rng.uniform(0.15, 0.85) * np.pi, rng.choice([-1, 1])
        size = np.interp(x, [-1150, -300], [0.45, 1.0])
        point = f.edge((x, 0, middle), (0, np.sin(a), np.cos(a)))
        f.bump(
            point,
            size * rng.uniform(38, 80, 3),
            size * rng.choice([-1, 1]) * rng.uniform(1.5, 3.5),
            yaw=rng.uniform(-40, 40),
            pitch=rng.uniform(-40, 40),
            side=int(side),
        )


def add_folds(f):
    rng = np.random.default_rng(21)
    _irregular(f)
    _neck_folds(f, rng)
    _shoulder_folds(f, rng)
    _hip_folds(f, rng)
    _vent_folds(f, rng)
    _belly_folds(f, rng)


def _neck_folds(f, rng):
    # Broad folds that sweep from the nape down in front of the shoulder.
    line_x, line_z = [498, 519, 538, 543, 531, 508], [1240, 1205, 1140, 1070, 1000, 935]
    for ahead, start, stop, width, depth in (
        (0, 0.12, 0.92, 18, 3.4),
        (33, 0.0, 0.6, 14, 2.0),
        (56, 0.42, 1.0, 12, 4.4),
        (97, 0.05, 0.5, 11, 2.6),
    ):
        t = np.linspace(start, stop, 8) * 5
        x = np.interp(t, range(6), line_x) + ahead + rng.uniform(-5, 5, 8)
        z = np.interp(t, range(6), line_z) + 0.62 * ahead
        _fold(f, rng, _from_side(f, x, z), width, depth, roll=(1, 0, 0.5))
    # Loops of slack skin round the throat, which bends back here. They meet, or nearly meet, on the midline.
    for x, start, stop, lean, width, depth, middle in (
        (628, 112, 172, 8, 10, 3.0, 0),
        (664, 80, 180, 34, 12, 5.0, 0.5),
        (693, 118, 180, 18, 9, 2.6, 0.7),
        (726, 96, 180, 26, 11, 3.2, 0.4),
    ):
        angles = np.linspace(start, stop, 9)
        stations = x - lean * (180 - angles) / 90 + rng.uniform(-5, 5, 9)
        _fold(f, rng, _ring(f, stations, angles), width, depth, roll=(1, 0, 0.6), ends=(0, middle))
    # Lengthwise folds of the loose throat below them, down to the chest.
    for x, stop, angle, side in ((545, 640, 157, 1), (560, 662, 164, -1), (590, 655, 142, 0)):
        stations = np.linspace(x, stop, 8)
        angles = angle + 5 * np.sin(np.linspace(0, 4, 8) + x) + rng.uniform(-1.5, 1.5, 8)
        _fold(f, rng, _ring(f, stations, angles), rng.uniform(10, 12), rng.uniform(1.8, 2.8), roll=(0, 1, 0), side=side)
    # Short creases where the nape lifts out of the back.
    for x, start, stop in ((520, 12, 48), (548, 22, 74), (590, 30, 66)):
        path = _ring(f, x + rng.uniform(-4, 4, 6), np.linspace(start, stop, 6))
        _fold(f, rng, path, 9, 2.0, roll=(1, 0, 0.6), side=int(rng.choice([-1, 1])))


def _shoulder_folds(f, rng):
    # Armpit fan.
    for angle in (128, 148, 168, 190, 212):
        a = np.deg2rad(angle + rng.uniform(-6, 6))
        reach = np.linspace(40, rng.uniform(80, 125), 6)
        bow = 10 * np.sin(np.linspace(0, np.pi, 6)) * rng.uniform(-1, 1)
        x, z = 440 + reach * np.cos(a) - bow * np.sin(a), 866 + reach * np.sin(a) + bow * np.cos(a)
        _fold(f, rng, _from_side(f, x, z), rng.uniform(9, 11), rng.uniform(1.2, 2.2), roll=(-np.sin(a), 0, np.cos(a)))
    # Short folds over the top of the joint.
    for x, z, length, depth in ((478, 1004, 74, 2.6), (450, 1036, 58, 1.8)):
        t = np.linspace(-0.5, 0.5, 7)
        path = _from_side(f, x + length * t, z - 0.35 * length * t - 26 * t**2 + rng.uniform(-2, 2, 7))
        _fold(f, rng, path, rng.uniform(11, 13), depth, roll=(0.3, 0, 1))
    # Skin drawn off the back of the shoulder, and the soft edge where the ribs give way to the gastralia.
    for path, width, depth in (
        ([(396, 1130), (374, 1066), (362, 1000), (362, 940), (372, 890)], 14, 3.0),
        ([(338, 1120), (322, 1060), (318, 1000), (326, 950)], 12, 2.2),
        ([(372, 838), (330, 830), (280, 822), (215, 818), (160, 826)], 17, 3.2),
        ([(330, 885), (285, 868), (235, 862)], 13, 2.0),
    ):
        x, z = np.array(path).T + rng.uniform(-4, 4, (2, len(path)))
        _fold(f, rng, _from_side(f, x, z), width, depth, roll=(0.6, 0, -1))
    # Slack skin between the arm and the breastbone.
    for x, z, dx, dz in ((520, 885, -60, -40), (538, 908, -52, -56), (500, 858, -66, -28)):
        t = np.linspace(0, 1, 7)
        path = np.column_stack([x + dx * t + rng.uniform(-3, 3, 7), 20 + 85 * t, z + dz * t + 14 * np.sin(np.pi * t)])
        _fold(f, rng, f.trace(path, (0.75, 0.5, -0.45)), rng.uniform(8, 10), rng.uniform(1.8, 3.0), roll=(0.5, 0, 1))


def _hip_folds(f, rng):
    # Arcs in front of the thigh, from the groin up toward the ilium.
    for x, low, high, width, depth in ((90, 775, 1035, 16, 4.0), (124, 800, 900, 13, 1.6), (158, 785, 965, 15, 2.2)):
        z = np.linspace(low, high, 8)
        arc = 26 * np.sin(np.linspace(0, np.pi, 8)) + rng.uniform(-3, 3, 8)
        path = _from_side(f, x + arc, z)
        _fold(f, rng, path, width, depth, roll=(1, 0, 0))
    # Behind the thigh and over the root of the tail, fading along it.
    for i, x in enumerate((-205, -240, -296, -338, -408, -462, -547, -640)):
        z = np.linspace(rng.uniform(826, 900), rng.uniform(945, 1040) - 7 * i, 7)
        arc = -18 * np.sin(np.linspace(0, np.pi, 7)) + rng.uniform(-3, 3, 7)
        arc += rng.uniform(-14, 14) * np.linspace(-1, 1, 7)
        path = _from_side(f, x + arc, z)
        _fold(f, rng, path, rng.uniform(12, 16), rng.uniform(0.7, 1.2) * (3.6 - 0.32 * i), roll=(-1, 0, 0))
    # A few more on the upper tail and hip, different on each side.
    for x, low, high, side in (
        (-262, 1035, 1100, 1),
        (-352, 1020, 1085, -1),
        (-318, 1010, 1080, 1),
        (-455, 1000, 1058, 1),
        (-405, 1010, 1070, -1),
        (-585, 985, 1035, -1),
    ):
        z = np.linspace(low, high, 6)
        path = _from_side(f, x - 0.35 * (z - low) + rng.uniform(-3, 3, 6), z)
        _fold(f, rng, path, rng.uniform(11, 14), rng.uniform(1.6, 2.6), roll=(-1, 0, 0), side=side)


def _vent_folds(f, rng):
    # Cloaca: a lengthwise slit with raised lips, and slack skin round it under the root of the tail.
    slit = f.trace([(x, 0, 900) for x in (-150, -168, -186, -204)], DOWN)
    f.bump(slit.mean(0), (46, 30, 24), 6)
    f.crease(f.trace(slit, DOWN), 8, [0.5, 7, 7, 0.5], step=8)
    for x, bend in ((-118, 14), (-132, 8), (-226, -10), (-248, -16), (-283, -12), (-322, -8)):
        y = np.linspace(-1, 1, 9) * rng.uniform(48, 80) + rng.uniform(-12, 12)
        path = np.column_stack([x + bend * (y / 60) ** 2 + rng.uniform(-2.5, 2.5, 9), y, np.full(9, 900.0)])
        _fold(f, rng, f.trace(path, DOWN), rng.uniform(9, 11), rng.uniform(2.0, 3.4), (np.sign(bend), 0, 0), side=1)


def _belly_folds(f, rng):
    # Cross-wrinkles over the gastralia. Each runs over the midline, so none is mirrored.
    for x in np.arange(95, 440, 27.0):
        x += rng.uniform(-9, 9)
        middle, half = rng.uniform(-45, 45), rng.uniform(55, 115)
        y = np.linspace(middle - half, middle + half, 9)
        path = np.column_stack([x - 0.0011 * y**2 + rng.uniform(-3, 3, 9), y, np.full(9, 860.0)])
        _fold(f, rng, f.trace(path, DOWN), rng.uniform(8, 11), rng.uniform(1.0, 3.6), roll=(1, 0, 0), side=1)
