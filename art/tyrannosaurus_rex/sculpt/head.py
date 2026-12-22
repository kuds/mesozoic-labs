"""Skull, jaw, face and upper throat.

The head is 400 mm long: snout tip at x = 1192, jaw joint near x = 792, closed lip line near z = 1235.
"""

import numpy as np

from field import Field

SIDE, UP, DOWN = (0, 1, 0), (0, 0, 1), (0, 0, -1)

EYE = np.array([931.0, 67.0, 1344.0])
EYE_RADIUS = 16.0
EYE_AXIS = np.array([0.47, 0.88, 0.04]) / np.linalg.norm([0.47, 0.88, 0.04])
NARIS = np.array([1164.0, 34.0, 1275.0])
EAR = np.array([806.0, 113.0, 1322.0])

#: The closed mouth from the snout midline to its corner on the left.
LIP = np.array(
    [
        (1188, 0, 1238),
        (1186, 19, 1238),
        (1176, 36, 1237),
        (1154, 48, 1235),
        (1112, 53, 1231),
        (1072, 55, 1229),
        (1032, 56, 1230),
        (992, 59, 1234),
        (957, 68, 1236),
        (926, 84, 1233),
        (899, 98, 1225),
    ],
    float,
)

#: Nasal rugosity: x, y, half length, half width, height. Low, because it wears smooth in old adults.
NASAL_BOSSES = [
    (1150, 7, 10, 9, 0.2),
    (1137, -8, 13, 9, 0.4),
    (1123, 9, 11, 7, 0.4),
    (1110, -4, 9, 12, 0.6),
    (1096, 9, 15, 8, 0.6),
    (1086, -10, 12, 7, 0.7),
    (1068, 1, 11, 12, 0.8),
    (1053, -11, 9, 7, 0.6),
    (1049, 10, 14, 8, 0.7),
    (1031, -4, 14, 10, 0.8),
    (1012, 10, 9, 7, 0.6),
    (1004, -8, 15, 8, 0.6),
    (984, 4, 12, 11, 0.4),
    (962, -7, 12, 8, 0.3),
]

#: Places on the finished surface for texturing, left side unless y is negative or zero.
LANDMARKS = {
    "eye": (tuple(EYE), EYE_RADIUS),
    "eye_axis": tuple(EYE_AXIS),
    "naris": (1164.0, 38.0, 1275.0),
    "ear": tuple(EAR),
    "lip": [tuple(p) for p in LIP],
    "bosses": [
        # Nasal row, along the midline.
        ((1150, 7, 1327), 10),
        ((1137, -8, 1330), 11),
        ((1123, 9, 1333), 9),
        ((1110, -4, 1336), 10),
        ((1096, 9, 1340), 12),
        ((1086, -10, 1343), 10),
        ((1068, 1, 1348), 12),
        ((1053, -11, 1350), 8),
        ((1049, 10, 1352), 11),
        ((1031, -4, 1357), 12),
        ((1012, 10, 1358), 8),
        ((1004, -8, 1360), 12),
        ((984, 4, 1366), 12),
        ((962, -7, 1375), 10),
        # Lacrimal and postorbital patches.
        ((957, 71, 1361), 13),
        ((900, 107, 1362), 18),
    ],
}


def _outward(path):
    """Horizontal unit normals of a path seen from above, pointing away from the midline."""
    along = np.gradient(path[:, :2], axis=0)
    along[0] = 0, 1
    normal = np.column_stack([along[:, 1], -along[:, 0], np.zeros(len(path))])
    return normal / np.linalg.norm(normal, axis=1, keepdims=True)


def _side(f, points):
    """Points (x, z) dropped onto the left side of the head."""
    return f.trace([(x, 0, z) for x, z in points], SIDE)


def _top(f, points):
    """Points (x, y) dropped onto the top of the head."""
    return f.trace([(x, y, 1300) for x, y in points], UP)


def _fold(f, path, width, depth, side=0):
    """A skin fold that fades out at both ends. A negative depth raises a ridge."""
    fade = np.sin(np.pi * np.linspace(0, 1, len(path))).clip(0) ** 0.6
    f.crease(path, width * (0.65 + 0.35 * fade), depth * fade, side=side)


def _cranium(f):
    # x, half width, bottom, top, height of greatest width, squareness. Narrow rostrum, then a sudden flare.
    f.loft(
        [
            (800, 98, 1190, 1362, 1290, 2.2),
            (830, 108, 1185, 1373, 1285, 2.2),
            (865, 110, 1190, 1379, 1280, 2.3),
            (900, 98, 1195, 1381, 1275, 2.3),
            (930, 79, 1200, 1378, 1272, 2.2),
            (960, 64, 1205, 1364, 1270, 2.1),
            (1000, 57, 1205, 1349, 1268, 2.05),
            (1050, 54, 1205, 1342, 1266, 2.05),
            (1100, 51, 1205, 1328, 1264, 2.05),
            (1138, 41, 1210, 1307, 1262, 2.0),
        ],
        blend=30,
    )
    # Broad flat roof between the orbits, over the lacrimals, frontals and postorbitals.
    f.loft(
        [
            (842, 66, 1320, 1384, 1352, 2.4),
            (875, 82, 1318, 1384, 1350, 2.6),
            (905, 81, 1322, 1381, 1350, 2.6),
            (935, 67, 1326, 1378, 1350, 2.5),
            (965, 52, 1324, 1366, 1344, 2.3),
            (995, 38, 1318, 1348, 1334, 2.2),
        ],
        blend=22,
    )
    # Premaxilla: a broad, steep, U-shaped snout front.
    f.ellipsoid((1140, 0, 1276), (50, 37, 50), blend=24)
    f.tube(LIP[:6] - 17 * _outward(LIP)[:6] + (0, 0, 26), 16, blend=22, flat=24, flat_axis=UP)
    # Fused nasals form a narrow vaulted roof.
    f.tube(
        [(1146, 0, 1297), (1112, 0, 1311), (1070, 0, 1322), (1020, 0, 1331), (965, 0, 1341)],
        [15, 18, 19, 20, 19],
        blend=18,
        flat=[24, 26, 26, 26, 24],
    )
    # Shoulder where the roof of the snout turns down into its side wall.
    f.tube([(1138, 25, 1288), (1096, 34, 1304), (1040, 38, 1316), (985, 41, 1330)], [7, 8, 8.5, 8], blend=17)
    # Tooth-bearing wall of the upper jaw, fullest over the biggest teeth.
    f.tube(
        [(1130, 34, 1262), (1072, 39, 1262), (1010, 42, 1264), (965, 52, 1262)],
        [14, 15, 14, 13],
        blend=20,
        flat=[24, 28, 24, 20],
        flat_axis=UP,
    )


def _jaw(f):
    f.loft(
        [
            (790, 84, 1180, 1262, 1225, 2.1),
            (825, 100, 1158, 1262, 1215, 2.2),
            (865, 101, 1149, 1262, 1212, 2.3),
            (900, 91, 1152, 1258, 1210, 2.4),
            (932, 75, 1160, 1255, 1210, 2.4),
            (962, 60, 1168, 1250, 1210, 2.4),
            (1000, 51, 1176, 1250, 1212, 2.4),
            (1050, 47, 1181, 1248, 1214, 2.3),
            (1100, 44, 1183, 1248, 1216, 2.3),
            (1140, 34, 1188, 1248, 1218, 2.2),
        ],
        blend=8,
    )
    # Sturdy chin.
    f.ellipsoid((1128, 0, 1216), (42, 40, 31), blend=16)
    f.tube(LIP[:7] * (1, 1, 0) - 21 * _outward(LIP)[:7] + (0, 0, 1213), 16, blend=18, flat=20, flat_axis=UP)


def _throat(f):
    # Loose skin and tongue-base muscles sag between the jaws and run back into the neck.
    f.tube(
        [
            (950, 0, 1202),
            (885, 0, 1189),
            (820, 0, 1182),
            (760, 0, 1169),
            (700, 0, 1136),
            (640, 0, 1094),
            (590, 0, 1059),
        ],
        [20, 34, 41, 42, 40, 37, 32],
        blend=30,
        flat=[30, 56, 66, 70, 72, 66, 56],
    )


def _cheek(f):
    # Jugal and quadratojugal flare, the widest part of the skull.
    f.tube([(945, 58, 1264), (905, 88, 1262), (862, 105, 1266), (812, 101, 1282)], [10, 14, 17, 14], blend=30)
    # Postorbital bar between the orbit and the temporal muscles.
    f.tube([(893, 74, 1360), (887, 88, 1325), (893, 95, 1285), (902, 93, 1264)], [13, 11, 11, 12], blend=26)
    # Upper temporal bar, from the postorbital boss back to the squamosal.
    f.tube([(893, 82, 1360), (868, 80, 1366), (840, 78, 1366), (812, 80, 1354)], [9, 8, 8, 9], blend=26)
    f.tube([(896, 88, 1358), (882, 95, 1344), (875, 99, 1322)], [9, 8, 6], blend=24)
    # Jaw-closing muscles: the temporal mass behind the eye, on the skull roof, and around the back of the jaw.
    f.ellipsoid((848, 86, 1324), (32, 29, 40), blend=18, yaw=-10, roll=8)
    f.ellipsoid((846, 36, 1354), (36, 27, 24), blend=20, yaw=8)
    f.ellipsoid((850, 84, 1204), (62, 22, 36), blend=34, yaw=-6, pitch=10)
    # Skin and superficial muscle bridge the gap between the cheek bone and the lower jaw.
    f.ellipsoid((846, 84, 1240), (48, 20, 26), blend=26, yaw=-4)
    # Throat constrictor and neck flexors carry the angle of the jaw into the side of the neck.
    f.tube([(812, 66, 1216), (755, 80, 1196), (700, 86, 1150), (640, 84, 1095)], [26, 29, 29, 24], blend=34)
    # Depressor muscle behind the jaw joint.
    f.ellipsoid((790, 90, 1262), (20, 24, 56), blend=42, pitch=-12)


def _brow(f):
    # Low rough lacrimal ridge in front of the eye, swollen postorbital boss above and behind it.
    f.tube([(980, 40, 1353), (952, 56, 1358), (926, 79, 1361), (898, 85, 1358)], [6, 8, 8, 9], blend=22)
    f.ellipsoid((899, 87, 1359), (19, 11, 11), blend=16, yaw=-25, pitch=6)
    f.ellipsoid((957, 54, 1360), (17, 9, 8), blend=16, yaw=-28, pitch=-6)


def _snout(f):
    # Antorbital fossa: a soft hollow bounded below by the maxilla and behind by the lacrimal bar.
    f.bump(_side(f, [(1012, 1298)])[0], (44, 26, 23), -5.5, pitch=4)
    _fold(f, _side(f, [(962, 1339), (957, 1316), (958, 1290), (950, 1268)]), 11, -3)
    _fold(f, _side(f, [(1072, 1290), (1058, 1306), (1020, 1318), (980, 1326)]), 8, -2.2)
    # Fleshy nostril at the low front end of a long hollow, rising backward like the opening in the bone.
    f.bump(f.edge((1142, 0, 1291), SIDE), (28, 14, 10), -5, pitch=-28)
    f.bump(NARIS + (-9, 3, 5), (11, 10, 9), 4)
    f.ellipsoid(NARIS + (0, 4, 0), (7.2, 8.5, 3.5), blend=4, yaw=-50, pitch=-35, cut=True)
    _fold(f, _side(f, [(1156, 1268), (1146, 1262), (1132, 1261)]), 5, 1.6)
    _fold(f, _side(f, [(1172, 1287), (1163, 1293), (1150, 1291), (1140, 1282)]), 4.5, 1.5)
    # Furrows of the thick muzzle skin.
    for path, width, depth in (
        ([(1120, 1300), (1110, 1288), (1106, 1274), (1110, 1258)], 6, 1.1),
        ([(1094, 1296), (1088, 1281), (1090, 1264)], 5, 0.8),
        ([(1066, 1284), (1059, 1268), (1062, 1250)], 6, 1.3),
        ([(1030, 1275), (1026, 1262), (1030, 1248)], 5, 1.2),
        ([(985, 1262), (978, 1252), (980, 1246)], 5, 1.2),
    ):
        _fold(f, _side(f, path), width, depth)


def _eye(f):
    ahead = np.cross(EYE_AXIS, UP)
    ahead /= np.linalg.norm(ahead)

    def lid(turns, rises, distance):
        """Points around the eyeball: degrees toward the snout, mm above its center."""
        turns = np.deg2rad(turns)[:, None]
        level = distance * (np.cos(turns) * EYE_AXIS + np.sin(turns) * ahead)
        rises = np.asarray(rises, float)[:, None]
        return EYE + level * np.sqrt(np.maximum(1 - (rises / distance) ** 2, 0.1)) + rises * np.array(UP)

    f.ellipsoid(EYE, (EYE_RADIUS + 2.2,) * 3, blend=14)
    f.ellipsoid(EYE + (2, 0, -17), (17, 13, 13), blend=16)
    # Almond opening between the lids, from the front corner to the rear corner.
    f.tube(
        lid([-46, -26, 0, 26, 46], [-3, -0.3, 0.6, 0, -2.5], 19.2), [1, 5.4, 6.8, 5.9, 1], blend=2.5, cut=True, step=3
    )
    # Thick lid rims, the hooded fold above the upper lid, and bags under the lower one.
    turns = [-52, -27, 0, 27, 52]
    f.crease(lid(turns, [0, 7.8, 9.8, 8, 0], 17), 3, [0, -1.7, -2.2, -1.9, 0])
    f.crease(lid(turns, [-5, -7, -8.6, -8, -5], 17), 2.8, [0, -1.2, -1.6, -1.4, 0])
    f.crease(lid(turns, [-9, -13, -14, -13, -9], 17), 3.2, [0, 1.4, 1.8, 1.6, 0])
    for path in (
        [(944, 1326), (932, 1320), (918, 1322), (908, 1330)],
        [(938, 1314), (926, 1309), (912, 1312)],
        [(909, 1343), (902, 1340), (894, 1334)],
        [(908, 1337), (902, 1331), (897, 1323)],
        [(953, 1340), (961, 1337), (968, 1331)],
    ):
        _fold(f, _side(f, path), 3.6, 1.6)


def _ear(f):
    at = f.edge((EAR[0], 0, EAR[2]), SIDE)
    f.bump(at, (13, 12, 15), -2)
    f.ellipsoid(at - (0, 2, 0), (1.8, 5, 4.5), blend=4, pitch=-15, cut=True)
    _fold(f, _side(f, [(813, 1336), (817, 1324), (812, 1311)]), 4, -2)


def _nape(f):
    # Sagittal trough between the jaw muscles; transverse crest where the neck muscles take hold.
    _fold(f, _top(f, [(915, 0), (885, 0), (855, 0), (836, 0), (822, 0)]), 13, 2.4)
    crest = np.vstack([_top(f, [(818, 0), (816, 26), (810, 50)]), _side(f, [(800, 1362), (792, 1340)])])
    f.crease(crest, 18, [-1, -1.5, -1.6, -1, 0])
    f.crease(crest - (24, 0, 0), 22, [0.5, 0.8, 0.8, 0.5, 0])


def _lips(f):
    out = _outward(LIP)
    # Two soft rolls; the upper one overhangs the lower.
    f.tube(LIP - 6.5 * out + (0, 0, 8), [8, 8, 8, 8, 9, 9.5, 9, 8.5, 8.5, 8, 6], blend=12)
    # The lower jaw ends behind the upper.
    back = np.array([22, 21.5, 19, 15.5, 12, 10.5, 10.5, 10.5, 10.5, 10.5, 10.5])[:, None]
    f.tube(LIP - back * out - (0, 0, 8), [9.5, 9.5, 9, 8.5, 8, 8, 8, 8, 8, 8, 6], blend=10)
    f.crease(f.trace(LIP - 25 * out, out, reach=200), 2.4, [2.6, 2.6, 2.6, 2.6, 2.6, 2.6, 2.6, 2.4, 1.9, 1.2, 0.4])


def _labials(f, rng):
    """Short upright creases divide the upper lip, closest at the front."""
    out = _outward(LIP)
    count = np.arange(len(LIP))
    for u in np.linspace(0.6, len(LIP) - 2, 20) + rng.normal(0, 0.12, 20):
        at, normal = ([np.interp(u, count, table[:, a]) for a in range(3)] for table in (LIP - 25 * out, out))
        tilt = rng.normal(0, 1.5)
        path = [np.array(at) + (s * tilt, 0, 11 + 6 * s) for s in (-1, -0.4, 0.4, 1)]
        _fold(f, f.trace(path, normal, reach=200), 2.8, rng.uniform(0.6, 1.3))


def _bosses(f, rng):
    """Rough skin over rough bone: an uneven row along the snout, and patches at the brow and cheek."""
    for x, y, long, wide, high in NASAL_BOSSES:
        at = _top(f, [(x, y)])[0]
        f.ellipsoid(at - (0, 0, 7 - high), (long, wide, 7), blend=8, yaw=rng.uniform(-25, 25), pitch=8, side=1)
    for _ in range(18):
        x = rng.uniform(975, 1140)
        at = _top(f, [(x, rng.normal(0, 10))])[0]
        f.bump(at, rng.uniform(3.5, 6, 3) + (1, 0, 2), rng.uniform(0.2, 0.6), side=1)
    for x in np.arange(1140, 965, -17) + rng.uniform(-5, 5, 11):
        across = np.linspace(rng.uniform(-22, -8), rng.uniform(8, 22), 5)
        _fold(f, _top(f, zip(x + rng.normal(0, 3.5, 5), across)), rng.uniform(2.8, 4), rng.uniform(0.2, 0.5), side=1)
    # Coarse, armor-like skin on the front of the snout and the chin.
    for low, high, count in ((1258, 1312, 14), (1200, 1224, 9)):
        turn = np.deg2rad(rng.uniform(-80, 80, count))
        outward = np.column_stack([np.cos(turn), np.sin(turn), np.zeros(count)])
        for at in f.trace(np.column_stack([np.full((count, 2), (1130, 0)), rng.uniform(low, high, count)]), outward):
            f.bump(at, rng.uniform(4, 8, 3), rng.choice([-1, 1]) * rng.uniform(0.5, 1.2), side=1)
    # Brow and cheek patches, a little different on each side.
    for side in (1, -1):
        for x, z, spread, count, high in ((899, 1362, 12, 10, 0.5), (955, 1361, 12, 9, 0.8), (888, 1268, 12, 7, 0.6)):
            for _ in range(count):
                at = f.trace([(x + rng.normal(0, spread), 0, z + rng.normal(0, spread / 2))], SIDE)[0]
                f.bump(at, rng.uniform(3.5, 6.5, 3), rng.uniform(0.5, 1.2) * high, side=side)


def _wrinkles(f, rng):
    # Jaw line: the skin tucks in under the edge of the lower jaw.
    f.crease(
        f.trace(
            [(x, 0, z) for x, z in ((985, 1185), (930, 1170), (880, 1158), (830, 1160), (795, 1178))], (0, 1, -0.75)
        ),
        9,
        [0, 2, 3, 3, 0],
    )
    # Fleshy corner of the mouth, with folds that bow around it and run down the jaw.
    f.bump(_side(f, [(889, 1225)])[0], (7, 9, 13), 2.5, yaw=-30)
    for path, width, depth in (
        ([(890, 1246), (881, 1238), (878, 1227), (884, 1214), (896, 1203)], 4.4, 2.3),
        ([(881, 1254), (869, 1240), (867, 1222), (875, 1204)], 4, 1.3),
        ([(872, 1231), (858, 1224), (851, 1211), (853, 1196)], 4.6, 1.4),
        ([(894, 1226), (901, 1216), (910, 1210), (921, 1209)], 4.2, 1.6),
        ([(838, 1214), (820, 1219), (804, 1229), (795, 1240)], 5, 1.2),
    ):
        _fold(f, _side(f, path), width, depth)
    # Loose rings behind the jaw and ear, leaning back as they run down.
    for x, z, top, bottom, lean, depth in (
        (783, 1262, 5, -40, 18, 1.5),
        (760, 1262, 62, 14, 30, 1.7),
        (770, 1195, 12, -78, 14, 2.4),
        (741, 1262, 28, -32, 34, 2.0),
        (742, 1175, 8, -80, 18, 2.2),
    ):
        turn = np.deg2rad(np.linspace(top, bottom, 8) + rng.normal(0, 1.5, 8))
        outward = np.column_stack([np.zeros(8), np.cos(turn), np.sin(turn)])
        start = np.column_stack([x - lean * np.sin(turn) + rng.normal(0, 1.5, 8), np.zeros(8), np.full(8, z)])
        _fold(f, f.trace(start, outward), rng.uniform(5, 7.5), depth)
    # Shallow groove and slack skin along the lower jaw.
    _fold(f, _side(f, [(1158, 1211), (1110, 1207), (1060, 1207), (1010, 1210), (965, 1213)]), 7, 1.6)
    for path, width, depth in (
        ([(1141, 1219), (1133, 1207), (1132, 1196)], 5, 1.1),
        ([(1094, 1216), (1088, 1203), (1089, 1192)], 5, 1.0),
        ([(1049, 1220), (1040, 1208), (1039, 1193)], 6, 1.2),
        ([(1001, 1222), (990, 1211), (985, 1197), (988, 1185)], 5.5, 1.5),
        ([(972, 1226), (958, 1214), (950, 1198), (951, 1184)], 5, 1.6),
        ([(935, 1212), (926, 1202), (921, 1188)], 4.5, 1.2),
        ([(985, 1217), (957, 1207), (930, 1201), (908, 1199)], 5, 1.2),
    ):
        _fold(f, _side(f, path), width, depth)
    # Old bites from rivals, healed to shallow scars. Each side has its own.
    for side, path, width, depth in (
        (1, [(1008, 1322), (1016, 1303), (1029, 1283), (1036, 1262)], 3.4, 2.0),
        (1, [(995, 1318), (1003, 1301), (1010, 1288)], 3, 1.5),
        (1, [(932, 1192), (917, 1181), (899, 1175)], 3.6, 1.2),
        (-1, [(1062, 1312), (1048, 1297), (1041, 1276)], 3.4, 1.9),
        (-1, [(872, 1312), (858, 1296), (850, 1277), (849, 1262)], 3.8, 2.0),
    ):
        _fold(f, _side(f, path), width, depth, side=side)
    # Lengthwise folds of the throat.
    for y, x0, x1, depth, side in (
        (6, 960, 760, 2.4, 1),
        (17, 935, 745, 2.6, 0),
        (30, 950, 735, 2.2, 0),
        (44, 900, 740, 2.2, 0),
        (9, 900, 770, 1.8, -1),
    ):
        xs = np.linspace(x0, x1, 7)
        ys = np.maximum(y + rng.normal(0, 2, 7) + np.linspace(0, 8, 7), 2)
        path = f.trace(np.column_stack([xs, ys, np.full(7, 1250)]), DOWN)
        _fold(f, path, rng.uniform(4.5, 6.5), depth, side=side)
    # Slack skin over the temporal muscles.
    _fold(f, _side(f, [(884, 1340), (873, 1327), (869, 1310), (872, 1294)]), 6, 0.9)
    _fold(f, _side(f, [(836, 1352), (824, 1338), (822, 1322)]), 6, 1.6)
    # Uneven flesh over the upper and lower jaws.
    for _ in range(30):
        x = rng.uniform(850, 1165)
        roof = np.interp(x, [1050, 1165], [1318, 1284])
        z = rng.choice([rng.uniform(1252, roof), rng.uniform(1190, 1222)])
        r = rng.uniform(7, 16)
        at = f.trace([(x, 0, z)], SIDE)[0]
        f.bump(
            at,
            (r * rng.uniform(1, 1.6), r, r * rng.uniform(0.6, 1)),
            rng.choice([-1, 1]) * rng.uniform(0.5, 1.3),
            pitch=rng.uniform(-30, 30),
            side=0 if r > 12 else rng.choice([1, -1]),
        )


def add(f):
    rng = np.random.default_rng(66)
    _cranium(f)
    _jaw(f)
    _throat(f)
    _cheek(f)
    _brow(f)
    _snout(f)
    _eye(f)
    _lips(f)
    _ear(f)
    _nape(f)
    _labials(f, rng)
    _bosses(f, rng)
    _wrinkles(f, rng)


def extras():
    eyes = []
    for side in (1, -1):
        center = EYE * (1, side, 1)
        ball = Field().ellipsoid(center, (EYE_RADIUS,) * 3, side=1)
        eyes.append((ball, center - EYE_RADIUS - 2, center + EYE_RADIUS + 2, 1.2))
    return {"eye": eyes}
