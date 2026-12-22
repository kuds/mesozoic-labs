"""Forelimbs, fixed to the trunk.

The upper arm and forearm are drawn around the joints in DRAWN and then moved to SHOULDER, ELBOW and WRIST, which adult.py
carries on to the measured joints of the adult.
"""

import numpy as np

from field import Field
from legs import both_sides, fold

DRAWN = np.array([(458, 136, 972), (446, 186, 880), (502, 176, 842)], float)
SHOULDER, ELBOW, WRIST = np.array([(465, 114, 891), (409, 186, 829), (433, 190, 771)], float)
#: How much thicker the arm and hand are than drawn, and how much longer the finger bones are.
THICKER, LONGER = 1.13, 1.36


def _unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


#: The hand hangs down with the palm facing the midline, so the first digit lies on the front edge.
ALONG = _unit((0.20, -0.02, -0.98))
PALM = _unit(np.cross(ALONG, np.cross((-0.10, -1, 0), ALONG)))
UPPER = np.cross(PALM, ALONG) * np.sign(np.cross(PALM, ALONG)[0])


def _frame(a, b):
    along = _unit(b - a)
    front = _unit(np.array([1.0, 0, 0]) - along * along[0])
    return np.array([along, front, np.cross(along, front)])


def place(points, bone):
    """Move points drawn beside the upper arm (0) or the forearm (1) to where that bone lies now."""
    a, b = DRAWN[bone], DRAWN[bone + 1]
    c, d = ((SHOULDER, ELBOW), (ELBOW, WRIST))[bone]
    t, u, v = _frame(a, b) @ (np.atleast_2d(np.asarray(points, float)) - a).T
    size = np.linalg.norm(d - c) / np.linalg.norm(b - a)
    return c + np.column_stack([size * t, THICKER * u, THICKER * v]) @ _frame(c, d)


def _finger(knuckle, spread, bones, bends, claw, curl):
    """Joint positions from the knuckle outward and the claw's center line, all curling toward the palm."""
    a = np.deg2rad(spread)
    ahead = np.cos(a) * ALONG + np.sin(a) * UPPER
    points, bend = [np.asarray(knuckle, float)], 0.0
    for length, more in zip(bones, bends):
        bend += np.deg2rad(more)
        points.append(points[-1] + length * (np.cos(bend) * ahead + np.sin(bend) * PALM))
    path = [points[-1]]
    for turn in np.linspace(0.1, 1.0, 8):
        angle = bend + np.deg2rad(curl * turn)
        path.append(path[-1] + claw / 8 * (np.cos(angle) * ahead + np.sin(angle) * PALM))
    return np.array(points), np.array(path)


#: Digit I is short with the bigger claw, digit II longer and more slender.
KNUCKLES = [
    WRIST + 16 * ALONG + 8.5 * UPPER - 1 * PALM,
    WRIST + LONGER * 26 * ALONG - 7 * UPPER - 1 * PALM,
]
FINGERS = [
    _finger(KNUCKLES[0], 20, (LONGER * 19,), (8,), 34, 66),
    _finger(KNUCKLES[1], -3, (LONGER * 15, LONGER * 13), (6, 12), 31, 62),
]
#: Radii at the joints, and the claw's half height and half width at its base.
THICKNESS = [(9.5, 7.4), (8.4, 7.0, 5.9)]
CLAWS = [(7.4, 4.8), (6.0, 4.0)]

LANDMARKS = {
    "fingers": [[tuple(p - r * PALM) for p, r in zip(points, radii)] for (points, _), radii in zip(FINGERS, THICKNESS)],
    "claw_bases": [tuple(path[1]) for _, path in FINGERS],
}


def mask(p, top=0.45, edge=1.55, fade=0.4):
    """1 on the arms from the middle of the upper arm down, 0 elsewhere.

    top is where on the upper arm it starts. It falls to 0 at edge times the arm's thickness, over fade times that.
    """
    p = np.asarray(p, float)
    p = np.column_stack([p[:, 0], np.abs(p[:, 1]), p[:, 2]])
    top = SHOULDER + top * (ELBOW - SHOULDER)
    bones = [(top, ELBOW, 19), (ELBOW, WRIST, 15), (WRIST, KNUCKLES[0], 15), (WRIST, KNUCKLES[1], 15)]
    for points, path in FINGERS:
        line = np.vstack([points, path[4], path[-1]])
        bones += [(a, b, 12) for a, b in zip(line[:-1], line[1:])]
    away = np.full(len(p), 1e9)
    for a, b, r in bones:
        t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        away = np.minimum(away, np.linalg.norm(p - a - t[:, None] * (b - a), axis=1) / r)
    x = np.clip((edge - away) / fade, 0, 1)
    return x * x * (3 - 2 * x)


def beyond_elbow(p):
    """0 on the upper arm, 1 on the forearm and hand."""
    p = np.column_stack([p[:, 0], np.abs(p[:, 1]), p[:, 2]])
    axis = _unit(_unit(WRIST - ELBOW) + _unit(ELBOW - SHOULDER))
    x = np.clip(((p - ELBOW) @ axis + 12) / 24, 0, 1)
    return x * x * (3 - 2 * x)


def _upper_arm(f):
    k = THICKER
    # Shoulder muscles sink into the chest wall.
    f.ellipsoid(SHOULDER + (2, -11, 14), (43, 33, 38), blend=26, pitch=20)
    f.tube(np.vstack([place([(465, 154, 960), (455, 174, 920)], 0), ELBOW]), k * np.array([22, 18, 14]), blend=9)
    # Deltoid and pectoral muscles meet on the crest down the front of the humerus.
    crest = place([(492, 138, 985), (485, 162, 950), (471, 177, 920), (459, 184, 895)], 0)
    f.tube(crest, k * np.array([12, 19, 15, 7]), blend=12, step=2.5)
    # Triceps behind, ending on the point of the elbow.
    f.tube(
        place([(436, 138, 968), (433, 168, 930), (431, 181, 900), (434, 187, 876)], 0),
        k * np.array([12, 18, 13, 8]),
        blend=11,
    )
    # Biceps on the inner front.
    f.tube(place([(480, 156, 928), (472, 168, 905), (462, 178, 884)], 0), k * np.array([10, 12, 7]), blend=12)
    # Seam between deltoid and triceps.
    seam = [
        f.edge(p, (0, 1, 0), 60) for p in place([(462, 160, 968), (455, 170, 942), (449, 176, 918), (446, 182, 900)], 0)
    ]
    f.crease(seam, [7, 7, 6, 4], [0, 2.4, 2.6, 0])


def _forearm(f):
    k = THICKER
    f.tube(np.vstack([ELBOW, place([(476, 181, 860)], 1), WRIST]), k * np.array([14, 12, 9.5]), blend=10)
    f.ellipsoid(place([DRAWN[1] + (-11, 1, -5)], 1)[0], (10, 9, 11), blend=7)
    # Extensors on the outer upper side, flexors below.
    f.tube(place([(452, 193, 888), (468, 191, 873), (488, 183, 853)], 1), k * np.array([8, 9.5, 5]), blend=9)
    f.tube(place([(448, 183, 868), (466, 180, 856), (488, 176, 845)], 1), k * np.array([9, 10, 6]), blend=9)
    f.ellipsoid(WRIST + 1.5 * UPPER, (13.5, 10.5, 13), blend=9)
    seam = [
        f.edge(p, (0, 1, 0), 40) for p in place([(456, 185, 876), (470, 182, 865), (484, 179, 855), (496, 177, 846)], 1)
    ]
    f.crease(seam, [3.5, 4, 3.5, 3], [0, 1.4, 1.2, 0])


def _hand(f):
    # Two metacarpals side by side in one palm.
    for start, end, radius in zip((WRIST + 4 * UPPER, WRIST - 4 * UPPER), KNUCKLES, (9.5, 9)):
        f.tube([start, end], [10, radius], blend=6)
    for (points, path), radii in zip(FINGERS, THICKNESS):
        middles = (points[:-1] + points[1:]) / 2
        line = [points[0]]
        thick = [radii[0]]
        for i, middle in enumerate(middles):
            line += [middle - 0.6 * PALM, points[i + 1]]
            thick += [0.78 * (radii[i] + radii[i + 1]) / 2, radii[i + 1]]
        f.tube(line, thick, blend=3.5, step=2.0)
        # Knuckles on the back, soft pads on the palm side.
        for point, radius in zip(points, radii):
            f.ellipsoid(point - 0.35 * radius * PALM, np.full(3, 0.82 * radius), blend=4)
        for middle, radius in zip(middles, radii):
            f.ellipsoid(middle + 0.3 * radius * PALM, np.full(3, 0.8 * radius), blend=5)
        # Extensor tendon along the back, and the cuticle around the claw base.
        f.crease([p - 0.97 * r * PALM for p, r in zip(points, radii)], 2.4, np.linspace(-1.0, -0.4, len(points)))
        half = (path[1] + path[2]) / 2
        f.tube([path[0], path[1], half], [radii[-1], radii[-1] * 0.95, radii[-1] * 0.82], blend=3, step=2.0)


def _folds(f, rng):
    # Bend of the elbow in front, loose skin over its point behind, wrist and knuckles.
    axis = _unit(ELBOW - SHOULDER)
    for step in (-16, -8, 0, 7):
        fold(f, rng, ELBOW + step * axis, 20, 120, 2.6, 1.2, reach=32)
    for step in (-14, -7, 0):
        fold(f, rng, ELBOW + step * axis, 125, 110, 2.8, 1.1, reach=32)
    axis = _unit(WRIST - ELBOW)
    for step in (-11, -5, 1, 7):
        fold(f, rng, WRIST + step * axis, 0, 170, 2.4, 1.1, reach=22, axis=axis, front=-PALM)
    for (points, path), radii in zip(FINGERS, THICKNESS):
        bones = np.vstack([points, path[2]])
        for i in range(len(radii)):
            axis = _unit(bones[i + 1] - bones[max(i - 1, 0)])
            for step in rng.normal((-2.2, 2.4), 0.5):
                fold(f, rng, points[i] + step * axis, 0, 130, 2.0, 0.7, reach=14, axis=axis, front=-PALM)


def add(f):
    rng = np.random.default_rng(38)
    _upper_arm(f)
    _forearm(f)
    _hand(f)
    _folds(f, rng)


def extras():
    """Hand claws, both sides: strongly hooked, narrow and sharp."""
    items = []
    for (_, path), (high, wide), spread in zip(FINGERS, CLAWS, (20, -5)):
        shape = np.interp(np.linspace(0, 1, len(path)), [0, 0.3, 0.6, 0.85, 1], [1, 0.96, 0.72, 0.38, 0.12])
        f = Field()
        # Flattened across the plane it curls in.
        a = np.deg2rad(spread)
        across = np.cos(a) * UPPER - np.sin(a) * ALONG
        f.tube(path, high * shape, blend=0, flat=wide * shape, flat_axis=across, step=1.5)
        items += both_sides(f, path.min(0) - 9, path.max(0) + 9, 0.8)
    return {"claw": items}
