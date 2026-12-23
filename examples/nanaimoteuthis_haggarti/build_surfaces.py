"""Draw the skins of the giant octopus round the neutral pose of its simulated skeleton.

The mantle tip, the fin hinges and the center lines of the arms come from model.xml. The shape round them comes from
the tables of evidence below. test_nanaimoteuthis_proportions.py keeps the simulated mantle, head and arms within
0.125 m of the drawn skin. Only lower jaws of this animal are fossil. The numbers belong to living finned octopuses of
the Cirrothauma magna type, enlarged to 8.0 m, and are estimates. Those marked "chosen" have no measurement behind them.
Neither have the small waves, bows and roundings inside the functions. The complete list with all sources will be kept
with the sculpted animal in the repository mesozoic-labs/mesozoic-skins, as nanaimoteuthis_haggarti/sculpt/adult.json.

Lengths are in meters, x points to the mantle tip, y to the animal's left and z up. The left half is built and then
mirrored. Mantle, head, backs of the arms, web and mouth are one closed surface without a seam.

Install the test and viz extras to regenerate the assets:
python -m examples.nanaimoteuthis_haggarti.build_surfaces
"""

import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
from scipy.interpolate import CubicHermiteSpline, CubicSpline, PchipInterpolator, make_smoothing_spline
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "visual"

# --- Evidence -------------------------------------------------------------------------------------------------------

#: Outline from the mantle tip to the mouth: distance behind the tip, half width, half height. There is no neck.
STATIONS = np.array(
    [
        (0, 0, 0),
        (0.005, 0.041, 0.036),
        (0.02, 0.083, 0.073),
        (0.05, 0.131, 0.115),
        (0.10, 0.189, 0.166),
        (0.19, 0.276, 0.242),
        (0.30, 0.336, 0.295),
        (0.45, 0.391, 0.343),
        (0.60, 0.428, 0.375),
        (0.80, 0.465, 0.408),
        (1.00, 0.509, 0.446),
        (1.18, 0.525, 0.460),
        (1.40, 0.525, 0.448),
        (1.65, 0.525, 0.435),
        (1.905, 0.525, 0.438),
        (2.19, 0.515, 0.448),
    ]
)
#: Distance of the eyes behind the mantle tip, height above the axis, half axes of the upright oval opening.
EYE_BACK, EYE_UP, EYE_OPENING = 1.905, 0.03, (0.0625, 0.0825)
#: Radius of the eyeball, and how far its front stands out of the skin (chosen).
EYEBALL, EYE_PROUD = 0.12, 0.005
#: The funnel lies on the lower midline: distance behind the mantle tip, height (chosen), half width, half height.
FUNNEL = np.array(
    [
        (1.60, -0.325, 0.050, 0.040),
        (1.71, -0.362, 0.070, 0.056),
        (1.83, -0.405, 0.068, 0.056),
        (1.95, -0.446, 0.060, 0.052),
        (2.04, -0.476, 0.050, 0.046),
        (2.079, -0.488, 0.045, 0.042),
    ]
)
#: Distance behind the mantle tip and half width of the slit in the mantle that closes round the funnel.
SLIT_BACK, SLIT_HALF_WIDTH = 1.71, 0.165

#: Edges of the left fin from above, (x, y) from the root to the tip, for a hinge at FIN_HINGE.
FIN_HINGE = (0.76, 0.43)
FIN_FRONT = np.array(
    [
        (1.037, 0.253),
        (1.022, 0.5),
        (0.981, 0.761),
        (0.941, 1.052),
        (0.898, 1.299),
        (0.845, 1.444),
        (0.77, 1.546),
        (0.664, 1.611),
        (0.544, 1.64),
    ]
)
FIN_REAR = np.array(
    [
        (0.514, 0.253),
        (0.514, 0.5),
        (0.453, 0.544),
        (0.378, 0.566),
        (0.311, 0.645),
        (0.261, 0.761),
        (0.238, 0.907),
        (0.235, 1.081),
        (0.253, 1.255),
        (0.294, 1.415),
        (0.355, 1.531),
        (0.453, 1.618),
        (0.544, 1.64),
    ]
)
#: Thickness at tenths of the free length, 1.14 m. In living animals the inner 0.55 is stiff and the rest a thin blade
#: that bends. The simulated fin is rigid, so here this share only shapes the paint.
FIN_THICKNESS = (0.18, 0.20, 0.19, 0.18, 0.155, 0.125, 0.11, 0.09, 0.07, 0.05, 0.01)
FIN_ROOT_Y, FIN_TIP_Y, FIN_STIFF = 0.50, 1.64, 0.55

#: Width of an arm and its height from the suckers to the back, at shares of its length.
ARM_SHARE = (0, 0.2, 0.4, 0.6, 0.8, 1)
ARM_WIDTH = (0.290, 0.258, 0.222, 0.162, 0.122, 0.008)
ARM_HEIGHT = (0.319, 0.310, 0.266, 0.194, 0.146, 0.010)
#: The packed arm bases turn into free arms this far from the mouth.
ARM_FREE = 1.2

#: Sectors of the web from the top (A) to the bottom (E), each with the arms on both sides of it.
SECTORS = {"A": (1, 1), "B": (1, 2), "C": (2, 3), "D": (3, 4), "E": (4, 4)}
#: Distance from the mouth to the web edge in the middle of each sector.
WEB_DEPTH = {"A": 5.23, "B": 5.11, "C": 4.94, "D": 4.82, "E": 4.13}
#: The web follows each arm to this share of its length. The rest is a bare whip.
WEB_CORNER = 0.91
#: Thickness of the web at the mouth, half way and near the edge, and at its rounded rim (chosen).
WEB_THICKNESS, WEB_RIM = (0.045, 0.018, 0.006), 0.010
#: Folds of the closed web between the arms, sector by sector. With the eight arms they make 22 round ridges.
FOLDS = {"A": 2, "B": 2, "C": 1, "D": 2, "E": 2}
#: Depth of the sharp valleys between the ridges, 0.05 to 0.08 (chosen).
VALLEY = 0.062

#: One single row of 73 suckers on an arm of 5.81 m, in millimeters: distance from the mouth, diameter, length and
#: root thickness of the two cirri in the gap behind the sucker. Shorter arms carry the same row closer together.
SUCKER_ARM = 5.81
SUCKERS = np.array(
    """
     100 51   0  0   234 51   0  0   378 52   0  0   521 52  36  6   642 52  54  6   790 53  84  6   920 53 113  6
    1063 54 143  6  1193 54 186  7  1310 55 231  9  1423 55 275 11  1532 55 318 13  1640 56 360 14  1744 56 394 16
    1814 56 427 17  1918 55 464 19  2013 55 498 20  2096 55 534 21  2204 54 574 23  2308 54 605 24  2456 54 616 25
    2569 53 626 25  2673 53 634 25  2777 52 644 26  2885 52 647 26  2990 55 639 26  3085 59 630 25  3198 63 622 25
    3272 66 614 25  3372 70 606 24  3454 67 596 24  3541 63 571 23  3619 60 547 22  3692 57 525 21  3766 54 502 20
    3840 51 480 19  3905 49 457 18  3987 45 434 17  4057 42 412 16  4118 41 391 16  4170 40 371 15  4222 39 351 14
    4278 38 330 13  4330 37 305 12  4409 36 282 11  4456 35 261 10  4517 33 241 10  4565 33 224  9  4604 32 202  8
    4682 30 184  7  4738 29 171  7  4786 29 158  6  4838 28 144  6  4890 27 131  6  4942 26 117  6  4998 25 104  6
    5038 24  93  6  5085 23  82  6  5124 23  70  6  5177 22  58  6  5220 21  47  6  5272 20  38  6  5324 19   0  0
    5372 18   0  0  5415 17   0  0  5458 16   0  0  5493 16   0  0  5528 15   0  0  5562 14   0  0  5597 13   0  0
    5632 12   0  0  5675 11   0  0  5706 10   0  0
    """.split(),
    dtype=float,
).reshape(-1, 4) * [1e-3, 1e-3, 1e-3, 1e-3]
#: Profiles of a sucker in diameters: radius, height over the arm and place on the color ramp. Number 1 to 5 are short
#: cylinders, 6 to 29 shallow dishes on thin stalks, 30 to 73 barrels that sit on the arm.
CYLINDER = ((0.30, -0.25, 0.02), (0.27, 0.22, 0.10), (0.46, 0.34, 0.25), (0.50, 0.62, 0.45), (0.33, 0.60, 0.72))
DISH = ((0.16, -0.25, 0.02), (0.115, 0.50, 0.10), (0.36, 0.76, 0.25), (0.50, 0.97, 0.45), (0.36, 0.93, 0.72))
BARREL = ((0.42, -0.25, 0.05), (0.50, 0.28, 0.15), (0.40, 0.62, 0.30), (0.36, 0.81, 0.45), (0.24, 0.76, 0.72))
#: Cirri stand this many sucker diameters beside the row, along the skin, where the inner face of the arm is wide
#: enough. In the closed bundle it is not over the first 0.7 of the arm. There they stand at 0.6 to 1.4 diameters, half
#: of them nearer than 0.9. They keep their thickness for two thirds of their length.
CIRRUS_BESIDE = 1.45
#: Center line and thickness of a cirrus as shares of its length and of its root, after one drawn by Guerra et al.
CIRRUS = np.array(
    [
        (0, 0, 1),
        (0.198, -0.007, 0.98),
        (0.418, -0.058, 0.95),
        (0.638, -0.062, 0.80),
        (0.808, 0.050, 0.50),
        (0.834, 0.121, 0.27),
    ]
)

#: Colors in sRGB (chosen; no color is preserved). The water adds its own blue.
BACK, FLANK, BELLY, MANTLE_TIP = (122, 74, 86), (138, 94, 104), (160, 120, 124), (106, 58, 68)
WEB_OUTSIDE, WEB_BAND, WEB_INSIDE, WEB_INSIDE_END = (110, 62, 72), (150, 104, 110), (62, 20, 28), (104, 58, 64)
FIN_ABOVE, FIN_BELOW, FIN_EDGE = (112, 66, 78), (170, 120, 112), (70, 28, 36)
PALE_PATCH, SUCKER_SKIN, LIPS = (206, 186, 196), (128, 72, 72), (150, 92, 92)
EYE_RIM_DARK, EYE_RIM_PALE = (92, 48, 52), (196, 174, 176)
#: One pale patch lies below the root of the fin and one behind the eye. Place of each from the hinge of the fin and
#: from the center of the eyeball, radius, and share of the pale color (chosen).
FIN_PATCH, EYE_PATCH = ((-0.16, 0.07, -0.19), 0.14, 0.42), ((-0.045, 0.10, -0.155), 0.11, 0.48)
#: Colors along a sucker from the stalk over the rim to the dish and the pit, along a cirrus, and along the funnel.
RAMPS = {
    "sucker": (
        (0, (128, 72, 72)),
        (0.3, (150, 88, 84)),
        (0.45, (164, 100, 92)),
        (0.6, (222, 190, 172)),
        (0.8, (214, 176, 158)),
        (0.93, (120, 62, 58)),
        (1, (70, 28, 28)),
    ),
    "cirrus": ((0, (128, 72, 66)), (0.3, (150, 88, 76)), (0.7, (150, 88, 76)), (1, (188, 130, 122))),
    "funnel": (
        (0, (150, 108, 112)),
        (0.35, (134, 84, 88)),
        (0.68, (134, 84, 88)),
        (0.8, (150, 74, 66)),
        (0.9, (112, 50, 46)),
        (1, (30, 10, 12)),
    ),
}
#: Share of the light that is left deep in the closed tube, and distance from the opening over which it fades (chosen).
DEEP_LIGHT, FADING = 0.24, 1.9

# --- Skeleton and skins ---------------------------------------------------------------------------------------------

PAIRS = (1, 2, 3, 4)
SECTIONS = [f"{side}_arm_{pair}_section_{part}" for side in ("left", "right") for pair in PAIRS for part in PAIRS]
BONES = ["mantle", "left_fin", "right_fin", *SECTIONS]
OTHER_SIDE = {"left": "right", "right": "left"}
#: Number of the bone on the other side of the animal.
MIRRORED = [BONES.index("_".join(OTHER_SIDE.get(part, part) for part in name.split("_"))) for name in BONES]


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def mix(a, b, t):
    return a + (b - a) * t


def rigid(bone, shape=()):
    weights = np.zeros((*shape, len(BONES)))
    weights[..., BONES.index(bone)] = 1
    return weights


class Skin:
    """Triangles, texture places and bone weights of one drawn part."""

    def __init__(self):
        self.count = 0
        self.points, self.places, self.weights, self.faces = [], [], [], []

    def add(self, points, places, weights):
        """Append points and return their numbers in the same arrangement."""
        shape = points.shape[:-1]
        numbers = np.arange(self.count, self.count + int(np.prod(shape))).reshape(shape)
        self.points.append(points.reshape(-1, 3))
        self.places.append(np.broadcast_to(places, (*shape, 2)).reshape(-1, 2))
        self.weights.append(np.broadcast_to(weights, (*shape, len(BONES))).reshape(-1, len(BONES)))
        self.count += numbers.size
        return numbers

    def sew(self, rows, *, closed=False, hole=None):
        """Join neighboring rows of points. Seen from outside, points run to the right and rows upward."""
        rows = np.asarray(rows)
        if closed:
            rows = np.concatenate([rows, rows[:, :1]], axis=1)
        a, b, c, d = rows[:-1, :-1], rows[:-1, 1:], rows[1:, 1:], rows[1:, :-1]
        corners = np.stack([a, b, c, d], axis=-1)
        corners = corners[~hole] if hole is not None else corners.reshape(-1, 4)
        faces = np.concatenate([corners[:, [0, 1, 2]], corners[:, [0, 2, 3]]])
        # A pole is a row that repeats one point.
        real = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])
        self.faces.append(faces[real])

    def lace(self, outer, inner, outer_turn, inner_turn):
        """Join two closed rings with different numbers of points. Turns count from a first point at the same angle."""
        outer_turn, inner_turn = (np.r_[turn, 2 * np.pi] for turn in (outer_turn, inner_turn))
        faces, i, j = [], 0, 0
        while i + j < len(outer) + len(inner):
            corners = outer[i % len(outer)], inner[j % len(inner)]
            # Go on along the ring whose next side lies nearer.
            if j == len(inner) or (i < len(outer) and outer_turn[i : i + 2].sum() < inner_turn[j : j + 2].sum()):
                i += 1
                faces.append((corners[0], outer[i % len(outer)], corners[1]))
            else:
                j += 1
                faces.append((corners[0], inner[j % len(inner)], corners[1]))
        self.faces.append(np.array(faces))

    def arrays(self):
        """All points in use, without those that a hole has left over."""
        faces = np.concatenate(self.faces)
        used, faces = np.unique(faces, return_inverse=True)
        parts = (np.concatenate(part)[used] for part in (self.points, self.places, self.weights))
        return *parts, faces.reshape(-1, 3)

    def mirror(self):
        """Add the right half. Points on the midline belong to both halves."""
        points, places, weights, faces = self.arrays()
        middle = np.abs(points[:, 1]) < 1e-9
        points[middle, 1] = 0
        other = np.where(middle, np.arange(len(points)), len(points) + np.cumsum(~middle) - 1)
        self.points = [points, points[~middle] * [1, -1, 1]]
        self.places = [places, places[~middle]]
        self.weights = [weights, weights[~middle][:, MIRRORED]]
        self.faces = [faces, other[faces][:, ::-1]]
        self.count = len(points) + int((~middle).sum())

    def write(self, path, data):
        points, places, weights, faces = self.arrays()
        weights = np.where(weights < 2e-3, 0, weights)
        weights /= weights.sum(axis=1, keepdims=True)
        bones = [number for number in range(len(BONES)) if weights[:, number].any()]
        with path.open("wb") as file:
            file.write(struct.pack("<4i", len(points), len(places), len(faces), len(bones)))
            for values, kind in ((points, "<f4"), (places, "<f4"), (faces, "<i4")):
                file.write(values.astype(kind).tobytes())
            for number in bones:
                body, ids = data.body(BONES[number]), np.flatnonzero(weights[:, number])
                file.write(struct.pack("<40s7fi", BONES[number].encode(), *body.xpos, *body.xquat, len(ids)))
                file.write(ids.astype("<i4").tobytes() + weights[ids, number].astype("<f4").tobytes())


class Arm:
    """Center line, frame and section of one left arm at rest."""

    def __init__(self, data, pair):
        names = [f"left_arm_{pair}_section_{part}" for part in PAIRS]
        joints = np.array([*(data.body(name).xpos for name in names), data.site(f"arm_tip_left_{pair}").xpos])
        self.pair, self.numbers = pair, [BONES.index(name) for name in names]
        self.at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(joints, axis=0), axis=1))]
        self.length = self.at[-1]
        self.base, self.x = joints[0], joints[:, 0]
        self.out = data.body(names[0]).xmat.reshape(3, 3)[:, 1].copy()
        self.across = np.array([0, self.out[2], -self.out[1]])  # Down the left side, away from the top of the animal.
        rise = (joints - joints[0]) @ self.out
        chords = np.diff(rise) / np.diff(self.at)
        slopes = np.r_[0, (chords[:-1] + chords[1:]) / 2, 0]
        # The bend of the last joint is spread over the section behind it, so that the bare tip hooks outward.
        slopes[3] = 1.3 * chords[2]
        slopes[4] = 2 * chords[3] - slopes[3]
        self.rise = CubicHermiteSpline(self.at, rise, slopes)

    def center(self, s):
        """Points of the center line at distances s from the mouth."""
        s = np.asarray(s, dtype=float)[..., None]
        # Chosen: a slight lateral bow of its own for each pair keeps the arms from looking like rods. It ends at the
        # tip. The bare tip hooks a little to one side.
        t = s / self.length
        bow = 0.022 * np.sin(np.pi * t) ** 2 * np.sin(2.2 * np.pi * t + 1.7 * self.pair) * smooth(s / 1.5)
        hook = 0.03 * np.sin(np.pi * np.clip((t - WEB_CORNER) / (1 - WEB_CORNER), 0, 1)) * (-1) ** self.pair
        forward = np.interp(s, self.at, self.x) - self.base[0]
        return self.base + forward * [1, 0, 0] + self.rise(s) * self.out + (bow + hook) * self.across

    def frame(self, s):
        """Directions toward the tip and out of the back of the arm."""
        s = np.asarray(s, dtype=float)
        along = unit(self.center(np.minimum(s + 0.01, self.length)) - self.center(np.maximum(s - 0.01, 0)))
        out = unit(self.out - along * (along @ self.out)[..., None])
        return along, out

    def weights(self, s):
        """Shares of the four sections, blended round each joint."""
        s = np.asarray(s, dtype=float)
        weights = np.zeros((*s.shape, len(BONES)))
        passed = [np.ones_like(s), *(smooth((s - joint + 0.43) / 0.86) for joint in self.at[1:-1]), np.zeros_like(s)]
        for number, (reached, left) in zip(self.numbers, zip(passed, passed[1:])):
            weights[..., number] = reached - left
        return weights


half_width = PchipInterpolator(ARM_SHARE, np.array(ARM_WIDTH) / 2)
half_height = PchipInterpolator(ARM_SHARE, np.array(ARM_HEIGHT) / 2)


def _even(column):
    """Even curve through the stations, at most 9 mm off them. The root of the distance keeps the tip round."""
    firm = np.r_[1e4, np.ones(len(STATIONS) - 1)]
    return make_smoothing_spline(np.sqrt(STATIONS[:, 0]), STATIONS[:, column], w=firm, lam=5e-4)


OUTLINE = _even(1), _even(2)


def girth(back):
    """Half width and half height of mantle and head."""
    place = np.sqrt(np.clip(back, 0, STATIONS[-1, 0]))
    return OUTLINE[0](place), OUTLINE[1](place)


# --- Arms and closed web --------------------------------------------------------------------------------------------

#: What lies side by side on the left half of the tube, from the upper midline to the lower: arms and folds of the web.
CELLS = [
    *"A" * (FOLDS["A"] // 2),
    1,
    *"B" * FOLDS["B"],
    2,
    *"C" * FOLDS["C"],
    3,
    *"D" * FOLDS["D"],
    4,
    *"E" * (FOLDS["E"] // 2),
]
#: Where the valleys begin on the head, as distances before the mouth (chosen). They leave the eye free.
VALLEY_START = (0.24, 0.30, 0.27, 0.24, 0.15, 0.115, 0.115, 0.15, 0.24, 0.26, 0.20, 0.16)
#: The folded web fills the gaps between the arms up to the first distance from its edge and has become a single sheet
#: at the second, as shares of the arm (chosen).
OPENING = (0.26, 0.04)


def half_ring(arm_steps, fold_steps=8, last_fold_steps=12):
    """Points round the left half: cell counted from the top, and place in it from -1 to 1."""
    cells, places = [], []
    for number, cell in enumerate(CELLS):
        steps = arm_steps if isinstance(cell, int) else last_fold_steps if cell == "E" else fold_steps
        place = np.linspace(-1, 1, steps + 1)
        # Closer together at the sharp valleys.
        place = 0.55 * place + 0.45 * np.sin(np.pi / 2 * place)
        cells += [number] * (steps + (number == len(CELLS) - 1))
        places += [*place[:-1]] if number < len(CELLS) - 1 else [*place]
    return np.array(cells), np.array(places)


def polar(points):
    """Angle from the top toward the left side, and distance from the axis."""
    return np.arctan2(points[..., 1], points[..., 2]), np.hypot(points[..., 1], points[..., 2])


def ring(x, angle, radius):
    return np.stack(np.broadcast_arrays(x, radius * np.sin(angle), radius * np.cos(angle)), axis=-1)


def around(angles, values, at):
    """Smooth and mirrored values round the animal from those at its four left arms, row by row."""
    knots = np.concatenate([angles, 2 * np.pi - angles[:, ::-1], angles[:, :1] + 2 * np.pi], axis=1)
    heights = np.concatenate([values, values[:, ::-1], values[:, :1]], axis=1)
    return np.array([CubicSpline(k, h, bc_type="periodic")(a) for k, h, a in zip(knots, heights, at)])


def ridge(place, power=0.6):
    """Drop from the round top of a ridge (0) to the valley beside it (1), which is sharp for a power below 1."""
    return 1 - (1 - np.clip(np.abs(place), 0, 1) ** 2) ** power


def valley_depths(s):
    """Depth of the twelve valleys at distances s from the mouth, which are negative on the head."""
    s = np.asarray(s, dtype=float)[:, None]
    number = np.arange(len(CELLS) + 1)
    grown = 1 - np.exp(-((np.clip(s + VALLEY_START, 0, None) / 0.55) ** 1.4))
    waves = 0.16 * np.sin(2 * np.pi * s / (1.7 + 0.13 * number) + 2.4 * number)
    waves = waves + 0.10 * np.sin(2 * np.pi * s / (0.9 + 0.07 * number) + 4.1 * number)
    return VALLEY * grown * (1 + waves)


class Crown:
    """The eight arms and the web that is folded between them, as a tube.

    Points are kept on a fine grid of shares of the arm and of columns round the left half, outside and inside.
    """

    def __init__(self, arms):
        self.arms = arms
        self.share = np.linspace(0, WEB_CORNER, 184)
        self.cell, self.place = half_ring(10)
        self.inner_cell, self.inner_place = half_ring(12)
        length = np.mean([arm.length for arm in arms])
        self.s = self.share * length
        # The arms at every share: centers, backs, half widths and half heights.
        s = [self.share * arm.length for arm in arms]
        self.centers = np.stack([arm.center(at) for arm, at in zip(arms, s)], axis=1)
        self.outs = np.stack([arm.frame(at)[1] for arm, at in zip(arms, s)], axis=1)
        self.acrosses = np.stack([np.broadcast_to(arm.across, (len(self.s), 3)) for arm in arms], axis=1)
        self.wide, self.high = half_width(self.share), half_height(self.share)
        self.bounds, self.depths = self._layout()
        self.angle, self.x, self.radius = self._surface(self.cell, self.place)
        self.outside = self._backs(ring(self.x, self.angle, self.radius))
        self.edge = self._edge(self.cell, self.place)
        self.inner_edge = self._edge(self.inner_cell, self.inner_place)
        self.inside = self._inside()

    def _layout(self):
        """Angles and depths of the valleys. The packed arm bases leave the web only narrow gaps."""
        backs, reach = polar(self.centers + self.high[:, None, None] * self.outs)
        self.backs, self.reach = backs, reach
        self.backs_x = (self.centers + self.high[:, None, None] * self.outs)[..., 0]
        depths = valley_depths(self.s)
        beside = [CELLS.index(pair) for pair in PAIRS]
        # At the corner of the web the valley beside an arm meets the middle of its flank.
        end = smooth((self.share - 0.74) / (WEB_CORNER - 0.74))[:, None]
        for shift in (0, 1):
            valleys = [cell + shift for cell in beside]
            depths[:, valleys] = mix(depths[:, valleys], 0.906 * self.high[:, None], end)
        gaps = np.diff(np.concatenate([-backs[:, :1], backs, 2 * np.pi - backs[:, -1:]], axis=1), axis=1)
        packed = 0.465 * np.minimum(gaps[:, :-1], gaps[:, 1:])
        depth = (depths[:, beside] + depths[:, [cell + 1 for cell in beside]]) / 2
        level = np.clip(1 - depth / self.high[:, None], 0, 1)
        free = np.arcsin(self.wide[:, None] * np.sqrt(1 - level**2) / (reach - depth))
        half = mix(packed, free, smooth(self.s / ARM_FREE)[:, None])
        bounds = np.full((len(self.s), len(CELLS) + 1), np.nan)
        bounds[:, 0], bounds[:, -1] = 0, np.pi
        for number, cell in enumerate(beside):
            bounds[:, cell], bounds[:, cell + 1] = (
                backs[:, number] - half[:, number],
                backs[:, number] + half[:, number],
            )
        for cell in np.flatnonzero(np.isnan(bounds[0])):
            # Two folds share a gap, one a little wider than the other, by turns.
            part = 0.5 + 0.14 * np.sin(2 * np.pi * self.s / (2.0 + 0.12 * cell) + 2.6 * cell)
            bounds[:, cell] = mix(bounds[:, cell - 1], bounds[:, cell + 1], part)
        return bounds, depths

    def _surface(self, cell, place):
        """Angle, x and radius of the outside. Its ridges touch a smooth tube round the backs of the arms."""
        part = (place + 1) / 2
        angle = mix(self.bounds[:, cell], self.bounds[:, cell + 1], part)
        x, radius = around(self.backs, self.backs_x, angle), around(self.backs, self.reach, angle)
        wide, high = girth(STATIONS[-1, 0])
        head = wide * high / np.hypot(high * np.sin(angle), wide * np.cos(angle))
        radius = mix(head, radius, smooth(self.s / 0.6)[:, None])
        return angle, x, radius - self.drop(self.s, self.depths, cell, place)

    @staticmethod
    def drop(s, depths, cell, place):
        """How far the surface lies below the ridges. The folds rise out of the grooves between the arms.

        The grooves begin on the head as soft hollows and become sharp behind the mouth.
        """
        s = np.asarray(s)[:, None]
        deep = np.where(place < 0, depths[:, cell], depths[:, cell + 1])
        fold = np.array([not isinstance(CELLS[number], int) for number in cell])
        low = fold * (1 - smooth((s - 0.15) / 1.2))
        return deep * mix(ridge(place, mix(1.35, 0.6, smooth((s + 0.25) / 1.0))), 1, low)

    def _backs(self, points):
        """Give each arm its own oval section where it leaves the web."""
        end = smooth((self.share - 0.76) / (WEB_CORNER - 0.76))[:, None, None]
        for number, pair in enumerate(PAIRS):
            first = np.flatnonzero(self.cell == CELLS.index(pair))
            own = np.r_[first, first[-1] + 1]
            place = np.r_[self.place[first], 1]
            points[:, own] = mix(points[:, own], self.shell(number, self.share, place), end)
        return points

    def shell(self, number, share, place, side=1):
        """Back (side 1) or sucker side (-1) of the oval section of one arm."""
        arm, turn = self.arms[number], np.pi / 2 * 0.94 * np.asarray(place)
        s = np.asarray(share) * arm.length
        out = arm.frame(s)[1][:, None]
        wide, high = half_width(share)[:, None, None], half_height(share)[:, None, None]
        across = wide * np.sin(turn)[None, :, None] * arm.across
        return arm.center(s)[:, None] + across + side * high * np.cos(turn)[None, :, None] * out

    @staticmethod
    def between(cell, place):
        """Sector of the web and place between its two arms, 0 at the upper one."""
        kinds = [CELLS[number] for number in cell]
        firsts = [CELLS.index(kind) for kind in kinds]
        counts = [FOLDS.get(kind, 1) if isinstance(kind, str) else 1 for kind in kinds]
        part = (cell - firsts + (place + 1) / 2) / counts
        return kinds, np.where([kind == "A" for kind in kinds], part + 0.5, part)

    def _edge(self, cell, place):
        """Share of the arm at which each column of the web ends. The edge hangs between the corners."""
        ends = np.full(len(cell), WEB_CORNER)
        lengths = {pair: arm.length for pair, arm in zip(PAIRS, self.arms)}
        kinds, part = self.between(cell, place)
        for sector, (upper, lower) in SECTORS.items():
            own = np.array([kind == sector for kind in kinds])
            middle = 2 * WEB_DEPTH[sector] / (lengths[upper] + lengths[lower])
            sag = 1 - np.abs(2 * part[own] - 1) ** 1.8
            ends[own] = WEB_CORNER - (WEB_CORNER - middle) * sag + 0.003 * (1 - 2 * ridge(place[own])) * sag**0.5
        return ends

    def _inside(self):
        """Inner side of the web and the sucker sides of the arms.

        Near the mouth the folded web fills the gaps between the arms. Toward its edge it becomes a thin sheet and the
        arms stand out from it.
        """
        cell, place = self.inner_cell, self.inner_place
        angle, x, radius = self._surface(cell, place)
        share = self.share[:, None]
        sheet = PchipInterpolator((0, 0.5, 0.95, 1), (*WEB_THICKNESS, WEB_RIM))(np.clip(share / self.inner_edge, 0, 1))
        self.full = 1 - smooth((share - self.inner_edge + OPENING[0]) / (OPENING[0] - OPENING[1]))
        # Sucker sides. The arm bases close over the mouth, a pit 60 mm wide, and leave room for the first suckers,
        # 0.1 m from it.
        s = self.s[:, None]
        closing = PchipInterpolator((0, 0.05, 0.10, 0.20, 0.6), (0.036, 0.080, 0.115, 0.130, 0.145))(np.clip(s, 0, 0.6))
        base = ring(self.centers[..., 0], polar(self.centers)[0], closing)
        free = self.centers - self.high[:, None, None] * self.outs
        self.faces = faces = mix(base, free, smooth((s - 0.2) / 0.4)[..., None])
        face_angle, face_radius = polar(faces)
        packed = around(face_angle, face_radius, angle) + 0.012
        inner = np.minimum(mix(radius - sheet, packed, self.full), radius - sheet)
        points = ring(x, angle, inner)
        for number, pair in enumerate(PAIRS):
            first = np.flatnonzero(cell == CELLS.index(pair))
            own = np.r_[first, first[-1] + 1]
            turn = place[first][None, :, None]
            turn = np.concatenate([turn, np.ones_like(turn[:, :1])], axis=1)
            left, right = points[:, own[:1]], points[:, own[-1:]]
            # Closed: a gently rounded wall from flank to flank through the sucker line.
            middle = faces[:, number][:, None]
            closed = middle + np.where(turn < 0, left - middle, right - middle) * np.abs(turn)
            # Open: the free half of the oval section, joined to the web on both sides.
            out, across = self.outs[:, number][:, None], self.acrosses[:, number][:, None]
            swing = np.pi / 2 * 0.94 * turn
            wide, high = self.wide[:, None, None], self.high[:, None, None]
            opened = self.centers[:, number][:, None] + wide * np.sin(swing) * across - high * np.cos(swing) * out
            opened = (
                opened
                + (left - opened[:, :1]) * np.clip((-turn - 0.1) / 0.9, 0, 1) ** 2
                + (right - opened[:, -1:]) * np.clip((turn - 0.1) / 0.9, 0, 1) ** 2
            )
            full = ((self.full[:, own[0]] + self.full[:, own[-1]]) / 2)[:, None, None]
            points[:, own] = mix(opened, closed, full)
        return points

    def stretch(self, rows, edge):
        """Shares of the arm for rows that end together at the edge of the web, column by column."""
        rows = np.asarray(rows)[:, None]
        start = 0.5
        return np.where(rows < start, rows, start + (rows - start) * (edge - start) / (WEB_CORNER - start))

    def take(self, grid, shares):
        """Points of a fine grid at shares that differ from column to column."""
        rows = np.interp(shares, self.share, np.arange(len(self.share)))
        low = np.minimum(rows.astype(int), len(self.share) - 2)
        part, column = (rows - low)[..., None], np.arange(grid.shape[1])
        return mix(grid[low, column], grid[low + 1, column], part)

    def weights(self, shares, cell, place):
        """The web follows its two arms in proportion to the distance from them."""
        kinds, part = self.between(cell, place)
        weights = np.zeros((*shares.shape, len(BONES)))
        for pair, arm in zip(PAIRS, self.arms):
            sections = arm.weights(shares * arm.length)
            own = np.array([kind == pair for kind in kinds], dtype=float)
            other = np.zeros_like(own)
            for column, kind in enumerate(kinds):
                if isinstance(kind, str) and pair in SECTORS[kind]:
                    upper, lower = SECTORS[kind]
                    amount = part[column]
                    if upper == lower:  # On a midline the web hangs between the arms of both sides.
                        own[column] = amount if kind == "A" else 1 - amount
                        other[column] = 1 - own[column]
                    else:
                        own[column] = amount if pair == lower else 1 - amount
            weights += sections * own[:, None] + sections[..., MIRRORED] * other[:, None]
        return weights


# --- Mantle, head, arms, web and mouth: one closed surface -----------------------------------------------------------

#: Stops of the texture along the animal: mantle tip, funnel slit, behind the eye, mouth, web corner, arm tip, and back
#: on the inside to the web corner and the mouth.
ALONG_BODY = ((0, 0.6, 1.70, 2.10, 2.19), (0.012, 0.065, 0.17, 0.29, 0.31))
ALONG_WEB, ALONG_TIPS, ALONG_INSIDE = (0.31, 0.665), (0.665, 0.70, 0.735), (0.735, 0.97)
#: A texture repeats itself, so its outer rows stay unused. Otherwise the belly would show through on the back.
MARGIN = 0.02


def across_texture(cell, place):
    """Place of each column on the texture, from the upper midline to the lower."""
    widths = np.array([0.26 if isinstance(kind, int) else 0.075 for kind in CELLS])
    starts = np.r_[0, np.cumsum(widths)]
    return mix(MARGIN, 1 - MARGIN, (starts[cell] + widths[cell] * (place + 1) / 2) / starts[-1])


def on_ramp(kind, t, light=1.0):
    """Texture places on the color ramp of one kind of tissue."""
    band = list(RAMPS).index(kind)
    return np.stack(np.broadcast_arrays(0.1 + 0.8 * light, (band + 0.06 + 0.88 * np.asarray(t)) / len(RAMPS)), axis=-1)


def daylight(s, opening):
    """Light at a distance s from the mouth inside the tube, which opens at another distance."""
    return mix(DEEP_LIGHT, 1, smooth(1 - (opening - s) / FADING))


def texture(u, v):
    """Places on the texture for rows u and columns v."""
    return np.stack(np.meshgrid(u, v, indexing="ij"), axis=-1)


class Body:
    """Left half of the animal without its fins, with what the painter has to know about every point."""

    def __init__(self, data, arms):
        self.crown = crown = Crown(arms)
        self.arms, self.skin = arms, Skin()
        self.tip, self.length = data.site("mantle_tip").xpos[0], STATIONS[-1, 0]
        self.hinge = data.body("left_fin").xpos.copy()
        cell, place = crown.cell, crown.place
        self.v = across_texture(cell, place)
        self.inner_v = across_texture(crown.inner_cell, crown.inner_place)
        back = self._mantle_rows()
        mantle, drops = self._mantle(back)
        rows = np.linspace(0, WEB_CORNER, 77)[1:]
        shares = crown.stretch(rows, crown.edge)
        tube = crown.take(crown.outside, shares)
        self.outside = np.concatenate([mantle, tube])
        self.u = np.r_[np.interp(back, *ALONG_BODY), mix(*ALONG_WEB, rows / WEB_CORNER)]
        weights = np.concatenate([rigid("mantle", mantle.shape[:2]), crown.weights(shares, cell, place)])
        numbers = self.skin.add(self.outside, texture(self.u, self.v), weights)
        pole = self.skin.add(np.array([self.tip, 0, 0]), (ALONG_BODY[1][0], 0.5), rigid("mantle"))
        self.skin.sew([np.full_like(numbers[0], pole), numbers[0]])
        self.skin.sew(numbers, hole=self._eye_socket(numbers, back))
        # What the painter needs: distance from the mouth, and depth in the grooves.
        length = np.mean([arm.length for arm in arms])
        self.s = np.concatenate([np.tile((back - self.length)[:, None], len(cell)), shares * length])
        grooves = crown.drop(crown.s, crown.depths, cell, place)[..., None]
        self.groove = np.concatenate([drops, crown.take(grooves, shares)[..., 0]])
        self._inside_and_edge(numbers)

    def _mantle_rows(self):
        """Distances behind the mantle tip, close together at the tip and at the slit of the funnel."""
        back = np.r_[0.62 * (np.arange(1, 12) / 12) ** 2, np.linspace(0.60, self.length, 24)]
        back = back[np.abs(back - SLIT_BACK) > 0.045]
        return np.sort(np.r_[back, SLIT_BACK + np.array([-0.04, -0.016, -0.007, -0.001, 0.003, 0.014, 0.036])])

    def _mantle(self, back):
        crown = self.crown
        s = back - self.length
        # Evenly spread columns on the mantle gather between the arm bases on the head.
        even = np.pi * (self.v - self.v[0]) / (self.v[-1] - self.v[0])
        angle = mix(crown.angle[0], even, smooth((-s - 0.35) / 0.8)[:, None])
        wide, high = (half[:, None] for half in girth(back))
        radius = wide * high / np.hypot(high * np.sin(angle), wide * np.cos(angle))
        drops = crown.drop(s, valley_depths(s), crown.cell, crown.place)
        # The rounded edge of the mantle closes over the root of the funnel. Behind it the head lies a little deeper.
        behind = (back - SLIT_BACK)[:, None]
        slit = smooth(2 - 2 * radius * np.sin(angle) / SLIT_HALF_WIDTH) * (angle > np.pi / 2)
        edge = np.where(behind > 0, 0.026 * np.exp(-behind / 0.11), 0.012 * np.clip(1 + behind / 0.014, 0, 1) ** 2)
        return ring((self.tip - back)[:, None], angle, radius - drops - edge * slit), drops

    def skin_y(self, x, z):
        """Distance of the bare skin of mantle and head from the midplane."""
        wide, high = girth(self.tip - x)
        return wide * np.sqrt(np.clip(1 - (z / high) ** 2, 0, 1))

    def _eye_socket(self, numbers, back):
        """Replace a patch of the head by rings round the eye. Returns the cells taken out of the grid."""
        crown = self.crown
        above, below = (np.flatnonzero((crown.cell == CELLS.index(pair)) & (crown.place == 0))[0] for pair in (2, 3))
        first, last = (np.abs(back - EYE_BACK - side * 0.17).argmin() for side in (-1, 1))
        hole = np.zeros((len(numbers) - 1, numbers.shape[1] - 1), dtype=bool)
        hole[first:last, above:below] = True
        frame = np.r_[
            numbers[first, above:below],
            numbers[first:last, below],
            numbers[last, below:above:-1],
            numbers[last:first:-1, above],
        ]
        points, places, _ = (
            np.concatenate(part)[frame] for part in (self.skin.points, self.skin.places, self.skin.weights)
        )
        center, half = np.array([self.tip - EYE_BACK, EYE_UP]), np.array(EYE_OPENING)
        ball = girth(EYE_BACK)[0] + EYE_PROUD - EYEBALL
        self.eye = np.array([center[0], ball, center[1]])
        away = (points[:, [0, 2]] - center) / half
        reach = np.linalg.norm(away, axis=1)
        turn = np.unwrap(np.arctan2(away[:, 1], away[:, 0]))
        # The points on the border of the patch stand unevenly. Those on the rings are even, so the opening is a clean
        # oval.
        spokes = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        angle = turn[0] + np.sign(turn[-1] - turn[0]) * spokes
        border = np.interp(angle, turn, reach, period=2 * np.pi)
        course = np.column_stack([np.cos(angle), np.sin(angle)])
        order = np.argsort(points[:, 2])
        rows = []
        for share in (0.80, 0.62, 0.46, 0.32, 0.21, 0.12, 0.05, 0, -1, -2):
            distance = 1 + (border - 1) * share if share >= 0 else np.full_like(border, 1 + 0.045 * share)
            x, z = (center + half * course * distance[:, None]).T
            y = self.skin_y(x, z) + 0.006 * smooth(1 - share) ** 2
            if share < 0:  # The lid rolls inward until it rests on the eyeball.
                y = mix(y, ball + np.sqrt(EYEBALL**2 - (x - center[0]) ** 2 - (z - center[1]) ** 2) - 0.004, -share / 2)
            u = np.interp(self.tip - x, *ALONG_BODY)
            v = np.interp(z, points[order, 2], places[order, 1])
            rows.append(self.skin.add(np.column_stack([x, y, z]), np.column_stack([u, v]), rigid("mantle")))
        inside = self.skin.add(self.eye + [0, 0.05, 0], (np.interp(EYE_BACK, *ALONG_BODY), 0.5), rigid("mantle"))
        self.skin.lace(frame, rows[0], np.abs(turn - turn[0]), spokes)
        self.skin.sew([*rows, np.full_like(rows[0], inside)], closed=True)
        return hole

    def _inside_and_edge(self, numbers):
        """Bare arm tips, rounded edge of the web, inside of the tube and mouth."""
        crown, skin = self.crown, self.skin
        cell, place = crown.inner_cell, crown.inner_place
        rows = WEB_CORNER * np.r_[1, 1 - np.cumsum([0.009, 0.013, *[0.0165] * 32, *[0.028] * 8, *[0.05] * 2])]
        rows = rows[rows > 0.02]
        rows = np.r_[rows, 0.055, 0.034, 0.018, 0.006]
        rows = np.unique(rows)[::-1]
        shares = crown.stretch(rows, crown.inner_edge)
        inside = crown.take(crown.inside, shares)
        u = mix(*ALONG_INSIDE, 1 - rows / WEB_CORNER)
        inner = skin.add(inside, texture(u, self.inner_v), crown.weights(shares, cell, place))
        skin.sew(inner)
        angle = polar(inside[-1])[0]
        pit = np.concatenate([ring(x, angle, radius)[None] for x, radius in ((0.0, 0.031), (0.035, 0.027))])
        pit[..., 0] += self.tip - self.length
        pit_rows = skin.add(pit, texture((0.978, 0.983), self.inner_v), rigid("mantle"))
        end = skin.add(np.array([self.tip - self.length + 0.055, 0, 0]), (0.988, 0.5), rigid("mantle"))
        skin.sew([inner[-1], *pit_rows, np.full_like(inner[-1], end)])
        self.inside, self.inner_u, self.inner_s = inside, u, shares * np.mean([arm.length for arm in self.arms])
        # The border of the outside and of the inside, point by point: along the web and round each arm tip.
        outer_border, inner_border = [], []
        self.tips = {}
        for number, kind in enumerate(CELLS):
            own, inner_own = np.flatnonzero(crown.cell == number), np.flatnonzero(cell == number)
            if isinstance(kind, str):
                outer_border += [*numbers[-1, own]]
                inner_border += [*inner[0, inner_own]]
                continue
            outer_border.append(numbers[-1, own[0]])
            inner_border.append(inner[0, inner_own[0]])
            backs, suckers = self._arm_tip(kind, own, inner_own, numbers[-1], inner[0])
            outer_border += [*backs[1:-1, 0], backs[-1, 0], *backs[-2:0:-1, -1]]
            inner_border += [*suckers[1:-1, 0], suckers[-1, 0], *suckers[-2:0:-1, -1]]
        outer_border, inner_border = np.array(outer_border), np.array(inner_border)
        points, places, weights = (np.concatenate(part) for part in (skin.points, skin.places, skin.weights))
        middle = (points[outer_border] + points[inner_border]) / 2
        # The rim is half a circle over the thickness of the edge.
        thickness = np.linalg.norm(points[outer_border] - points[inner_border], axis=1, keepdims=True)
        course = np.gradient(middle, axis=0)
        outward = np.cross(points[outer_border] - points[inner_border], course)
        length = np.linalg.norm(outward, axis=1, keepdims=True)
        middle = middle + thickness / 2 * np.divide(outward, length, out=np.zeros_like(outward), where=length > 1e-12)
        middle[[0, -1], 1] = 0
        # Outside and inside share the points of the rim. Their place on the texture lies half way between both.
        places = np.column_stack([np.full(len(middle), ALONG_TIPS[1]), places[outer_border][:, 1]])
        edge = np.where(outer_border == inner_border, outer_border, skin.add(middle, places, weights[outer_border]))
        skin.sew([outer_border, edge, inner_border])

    def _arm_tip(self, pair, own, inner_own, last_outer, last_inner):
        """The bare whip beyond the web. Rows run from the web corner to the tip."""
        crown, skin, arm = self.crown, self.skin, self.arms[PAIRS.index(pair)]
        steps = np.linspace(0, 1, 15)[1:-1]
        share = mix(WEB_CORNER, 1, 1 - (1 - steps) ** 1.25)
        weights = arm.weights(share * arm.length)[:, None]
        end = skin.add(arm.center(arm.length), (ALONG_TIPS[1], self.v[own].mean()), arm.weights(arm.length))
        result = []
        for side, columns, last, all_places, all_v, start in (
            (1, own, last_outer, crown.place, self.v, ALONG_TIPS[0]),
            (-1, inner_own, last_inner, crown.inner_place, self.inner_v, ALONG_TIPS[2]),
        ):
            place = np.r_[all_places[columns], 1]
            v = all_v[np.r_[columns, columns[-1] + 1]]
            points = crown.shell(PAIRS.index(pair), share, place, side)
            u = mix(start, ALONG_TIPS[1], (share - WEB_CORNER) / (1 - WEB_CORNER))
            rows = skin.add(points, texture(u, v), weights)
            rows = np.array([last[np.r_[columns, columns[-1] + 1]], *rows, np.full(len(v), end)])
            skin.sew(rows if side == 1 else rows[::-1])
            result.append(rows)
            self.tips[pair, side] = points, u, v
        return result


# --- Eyes, funnel and fins ------------------------------------------------------------------------------------------


def dome(center, radius, toward, spread, steps, spokes):
    """Rings of a cap of a sphere from its pole outward, closed at the back by the center of the sphere."""
    toward = unit(np.asarray(toward, dtype=float))
    first = unit(np.cross(toward, [0, 0, 1]))
    second = np.cross(toward, first)
    lean = np.linspace(0, spread, steps)[1:, None, None]
    turn = np.linspace(0, 2 * np.pi, spokes, endpoint=False)[None, :, None]
    sideways = np.cos(turn) * first + np.sin(turn) * second
    return center + radius * (np.cos(lean) * toward + np.sin(lean) * sideways), center + radius * toward


def eyes(body):
    """Glossy dark eyeballs, each with one small highlight."""
    ball, glint = Skin(), Skin()
    for skin, radius, toward, spread, steps, spokes in (
        (ball, EYEBALL, (0, 1, 0), 1.25, 13, 32),
        (glint, EYEBALL + 0.0012, (0.26, 1, 0.30), 0.075, 4, 14),
    ):
        rings, pole = dome(body.eye, radius, toward, spread, steps, spokes)
        front = skin.add(pole, (0, 0), rigid("mantle"))
        rows = skin.add(rings, (0, 0), rigid("mantle"))
        back = skin.add(body.eye, (0, 0), rigid("mantle"))
        skin.sew([np.full(spokes, back), *rows[::-1], np.full(spokes, front)], closed=True)
        skin.mirror()
    return ball, glint


def funnel(tip):
    """A tube that comes out from under the edge of the mantle and points to the arms. Its opening is dark."""
    skin = Skin()
    t = np.linspace(0, 1, 15)
    back, up, wide, high = PchipInterpolator(np.linspace(0, 1, len(FUNNEL)), FUNNEL)(t).T
    # Round lip, then the inside.
    back = np.r_[back, back[-1] + np.array([0.006, 0.009, 0.006, -0.01, -0.06])]
    up = np.r_[up, [up[-1]] * 4, np.interp(back[-1], back[:15], up[:15])]
    wide, high = (np.r_[half, half[-1] - np.array([0.003, 0.009, 0.014, 0.017, 0.018])] for half in (wide, high))
    ramp = np.r_[0.8 * t, 0.82, 0.84, 0.87, 0.92, 0.99]
    angle = np.linspace(0, np.pi, 15)
    points = np.stack(
        [
            np.broadcast_to((tip - back)[:, None], (len(back), len(angle))),
            wide[:, None] * np.sin(angle),
            up[:, None] + high[:, None] * np.cos(angle),
        ],
        axis=-1,
    )
    points[:, [0, -1], 1] = 0
    rows = skin.add(points, on_ramp("funnel", ramp[:, None]), rigid("mantle"))
    base = skin.add(
        np.array([tip - FUNNEL[0, 0] + 0.06, 0, FUNNEL[0, 1] + 0.02]), on_ramp("funnel", 0), rigid("mantle")
    )
    end = skin.add(np.array([tip - back[-1] + 0.05, 0, up[-1]]), on_ramp("funnel", 1), rigid("mantle"))
    skin.sew([np.full(len(angle), base), *rows, np.full(len(angle), end)])
    skin.mirror()
    return skin


class Fin:
    """The left fin: a paddle with a thick stiff core whose root widens into the skin of the mantle."""

    def __init__(self, data, body):
        self.body, self.hinge = body, body.hinge
        shift = self.hinge[:2] - FIN_HINGE
        self.front, self.rear = (self._edge(np.array(edge) + shift) for edge in (FIN_FRONT, FIN_REAR))
        # The seam of the texture lies in the flat middle of the lower face, where it cannot be seen.
        self.steps = 40
        self.turn = np.linspace(-np.pi / 2, 3 * np.pi / 2, self.steps + 1)
        self.skin = Skin()
        self.points, self.t = self._surface()
        self.u, self.v = self.turn / (2 * np.pi) + 0.25, mix(MARGIN, 1 - MARGIN, np.clip((self.t + 0.06) / 1.06, 0, 1))
        lift = self.points[..., 1] - body.skin_y(self.points[..., 0], self.points[..., 2])
        # Each simulated fin is one rigid blade, so the drawing has to bend at the root, evenly over 0.46 m. In living
        # finned octopuses the inner half is stiff and the outer half bends.
        moved = PchipInterpolator((0, 0.115, 0.345, 0.46), (0, 1 / 6, 5 / 6, 1))(np.clip(lift, 0, 0.46))[..., None]
        weights = mix(rigid("mantle", moved.shape[:2]), rigid("left_fin", moved.shape[:2]), moved)
        rows = self.skin.add(self.points, np.stack([np.broadcast_to(self.u, self.t.shape), self.v], axis=-1), weights)
        inside = self.skin.add(self.hinge - [0, 0.05, 0], (0.5, MARGIN), rigid("mantle"))
        tip = self.skin.add(self.at(np.array([1.0]), np.array([np.pi]))[0], (0.5, 1 - MARGIN), rigid("left_fin"))
        self.skin.sew([np.full(len(self.u), inside), *rows, np.full(len(self.u), tip)])

    @staticmethod
    def _edge(edge):
        """One edge as a curve from the root (0) to the tip (1), continued straight into the body."""
        outside = edge[1:]
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(outside, axis=0), axis=1))]
        curve = PchipInterpolator(length / length[-1], outside)
        return lambda t: np.where(t[..., None] < 0, outside[0] + t[..., None] * [0, 1.4], curve(np.clip(t, 0, 1)))

    def at(self, t, turn):
        """Points of the blade: turn 0 is the rear edge, a quarter the upper face, half the front edge."""
        chord = (1 - np.cos(turn)) / 2
        x, y = np.moveaxis(mix(self.rear(t), self.front(t), chord[..., None]), -1, 0)
        free = np.clip(t, 0, 1)
        length = np.clip((y - self.hinge[1] + FIN_HINGE[1] - FIN_ROOT_Y) / (FIN_TIP_Y - FIN_ROOT_Y), 0, 1)
        half = PchipInterpolator(np.linspace(0, 1, 11), FIN_THICKNESS)(length) / 2
        # The root is an ellipse. Farther out the section becomes a leaf, thickest near the front, with a sharp rear edge.
        power = mix(0.5, 0.8, smooth(free / 0.35))
        crest = power / (power + 0.5)
        profile = np.clip(chord, 0, 1) ** power * np.clip(1 - chord, 0, 1) ** 0.5 / (crest**power * (1 - crest) ** 0.5)
        # Chosen: a slight droop, and waves in the thin blade outside the stiff part. Front and rear edge bend
        # differently. Over the last quarter both come to follow the distance from the body, so that they meet smoothly.
        last = smooth((free - 0.75) / 0.25)
        level, reach = mix(chord, 0.5, last), mix(free, length, last)
        bend = 0.022 * np.sin(np.pi * reach) - 0.03 * reach**3 - 0.012 * (level - 0.5) * smooth(reach / 0.4)
        thin = smooth((reach - 0.3) / 0.5) * ((1 - level) ** 3 + 0.35 * level**6) + 0.5 * smooth((reach - 0.8) / 0.2)
        wave = 0.017 * thin * np.sin(2 * np.pi * (3.4 * reach + 0.35 * level) + 0.6)
        return np.stack(
            [x, y, self.hinge[2] + bend + wave + half * profile * np.sign(np.sin(turn)) * (chord < 1)], axis=-1
        )

    def _surface(self):
        fine = np.linspace(-0.12, 1, 600)[:, None]
        points = self.at(
            np.broadcast_to(fine, (600, self.steps + 1)), np.broadcast_to(self.turn, (600, self.steps + 1))
        )
        lift = points[..., 1] - self.body.skin_y(points[..., 0], points[..., 2])
        # A quarter circle of 70 mm joins the fin to the skin. Its border runs on into the body at a flat angle.
        fillet, lean = 0.07, np.radians([0, 13, 27, 42, 58, 74, 90])
        heights = np.r_[-0.010, -0.003, fillet * (1 - np.cos(lean))]
        spreads = np.r_[fillet + 0.060, fillet + 0.028, fillet * (1 - np.sin(lean))]
        near = np.array(
            [[np.interp(h, lift[:, column], fine[:, 0]) for column in range(self.steps + 1)] for h in heights]
        )
        out = np.linspace(0, 1, 32)[1:-1]
        out = 0.72 * out + 0.28 * np.sin(np.pi / 2 * out)
        # Near the body the rings keep an equal height over the skin, farther out they become chords of the fin.
        far = near[-1] + (1 - near[-1]) * out[:, None]
        far = mix(far, far.mean(axis=1, keepdims=True), smooth(out / 0.3)[:, None])
        t = np.concatenate([near, far])
        points = self.at(t, np.broadcast_to(self.turn, t.shape))
        course = np.gradient(points[len(heights) - 1][:, [0, 2]], axis=0)
        course[[0, -1]] = course[1] + course[-2]
        normal = unit(np.column_stack([-course[:, 1], course[:, 0]]))
        foot = points[len(heights) - 1][:, [0, 2]].copy()
        for row, (height, away) in enumerate(zip(heights, spreads)):
            points[row][:, [0, 2]] = foot + away * normal
            points[row][:, 1] = self.body.skin_y(points[row][:, 0], points[row][:, 2]) + height
        return points, t


# --- Suckers and cirri ----------------------------------------------------------------------------------------------


def opening_beside(pair):
    """Distance from the mouth at which the web beside an arm ends."""
    return np.mean([WEB_DEPTH[sector] for sector, arms in SECTORS.items() if pair in arms])


def suckers(body):
    """One single row on every arm."""
    skin = Skin()
    for number, arm in enumerate(body.arms):
        opening = opening_beside(arm.pair)
        for count, (distance, diameter, _, _) in enumerate(SUCKERS, start=1):
            s = distance * arm.length / SUCKER_ARM
            share = np.array([s / arm.length])
            along, out = arm.frame(s)
            if share[0] <= WEB_CORNER:
                faces = body.crown.faces[:, number]
                place = np.array([np.interp(share[0], body.crown.share, faces[:, axis]) for axis in range(3)])
            else:
                place = body.crown.shell(number, share, np.zeros(1), -1)[0, 0]
            profile = CYLINDER if count < 6 else DISH if count < 30 else BARREL
            spokes = 12 if 30 <= count < 52 else 8
            turn = np.linspace(0, 2 * np.pi, spokes, endpoint=False)[:, None]
            circle = np.cos(turn) * along + np.sin(turn) * np.cross(-out, along)
            radius, height, ramp = (np.array(column)[:, None] for column in zip(*profile))
            points = place + diameter * (radius[..., None] * circle - height[..., None] * out)
            weights = arm.weights(s)
            light = daylight(s, opening)
            rows = skin.add(points, on_ramp("sucker", ramp, light), weights)
            pit = skin.add(place - diameter * (height[-1] - 0.14) * out, on_ramp("sucker", 1, light), weights)
            skin.sew([*rows, np.full(spokes, pit)], closed=True)
    skin.mirror()
    return skin


def cirri(body):
    """Soft fingers in pairs, one on each side of every gap between the suckers of the web."""
    skin, crown, rng = Skin(), body.crown, np.random.default_rng(18)
    form = PchipInterpolator(np.linspace(0, 1, len(CIRRUS)), CIRRUS)
    # Steps along a cirrus, close together in its curled outer part. Those deep in the tube are hidden and need fewer.
    many, few = np.r_[0, 0.3, 0.5, np.linspace(0.6, 1, 9)], np.array([0, 0.45, 0.62, 0.76, 0.88, 1])
    for number, arm in enumerate(body.arms):
        opening = opening_beside(arm.pair)
        first = np.flatnonzero(crown.inner_cell == CELLS.index(arm.pair))
        profiles = crown.inside[:, np.r_[first, first[-1] + 1]]
        middle = len(first) // 2
        for count in np.flatnonzero(SUCKERS[:, 2]):
            distance = SUCKERS[count : count + 2, 0].mean()
            diameter, length, root = SUCKERS[count, 1:]
            s = distance * arm.length / SUCKER_ARM
            row = np.interp(s / arm.length, crown.share, np.arange(len(crown.share)))
            profile = mix(profiles[int(row)], profiles[min(int(row) + 1, len(profiles) - 1)], row % 1)
            along, out = arm.frame(s)
            # Trailing deep in the closed tube, standing off toward its open end.
            free = 1 - np.interp(s / arm.length, crown.share, crown.full[:, first[middle]])
            for side in (-1, 1):
                half = profile[middle:] if side > 0 else profile[middle::-1]
                path = np.r_[0, np.cumsum(np.linalg.norm(np.diff(half, axis=0), axis=1))]
                beside = min(CIRRUS_BESIDE * diameter, 0.86 * path[-1])
                foot = np.array([np.interp(beside, path, half[:, axis]) for axis in range(3)])
                sideways = side * arm.across
                lean = mix(0.16, 0.95, free) * (1 + 0.12 * np.sin(2.1 * count + number)) + 0.7 * np.exp(-length / 0.06)
                stand = unit(-out + mix(0.1, 0.75, free) * smooth(length / 0.12) * sideways)
                course = unit(np.cos(lean) * along + np.sin(lean) * stand)
                curl = unit(along - course * (along @ course)) if free > 0.3 else -sideways
                # Each finger curls its own way where there is room. Those deep in the tube stay hidden and simple.
                roll, more = free * rng.uniform(-1.0, 1.0), 1 + free * rng.uniform(-0.5, 0.7)
                curl = np.cos(roll) * curl + np.sin(roll) * np.cross(course, curl)
                t, bend, thick = form(many if free > 0 else few).T
                turn = np.linspace(0, 2 * np.pi, 4 if free > 0 else 3, endpoint=False)[:, None]
                center = foot + length * (t[:, None] * course + more * bend[:, None] * curl) - 0.006 * course
                first_side = np.cross(course, curl)
                circle = np.cos(turn) * first_side + np.sin(turn) * np.cross(course, first_side)
                points = center[:, None] + root / 2 * thick[:, None, None] * circle
                tip = center[-1] + 0.35 * (center[-1] - center[-2])
                weights = arm.weights(s + (center - foot) @ along)[:, None]
                light = daylight(s + (center - foot) @ along, opening)[:, None]
                rows = skin.add(points, on_ramp("cirrus", t[:, None] / t[-1], light), weights)
                end = skin.add(tip, on_ramp("cirrus", 1, light[-1, 0]), weights[-1, 0])
                skin.sew([*rows, np.full(len(turn), end)], closed=True)
    skin.mirror()
    return skin


# --- Paint ----------------------------------------------------------------------------------------------------------


def clouds(points, seed, shortest, longest, waves=36):
    """Soft irregular patches between about -1 and 1."""
    rng = np.random.default_rng(seed)
    turns = 2 * np.pi / rng.uniform(shortest, longest, (waves, 1)) * unit(rng.normal(size=(waves, 3)))
    phases = rng.uniform(0, 2 * np.pi, waves)
    return sum(np.cos(points @ turn + phase) for turn, phase in zip(turns, phases)) / np.sqrt(waves)


def beside_midline(points):
    """Both halves share one texture. Clouds fade toward the midline, where the mirror image would show."""
    return mix(0.25, 1, smooth(np.abs(points[..., 1]) / 0.25))


def lighter(colors, steps):
    """Move colors by steps of lightness (L*)."""
    return colors * (1 + 0.026 * np.asarray(steps))[..., None]


def over(colors, color, amount):
    return mix(colors, np.array(color, dtype=float), np.clip(amount, 0, 1)[..., None])


def per_pixel(grid, rows, columns, size):
    """Values of a grid of points at every pixel, from the texture places of its rows and columns."""
    width, height = size
    u, v = (np.arange(width) + 0.5) / width, (np.arange(height) + 0.5) / height
    where = np.meshgrid(np.interp(u, rows, np.arange(len(rows))), np.interp(v, columns, np.arange(len(columns))))
    grid = grid[..., None] if grid.ndim == 2 else grid
    return np.stack(
        [map_coordinates(grid[..., k], where, order=1, mode="nearest") for k in range(grid.shape[-1])], axis=-1
    )


def hide(body, points):
    """Color of mantle and head: dark above, paler below, with soft clouds and pale patches."""
    x, z = points[..., 0], points[..., 2]
    level = z / girth(np.clip(body.tip - x, 0.03, body.length))[1]
    colors = over(np.broadcast_to(np.array(FLANK, dtype=float), points.shape), BACK, smooth((level - 0.02) / 0.62))
    colors = over(colors, BELLY, smooth((-level - 0.12) / 0.7))
    colors = over(colors, MANTLE_TIP, 1 - smooth((body.tip - x) / 0.6))
    colors = lighter(colors, 3.6 * clouds(points, 11, 0.25, 0.7) * beside_midline(points))
    ragged = np.clip(1 + 0.25 * clouds(points, 19, 0.08, 0.2), 0.7, 1.6)
    for landmark, (place, radius, amount) in ((body.hinge, FIN_PATCH), (body.eye, EYE_PATCH)):
        away = np.linalg.norm(points - landmark - place, axis=-1) / radius
        colors = over(colors, PALE_PATCH, amount * np.exp(-((away * ragged) ** 2)))
    return colors


def paint_body(body, size=(1024, 512)):
    crown, (width, height) = body.crown, size
    v = np.broadcast_to(((np.arange(height) + 0.5) / height)[:, None], (height, width))
    u = np.broadcast_to((np.arange(width) + 0.5) / width, (height, width))
    borders = np.r_[across_texture(np.arange(len(CELLS)), -1), 1 - MARGIN]
    cell = np.clip(np.searchsorted(borders, v, side="right") - 1, 0, len(CELLS) - 1)
    place = np.clip(2 * (v - borders[cell]) / np.diff(borders)[cell] - 1, -1, 1)
    is_arm = np.array([isinstance(kind, int) for kind in CELLS])[cell]
    _, between = crown.between(cell.ravel(), place.ravel())
    beside = np.where(is_arm, 0, np.minimum(between, 1 - between).reshape(v.shape))
    # Outside, with the backs of the bare arm tips.
    tips = np.repeat(body.outside[-1:], len(body.tips[1, 1][1]), axis=0)
    tips_inside = np.repeat(body.inside[:1], len(tips), axis=0)
    for pair in PAIRS:
        for side, target, cells in ((1, tips, crown.cell), (-1, tips_inside, crown.inner_cell)):
            first = np.flatnonzero(cells == CELLS.index(pair))
            target[:, np.r_[first, first[-1] + 1]] = body.tips[pair, side][0]
    tip_u, inner_tip_u = body.tips[1, 1][1], body.tips[1, -1][1]
    rows = np.r_[body.u, tip_u]
    points = per_pixel(np.concatenate([body.outside, tips]), rows, body.v, size)
    distance = per_pixel(np.concatenate([body.s, np.repeat(body.s[-1:], len(tips), axis=0)]), rows, body.v, size)[
        ..., 0
    ]
    groove = per_pixel(np.concatenate([body.groove, 0 * tips[..., 0]]), rows, body.v, size)[..., 0] / VALLEY
    level = points[..., 2] / np.hypot(points[..., 1], points[..., 2]).clip(1e-6)
    web = over(np.broadcast_to(np.array(WEB_OUTSIDE, dtype=float), points.shape), BACK, 0.65 * is_arm)
    web = over(web, WEB_BAND, 0.8 * (1 - smooth(beside / 0.42)) * ~is_arm * (1 - smooth((distance - 1.1) / 1.9)))
    web = over(web, BELLY, 0.30 * smooth(-level))
    web = lighter(web, 3.6 * clouds(points * [0.45, 1, 1], 12, 0.2, 0.6) * beside_midline(points))
    web = lighter(web, 1.2 * clouds(points * [0.12, 1, 1], 13, 0.025, 0.06))
    outside = mix(hide(body, points), web, smooth((distance + 0.25) / 1.3)[..., None])
    outside = lighter(outside, -3 * groove) * (1 - 0.42 * np.clip(groove, 0, 1.2) ** 1.6)[..., None]
    ends = body.s[-1]
    from_edge = np.interp(v[:, 0], body.v, ends)[:, None] - distance
    outside = over(outside, WEB_BAND, 0.55 * ~is_arm * (1 - smooth(from_edge / 0.05)) * (distance > 3))
    # The slit round the funnel is dark.
    behind = body.tip - points[..., 0] - SLIT_BACK
    slit = np.exp(-np.clip(behind, 0, None) / 0.022) * (behind > -0.006) * (points[..., 2] < 0)
    outside *= 1 - 0.7 * (slit * smooth((SLIT_HALF_WIDTH - points[..., 1]) / (0.5 * SLIT_HALF_WIDTH)))[..., None]
    # Rings round the eye: a dark rim, a pale ring, and faint folds.
    away = np.hypot((points[..., 0] - body.eye[0]) / EYE_OPENING[0], (points[..., 2] - body.eye[2]) / EYE_OPENING[1])
    on_head = (distance < 0) & (points[..., 1] > 0.3)
    folds = np.cos(2 * np.pi * (away - 1) / 0.25) * smooth((away - 1.2) / 0.1) * (1 - smooth((away - 1.4) / 0.7))
    outside = lighter(outside, -1.0 * on_head * folds)
    outside = over(outside, EYE_RIM_PALE, on_head * 0.85 * (1 - smooth(np.abs(away - 1.17) / 0.10)))
    outside = over(outside, EYE_RIM_DARK, on_head * (1 - smooth((away - 1.06) / 0.05)))
    outside = over(outside, (26, 16, 20), on_head * (1 - smooth((away - 0.93) / 0.07)))
    # Inside. Little light reaches the depth of the closed tube.
    rows = np.r_[inner_tip_u[::-1], body.inner_u, 0.988]
    points = per_pixel(np.concatenate([tips_inside[::-1], body.inside, body.inside[-1:]]), rows, body.inner_v, size)
    s = np.concatenate([np.repeat(body.inner_s[:1], len(tips), axis=0), body.inner_s, body.inner_s[-1:]])
    distance = per_pixel(s, rows, body.inner_v, size)[..., 0]
    inside = over(
        np.broadcast_to(np.array(WEB_INSIDE, dtype=float), points.shape), WEB_INSIDE_END, smooth((distance - 1.7) / 0.7)
    )
    inside = over(inside, SUCKER_SKIN, is_arm * (1 - smooth((np.abs(place) - 0.62) / 0.3)))
    inside = lighter(inside, 4 * clouds(points, 14, 0.15, 0.5))
    from_edge = np.interp(v[:, 0], body.inner_v, body.inner_s[0])[:, None] - distance
    inside *= daylight(-from_edge, 0)[..., None]
    inside = over(inside, WEB_BAND, 0.55 * ~is_arm * (1 - smooth(from_edge / 0.05)))
    inside = over(inside, LIPS, 0.5 * (1 - smooth(distance / 0.12)))
    inside = over(inside, (12, 4, 6), smooth((u - 0.972) / 0.005))
    # The texture repeats, so its far end borders on the mantle tip.
    inside = np.where((u > 0.993)[..., None], MANTLE_TIP, inside)
    return finish(np.where((u < ALONG_TIPS[1])[..., None], outside, inside), 15)


def paint_fin(fin, size=(512, 384)):
    width, height = size
    turn = 2 * np.pi * (np.arange(width) + 0.5) / width - np.pi / 2
    chord = (1 - np.cos(turn)) / 2
    # The thick front edge has the color of the upper face.
    above = smooth((np.sin(turn) + 0.12 + 0.45 * chord**6) / 0.3)
    v = (np.arange(height) + 0.5) / height
    # The places of the rings differ from column to column, so each column is spread by itself.
    columns = np.interp(turn, fin.turn, np.arange(len(fin.turn)))
    rows = np.array([np.interp(v, fin.v[:, k], np.arange(len(fin.v))) for k in range(len(fin.turn))])
    where = [
        np.array([np.interp(columns, np.arange(len(fin.turn)), row) for row in rows.T]),
        np.tile(columns, (height, 1)),
    ]
    points = np.stack([map_coordinates(fin.points[..., k], where, order=1, mode="nearest") for k in range(3)], axis=-1)
    free = np.clip((v - MARGIN) / (1 - 2 * MARGIN) * 1.06 - 0.06, 0, 1)[:, None]
    blade = mix(np.array(FIN_BELOW, dtype=float), np.array(FIN_ABOVE, dtype=float), above[None, :, None])
    blade = np.broadcast_to(blade, points.shape)
    core = np.exp(-(((chord - 0.6) / 0.26) ** 2)) * (1 - smooth((free - 0.25) / (FIN_STIFF - 0.1)))
    blade = over(blade, PALE_PATCH, 0.3 * core)
    ribs = np.cos(2 * np.pi * 15 * chord + 2.2 * clouds(points, 20, 0.3, 0.9)) * smooth((free - 0.12) / 0.2)
    blade = lighter(blade, 3.0 * clouds(points, 16, 0.2, 0.6) + 0.8 * ribs)
    blade = over(blade, FIN_EDGE, 0.9 * (1 - smooth((chord - 0.02) / 0.10)) * smooth(free / 0.12))
    blade = over(blade, FIN_EDGE, 0.45 * smooth((free - 0.93) / 0.07))
    lift = points[..., 1] - fin.body.skin_y(points[..., 0], points[..., 2])
    return finish(mix(hide(fin.body, points), blade, smooth((lift - 0.02) / 0.22)[..., None]), 17)


def finish(colors, seed):
    """A picture with a faint grain, which hides the steps between neighboring shades."""
    grain = np.random.default_rng(seed).normal(0, 0.25, colors.shape[:2])
    return Image.fromarray(np.clip(lighter(colors, grain), 0, 255).round().astype(np.uint8))


def paint_ramps(size=(16, 144)):
    """Bands of color for suckers, cirri and funnel, darker toward the left for the depth of the tube."""
    width, height = size
    t = np.clip(((np.arange(height // len(RAMPS)) + 0.5) / (height // len(RAMPS)) - 0.06) / 0.88, 0, 1)
    bands = [
        np.transpose([np.interp(t, *zip(*[(stop, color[k]) for stop, color in stops])) for k in range(3)])
        for stops in RAMPS.values()
    ]
    light = np.clip(((np.arange(width) + 0.5) / width - 0.1) / 0.8, 0, 1)
    return Image.fromarray((np.concatenate(bands)[:, None] * light[:, None]).round().astype(np.uint8))


def generate(output=OUTPUT):
    # Compile just the physical plant so the authoring command also works with no generated files.
    tree = ET.parse(HERE / "model.xml")
    asset = tree.find("asset")
    asset.remove(asset.find("include[@file='surfaces.xml']"))
    water = tree.getroot().find("include").get("file")
    model = mujoco.MjModel.from_xml_string(
        ET.tostring(tree.getroot(), encoding="unicode"), assets={water: (HERE / water).read_bytes()}
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    body = Body(data, [Arm(data, pair) for pair in PAIRS])
    fin = Fin(data, body)
    ball, glint = eyes(body)
    skins = {"funnel": funnel(body.tip), "eye": ball, "glint": glint, "cups": suckers(body), "cirri": cirri(body)}
    for name, half in (("body", body), ("fin", fin)):
        half.skin.mirror()
        skins[name] = half.skin
    output.mkdir(exist_ok=True)
    for name, image in (("pigment", paint_body(body)), ("membrane", paint_fin(fin)), ("ramps", paint_ramps())):
        image.save(output / f"{name}.png", optimize=True)
    for name, skin in skins.items():
        skin.write(output / f"{name}.skn", data)


if __name__ == "__main__":
    generate()
