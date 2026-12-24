"""Author the anatomical specimen's articulated render surface in its unrotated bind pose.

All coordinates are millimeters from the point midway between the hips: x forward, y to the left, z up. The tables
repeat the evidence for an adult the size of IGM 100/986 that the MJCF names in its header, with heights counted from
the hips. Joints, hip height and floor follow from the model.

The hide is the evidence's body without feathers. The coat of feathers over it has the height that the evidence chose
for each region, 1 to 18 mm. It departs from it in three ways. The folded wing presses the coat of flank and thigh
flat, with room for the leg to swing under it. On the upper arm the coat is 1.5 mm high instead of 7. The feathers are
larger and so fewer: up to 40 % wider on neck and trunk, and up to about twice as large on chin and ankles. A feather is
drawn 1.9 rows long, because only that much of the real one shows or lifts the next.

Run this file to rebuild only the delimited visual asset block.
"""

import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

# Preserve invocation by filename from a source checkout.
if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[3])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from environments.shared.skin_builder import SkinBuilder
from environments.velociraptor_mongoliensis.scripts.hide_surface import (
    Loft,
    Samples,
    bridge,
    ease,
    join,
    mesh_normals,
    rims,
    section,
    settle,
    slope,
    strand,
    surface_net,
    unit,
)

MODEL = Path(__file__).resolve().parents[1] / "anatomical/assets/velociraptor_mongoliensis_anatomical.xml"
BEGIN = "    <!-- BEGIN generated integument; edit scripts/build_integument.py -->"
END = "    <!-- END generated integument -->"

PALETTE = {
    "mantle": ((0.17, 0.09, 0.045), (0.90, 0.79, 0.64)),
    "scale": ((0.24, 0.19, 0.145), (0.74, 0.63, 0.50)),
    "horn": ((0.10, 0.085, 0.075), (0.42, 0.35, 0.28)),
    "vane": ((0.13, 0.09, 0.065), (0.87, 0.73, 0.56)),
    "covert": ((0.17, 0.10, 0.06), (0.86, 0.71, 0.53)),
    "plume": ((0.23, 0.125, 0.065), (0.90, 0.79, 0.64)),
    "mouth": ((0.10, 0.075, 0.065), (0.30, 0.22, 0.18)),
    "eye": ((0.02, 0.018, 0.016), (0.95, 0.93, 0.88)),
    "iris": ((0.42, 0.22, 0.06), (0.86, 0.56, 0.18)),
}

# The texture of a tone runs from the dark color in its middle to the light one at its rim. These are the shares of the
# light color along that way, read from the compiled texture.
LIGHTNESS = (0.09, 0.13, 0.23, 0.37, 0.54, 0.70, 0.84, 0.94, 1.0)
RAMP = tuple(np.linspace(0.5, 1.0, 9))

# Trunk and tail without the thighs, upright slices: x, half-width, bottom, top. The last rows, from 354.5 on, are the
# outline of the neck and head and check it.
BODY = [
    (-828.7, 3, -5.2, 0.8), (-800, 5.5, -7.3, 4.7), (-750, 7, -7.8, 8.2), (-700, 8.5, -7.7, 11.3),
    (-650, 9.5, -7.6, 14.4), (-600, 10.5, -7.6, 17.4), (-550, 11.5, -8, 21), (-500, 13.5, -8.2, 24.5),
    (-450, 15.5, -8.2, 27.7), (-400, 18.8, -8.5, 30.5), (-350, 23.2, -9.7, 34.2), (-300, 28.3, -12, 38.3),
    (-250, 33.8, -15.5, 43), (-210, 37, -28.5, 45.5), (-190, 38, -54, 47), (-170, 39, -108, 48.5),
    (-150, 40, -124, 50), (-100, 46, -125.5, 53), (-50, 56, -128.5, 55.5), (0, 67, -131, 58.5),
    (50, 76.5, -132.5, 63.5), (100, 83.5, -132.5, 70.5), (150, 87.5, -129, 77.5), (200, 88, -119.5, 85.5),
    (250, 85, -105, 92), (280, 81, -95, 94.5), (300, 76, -87, 104), (325, 64, -69, 126),
    (345, 50, -45.5, 155.5), (354.5, 43.5, 1.5, 171.5), (379.5, 34.5, 45.5, 208), (409.5, 31.3, 116, 240),
    (439.5, 31.2, 171, 261.5), (469.5, 36.2, 190.9, 268.5),
]  # fmt: skip
# Slices that turn from upright in the chest to square across the neck: x of the upper and of the lower point, both on
# the outline above, half-width, exponent.
NECK = [
    (257, 281, 83.5, 2.2), (264, 310, 80, 2.2), (271, 334, 74, 2.15), (280, 350, 66, 2.1), (294, 361, 56, 2.05),
    (310, 380, 47, 2), (323.5, 391.5, 41, 2), (337, 402, 36, 2), (351, 413, 33, 2), (368.5, 426, 31.5, 2),
    (391, 440, 31, 2), (418, 455, 31.2, 2), (446, 468, 33.5, 2.1), (470, 479, 37.5, 2.2),
]  # fmt: skip
# The head in its own frame: u forward from the jaw joint, v up, w out, turned 7 degrees nose-down.
JAW_JOINT, NOD = (474.0, 211.9), np.radians(7)
HEAD = [
    (16.4, 41.7, -17.8, 70.8), (31.4, 37.9, -21.6, 71.4), (46.4, 34.1, -23.9, 69.8), (61.4, 31.3, -24.7, 67.1),
    (76.4, 25.1, -24.4, 62.9), (91.4, 22.8, -23.7, 57.4), (106.4, 16.8, -20.7, 52), (121.4, 15.2, -21.7, 47.4),
    (136.4, 14.2, -22, 42.5), (151.4, 13.7, -20.9, 38.8), (161.4, 11.7, -18.8, 37.1), (171.4, 11.5, -15.8, 37.1),
    (181.4, 10.8, -15, 36), (191.4, 10.4, -13.2, 33.3), (196.4, 9.9, -11.9, 31.3), (201.4, 9.2, -9, 30.1),
    (205.4, 8, -5, 27.5), (208.4, 5.8, -3, 22.5), (210.4, 4.1, 0, 17.5),
]  # fmt: skip
LIPS = [
    (68, 0.5), (78, -1.1), (90, -1.2), (104, -3), (120, -4.2), (136, -4.7), (152, -5.1), (168, -3.4), (184, 0),
    (196, -0.6), (205, -2.1), (209, -4.9),
]  # fmt: skip
# Limb slices: share of the bone, depth, width, forward and outward of the line between the joints. The rows above the
# hip only close the thigh inside the trunk.
THIGH = [
    (-0.33, 24, 20, -14, 20), (-0.31, 46, 40, -14, 20), (-0.26, 72, 58, -12, 21), (-0.16, 104, 70, -7, 22),
    (0, 134, 78, 0, 22), (0.2, 126, 84, 0, 17.5), (0.4, 115, 80, 0, 12.5), (0.6, 99, 70, 0, 8), (0.8, 81, 59, 0, 3),
]  # fmt: skip
SHANK = [
    (0.12, 70, 51, -11, 0), (0.2, 69, 51, -12, 0), (0.3, 62, 47, -10, 0), (0.4, 52, 41, -7, 0), (0.5, 42, 35, -4, 0),
    (0.6, 33, 31, -2, 0), (0.7, 27, 30, 0, 0), (0.8, 24, 30, 0, 0), (0.9, 25, 35, 0, 0), (0.98, 29, 40, 0, 0),
]  # fmt: skip
METATARSUS = [
    (0.1, 29, 38, -2, 0), (0.3, 25, 32, -2, 0), (0.5, 23, 30, -2, 0), (0.7, 22, 32, -2, 0), (0.9, 24, 38, -2, 0),
    (1.0, 26, 42, -2, 0),
]  # fmt: skip
UPPER_ARM = [
    (-0.2, 14, 8, 0, 0), (-0.17, 30, 20, 0, 0), (-0.1, 46, 30, 0, 0), (0, 52, 34, 0, 0), (0.25, 46, 32, 0, 0),
    (0.5, 38, 28, 0, 0), (0.75, 31, 25, 0, 0), (1, 29, 24, 0, 0), (1.08, 22, 18, 0, 0), (1.12, 10, 8, 0, 0),
]  # fmt: skip
FOREARM = [
    (-0.12, 14, 12, 0, 0), (0, 32, 24, 0, 0), (0.25, 33, 24, 0, 0), (0.5, 28, 21, 0, 0), (0.75, 25, 18, 0, 0),
    (1, 24, 18, 0, 0), (1.08, 19, 14, 0, 0), (1.12, 9, 7, 0, 0),
]  # fmt: skip
# Details of the head: height over the plain slices, radius, line in u, v, w.
RELIEF = [
    (3.5, 7, [(100, 48, 17), (82, 57, 24), (64, 62, 27), (46, 64, 28), (30, 62, 30)]),
    (1.5, 6, [(86, 57, 24), (80, 58, 26)]),
    (-1.8, 12, [(112, 25, 15), (92, 28, 20)]),
    (-1.0, 8, [(190, 25, 11), (172, 25, 12)]),
    (1.5, 15, [(10, 10, 40), (24, 20, 39)]),
    (-1.0, 8, [(30, 50, 35), (20, 54, 36)]),
]
# Standing toes: distance from the first joint, lower and upper height over the floor, half-width. The pads under the
# joints lie on the floor, the creases between them 2 to 3 mm above it.
TOE_III = [
    (0, 0, 28.9, 10.5), (12, 0.6, 26.5, 10.2), (24, 2.6, 23, 9.2), (36, 0.4, 20.8, 9.6), (44.6, 0, 19.7, 9.5),
    (52, 0.4, 18.6, 9.1), (58.5, 2.4, 17.6, 8.2), (65, 0.3, 17.6, 8.9), (71.2, 0, 17.5, 9), (77, 0.4, 16.6, 8.5),
    (83, 2.2, 15, 7.2), (90, 0.3, 15, 6.9), (96.4, 0, 14.8, 6.5), (102, 0.6, 13.5, 5.6), (107, 3, 11.5, 3.6),
]  # fmt: skip
TOE_IV = [
    (0, 0, 34.5, 9.5), (10, 0.4, 29, 9), (16, 2.4, 25, 8.2), (23, 0.4, 21.5, 8.1), (29.3, 0, 20, 8),
    (36, 0.5, 18.8, 7.7), (41, 2.3, 17.9, 7.1), (46.5, 0.4, 17.4, 7.4), (51.9, 0, 17, 7.5), (57, 0.5, 16.4, 7.2),
    (61, 2.2, 15.9, 6.6), (65, 0.4, 15.8, 6.9), (69, 0, 15.8, 7), (74, 0.5, 15.2, 6.6), (79, 2.1, 14.5, 5.9),
    (83.5, 0.3, 14.3, 6), (87.4, 0, 14.2, 6), (92, 0.5, 13, 5.2), (97, 2.8, 11, 3.4),
]  # fmt: skip
# The pad under the bases of toes III and IV, by its distance ahead of the hips.
BALL_PAD = [
    (33, 7, 15, 7), (35.5, 3, 20, 12), (39, 0.6, 25, 15.4), (44, 0, 28, 17), (51, 0, 29, 17), (57, 0.5, 27, 15.5),
    (62, 3, 22, 12), (65, 7, 16, 7),
]  # fmt: skip
# Wing quills: length, width, ratio of the rear to the front vane, base and tip of the folded wing (x, z). P1 and S1
# stand at the wrist.
PRIMARIES = [
    (232, 28, 1.2, 240, -124.7, 10.2, -157), (248, 28, 1.2, 230.6, -133.1, -13.6, -176.2),
    (262, 28, 1.3, 221.3, -141.5, -35, -196), (273, 27, 1.4, 211.9, -149.9, -53, -216),
    (282, 27, 1.5, 202.6, -158.3, -68.4, -236), (285, 26, 1.6, 193.3, -166.7, -77.8, -254.8),
    (283, 25, 1.7, 184, -175.1, -81.9, -271.9), (276, 23, 1.8, 174.6, -183.5, -81.3, -286.9),
    (263, 21, 1.9, 165.3, -191.9, -74.9, -298.8), (245, 18, 2, 156, -200.3, -64.2, -307.7),
]  # fmt: skip
SECONDARIES = [
    (230, 27, 1.2, 243.8, -113.3, 17.3, -153.3), (229, 26, 1.2, 240.5, -110.8, 14.4, -146.6),
    (228, 25, 1.2, 237.3, -108.3, 11.5, -140), (227, 24, 1.2, 234.1, -105.7, 8.8, -133.4),
    (226, 24, 1.2, 230.8, -103.2, 6.5, -130.8), (225, 24, 1.2, 227.6, -100.7, 3.8, -124.2),
    (224, 24, 1.2, 224.4, -98.1, 1.2, -117.7), (224, 24, 1.2, 221.1, -95.6, -2.3, -111.3),
    (222, 24, 1.2, 217.9, -93.1, -3.8, -104.7), (220, 24, 1.2, 214.7, -90.6, -5.2, -98.3),
    (218, 23, 1.1, 211.4, -88, -6.4, -95.7), (216, 23, 1.1, 208.2, -85.5, -7.8, -89.3),
    (213, 23, 1.1, 204.9, -83, -8.1, -83), (208, 22, 1.1, 201.7, -80.5, -6.3, -76.9),
    (201, 22, 1.1, 198.5, -77.9, -2.4, -70.9), (194, 21, 1.1, 195.2, -75.4, 1.5, -65.3),
    (185, 20, 1.1, 192, -72.9, 7.3, -63.2), (174, 19, 1.1, 188.8, -70.3, 15.2, -58.2),
    (160, 18, 1.1, 185.5, -67.8, 26.1, -53.9), (143, 17, 1.1, 182.3, -65.3, 40.1, -50.4),
]  # fmt: skip
# Bars of the feathers: share of the length and tone.
PRIMARY_BANDS = (
    [0, 0.535, 0.55, 0.595, 0.61, 0.685, 0.70, 0.745, 0.76, 0.855, 0.87, 1],
    [0.6, 0.62, 0.12, 0.12, 0.6, 0.6, 0.1, 0.1, 0.62, 0.62, 0.05, 0.0],
)
SECONDARY_BANDS = ([0, 0.68, 0.695, 0.745, 0.76, 0.87, 0.885, 1], [0.6, 0.62, 0.12, 0.12, 0.62, 0.62, 0.06, 0.02])
TAIL_BANDS = ([0, 0.42, 0.70, 0.725, 0.80, 0.825, 0.85, 1], [0.55, 0.6, 0.6, 0.14, 0.14, 0.55, 0.12, 0.04])
COVERT_BANDS = ([0, 0.5, 0.80, 0.84, 1], [0.42, 0.52, 0.60, 0.16, 0.10])
# The coat of head, neck, trunk and tail at distances ahead of the hips: its height over the skin and the distance
# between two rows of feathers, each below, at the side and on top.
COAT = [
    (592, 1, 1, 1, 6, 6, 6), (556, 2, 1.5, 2, 6, 6, 7), (520, 2, 2.5, 2.5, 7, 7, 9), (495, 2, 3, 3, 8, 8, 11),
    (470, 4, 5, 6, 11, 11, 15), (450, 5, 7, 9, 12, 14, 18), (400, 7, 10, 13, 13, 18, 20), (345, 7, 10, 13, 13, 18, 21),
    (300, 6, 11, 14, 14, 20, 23), (200, 8, 12, 14, 16, 22, 24), (115, 8, 10, 17, 16, 22, 28),
    (0, 8, 12, 18, 16, 24, 30), (-60, 9, 12, 17, 16, 23, 28), (-115, 12, 11, 11, 16, 19, 20),
    (-165, 12, 8, 9, 16, 17, 18), (-215, 4, 3, 5, 12, 13, 14), (-400, 3, 2, 4, 12, 12, 12),
    (-829, 1.5, 1, 1.5, 10, 10, 10),
]  # fmt: skip
# The same down the leg by the height over the hips: height of the coat outside and inside, distance between rows.
LEG_COAT = [
    (0, 13, 8, 24), (-110, 12, 8, 21), (-135, 8, 7, 18), (-190, 7, 7, 17), (-225, 5, 5, 13), (-280, 3, 3, 10),
    (-310, 2, 2, 8), (-332, 1, 1, 8),
]  # fmt: skip
# Tail feathers, 25 on each side: place of the base, length, width, angle to the tail.
TAIL_QUILLS = [
    (-109.3, 84, 22, 40), (-139.3, 88, 21.7, 34), (-169.3, 92, 19.4, 30), (-199.3, 96, 17.6, 27),
    (-229.3, 100, 16.8, 25), (-259.3, 104, 15.2, 23), (-289.3, 108, 14.5, 22), (-319.3, 113, 14.3, 21),
    (-349.3, 117, 15.1, 20), (-379.3, 121, 15.1, 20), (-409.3, 124, 15.1, 20), (-439.3, 129, 15.1, 20),
    (-469.3, 133, 15.1, 19), (-499.3, 137, 16, 19), (-529.3, 141, 16, 19), (-559.3, 146, 16, 19),
    (-589.3, 150, 16, 19), (-619.3, 155, 16.8, 19), (-649.3, 159, 16.8, 19), (-679.3, 163, 16.8, 19),
    (-709.3, 167, 16.8, 16), (-739.3, 171, 16.8, 13), (-769.3, 176, 17.6, 10), (-799.3, 181, 17.6, 7),
    (-829.3, 185, 17.6, 4),
]  # fmt: skip
# Dark bars across the tail, 14 mm wide.
TAIL_BARS = -285 - 85.0 * np.arange(7)
# Radius of the eyeball.
BALL = 16.5
HEAD_COLUMNS = 40
MIRROR = np.array([1, -1, 1])
BOTH = (1, -1)


def head_frame(u, v, w=0.0):
    """Points of the head's own frame in the frame of the hips."""
    u, v, w = np.broadcast_arrays(np.asarray(u, float), v, w)
    x = JAW_JOINT[0] + u * np.cos(NOD) + v * np.sin(NOD)
    return np.stack([x, w, JAW_JOINT[1] - u * np.sin(NOD) + v * np.cos(NOD)], axis=-1)


def limb(start, end, table):
    """Cross sections of a limb from the lines of its table, square to the bone in side view."""
    bone = end - start
    front = unit([-bone[2], 0, bone[0]])
    front = front * (np.sign(front[0]) if abs(bone[2]) > abs(bone[0]) else np.sign(front[2]))
    return [
        np.r_[start + share * bone + forward * front + (0, outward, 0), front * depth / 2, 0, width / 2, 0, 2]
        for share, depth, width, forward, outward in table
    ]


def spine_rows():
    x, _, bottom, top = np.array(BODY).T
    low, high = PchipInterpolator(x, bottom), PchipInterpolator(x, top)
    rows = [section((x, a), (x, b), w, 2.2) for x, w, a, b in BODY if x <= 250]
    rows += [section((q, low(q)), (p, high(p)), w, n) for p, q, w, n in NECK]
    rows += [section(head_frame(u, a)[[0, 2]], head_frame(u, b)[[0, 2]], w, 2.4) for u, w, a, b in HEAD]
    return rows


def lattice(rows, columns, closed):
    """Faces of a grid of points that runs along rows of columns, round its columns if closed."""
    faces = []
    for j in range(rows - 1):
        for k in range(columns if closed else columns - 1):
            a, b = j * columns + k, j * columns + (k + 1) % columns
            faces += [(a, b, b + columns), (a, b + columns, a + columns)]
    return np.array(faces)


class Integument(SkinBuilder):
    def __init__(self, xml):
        super().__init__(xml)
        self.hips = (self.bind_positions["l_thigh"] + self.bind_positions["r_thigh"]) / 2
        self.joint = {bone: position - self.hips for bone, position in self.bind_positions.items()}
        self.spine = Loft(spine_rows())
        hip, knee, ankle = (self.joint[f"l_{bone}"] for bone in ("thigh", "tibia", "metatarsus"))
        toes = self.joint["l_toe_d3"]
        thigh, shank, foot = limb(hip, knee, THIGH), limb(knee, ankle, SHANK), limb(ankle, toes, METATARSUS)
        # One slice through the bent knee, from the kneecap to the fold behind it.
        fold = (thigh[-1][:3] - thigh[-1][3:6] + shank[0][:3] - shank[0][3:6]) / 2
        cap = knee + (35, 0, -3)
        self.leg = Loft([*thigh, np.r_[(cap + fold) / 2, (cap - fold) / 2, 0, 25.5, 0, 2], *shank, *foot])
        shoulder, elbow, wrist = (self.joint[f"l_{bone}"] for bone in ("arm", "forearm", "hand"))
        self.arm = Loft(limb(shoulder, elbow, UPPER_ARM))
        self.forearm = Loft(limb(elbow, wrist, FOREARM))
        # Where feathers of the flank lie on the upper edge of the folded wing.
        edge = [
            (276, 88, -58),
            (264, 93, -60),
            (240, 98, -63),
            (200, 101, -64),
            (160, 100, -65),
            (130, 97, -67),
            (112, 91, -70),
        ]
        self.shelf = Loft(strand(edge, [5, 11, 16, 16, 15, 11, 4], [10, 20, 26, 27, 26, 19, 8], exponent=2.4))
        shaft, shin, sole = unit(knee - hip), unit(ankle - knee), unit(toes - ankle)
        # The eye looks 65 degrees off straight ahead and 5 degrees up, its front corner turned down by 8.
        self.eye = head_frame(52.7, 36.7, 16.5)
        aside, lift, roll = np.radians([65, 5, -8])
        ahead = np.array([np.cos(aside) * np.cos(lift), np.sin(aside) * np.cos(lift), np.sin(lift)])
        front = unit(np.array([1, 0, 0]) - ahead[0] * ahead)
        up = np.cross(front, ahead) * np.sign(np.cross(front, ahead)[2])
        self.gaze = (ahead, np.cos(roll) * front + np.sin(roll) * up, np.cos(roll) * up - np.sin(roll) * front)
        self.bends = ((knee, unit(shaft + shin), 28), (ankle, unit(shin + sole), 15))

    def add_point(self, surface, position, weights, shade=0.5):
        """A shade of 0 is the dark color of the material and 1 the light one."""
        super().add_point(surface, position, weights, np.interp(shade, LIGHTNESS, RAMP))
        surface.texcoords[-1] = (0.5, surface.texcoords[-1][1])

    def mesh(self, region, material, points, faces, weights, tones, sides=(1,)):
        """Add triangles bound to bones, for a pair of parts the left one and its mirror image."""
        weights = weights(points) if callable(weights) else weights
        weights = {weights: np.ones(len(points))} if isinstance(weights, str) else weights
        tones = np.broadcast_to(tones(points) if callable(tones) else tones, len(points))
        surface = self.surface(region, material)
        for side in sides:
            first = len(surface.vertices)
            names = {
                bone: bone if side > 0 else {"l_": "r_", "r_": "l_"}.get(bone[:2], bone[:2]) + bone[2:]
                for bone in weights
            }
            for i, point in enumerate(points * (1, side, 1)):
                self.add_point(surface, point + self.hips, {names[b]: w[i] for b, w in weights.items()}, tones[i])
            surface.faces.extend(tuple(f) for f in (np.asarray(faces)[:, ::side] + first).tolist())

    def shell(self, region, material, loft, stations, weights, tones, spokes=16, caps=(True, True), sides=(1,)):
        """A plain tube along a loft, closed at the ends that no other surface covers."""
        ring = loft.points(stations, np.arange(spokes) * 2 * np.pi / spokes)
        points, faces = ring.reshape(-1, 3), lattice(len(stations), spokes, True)
        for end, capped in zip((0, -1), caps, strict=True):
            if capped:
                start = 0 if end == 0 else (len(stations) - 1) * spokes
                around = np.arange(spokes)
                fan = np.stack([start + around, np.full(spokes, len(points)), start + (around + 1) % spokes], axis=1)
                faces = np.concatenate([faces, fan if end == 0 else fan[:, ::-1]])
                points = np.vstack([points, ring[end].mean(axis=0)])
        self.mesh(region, material, points, faces, weights, tones, sides)

    # --- binding -------------------------------------------------------------------------------------------------

    def spine_weights(self, points):
        """Grade the skin across each joint from the tail to the head."""
        ahead = [np.ones(len(points))]
        bones = ["tail_5", "tail_4", "tail_3", "tail_2", "tail_1", "pelvis", "neck", "skull"]
        # Each joint, the rise of the axis there in degrees, and half the length of the graded zone.
        for joint, tilt, half in (
            ("tail_5", 0, 23),
            ("tail_4", 0, 29),
            ("tail_3", 0, 28),
            ("tail_2", 0, 31),
            ("tail_1", 0, 46),
            ("neck", 45, 42),
            ("skull", 5, 18),
        ):
            line = np.array([np.cos(np.radians(tilt)), 0, np.sin(np.radians(tilt))])
            ahead.append(np.minimum(ahead[-1], ease((points - self.joint[joint]) @ line / (2 * half) + 0.5)))
        ahead.append(np.zeros(len(points)))
        return {bone: a - b for bone, a, b in zip(bones, ahead[:-1], ahead[1:], strict=True)}

    def leg_weights(self, points):
        below = [ease((points - joint) @ line / (2 * half) + 0.5) for joint, line, half in self.bends]
        return {"l_thigh": 1 - below[0], "l_tibia": below[0] * (1 - below[1]), "l_metatarsus": below[0] * below[1]}

    def leg_share(self, points):
        """How far a point of the hide follows the leg rather than the trunk. The hip blade stays with the trunk."""
        share = ease((self.spine.distance(points) - self.leg.distance(points)) / 96 + 0.5)
        return share * ease((30 - points[:, 2]) / 80)

    def leg_side(self, points):
        """Place between the inner (-1) and the outer (1) side of the leg."""
        rows = self.leg.row_at(self.leg.station(points))
        return np.sum((points - rows[:, :3]) * rows[:, 6:9], axis=1) / np.sum(rows[:, 6:9] ** 2, axis=1)

    def hide_weights(self, points):
        left = points * np.where(points[:, 1:2] < 0, MIRROR, 1)
        share = self.leg_share(left)
        weights = {bone: value * (1 - share) for bone, value in self.spine_weights(points).items()}
        for bone, value in self.leg_weights(left).items():
            weights[bone] = value * share * (points[:, 1] >= 0)
            weights["r" + bone[1:]] = value * share * (points[:, 1] < 0)
        return weights

    # --- hide ----------------------------------------------------------------------------------------------------

    def hide(self, points):
        """Distance from the skin of trunk, neck, thighs, knees and shoulders in one."""
        left = points * np.where(points[:, 1:2] < 0, MIRROR, 1)
        arm = join(self.arm.distance(left), self.forearm.distance(left), 14)
        return join(join(self.face(points), self.leg.distance(left), 40), arm, 24)

    def height(self, points):
        """Place between the lower (-1) and the upper (1) outline of trunk, neck and head."""
        rows = self.spine.row_at(self.spine.station(points))
        return np.sum((points - rows[:, :3]) * rows[:, 3:6], axis=1) / np.sum(rows[:, 3:6] ** 2, axis=1)

    def coat(self, points):
        """Tone of the plumage: dark on the back, pale on the belly and inside the legs, in between on the arms."""
        body = np.interp(self.height(points), [-1, -0.45, 0.05, 0.6, 1], [0.97, 0.90, 0.60, 0.42, 0.34])
        left = points * np.where(points[:, 1:2] < 0, MIRROR, 1)
        x = points[:, 0]
        # Breast and lower neck are a little darker than throat and belly.
        body -= 0.10 * ease((x - 215) / 60) * ease((430 - x) / 60) * ease((0.1 - self.height(points)) / 0.5)
        share = self.leg_share(left) * ease((-45 - points[:, 2]) / 60)
        leg = np.interp(self.leg_side(left), [-1, -0.3, 0.5, 1], [0.93, 0.85, 0.66, 0.60])
        body = body * (1 - share) + leg * share
        near = np.minimum(self.arm.distance(left), self.forearm.distance(left)) - self.spine.distance(points)
        body += (0.52 - body) * ease(0.2 - near / 20) * ease((left[:, 1] - 64) / 28) * ease((290 - x) / 30)
        body += (0.50 - body) * ease(0.8 - self.shelf.distance(left) / 12)
        bar = 1 - ease((np.min(np.abs(x[:, None] - TAIL_BARS), axis=1) - 4) / 6)
        body *= 1 - 0.6 * bar * ease((self.height(points) + 0.7) / 0.7)
        head = ease((x - 450) / 45)
        return body * (1 - head) + self.head_tone(points) * head

    def add_hide(self):
        step = 10.0
        low, high = np.array([-220.0, -13.5 * step, -200.0]), np.array([470.0, 13.5 * step, 290.0])
        points, faces, holes = surface_net(self.hide, low, high, step)
        spokes = np.arange(18) * 2 * np.pi / 18
        tail = np.r_[-236, -254, (TAIL_BARS[:, None] + (10, 5, -5, -10, -42)).ravel(), -828.7]
        tail = self.spine.points(self.spine.station_at(0, tail), spokes[:16] * 18 / 16)
        shank = self.leg.points(self.leg.station_at(2, -np.r_[np.arange(216, 316, 9.0), 322, 332]), spokes)
        # The plumage ends below the ankle, a little wider than the scales under it.
        middle = shank.mean(axis=1, keepdims=True)
        arm = shank - middle
        reach = np.linalg.norm(arm, axis=2, keepdims=True)
        shank = middle + arm * (1 + np.interp(np.arange(-len(shank), 0), [-5, -1], [0, 1.0])[:, None, None] / reach)
        head, head_faces, head_tones = self.head_mesh()
        start = len(points)
        tone = np.r_[self.coat(points), head_tones]
        points = np.vstack([points, head])
        ring = np.arange(start, start + HEAD_COLUMNS)
        faces = np.concatenate(
            [faces, bridge(points, self.rim_near(points, holes, ring), ring, (1, 0, 0)), head_faces + start]
        )
        for tube, axis, way in ((tail, (1, 0, 0), -1), (shank, (0, 0, 1), 1), (shank * MIRROR, (0, 0, 1), -1)):
            start, (count, columns) = len(points), tube.shape[:2]
            tube = tube.reshape(-1, 3)
            points, tone = np.vstack([points, tube]), np.r_[tone, self.coat(tube)]
            ring = np.arange(start, start + columns)
            grid = lattice(count, columns, True)[:, ::way] + start
            faces = np.concatenate([faces, bridge(points, self.rim_near(points, holes, ring), ring, axis), grid])
            if axis[0]:
                last = start + (count - 1) * columns + np.arange(columns)
                faces = np.concatenate(
                    [faces, np.stack([np.roll(last, -1), last, np.full(columns, len(points))], axis=1)]
                )
                points, tone = (
                    np.vstack([points, points[last].mean(axis=0) - (3.5, 0, 0)]),
                    np.r_[tone, tone[last].mean()],
                )
        self.mesh("hide", "mantle", points, faces, self.hide_weights, tone)
        normals = mesh_normals(points, faces)
        self.finished = Samples(points, normals)
        # The outside of the plumage is the hide moved outward by the height of the coat.
        self.depth, self.apart = self.plumage(points)
        raised = points + self.depth[:, None] * normals
        self.coated, self.corners = Samples(raised, mesh_normals(raised, faces)), raised[faces]

    @staticmethod
    def rim_near(points, holes, ring):
        return min(holes, key=lambda rim: np.linalg.norm(points[rim].mean(axis=0) - points[ring].mean(axis=0)))

    # --- head ----------------------------------------------------------------------------------------------------

    def relief(self, points):
        """Height of the head's details over its plain cross sections."""
        flat = np.abs(points - (JAW_JOINT[0], 0, JAW_JOINT[1]))[:, 1]
        x, z = points[:, 0] - JAW_JOINT[0], points[:, 2] - JAW_JOINT[1]
        place = np.stack([x * np.cos(NOD) - z * np.sin(NOD), x * np.sin(NOD) + z * np.cos(NOD), flat], axis=1)
        height = np.zeros(len(points))
        for amount, radius, line in RELIEF:
            line = np.array(line, float)
            gap = np.full(len(points), np.inf)
            for a, b in zip(line[:-1], line[1:], strict=True):
                share = np.clip((place - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)[:, None]
                gap = np.minimum(gap, np.linalg.norm(place - a - share * (b - a), axis=1))
            height += amount * np.exp(-((gap / radius) ** 2))
        return height

    def face(self, points):
        """Distance from the skin of the head."""
        return self.spine.distance(points) - self.relief(points)

    def onto(self, points, direction, distance):
        """Slide points along a direction until they lie on a surface."""
        points = np.array(points, float)
        for _ in range(6):
            points -= (distance(points) / np.maximum(slope(distance, points) @ direction, 0.2))[:, None] * direction
        return points

    def head_tone(self, points):
        x, z = points[:, 0] - JAW_JOINT[0], points[:, 2] - JAW_JOINT[1]
        u, v = x * np.cos(NOD) - z * np.sin(NOD), x * np.sin(NOD) + z * np.cos(NOD)
        up = self.height(points)
        tone = np.interp(up, [-1, -0.5, -0.1, 0.35, 0.75, 1], [0.95, 0.93, 0.82, 0.42, 0.26, 0.22])
        snout = np.interp(up, [-1, -0.6, -0.2, 0.4, 0.8, 1], [0.66, 0.58, 0.48, 0.36, 0.22, 0.18])
        bare = ease((u - 86) / 40)
        tone = tone * (1 - bare) + snout * bare
        # The band through the eye runs from behind the nostril to 40 mm behind the eye.
        middle = np.interp(u, [10, 52, 90, 170], [31, 37, 31, 23])
        width = np.interp(u, [-5, 14, 45, 70, 110, 150, 182], [2, 6, 9, 9, 6, 4, 2])
        strength = ease((u + 4) / 30) * ease((186 - u) / 50)
        band = strength * np.exp(-(np.abs((v - middle) / width) ** 2.2)) * ease((np.abs(points[:, 1]) - 2) / 5)
        return tone * (1 - band)

    def head_mesh(self):
        """The head from the neck to the tip of the snout, its lids round two holes for the eyes, and its tones."""
        u = np.r_[
            9,
            16,
            22,
            28,
            33.5,
            39,
            44,
            49,
            54,
            59,
            64,
            69,
            74,
            79,
            84.5,
            91,
            98,
            106,
            114,
            122,
            130,
            139,
            148,
            157,
            165,
            172,
            178,
            184,
            190,
            195,
            199,
            202.5,
            205.5,
            208,
            210.4,
        ]
        stations = np.interp(u, [0.0, *(row[0] for row in HEAD)], self.spine.stations[-len(HEAD) - 1 :])
        rows = self.spine.row_at(stations)
        # Twenty-one points on each side from the chin to the crown. The seventh lies in the line of the closed lips.
        middle = rows[:, 2] - JAW_JOINT[1]
        along = rows[:, 0] - JAW_JOINT[0]
        at_u, at_v = along * np.cos(NOD) - middle * np.sin(NOD), along * np.sin(NOD) + middle * np.cos(NOD)
        half = np.linalg.norm(rows[:, 3:6], axis=1)
        lips = np.interp(at_u, *np.array(LIPS).T, left=0.5)
        turns = []
        for shift in (-2.4, 0, 2.4):
            share = np.clip((lips + shift - at_v) / half, -0.95 + 0.01 * shift, 0.95)
            turns.append(np.arcsin(np.sign(share) * np.abs(share) ** (rows[:, 9] / 2)))
        quarter = np.full(len(rows), np.pi / 2)
        rise = np.hstack(
            [np.linspace(-quarter, turns[0], 6).T, turns[1][:, None], np.linspace(turns[2], quarter, 14).T]
        )
        angles = np.hstack([rise, np.pi - rise[:, -2:0:-1]])
        columns = angles.shape[1]
        points = settle(self.face, self.spine.points(stations, angles).reshape(-1, 3), 3)
        normal = unit(slope(self.face, points))
        column = np.tile(np.arange(columns), len(stations))
        length = np.repeat(at_u, columns)
        tones = self.coat(points)
        # The lips meet in a groove from the corner of the mouth to the front of the snout.
        groove = ease((length - 62) / 12) * ease((206 - length) / 5)
        points -= normal * (1.7 * groove * np.isin(column, (6, columns - 6)))[:, None]
        points += normal * (0.35 * groove * np.isin(column, (5, 7, columns - 7, columns - 5)))[:, None]
        tones -= 0.3 * groove * np.isin(column, (6, columns - 6))
        tip = (len(stations) - 1) * columns + np.arange(columns)
        faces = np.concatenate(
            [
                lattice(len(stations), columns, True),
                np.stack([tip, np.roll(tip, -1), np.full(columns, len(points))], axis=1),
            ]
        )
        points = np.vstack([points, points[tip].mean(axis=0) + (1.2, 0, 0)])
        tones = np.r_[tones, tones[tip].mean()]
        for side in BOTH:
            points, faces, tones = self.lids(points, faces, tones, side)
        return points, faces, np.clip(tones, 0, 1)

    def lids(self, points, faces, tones, side):
        """Cut a hole for an eye and lead the skin from its edge over the rounded lids onto the eyeball."""
        mirror = np.array([1, side, 1])
        ahead, front, up = (axis * mirror for axis in self.gaze)
        eye = self.eye * mirror
        offset = points - eye
        level = np.stack([offset @ front / 17.8, offset @ up / 15.4], axis=1)
        reach = np.where(offset @ ahead > 0, np.hypot(*level.T), np.inf)
        faces = faces[~(reach < 1)[faces].any(axis=1)]
        hole = min(rims(faces), key=lambda rim: np.linalg.norm(points[rim].mean(axis=0) - eye - 14 * ahead))
        # Its edge becomes an even oval, and the net around it follows.
        turn = np.unwrap(np.arctan2(level[hole, 1], level[hole, 0]))
        even = np.linspace(turn[0], turn[0] + np.sign(turn[-1] - turn[0]) * 2 * np.pi, len(hole), endpoint=False)
        turn = 0.25 * turn + 0.75 * (even + np.mean(turn - even))
        oval = 17.8 * np.cos(turn)[:, None] * front + 15.4 * np.sin(turn)[:, None] * up
        points[hole] = self.onto(eye + oval + 14 * ahead, ahead, self.face)
        loose = np.setdiff1d(np.flatnonzero((reach > 1) & (reach < 1.8)), hole)
        pairs = np.concatenate([faces[:, [k, (k + 1) % 3]] for k in range(3)])
        pairs = np.unique(np.concatenate([pairs, pairs[:, ::-1]]), axis=0)
        pairs = pairs[np.isin(pairs[:, 0], loose)]
        for _ in range(6):
            middle = np.zeros_like(points)
            np.add.at(middle, pairs[:, 0], points[pairs[:, 1]])
            ties = np.bincount(pairs[:, 0], minlength=len(points))
            points[loose] = settle(self.face, middle[loose] / ties[loose][:, None], 1)
        tones[loose] = self.coat(points[loose])
        tones[hole] = 0.6 * self.coat(points[hole])
        turns = np.arange(24) * 2 * np.pi / 24
        circle = np.cos(turns)[:, None] * front + np.sin(turns)[:, None] * up
        half = np.hypot(12.5 * np.cos(turns), np.where(np.sin(turns) > 0, 9.0, 10.3) * np.sin(turns))
        rows = []
        for out, height, blend in ((3.4, 0.7, 0.85), (1.7, 1.5, 0.5), (0.3, 1.3, 0.0), (-0.6, -0.5, 0.0)):
            reach = np.minimum(half + out, BALL - 0.5)
            flat = eye + (half + out)[:, None] * circle
            on_ball = flat + np.sqrt(BALL**2 - reach**2)[:, None] * ahead
            on_face = self.onto(flat + 14 * ahead, ahead, self.face)
            rows.append(on_ball * (1 - blend) + on_face * blend + height * ahead)
        first = len(points)
        points = np.vstack([points, *rows])
        ring = lattice(4, 24, True)[:, ::-side] + first
        faces = np.concatenate([faces, bridge(points, hole, np.arange(first, first + 24), ahead), ring])
        tones = np.r_[tones, np.repeat([0.10, 0.03, 0.0, 0.0], 24)]
        kept = np.unique(faces)
        number = np.zeros(len(points), int)
        number[kept] = np.arange(len(kept))
        return points[kept], number[faces], tones[kept]

    def add_eye(self):
        ahead, front, up = self.gaze
        turns = np.arange(24) * 2 * np.pi / 24
        circle = np.cos(turns)[:, None] * front + np.sin(turns)[:, None] * up
        for material, rows in (
            ("eye", [(0, 0.0), (15.8, 0.0)]),
            ("iris", [(15.8, 0.75), (23, 0.95), (38, 0.7), (52, 0.12)]),
            ("eye", [(52, 0.0), (66, 0.02)]),
        ):
            polar = np.radians([row[0] for row in rows])[:, None, None]
            points = self.eye + BALL * (np.cos(polar) * ahead + np.sin(polar) * circle)
            shades = np.repeat([row[1] for row in rows], 24)
            self.mesh("eyeball", material, points.reshape(-1, 3), lattice(len(rows), 24, True), "skull", shades, BOTH)
        # A small reflection keeps the eye bright from every side.
        spot = unit(ahead + 0.30 * front + 0.42 * up)
        aside = unit(np.cross(spot, up))
        ring = np.cos(turns[::3])[:, None] * aside + np.sin(turns[::3])[:, None] * np.cross(aside, spot)
        points = np.vstack([self.eye + (BALL + 0.35) * spot, self.eye + (BALL + 0.15) * spot + 1.5 * ring])
        fan = np.stack([np.zeros(8, int), 1 + (np.arange(8) + 1) % 8, 1 + np.arange(8)], axis=1)
        self.mesh("glint", "eye", points, fan, "skull", 1.0, BOTH)

    def add_nostril(self):
        turns = np.arange(12) * 2 * np.pi / 12
        rows = []
        for size, lift in ((0.0, 0.2), (0.8, 0.35), (1.05, 1.0), (1.5, 0.55), (2.1, -0.4)):
            flat = head_frame(
                188.4 + size * 4.5 * np.cos(turns), 25.0 + size * 2.4 * np.sin(turns) - 0.8 * np.cos(turns) * size, 10.0
            )
            place = self.onto(flat, np.array([0.0, 1.0, 0.0]), self.face)
            rows.append(place + lift * unit(slope(self.face, place)))
        grid = lattice(3, 12, True)
        self.mesh("nostril", "mouth", np.vstack(rows[:3]), grid, "skull", np.repeat([0.0, 0.05, 0.5], 12), BOTH)
        self.mesh("nostril", "mantle", np.vstack(rows[2:]), grid, "skull", np.repeat([0.12, 0.2, 0.26], 12), BOTH)

    # --- limbs ---------------------------------------------------------------------------------------------------

    def claw(self, region, root, chord, bulge, curve, arc, height, width, bone, rim, sides=BOTH):
        """Horn along an arc: from the upper edge of its root toward ``chord``, bulging toward ``bulge``.

        ``rim`` names the skin that closes round the root.
        """
        chord = unit(chord)
        bulge = unit(np.array(bulge, float) - np.dot(bulge, chord) * chord)
        half = np.radians(arc) / 2
        radius = curve / (2 * half)

        def slices(share, spare=0.0):
            turn = (2 * share - 1) * half
            crest = radius * (
                (np.sin(turn) + np.sin(half))[:, None] * chord + (np.cos(turn) - np.cos(half))[:, None] * bulge
            )
            inward = -(np.sin(turn)[:, None] * chord + np.cos(turn)[:, None] * bulge)
            deep = np.maximum(height * (1 - np.clip(share, 0, 1) ** 1.25) ** 0.9, 1.2)
            wide = np.maximum(width * (1 - np.clip(share, 0, 1) ** 1.6) ** 0.9, 1.1)
            path = np.array(root) + crest + inward * deep[:, None] / 2
            return Loft(strand(path, wide / 2 + spare, deep / 2 + spare, side=np.cross(chord, bulge)))

        horn = slices(np.array([0, 0.1, 0.24, 0.4, 0.56, 0.72, 0.86, 0.95, 1]))
        span = 2 * radius * np.sin(half)

        def tone(points):
            return np.interp((points - root) @ chord / span, [-0.1, 0.05, 0.35, 1], [0.8, 0.75, 0.35, 0.12])

        self.shell(region, "horn", horn, horn.stations, bone, tone, spokes=10, caps=(False, True), sides=sides)
        skin = slices(np.array([-0.07, -0.03, 0.04, 0.10, 0.13]), np.array([-0.32 * width, 0.9, 1.5, 1.1, 0.0]))
        self.shell(rim, "scale", skin, skin.stations, bone, 0.34, spokes=10, caps=(True, False), sides=sides)

    def toe(self, region, bone, joint, heading, table):
        """A toe on the ground. It comes down out of the foot and turns forward at its first joint.

        Rows of the table: distance from the first joint, lower and upper height over the floor, half-width.
        """
        along, low, high, half = np.array(table, float).T
        floor = -self.hips[2]
        ahead = np.array([np.cos(heading), np.sin(heading), 0])
        path = joint * (1, 1, 0) + along[:, None] * ahead + (0, 0, floor) + ((low + high) / 2)[:, None] * (0, 0, 1)
        foot, middle = self.joint["l_metatarsus"], self.joint["l_toe_d3"]
        rise = np.array([[0.34], [0.24], [0.12]])
        roots = middle + rise * (foot - middle) + (1 - 2.4 * rise) * (joint - middle) * (0, 1, 0)
        path = np.vstack([roots, joint * (1, 1, 0) + 1.5 * ahead + (0, 0, floor + 17), path[1:]])
        half, deep = np.r_[0.5 * half[0], 0.8 * half[0], half[0], half], np.r_[4.5, 7.5, 10, 13, (high - low)[1:] / 2]
        loft = Loft(strand(path, half, deep, exponent=2.4))
        joints = np.array([row[0] for row in table if row[1] == 0])

        def tone(points):
            place = (points - joint) @ ahead
            up = (points[:, 2] - floor) / np.interp(place, along, high)
            crease = np.exp(-((np.min(np.abs(place[:, None] - joints), axis=1) / 3.5) ** 2))
            return np.clip(0.30 + 0.34 * np.minimum(up, 1) - 0.20 * crease * (up > 0.5), 0.05, 1)

        self.shell(region, "scale", loft, loft.stations, bone, tone, spokes=12, sides=BOTH)

    def add_feet(self):
        floor = -self.hips[2]
        ground = np.array([0, 0, floor])
        ankle = self.joint["l_metatarsus"]
        two, three, four, sickle = (self.joint[f"l_toe_{name}"] for name in ("d2", "d3", "d4", "claw"))
        loft = self.leg
        start = loft.station_at(2, ankle[2] + 9)
        stations = np.r_[np.linspace(start, loft.stations[-6], 4)[:-1], np.linspace(loft.stations[-6], loft.length, 9)]

        def shin(points):
            front = np.sum((points - loft.row_at(loft.station(points))[:, :3]) * (0.95, 0, 0.3), axis=1) / 13
            return np.clip(0.40 + 0.16 * front, 0, 1)

        self.shell("metatarsal", "scale", loft, stations, self.leg_weights, shin, spokes=16, sides=BOTH)
        # The pad under the bases of toes III and IV.
        x, low, high, half = np.array(BALL_PAD, float).T
        path = np.stack([x, np.full(len(x), 66.0), floor + (low + high) / 2], axis=1)
        pad = Loft(strand(path, half, (high - low) / 2, exponent=2.5))
        self.shell("ball", "scale", pad, pad.stations, "l_metatarsus", self.footing, spokes=12, sides=BOTH)
        spread = np.radians(12)
        for region, joint, heading, reach, top, table in (
            ("3", three, 0.0, 97.5, 13.2, TOE_III),
            ("4", four, spread, 88.5, 12.8, TOE_IV),
        ):
            self.toe(f"digit_{region}", f"l_toe_d{region}", joint, heading, table)
            ahead = np.array([np.cos(heading), np.sin(heading), 0])
            root = joint * (1, 1, 0) + reach * ahead + ground + (0, 0, top)
            self.claw(
                f"ungual_{region}",
                root,
                ahead - (0, 0, 0.30),
                (0, 0, 1),
                50,
                121,
                13,
                7.8,
                f"l_toe_d{region}",
                f"digit_{region}",
            )
        # Toe II: its first bone runs level to a fold, its second stands up behind it and carries the sickle claw.
        fold = two + (26.2, -2.5, -7.4)
        path = [
            two + (-9, 1, 25),
            two + (-5, 0.5, 13),
            two + (2, 0, 1),
            two + (14, -1.3, -4),
            fold,
            fold + (7, -0.6, -1),
        ]
        first = Loft(strand(path, [5, 7.5, 8.8, 8, 8, 5], [5, 8, 9.5, 8.4, 8.6, 5], exponent=2.2))
        self.shell(
            "digit_II",
            "scale",
            first,
            np.linspace(0, first.length, 12),
            "l_toe_d2",
            self.footing,
            spokes=12,
            sides=BOTH,
        )
        upward = sickle - fold
        path = [fold - 0.25 * upward, fold, fold + 0.35 * upward, fold + 0.7 * upward, sickle, sickle + 0.32 * upward]
        second = Loft(strand(path, [5, 7.6, 7.2, 6.9, 7.3, 5], [5, 8, 8, 8.4, 9.6, 6], exponent=2.2))

        def bend(points):
            share = ease((points - sickle) @ unit(upward) / 14 + 0.5)
            return {"l_toe_d2": 1 - share, "l_toe_claw": share}

        self.shell(
            "digit_II", "scale", second, np.linspace(0, second.length, 9), bend, self.footing, spokes=12, sides=BOTH
        )
        self.claw(
            "ungual_II",
            sickle + (-5.5, 0.4, 11.5),
            (0.955, -0.08, -0.27),
            (0, 0, 1),
            98,
            137,
            21.5,
            9.9,
            "l_toe_claw",
            "digit_II",
        )
        # Toe I is short and hangs on the inner side of the foot.
        path = (
            np.array(
                [(33, 51, 62), (35.5, 42.5, 55), (37.6, 38.6, 48), (40.3, 37.4, 40), (43.2, 36.6, 31.5), (45, 36.2, 26)]
            )
            + ground
        )
        hallux = Loft(strand(path, [3, 5.2, 5.2, 4.8, 4.8, 3.2], [3, 5.6, 5.8, 5.2, 5.4, 3.6]))
        self.shell(
            "hallux",
            "scale",
            hallux,
            np.linspace(0, hallux.length, 9),
            "l_metatarsus",
            self.footing,
            spokes=10,
            sides=BOTH,
        )
        root = np.array([48.0, 36.6, 33.5]) + ground
        self.claw("hallux_claw", root, (0.17, -0.17, -0.97), (1, -0.2, 0.2), 33, 121, 9.2, 5, "l_metatarsus", "hallux")

    def footing(self, points):
        """Tone of pad and raised toes: darker below."""
        return np.interp(points[:, 2] + self.hips[2], [4, 24, 60], [0.28, 0.50, 0.50])

    def add_hands(self):
        """Fingers II and III share one skin up to their last joints. Finger I is free."""
        wrist = self.joint["l_hand"]
        path = wrist + np.array(
            [
                (9, 0, 7),
                (1, 0, 1),
                (-9, 0.8, -8.5),
                (-24, 2.2, -21.5),
                (-42, 3.6, -36.5),
                (-62, 5, -53),
                (-80, 6, -69),
                (-97, 6.4, -86),
                (-107, 6.2, -96),
            ]
        )
        loft = self.hand = Loft(
            strand(path, [5, 7.6, 8, 7.8, 7.4, 7, 6.8, 6.4, 5], [7, 13, 14.6, 14.4, 13.6, 12, 10.4, 9, 7])
        )

        def back(points):
            return np.clip(0.42 + 0.012 * (points - wrist - (-50, 4, -44)) @ (0.62, 0.3, -0.72), 0.2, 0.7)

        self.shell("hand", "scale", loft, np.linspace(0, loft.length, 13), "l_hand", back, spokes=12, sides=BOTH)
        thumb = wrist + np.array(
            [(-10, 0.5, -2), (-5, 0.8, -10), (-5, 1.2, -21), (-14, 2.2, -42), (-24, 3, -61), (-28, 3, -70)]
        )
        loft = Loft(strand(thumb, [4, 6, 6, 5.4, 5.8, 4.6], [5, 7.5, 7.6, 6.4, 7.6, 6]))
        self.shell("fingers", "scale", loft, np.linspace(0, loft.length, 11), "l_hand", back, spokes=10, sides=BOTH)
        dorsal = np.array([0.45, 0.8, -0.5])
        for joint, chord, curve, height, width in (
            ((-26.5, 3.0, -65), (-0.42, -0.36, -0.83), 57, 15, 7.5),
            ((-105, 6.0, -94), (-0.62, -0.34, -0.55), 66, 16, 8),
            ((-87, 3.0, -68), (-0.62, -0.42, -0.50), 46, 13, 6),
        ):
            root = wrist + joint + unit(dorsal) * height * 0.42
            self.claw("manual_claws", root, chord, dorsal, curve, 150, height, width, "l_hand", "fingers")

    # --- feathers ------------------------------------------------------------------------------------------------

    def plumage(self, points):
        """Height of the coat over the skin and distance between two rows of its feathers."""
        left = points * np.where(points[:, 1:2] < 0, MIRROR, 1)
        x, *columns = np.array(COAT, float)[::-1].T
        place, level = self.spine.row_at(self.spine.station(points))[:, 0], np.clip(self.height(points), -1, 1)
        columns = np.array([np.interp(place, x, column) for column in columns]).reshape(2, 3, -1)
        below, beside, above = columns.swapaxes(0, 1)
        trunk = beside + np.abs(level) * (np.where(level < 0, below, above) - beside)
        z, *columns = np.array(LEG_COAT, float)[::-1].T
        outer, inner, apart = (np.interp(left[:, 2], z, column) for column in columns)
        leg = np.stack([inner + ease(0.5 + self.leg_side(left) / 2) * (outer - inner), apart])
        height, apart = trunk + self.leg_share(left) * (leg - trunk)
        near = ease(1 - np.minimum(self.arm.distance(left), self.forearm.distance(left)) / 16)
        height += near * (np.minimum(height, 1.5) - height)
        # The folded wing leaves this much room inside its quills.
        room = 100.0 - left[:, 1] + 0.6 * np.maximum(left[:, 2] + 45, 0)
        return np.minimum(height, np.maximum(room, 1.0)), apart

    def aside(self, points):
        """How far from the midline the plumage may lie. The folded wing covers the leg from 45 mm below the hip on. In the
        scripted walk each hip rolls by up to 4.2 degrees, and with this room the leg's feathers stay inside the wing."""
        share = self.leg_share(points * np.where(points[:, 1:2] < 0, MIRROR, 1))
        room = np.interp(-points[:, 2], [50, 70, 130, 170, 310], [98, 96.4, 91.9, 89.7, 85.8])
        free = np.maximum(ease((points[:, 2] + 50) / 40), 1 - ease((share - 0.2) / 0.3))
        return room + (115 - 15 * ease((share - 0.35) / 0.15) - room) * free

    def trunk_coat(self, points):
        """Distance from the outside of the plumage of the trunk. It lies over the upper edge of the folded wing."""
        coat = join(self.coated.distance(points), self.shelf.distance(points), 18)
        return np.maximum(coat, np.abs(points[:, 1]) - self.aside(points))

    def leg_coat(self, points):
        """Distance from the outside of the plumage of the legs."""
        return np.maximum(self.coated.distance(points), np.abs(points[:, 1]) - self.aside(points))

    def lie(self, points):
        """The way the feathers of the left half point: to the tail and down the flanks, down and back on the leg."""
        station, level = self.spine.station(points), self.height(points)
        rows = self.spine.row_at(station)
        droop = np.interp(
            rows[:, 0], [-200, -110, -60, 10, 60, 150, 250, 300, 400, 500], [0, 5, 12, 20, 28, 30, 25, 15, 10, 5]
        )
        droop = np.radians(droop) * np.sqrt(np.clip(1 - np.abs(level + 0.1), 0, 1))
        way = -np.cos(droop)[:, None] * unit(self.spine.row_at.derivative()(station)[:, :3])
        way -= np.sin(droop)[:, None] * unit(rows[:, 3:6])
        shank = unit(self.leg.row_at.derivative()(self.leg.station(points))[:, :3])
        thigh = np.array([-0.5, 0, -0.87])
        leg = thigh + ease((-110 - points[:, 2]) / 60)[:, None] * (shank - thigh)
        share = self.leg_share(points) * ease((-10 - points[:, 2]) / 80)
        return unit(way + share[:, None] * (leg - way))

    def bare(self, points):
        """Skin without feathers of the coat: snout, lips, the ring round the eye, the arm and the tip of the tail."""
        x, z = points[:, 0] - JAW_JOINT[0], points[:, 2] - JAW_JOINT[1]
        u, v = x * np.cos(NOD) - z * np.sin(NOD), x * np.sin(NOD) + z * np.cos(NOD)
        snout = u > np.where(np.abs(self.height(points)) < 0.5, 56, 96)
        lips = (u > 55) & (np.abs(v - np.interp(u, *np.array(LIPS).T)) < 7)
        ahead, front, up = self.gaze
        offset = points - self.eye
        lids = (offset @ ahead > 0) & (np.hypot(offset @ front / 24, offset @ up / 20) < 1)
        arm = np.minimum(self.arm.distance(points), self.forearm.distance(points))
        return snout | lips | lids | (arm < np.minimum(3, self.spine.distance(points))) | (points[:, 0] < -826)

    def spread(self, chance):
        """Places for feathers on the left half of the coat's outside, their directions, the distance of their rows, and
        which of them lie on the midline and have no mirror image.

        Places are drawn at random and kept if no other one is near. Near is 0.84 of the distance between two rows along
        a feather and 0.40 of it across. So the feathers cover the body without the regular rows of scales.
        """
        corners = self.corners[self.corners[:, :, 1].min(axis=1) >= -1]
        area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
        cuts = np.sort(chance.random((60000, 2)), axis=1)
        shares = np.diff(np.pad(cuts, ((0, 0), (1, 1)), constant_values=(0, 1)), axis=1)
        places = np.einsum("nk,nkd->nd", shares, corners[chance.choice(len(area), len(cuts), p=area / area.sum())])
        line = self.spine.points(np.linspace(0.5, self.spine.length, 3000), [np.pi / 2, -np.pi / 2]).reshape(-1, 3)
        places = np.vstack([settle(self.coated.distance, line) * (1, 0, 1), places])
        index, weight = self.coated.nearest(places)
        # Fewer and larger feathers than the tables give, by 15 % each way.
        apart = 1.15 * np.sum(weight * self.apart[index], axis=1)
        normal, ways = unit(slope(self.coated.distance, places)), self.lie(places)
        ways = unit(ways - np.sum(ways * normal, axis=1, keepdims=True) * normal)
        beside = np.cross(normal, ways)
        free = ~self.bare(places)
        free[len(line) :] &= places[len(line) :, 1] > 0.2 * apart[len(line) :]
        tree, chosen = cKDTree(places), []
        for i in np.r_[chance.permutation(len(line)), len(line) + chance.permutation(len(cuts))]:
            if free[i]:
                near = np.array(tree.query_ball_point(places[i], 0.84 * apart[i]))
                offset = (places[near] - places[i]) / apart[i]
                free[near[np.hypot(offset @ ways[i] / 0.84, offset @ beside[i] / 0.40) < 1]] = False
                chosen.append(i)
        return places[chosen], ways[chosen], apart[chosen], np.array(chosen) < len(line)

    def plumes(self, region, material, seeds, ways, sizes, streaks, tones=None, sides=BOTH, sheet=None, chance=None):
        """Body feathers that follow a surface. Their tips lie over the roots of the next ones.

        ``ways`` point from root to tip, ``sizes`` are lengths, widths and heights of the tips over the surface, and
        ``streaks`` how much darker the shaft and lighter the rim are than the rest. ``tones`` replaces the tone of the
        plumage, and ``sheet`` the hide as the surface to lie on. With ``chance`` no two vanes have the same tip.
        """
        sheet, count = sheet or self.finished.distance, len(seeds)
        along = np.tile([0, 0.45, 0.5, 0.45, 0.80, 0.88, 0.80, 1], (count, 1))
        across = np.tile([0, -0.5, 0, 0.5, -0.39, 0, 0.39, 0], (count, 1))
        height = np.array([0.1, 0.35, 0.6, 0.35, 0.65, 0.9, 0.65, 1.0])
        tint = np.array([-0.6, 0.1, -1, 0.1, 0.4, -0.8, 0.4, 0.4])
        faces = np.array([(0, 1, 2), (0, 2, 3), (1, 4, 5), (1, 5, 2), (2, 5, 6), (2, 6, 3), (4, 7, 5), (5, 7, 6)])
        if chance:
            along[:, [4, 6, 7]] += np.clip(chance.normal(0, 0.05, (count, 3)), -0.09, 0.09)
            across[:, [4, 6, 7]] += np.clip(chance.normal(0, 0.07, (count, 3)), -0.14, 0.14)
            # Its outer edge lies over the next feather and its inner one under the last, so that neighbors do not cut
            # through each other. A feather on the midline has two outer edges.
            height = height + 0.9 * (np.abs(across) if sides == (1,) else -across)
        seeds = settle(sheet, seeds, 2)
        normal = unit(slope(sheet, seeds))
        ways = unit(ways - np.sum(ways * normal, axis=1, keepdims=True) * normal)
        lengths, widths, rises, streaks = (np.broadcast_to(a, count)[:, None] for a in (*sizes, streaks))
        flat = (
            seeds[:, None]
            + (along * lengths)[..., None] * ways[:, None]
            + (across * widths)[..., None] * np.cross(normal, ways)[:, None]
        )
        points = settle(sheet, flat.reshape(-1, 3), 2)
        facing = unit(slope(sheet, points)).reshape(flat.shape)
        tones = (self.coat(points) if tones is None else np.full(8 * count, tones)).reshape(count, 8) + tint * streaks
        if chance:
            tones = tones + chance.normal(0, 0.03, (count, 1))
        # A feather that a fold of the surface would bend, stretch or crush is left out, one of the trunk near the arm
        # sooner.
        shape = points.reshape(flat.shape)
        ends = np.array([(0, 2), (2, 5), (5, 7), (1, 3), (4, 6)]).T
        spans = [np.linalg.norm(form[:, ends[0]] - form[:, ends[1]], axis=2) for form in (shape, flat)]
        kept = np.all((spans[0] > 0.6 * spans[1]) & (spans[0] < 1.4 * spans[1]), axis=1)
        fold = (np.minimum(self.arm.distance(seeds), self.forearm.distance(seeds)) < 25) & (
            region == "contour_feathers"
        )
        kept &= np.min(np.sum(facing * facing[:, 2:3], axis=2), axis=1) > np.where(fold, 0.8, 0.35)
        points = (shape + (height * rises)[..., None] * facing)[kept].reshape(-1, 3)
        grid = (faces + 8 * np.arange(kept.sum())[:, None, None]).reshape(-1, 3)
        self.mesh(region, material, points, grid, self.plume_weights, np.clip(tones[kept].ravel(), 0, 1), sides)

    def plume_weights(self, points):
        """A feather follows the hide under it. Where it lies on the folded wing it stays with the trunk."""
        off = ease(self.coated.distance(points) / 12 - 0.3)
        weights = {bone: value * (1 - off) for bone, value in self.hide_weights(points).items()}
        weights["pelvis"] = weights["pelvis"] + off
        return weights

    def add_undercoat(self):
        """The down under the feathers: a coarse net 1.2 mm below their roots, and a tube on the slim tail."""

        def inner(points):
            return np.maximum(self.coated.distance(points) + 1.2, np.abs(points[:, 1]) - self.aside(points))

        step = 15.0
        points, faces, _ = surface_net(inner, (-240, -9 * step, -315), (540, 9 * step, 300), step, 5)
        left = points * np.where(points[:, 1:2] < 0, MIRROR, 1)
        index, weight = self.finished.nearest(points)
        deep = np.sum(weight * self.depth[index], axis=1) > 2.4
        deep &= (np.minimum(self.arm.distance(left), self.forearm.distance(left)) > 14) & (points[:, 0] < 508)
        used, faces = np.unique(faces[deep[faces].all(axis=1)], return_inverse=True)
        self.mesh("undercoat", "mantle", points[used], faces.reshape(-1, 3), self.plume_weights, self.coat)
        ring = self.spine.points(self.spine.station_at(0, np.linspace(-222, -780, 32)), np.arange(12) * np.pi / 6)
        ring = settle(inner, ring.reshape(-1, 3), 2)
        self.mesh("undercoat", "mantle", ring, lattice(32, 12, True)[:, ::-1], self.plume_weights, self.coat)

    def add_plumage(self):
        """Feathers from the forehead to the end of the tail and down to the ankles, and rows on the upper arm."""
        chance = np.random.default_rng(986)
        places, ways, apart, middle = self.spread(chance)
        share = self.leg_share(places)
        # On the back a dark streak and a pale rim, on the underside hardly any.
        streaks = np.interp(self.height(places), [-1, -0.4, 0.2, 1], [0.03, 0.05, 0.11, 0.14])
        streaks = streaks * np.interp(apart, [7, 20], [0.45, 1]) * (1 - share) + 0.06 * share
        for alone in (True, False):
            for region, chosen, sheet in (
                ("contour_feathers", share <= 0.5, self.trunk_coat),
                ("leg_feathers", share > 0.5, self.leg_coat),
            ):
                # No feather starts where the upper edge of the folded wing lies on the coat.
                chosen = chosen & (middle == alone) & (sheet(places) > self.coated.distance(places) - 1)
                if chosen.any():
                    way = (ways[chosen] + chance.normal(0, 0.06, (chosen.sum(), 3))) * (1, not alone, 1)
                    size = apart[chosen] * chance.normal(1, 0.07, chosen.sum())
                    sizes = 1.9 * size, 0.85 * apart[chosen], np.interp(size, [6, 30], [0.9, 2.6])
                    sides = (1,) if alone else BOTH
                    self.plumes(
                        region, "plume", places[chosen], way, sizes, streaks[chosen], None, sides, sheet, chance
                    )
        # The upper arm: rows from the shoulder back to the elbow, between the flank and the coverts of the wing.
        shoulder, elbow = self.joint["l_arm"], self.joint["l_forearm"]
        for row, down in enumerate((-15, -3, 9, 20)):
            back = np.arange(0.06 + 0.07 * (row % 2), 0.86, 0.14)
            seeds = shoulder + back[:, None] * (elbow - shoulder) + (0, 45, -down)
            way = unit(elbow - shoulder) + chance.normal(0, 0.05, seeds.shape)
            fade = np.clip(back / 0.35, 0.2, 1)
            self.plumes("contour_feathers", "plume", seeds, way, (28, 17, 2.0 * fade), 0.10 * fade, chance=chance)
        self.add_undercoat()

    def vanes(
        self,
        region,
        material,
        bases,
        tips,
        edges,
        outward,
        widths,
        ratios,
        tilt,
        bow,
        bands,
        weights,
        below=(),
        sides=BOTH,
    ):
        """Flat quills and coverts with a rounded tip. ``edges`` points to the narrow front vane, which lies on top."""
        shares = np.array(sorted({0, *bands[0], *((0.94, 0.98, 1) if below else (0.94, 1))}))
        across = np.array([-1, 0, 1.0])
        outline = np.interp(shares, [0, 0.1, 0.3, 0.75, 0.87, 0.94, 0.98, 1], [0.6, 0.85, 1, 1, 0.97, 0.82, 0.55, 0.2])
        for base, tip, edge, width, ratio, grade in zip(bases, tips, edges, widths, ratios, weights, strict=True):
            shaft = tip - base
            forward = unit(shaft)
            edge = unit(edge - np.dot(edge, forward) * forward)
            normal = np.cross(forward, edge)
            normal *= np.sign(np.dot(normal, outward))
            edge, normal = edge * np.cos(tilt) + normal * np.sin(tilt), normal * np.cos(tilt) - edge * np.sin(tilt)
            middle = base + shares[:, None] * shaft + (bow * 4 * shares * (1 - shares))[:, None] * edge
            reach = np.where(across > 0, width / (1 + ratio), width * ratio / (1 + ratio)) * across
            hollow = -0.05 * width * across**2
            points = (
                middle[:, None]
                + (outline[:, None] * reach)[..., None] * edge
                + (outline[:, None] * hollow)[..., None] * normal
            )
            tone = np.interp(shares, *bands)[:, None] + np.array([0.05, -0.10, 0.06])
            faces = lattice(len(shares), len(across), False)
            flip = np.dot(np.cross(points[1, 1] - points[1, 0], points[2, 0] - points[1, 0]), normal) < 0
            self.mesh(
                region,
                material,
                points.reshape(-1, 3),
                faces[:, :: -1 if flip else 1],
                grade,
                np.clip(tone, 0, 1).ravel(),
                sides,
            )
            if below:
                # Only the front of a face is drawn, so the quills get a plain back.
                few = np.searchsorted(shares, below)
                back = (points[few] - 0.3 * normal).reshape(-1, 3)
                pale = np.clip(tone[few] + 0.08, 0, 1).ravel()
                self.mesh(
                    region,
                    material,
                    back,
                    lattice(len(few), len(across), False)[:, :: 1 if flip else -1],
                    grade,
                    pale,
                    sides,
                )

    def add_wings(self):
        quills = np.array(SECONDARIES[::-1] + PRIMARIES, float)
        order = np.arange(len(quills))
        plane = (
            np.interp(order, [0, 19, 29], [107.5, 107.5, 109.5]),
            np.interp(order, [0, 19, 29], [106.5, 107.5, 111.5]),
        )
        bases = np.stack([quills[:, 3], plane[0], quills[:, 4]], axis=1)
        tips = np.stack([quills[:, 5], plane[1], quills[:, 6]], axis=1)
        # The front edge of forearm and hand: up and forward along the forearm, down and forward along the hand.
        lead = np.stack(
            [
                np.interp(order, [0, 17, 22, 29], a)
                for a in ([0.62, 0.70, 0.95, 0.67], [0, 0, 0, 0], [0.78, 0.71, -0.3, -0.74])
            ],
            axis=1,
        )
        lead = unit(lead)
        down = np.array([0, 0, -1.0])
        outward = np.array([0, 1.0, 0])

        def layer(region, material, at, shift, rise, lengths, widths, bands, ratios, tilt=9.0, below=()):
            base, tip, front = (
                np.stack([np.interp(at, order, line[:, k]) for k in range(3)], axis=1) for line in (bases, tips, lead)
            )
            root = base + shift * front + rise[0] * outward
            along = unit(tip - base)
            count = len(at)
            self.vanes(
                region,
                material,
                root,
                root + along * np.broadcast_to(lengths, count)[:, None] + (rise[1] - rise[0]) * outward,
                np.tile(down, (count, 1)),
                outward,
                np.broadcast_to(widths, count),
                np.broadcast_to(ratios, count),
                np.radians(tilt),
                0.022 * np.mean(lengths),
                bands,
                ["l_forearm" if place < 19.5 else "l_hand" for place in at],
                below,
            )

        ulna, manus = order[:20], order[20:]
        layer(
            "secondaries",
            "vane",
            ulna,
            0,
            (0, 0),
            quills[ulna, 0],
            quills[ulna, 1],
            SECONDARY_BANDS,
            quills[ulna, 2],
            below=(0, 0.68, 0.87, 0.885, 1),
        )
        layer(
            "primaries",
            "vane",
            manus,
            0,
            (0, 0),
            quills[manus, 0],
            quills[manus, 1],
            PRIMARY_BANDS,
            quills[manus, 2],
            below=(0, 0.535, 0.855, 0.87, 1),
        )
        # Rows of coverts: count, shift toward the front edge, height of roots and tips over the quills, length, width,
        # tilt.
        layer("coverts", "covert", ulna, 1, (2.6, 2.6), 0.7 * quills[ulna, 0], 21, COVERT_BANDS, 1.2)
        layer("hand_coverts", "covert", manus, 1, (2.6, 2.6), 0.47 * quills[manus, 0], 20, COVERT_BANDS, 1.2)
        for count, shift, rise, length, width, tilt in (
            (17, 6, (4.0, 4.6), 92, 20, 9),
            (15, 13, (0.0, 6.0), 55, 17, 11),
        ):
            layer(
                "coverts", "covert", np.linspace(-0.5, 19.4, count), shift, rise, length, width, COVERT_BANDS, 1.2, tilt
            )
        for count, shift, rise, length, width, tilt in (
            (11, 6, (4.0, 4.6), 78, 19, 9),
            (10, 13, (0.0, 6.0), 52, 16, 11),
        ):
            layer(
                "hand_coverts",
                "covert",
                np.linspace(20, 28.5, count),
                shift,
                rise,
                length,
                width,
                COVERT_BANDS,
                1.2,
                tilt,
            )
        # The smallest coverts wrap round the front edge of the arm.
        for region, loft, sheet, shares, first in (
            ("coverts", self.forearm, self.finished.distance, np.linspace(0.08, 0.92, 9), 0),
            ("hand_coverts", self.hand, self.hand.distance, np.linspace(0.1, 0.72, 8), 20),
        ):
            at = np.linspace(first, first + 9 if first else 19, len(shares))
            way = unit(np.stack([np.interp(at, order, (tips - bases)[:, k]) for k in range(3)], axis=1))
            for turn, length, step, count in ((0.5, 26, -0.5, 4), (1.15, 27, 0, 9), (1.95, 24, 0.5, 9)):
                place = (shares[:count] + step * (shares[1] - shares[0])) * loft.length
                seeds = np.concatenate([loft.points([q], [turn])[0] for q in place])
                self.plumes(region, "covert", seeds, way[:count], (length, 15, 5.5), 0.14, 0.42, sheet=sheet)

    def add_tail_feathers(self):
        """One row of quills on each side of the tail, flat like a palm leaf, and two rows of coverts on their roots."""
        upward = np.array([0, 0, 1.0])
        for x, length, width, angle in TAIL_QUILLS:
            for region, material, back, over, size, wide, bands in (
                ("tail_fringe", "vane", 0, 0.0, length, width, TAIL_BANDS),
                ("tail_coverts", "covert", 3, 2.2, 50, 17, COVERT_BANDS),
                ("tail_coverts", "covert", -9, 3.6, 38, 15, COVERT_BANDS),
            ):
                at = max(x + back, -826)
                # The row follows the middle of the slim tail, also where the body behind the hips is deep.
                level = (
                    np.interp(at, [-250, -100], [self.tail_level(-250), self.tail_level(-250) + 3])
                    if at > -250
                    else self.tail_level(at)
                )
                side = self.onto(np.array([[at, 60.0, level + over]]), np.array([0, 1.0, 0]), self.finished.distance)[0]
                slant = np.radians(angle)
                base = side * (1, 0.78 if material == "vane" else 0.90, 1) - (0, np.interp(x, [-829, -760], [5, 0]), 0)
                tip = base + size * np.array([-np.cos(slant), np.sin(slant), -0.03])
                edge = np.array([np.sin(slant), np.cos(slant), 0])
                self.vanes(
                    region,
                    material,
                    [base],
                    [tip],
                    [edge],
                    upward,
                    [wide],
                    [2.0],
                    -np.radians(7),
                    0.02 * size,
                    bands,
                    [self.spine_weights],
                    (0, 0.70, 0.825, 0.85, 1) if material == "vane" else (),
                )

    def tail_level(self, x):
        row = self.spine.row_at(self.spine.station_at(0, x))
        return row[2] + 0.1 * row[5]


def build_integument(xml: str) -> str:
    skin = Integument(xml)
    skin.add_hide()
    skin.add_eye()
    skin.add_nostril()
    skin.add_feet()
    skin.add_hands()
    skin.add_plumage()
    skin.add_wings()
    skin.add_tail_feathers()
    return skin.xml(PALETTE, "Articulated visual surfaces. UV shade varies with plumage tract and contour.")


def main() -> None:
    source = MODEL.read_text(encoding="utf-8")
    prefix, start, remainder = source.partition(BEGIN)
    _, stop, suffix = remainder.partition(END)
    if not start or not stop:
        raise ValueError("Could not find the delimited integument in the anatomical MJCF.")
    revised = prefix + start + "\n" + build_integument(source) + "\n" + stop + suffix
    if revised != source:
        MODEL.write_text(revised, encoding="utf-8")


if __name__ == "__main__":
    main()
