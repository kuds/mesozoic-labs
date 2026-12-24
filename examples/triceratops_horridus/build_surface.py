"""Rebuild the adult reference model's massless soft tissues, contact shapes and hide texture.

Run python -m examples.triceratops_horridus.build_surface with the test extras.

The tables hold the outline of the standing adult in millimeters: x ahead of the hip joints, y left of the midline,
z above the ground. The head, the frill and the horns use the axes of the head: origin at the joint between skull and
neck, X along the upper tooth row, Y left, Z up. The outlines are estimates of the flesh, skin and horn over the
scanned bones named in anatomical.xml. Their sources are in tests/test_adult_proportions.py. The hide moves along if a
joint of the model lies elsewhere than in JOINTS. The pose, the masses and the pads under the feet are authored
independently in anatomical.xml. All other shapes that touch the ground are convex hulls of the surfaces made here.
"""

import re
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from environments.shared.skin_builder import SkinBuilder, format_rows, format_vector
from environments.triceratops_horridus.anatomical import MODEL_PATH as MODEL

BEGIN = "    <!-- Begin adult soft tissues (build_surface.py). -->"
END = "    <!-- End adult soft tissues. -->"

# Joint centers of the pose in which the outlines were drawn.
JOINTS = {
    "caudals_3": (-2178, 0, 1031),
    "caudals_2": (-1462, 0, 1487),
    "caudals_1": (-721, 0, 2000),
    "hind_upper": (0, 370, 2059),
    "hind_lower": (176, 522, 1152),
    "hind_pes": (-51, 384, 410),
    "fore_upper": (1830, 400, 1267),
    "fore_lower": (1419, 583, 884),
    "fore_manus": (1565, 477, 340),
    "cervicals": (1968, 0, 1522),
    "skull": (2885, 0, 1433),
}

# Trunk, tail and neck: x, belly, back, then the half-width at eleven heights from the belly to the back. The heights
# are spaced like points on a half circle: 2, 7, 15, 25, 37, 50, 63, 75, 85, 93 and 98 % of the way up. A narrow ridge
# runs along a roof-shaped back, the hips are broad and flat, and the rib cage is widest 0.6 m ahead of the hips.
AXIS = [
    (-3012, 856, 890, 4, 7, 9, 11, 12, 12, 12, 10, 8, 6, 3),
    (-2930, 850, 907, 6, 12, 17, 21, 23, 24, 23, 20, 16, 11, 6),
    (-2700, 858, 950, 11, 21, 30, 37, 40, 41, 39, 34, 26, 18, 9),
    (-2500, 874, 1010, 14, 28, 39, 48, 53, 53, 50, 43, 33, 22, 11),
    (-2250, 893, 1108, 19, 37, 53, 64, 71, 71, 65, 55, 42, 28, 14),
    (-2000, 940, 1260, 25, 48, 69, 84, 93, 92, 80, 64, 50, 35, 18),
    (-1750, 1030, 1458, 32, 63, 90, 110, 122, 120, 100, 78, 61, 44, 24),
    (-1500, 1147, 1700, 41, 80, 114, 139, 156, 152, 122, 93, 74, 55, 31),
    (-1250, 1290, 1932, 53, 101, 147, 181, 202, 194, 154, 124, 100, 66, 38),
    (-1100, 1312, 2060, 64, 121, 174, 216, 240, 234, 196, 176, 150, 86, 45),
    (-1000, 1301, 2140, 72, 137, 197, 242, 270, 269, 238, 233, 205, 110, 53),
    (-900, 1271, 2216, 83, 161, 230, 283, 316, 321, 303, 317, 291, 154, 66),
    (-800, 1222, 2288, 94, 184, 265, 328, 371, 382, 376, 404, 382, 213, 84),
    (-700, 1177, 2350, 104, 206, 299, 370, 419, 436, 441, 472, 448, 286, 116),
    (-620, 1156, 2392, 111, 221, 324, 401, 454, 474, 482, 511, 488, 324, 131),
    (-550, 1148, 2425, 118, 235, 345, 428, 484, 508, 517, 546, 524, 356, 142),
    (-400, 1150, 2486, 135, 272, 402, 498, 560, 585, 593, 609, 583, 407, 156),
    (-200, 1137, 2548, 145, 290, 425, 526, 590, 622, 634, 641, 609, 425, 160),
    (0, 1080, 2594, 155, 310, 450, 548, 610, 640, 647, 635, 592, 421, 158),
    (200, 990, 2620, 172, 344, 495, 592, 648, 666, 657, 626, 572, 416, 156),
    (400, 895, 2622, 180, 358, 516, 622, 684, 694, 677, 630, 575, 423, 152),
    (600, 828, 2602, 184, 362, 520, 632, 700, 707, 682, 621, 567, 420, 146),
    (800, 798, 2562, 185, 360, 512, 622, 690, 692, 654, 584, 514, 341, 115),
    (1000, 788, 2510, 178, 343, 485, 588, 651, 654, 610, 530, 437, 278, 103),
    (1200, 802, 2448, 162, 314, 446, 542, 602, 608, 565, 490, 410, 254, 92),
    (1400, 832, 2374, 145, 285, 406, 496, 554, 564, 528, 469, 446, 276, 91),
    (1600, 862, 2284, 136, 268, 383, 471, 528, 540, 510, 461, 478, 296, 89),
    (1800, 888, 2184, 132, 259, 370, 455, 511, 522, 493, 442, 412, 253, 84),
    (2000, 920, 2094, 160, 300, 398, 458, 490, 486, 436, 356, 282, 173, 68),
    (2200, 978, 2032, 146, 276, 366, 418, 444, 437, 388, 312, 236, 145, 64),
    (2400, 1022, 1988, 113, 217, 303, 361, 391, 389, 350, 287, 217, 138, 64),
    (2600, 1035, 2006, 103, 197, 275, 329, 357, 356, 326, 274, 212, 138, 66),
    (2800, 1012, 1925, 96, 185, 260, 313, 341, 342, 316, 267, 204, 134, 66),
    (2960, 972, 1735, 84, 162, 228, 276, 304, 308, 292, 256, 202, 135, 68),
]

# Horizontal cuts through the left limbs: height, rear, front, inner and outer side, exponent of the rounded outline.
LEGS = {
    "hind": [
        (2250, -270, 170, 390, 618, 2.0),
        (2100, -455, 345, 320, 726, 2.1),
        (1930, -520, 455, 302, 754, 2.2),
        (1750, -530, 530, 292, 768, 2.3),
        (1500, -425, 465, 280, 774, 2.3),
        (1300, -275, 410, 274, 778, 2.3),
        (1150, -165, 375, 276, 770, 2.3),
        (1000, -116, 330, 281, 740, 2.3),
        (900, -104, 292, 288, 716, 2.3),
        (750, -115, 225, 288, 680, 2.3),
        (600, -142, 158, 258, 646, 2.3),
        (500, -168, 118, 216, 626, 2.8),
        (410, -186, 94, 186, 616, 2.8),
        (330, -174, 106, 190, 614, 2.3),
        (250, -156, 140, 190, 624, 2.3),
        (165, -138, 220, 188, 634, 2.3),
        (80, -132, 378, 176, 640, 2.4),
    ],
    "fore": [
        (1010, 1190, 1560, 440, 780, 2.0),
        (900, 1132, 1600, 388, 796, 2.2),
        (800, 1130, 1578, 400, 758, 2.3),
        (700, 1172, 1572, 414, 716, 2.3),
        (600, 1242, 1598, 408, 682, 2.3),
        (500, 1304, 1634, 374, 652, 2.8),
        (400, 1346, 1668, 347, 634, 2.6),
        (320, 1372, 1698, 328, 640, 2.3),
        (240, 1404, 1746, 304, 668, 2.3),
        (165, 1418, 1786, 294, 700, 2.3),
        (80, 1462, 1838, 300, 704, 2.4),
    ],
}
# Upper arm with its shoulder and triceps, cut across the line from shoulder to elbow: position on that line, reach
# toward the front and below, reach toward the rear and above, inner and outer side.
ARM = [
    (-0.66, 40, 40, 380, 460),
    (-0.56, 150, 170, 340, 545),
    (-0.34, 265, 320, 300, 640),
    (0.00, 310, 415, 280, 708),
    (0.25, 292, 395, 300, 736),
    (0.50, 258, 340, 340, 760),
    (0.75, 222, 272, 385, 784),
    (1.00, 188, 212, 412, 792),
    (1.18, 140, 160, 440, 748),
    (1.30, 40, 60, 540, 670),
]
# The pads on the ground without the hooves.
PADS = {
    "hind": [(122, 185), (10, 187), (-78, 245), (-103, 300), (-114, 380), (-112, 470), (-79, 564), (-20, 610),
             (60, 631), (150, 631), (260, 606), (335, 552), (372, 500), (381, 400), (362, 345), (320, 280), (238, 225)],
    "fore": [(1640, 316), (1585, 318), (1557, 340), (1545, 420), (1536, 520), (1548, 600), (1571, 664), (1600, 684),
             (1690, 700), (1752, 684), (1815, 618), (1829, 530), (1831, 462), (1800, 412), (1743, 352), (1700, 324)],
}  # fmt: skip
# Largest tilt that a sole allows a standing foot in degrees: with its front, its rear, its outer and its inner side down.
# The feet need the last two in the walk across a slope of 5 degrees.
TILTS = {"hind": (4, 8, 11, 6), "fore": (6, 8, 15, 12)}
# Toes and fingers from the inside to the outside: tip x and y, heading in degrees (outward is positive), length of
# the digit, width, length and height of its hoof. Fingers IV and V are knobs without a hoof.
TOES = {
    "hind": [
        (230, 242, -16, 190, 102, 99, 64),
        (400, 313, 3, 300, 140, 97, 72),
        (432, 482, 8, 320, 146, 102, 72),
        (291, 648, 33, 230, 100, 83, 62),
    ],
    "fore": [
        (1737, 313, -29, 140, 86, 60, 58),
        (1917, 481, 11, 230, 100, 80, 66),
        (1911, 652, 27, 230, 94, 72, 64),
        (1774, 750, 41, 170, 118, 0, 62),
        (1556, 764, 70, 150, 122, 0, 84),
    ],
}

# Gap in the flesh in front of the first toe of the foot: its start behind the tip, its outer side from the middle of the
# toe and the height above which it narrows. The evidence describes four toes with separate hooves, the first with 38 mm
# of free length, while its drawn outline of the pad covers the first hoof. The skin follows the description.
FIRST_TOE = (50, 24, 62)

# Skull, cheeks, jaws and beak in the axes of the head, in the same form as the trunk. The mouth is closed.
HEAD = [
    (-160, -400, 235, 77, 138, 196, 246, 287, 313, 320, 301, 257, 173, 82),
    (-80, -410, 280, 120, 203, 265, 306, 335, 348, 348, 322, 264, 178, 87),
    (0, -385, 335, 159, 255, 312, 340, 354, 358, 353, 329, 276, 193, 97),
    (100, -366, 396, 225, 315, 346, 348, 350, 354, 344, 304, 266, 222, 130),
    (200, -367, 372, 215, 340, 355, 350, 349, 343, 315, 277, 254, 209, 114),
    (300, -378, 308, 190, 248, 276, 290, 312, 322, 298, 256, 215, 165, 88),
    (400, -383, 258, 146, 200, 215, 225, 246, 264, 267, 209, 172, 125, 61),
    (500, -390, 223, 108, 146, 154, 160, 181, 214, 211, 167, 136, 101, 50),
    (600, -393, 209, 84, 116, 122, 123, 145, 178, 163, 125, 118, 107, 59),
    (700, -398, 214, 58, 93, 108, 106, 122, 146, 109, 90, 84, 82, 50),
    (800, -406, 203, 44, 69, 101, 116, 119, 109, 77, 63, 56, 49, 36),
    (860, -394, 168, 22, 47, 80, 100, 104, 98, 66, 54, 47, 41, 23),
    (910, -366, 118, 15, 34, 63, 85, 92, 86, 58, 46, 41, 32, 17),
    (960, -318, 82, 13, 30, 54, 72, 82, 67, 50, 40, 33, 24, 12),
    (1000, -272, 44, 13, 28, 47, 61, 63, 52, 41, 33, 26, 19, 9),
    (1035, -266, 0, 12, 23, 36, 43, 46, 40, 33, 26, 20, 13, 6),
    (1060, -252, -46, 9, 16, 24, 28, 29, 28, 23, 19, 14, 9, 4),
    (1078, -222, -86, 5, 8, 12, 14, 15, 15, 14, 11, 8, 5, 3),
    (1086, -180, -125, 1, 2, 3, 4, 5, 5, 5, 4, 3, 2, 1),
]
# Hollows and swellings of the face: center, reach along X, Y and Z, and height above the surface of the table.
RELIEF = [
    (250, 245, 194, 68, 80, 56, -26),  # eye socket
    (352, 200, 212, 36, 48, 56, 50),  # front rim of the socket
    (190, 108, 408, 90, 46, 42, 42),  # inner side of the brow horn's base
    (400, 230, -110, 90, 90, 45, -13),  # below the cheekbone
    (710, 100, 55, 110, 60, 60, -13),  # large bony nostril, closed by skin
    (920, 52, -60, 50, 40, 36, 7),  # rim of the fleshy nostril
    (150, 340, -280, 70, 90, 60, 12),  # lower end of the cheekbone
    (768, 56, 176, 100, 48, 36, 25),  # around the nose horn
    (0, 370, 0, 70, 200, 95, 20),  # root of the frill
]
# Sheath of the left brow horn along its axis: center and diameter.
BROW_HORN = [
    (220, 205, 365, 205),
    (273, 235, 444, 175),
    (332, 262, 521, 148),
    (396, 286, 593, 128),
    (465, 308, 662, 106),
    (539, 326, 727, 87),
    (617, 343, 787, 71),
    (699, 356, 843, 53),
    (783, 368, 895, 35),
    (876, 378, 953, 16),
]

# Line between the face and the lower jaw behind and along the mouth, whose corner lies at X 600.
MOUTH = [
    (120, -335),
    (250, -300),
    (400, -255),
    (520, -226),
    (600, -210),
    (700, -207),
    (760, -212),
    (900, -216),
    (1000, -222),
]
# Widest opening of the mouth in degrees.
GAPE = 20
# Rings of the face and of the lower jaw ahead of the joint between skull and neck.
FACE_RINGS = [35, 70, 103, 135, 165, 195, 225, 255, 285, 315, 347, 382, 420, 460, 500, 540, 580, 620, 660, 700, 738,
              774, 808, 838, 866, 892, 916, 940, 966, 992]  # fmt: skip
# Horn of the beak: its border on the side of the head and its keel, as points X and Z from one end to the other.
UPPER_BEAK = (
    [(878, 146), (900, 95), (925, 50), (946, 5), (958, -45), (957, -90), (940, -132), (902, -170), (850, -192), (798, -204)]
    + [(752, -212), (790, -217), (850, -219), (910, -221), (960, -227), (1000, -240), (1028, -257), (1048, -268)],
    [(878, 146), (915, 120), (955, 92), (990, 60), (1020, 22), (1045, -18), (1065, -62), (1080, -108), (1088, -150)]
    + [(1084, -200), (1070, -245), (1048, -268)],
)  # fmt: skip
LOWER_BEAK = (
    [(1008, -206), (960, -196), (900, -192), (830, -191), (778, -195), (752, -226), (750, -290), (766, -345),
     (800, -409)],
    [(1008, -206), (994, -246), (974, -290), (946, -335), (906, -372), (856, -396), (800, -409)],
)  # fmt: skip
# Cuts through the nose horn from its seat on the skin to its tip: height Z, front, rear, half-width.
NOSE_HORN = [
    (205, 856, 686, 72),
    (240, 855, 705, 62),
    (275, 853, 727, 51),
    (310, 850, 752, 40),
    (340, 847, 777, 30),
    (360, 845, 796, 22),
    (373, 842, 809, 16),
    (380, 837, 815, 11),
]
# Cheek horn on the left: a blunt cone over its footprint on the skin, wide enough to enclose the end of the cheekbone.
# Middle of the footprint, reach along X and Z, tip, then its width at shares of the way to the tip.
CHEEK_HORN = (
    (174, -220),
    (64, 70),
    (183, 381, -262),
    [(0, 1), (0.2, 0.93), (0.42, 0.79), (0.64, 0.6), (0.82, 0.4), (0.94, 0.2)],
)
# Outer surface of the left half of the frill at 0, 25, 50, 75, 90 and 100 % of the way from the skull to the rim. Each
# row starts with its distance along the rim from the top. Low merged pieces of bone and horn sit between FRILL_JOINTS.
FRILL = [
    (0, 34, 0, 347, -138, 0, 303, -295, 0, 336, -452, 0, 384, -540, 0, 455, -580, 0, 591),
    (110, 37, 45, 342, -137, 56, 279, -297, 71, 304, -453, 87, 356, -538, 99, 445, -573, 105, 582),
    (255, 39, 99, 344, -139, 124, 262, -307, 150, 262, -466, 185, 316, -548, 215, 435, -588, 239, 560),
    (400, 43, 153, 347, -144, 184, 223, -316, 226, 220, -480, 278, 273, -564, 321, 391, -604, 372, 521),
    (500, 48, 200, 342, -145, 224, 196, -324, 275, 178, -491, 342, 234, -579, 397, 338, -624, 446, 459),
    (600, 53, 245, 309, -144, 267, 185, -328, 316, 148, -498, 396, 202, -590, 462, 290, -641, 518, 403),
    (760, 50, 299, 241, -140, 324, 171, -326, 362, 122, -497, 453, 160, -593, 527, 217, -660, 598, 275),
    (890, 52, 343, 172, -128, 388, 143, -306, 419, 93, -472, 513, 109, -570, 581, 131, -637, 642, 163),
    (1040, 47, 360, 101, -109, 432, 81, -272, 473, 43, -425, 552, 31, -516, 612, 31, -578, 679, 37),
    (1170, 38, 367, 42, -96, 440, 16, -232, 496, -16, -368, 559, -44, -445, 618, -52, -490, 674, -52),
    (1280, 32, 370, -4, -79, 441, -33, -192, 497, -67, -305, 555, -99, -366, 612, -110, -410, 657, -119),
    (1400, 27, 377, -37, -61, 437, -72, -151, 488, -108, -241, 534, -144, -291, 582, -162, -316, 620, -176),
    (1500, 23, 383, -65, -45, 431, -101, -115, 474, -138, -186, 506, -176, -218, 559, -199, -249, 565, -223),
    (1590, 17, 379, -90, -33, 418, -125, -83, 456, -160, -135, 481, -194, -166, 496, -215, -188, 500, -229),
]
FRILL_JOINTS = [110, 400, 600, 760, 890, 1040, 1170, 1280, 1400, 1500]
# Cuts through a hoof from the skin to the tip as shares of its length, width and height: position, half-width, lower and
# upper edge. The top slopes by 25 degrees to a blunt front edge.
HOOF = [
    (-0.12, 0.40, 0.42, 0.84),
    (0.02, 0.45, 0.30, 0.97),
    (0.14, 0.47, 0.05, 0.98),
    (0.38, 0.50, 0.00, 0.84),
    (0.62, 0.48, 0.00, 0.65),
    (0.80, 0.40, 0.00, 0.48),
    (0.92, 0.28, 0.01, 0.35),
    (0.98, 0.14, 0.05, 0.26),
]

RAYS = np.linspace(-np.pi, np.pi, 145)
HEIGHTS = np.linspace(0, np.pi, 13)
SPOKES = 44
# From this spoke up to the spine the points of a ring gather where its outline bends. The legs leave below it.
BEND = 14
# Rings of the hide from the tail to the neck: start, end and number. The legs leave the trunk between the rings at
# -560 and 500 and at 1080 and 2170. NECK more rings lead to the head.
RINGS = [(-3012, -2930, 3), (-2930, -1260, 16), (-1260, -560, 14), (-560, 500, 10), (500, 1080, 6), (1080, 2170, 10)]
NECK = 10
# The face starts at this spoke of the hide, counted from the throat.
CHEEK = 5

# Largest angle in degrees by which the head alone can be raised.
RAISED = 35
# Contact shapes on the midline and on the left: the bone whose hide each one encloses and the meshes that belong to it.
CONTACTS = {
    "ribcage_contact": ("trunk", ()),
    "cervical_contact": ("cervicals", ()),
    "cranium_contact": (
        "skull",
        ("cranium", "upper_beak", "left_cheek_horn", "right_cheek_horn", "nasal_core_profile"),
    ),
    "frill_contact": (None, ("solid_frill",)),
    "left_horn_contact": (None, ("left_brow_horn",)),
    "mandibular_contact": ("dentary", ("lower_jaw", "predentary_sheath")),
    **{f"caudal_contact_{i}": (f"caudals_{i}", ()) for i in (1, 2, 3)},
    **{
        f"left_{limb}_{part}_contact": (f"left_{limb}_{part}", ())
        for limb in ("fore", "hind")
        for part in ("upper", "lower")
    },
}
# Distance on either side of a joint of the trunk over which the skin follows both bones.
AXIAL_JOINTS = {"caudals_3": 185, "caudals_2": 210, "caudals_1": 500, "cervicals": 270}


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def join(a, b, width):
    """Unite two bodies, given by their distances, with a rounded transition instead of a crease."""
    h = np.clip(0.5 + 0.5 * (b - a) / width, 0, 1)
    return b + (a - b) * h - width * h * (1 - h)


def texture(along, up):
    """Texture coordinates of a point: millimeters ahead of the hip joints, and above the middle of the flank."""
    return (along - 920 + 4120) / 6030, 0.52 + up / 3250


def polar(center, outline):
    """Radii of a closed outline along RAYS from its center."""
    a, b = (np.asarray(outline, float) - center).T
    angle = np.arctan2(b, a)
    order = np.argsort(angle)
    return np.interp(RAYS, angle[order], np.hypot(a, b)[order], period=2 * np.pi)


def rounded(rear, front, inner, outer, exponent=2.2):
    c, s = np.abs(np.cos(RAYS)) / ((front - rear) / 2), np.abs(np.sin(RAYS)) / ((outer - inner) / 2)
    return (c**exponent + s**exponent) ** (-1 / exponent)


def sections(rows):
    """Outlines given by the lower and the upper edge and the half-widths between them."""
    low, high = rows[:, 1], rows[:, 2]
    turn = np.linspace(0, np.pi, 241)
    table = np.column_stack((0 * low, rows[:, 3:], 0 * low))
    width = CubicSpline(HEIGHTS, table, axis=1, bc_type="natural")(turn)
    middle = (low + high) / 2
    radii = []
    for w, m, h in zip(width, middle, (high - low) / 2):
        left = np.column_stack((w, m - h * np.cos(turn)))
        radii.append(polar((0, m), np.concatenate((left, left[1:-1] * (-1, 1)))))
    return rows[:, 0], np.column_stack((0 * middle, middle)), radii


def leave(field, start, direction, reach, step):
    """Points where rays from inside a body reach its surface."""
    r = np.arange(0, reach, step)
    rows = np.arange(len(start))
    values = field((start[:, None] + direction[:, None] * r[:, None]).reshape(-1, 3)).reshape(len(start), -1)
    outside = values > 0
    i = np.where(outside.any(1), outside.argmax(1), len(r) - 1).clip(1)
    before, after = values[rows, i - 1], values[rows, i]
    return start + direction * (r[i - 1] + step * np.clip(before / (before - after), 0, 1))[:, None]


def onto(field, points, rounds, depth=0):
    """Move points along the surface normal until they lie at a depth below the surface."""
    p = points.copy()
    steps = np.eye(3) * 4
    for _ in range(rounds):
        gradient = np.column_stack([(field(p + s) - field(p - s)) / 8 for s in steps])
        gradient /= np.maximum(0.3, np.linalg.norm(gradient, axis=1))[:, None]
        p -= np.clip(field(p) + depth, -60, 60)[:, None] * gradient
    return p


def contact_pads(xml, bones):
    """Centers of the contact pads of the left feet, their half axes and the turn of the foot about the vertical."""
    pads, world = {}, ET.fromstring(xml)
    for limb, foot in (("hind", "left_hind_pes"), ("fore", "left_fore_manus")):
        frame = world.find(f".//body[@name='{foot}']/frame")
        yaw = np.deg2rad(float(frame.attrib["euler"].split()[2]))
        turn = np.array([(np.cos(yaw), np.sin(yaw), 0), (-np.sin(yaw), np.cos(yaw), 0), (0, 0, 1)])
        rows = [(g.attrib["pos"], g.attrib["size"]) for g in frame.iter("geom") if "_pad_" in g.get("name", "")]
        place, size = 1000 * np.array([[np.array(v.split(), float) for v in row] for row in rows]).swapaxes(0, 1)
        pads[limb] = bones[foot] - bones["left_hind_upper"] * (1, 0, 0) + place @ turn, size, turn
    return pads


def clear(limb, p, pads):
    """Raise the edge of a sole to where a foot that rolls over its contact pads does not press it into the ground."""
    front, rear, outer, inner = np.deg2rad(TILTS[limb])
    way = np.deg2rad(np.arange(0, 360, 10))
    c, s = np.cos(way), np.sin(way)
    limit = np.where(c > 0, front, rear) * c**2 + np.where(s > 0, outer, inner) * s**2
    center, size, turn = pads[limb]
    need = []
    for tilt in np.outer((0.25, 0.5, 0.75, 1), limit):
        # The direction to the ground below the tilted foot, seen from the foot.
        down = np.column_stack((c * np.sin(tilt), s * np.sin(tilt), -np.cos(tilt)))
        reach = (down @ center.T + np.linalg.norm((down @ turn.T)[:, None] * size, axis=2)).max(1)
        need.append((p[:, :2] @ down[:, :2].T - reach) / np.cos(tilt))
    # At rest the sole lies 7 mm above the ground. A tilted foot keeps 3 mm, because the pads give way under load.
    return np.column_stack((p[:, :2], 3 * np.logaddexp(p[:, 2] / 3, (np.max(need, axis=(0, 2)) + 3) / 3)))


class Loft:
    """A closed body through outlines that are stacked along an axis.

    Points come as their position along the axis and their two coordinates across it."""

    def __init__(self, levels, centers, radii, step=10):
        levels = np.asarray(levels, float)
        self.grid = np.linspace(levels[0], levels[-1], int((levels[-1] - levels[0]) / step) + 2)
        self.step = self.grid[1] - self.grid[0]
        self.centers = PchipInterpolator(levels, centers)(self.grid)
        self.radii = PchipInterpolator(levels, radii)(self.grid)
        along, around = np.gradient(self.radii, self.step, RAYS[1] - RAYS[0])
        self.slope = 1 / np.sqrt(1 + along**2 + (around / self.radii) ** 2)

    def center(self, level):
        return np.column_stack([np.interp(level, self.grid, c) for c in self.centers.T])

    def distance(self, level, a, b):
        """Distance from the surface, nearly exact close to it and negative inside."""
        i = np.clip((level - self.grid[0]) / self.step, 0, len(self.grid) - 1)
        a, b = np.column_stack((a, b)).T - self.center(level).T
        where = (i, (np.arctan2(b, a) + np.pi) / (RAYS[1] - RAYS[0]))
        radius, slope = (map_coordinates(table, where, order=1, mode="nearest") for table in (self.radii, self.slope))
        beyond = np.maximum(0, np.maximum(self.grid[0] - level, level - self.grid[-1]))
        return (np.hypot(a, b) - radius) * slope + beyond


def toe_loft(row, limb, spare=0):
    """One digit along its heading, measured from its tip. Its flesh ends inside the hoof."""
    x, y, heading, length, width, hoof, height = row
    root = 190 if limb == "hind" else 165
    if hoof:
        level = np.array([-length, -0.6 * length - 0.4 * hoof, -hoof - 34, -hoof - 4, -hoof + 14, -hoof + 44])
        half = np.array([0.40, 0.49, 0.53, 0.54, 0.47, 0.30]) * width
        top = np.array([root, 0.55 * root + 0.45 * height, height + 22, height + 9, height - 5, height - 30])
        low = np.array([24, 14, 6, 6, 8, 14.0])
    else:
        level = -np.array([1, 0.62, 0.32, 0.14, 0.04, 0]) * length
        half = np.array([0.46, 0.5, 0.5, 0.45, 0.31, 0.1]) * width
        top = np.array([root - 10, 0.55 * root + 0.55 * height, height + 44, height + 36, height + 20, height - 2])
        low = np.array([50, 34, 22, 16, 20, 32.0]) + (40 if heading > 60 else 0)
    middle = (top + low) / 2
    radii = [rounded(-w, w, -h, h, 2.5) for w, h in zip(half - spare, (top - low) / 2 - spare)]
    return Loft(level, np.column_stack((0 * middle, middle)), radii, 4)


class Body:
    """The outline of the whole animal as one smooth surface around the joints of the model."""

    def __init__(self, builder, head):
        self.origin = builder.bind_positions["left_hind_upper"] * (1, 0, 0)
        self.head = head
        bones = builder.bind_positions
        self.joints = {n: bones[n if n in bones else "left_" + n] - self.origin for n in JOINTS}
        self.shift = {n: self.joints[n] - JOINTS[n] for n in JOINTS}
        chain = sorted((n for n in JOINTS if not re.search("lower|pes|manus", n)), key=lambda n: JOINTS[n][0])
        self.axial = np.array([JOINTS[n][0] for n in chain]), np.array([self.shift[n] for n in chain])
        self.trunk = self.loft_trunk()
        self.legs = {limb: self.loft_leg(limb) for limb in LEGS}
        self.toes = {}
        for limb, rows in TOES.items():
            move = self.shift["hind_pes" if limb == "hind" else "fore_manus"][:2]
            turn = np.deg2rad([row[2] for row in rows])
            tips = np.array([row[:2] for row in rows]) + move
            self.toes[limb] = [
                (p, (np.cos(a), np.sin(a)), toe_loft(row, limb, 4), 40 if row[5] else 60)
                for p, a, row in zip(tips, turn, rows)
            ]
        self.loft_arm()

    def carry(self, x):
        """How far the outline around x moves with the joints of the model."""
        return np.column_stack([np.interp(x, self.axial[0], move) for move in self.axial[1].T])

    def loft_trunk(self):
        rows = np.array(AXIS, float)
        move = self.carry(rows[:, 0])
        rows[:, 0] += move[:, 0]
        rows[:, 1:3] += move[:, 2:]
        return Loft(*sections(rows))

    def loft_leg(self, limb):
        rows = np.array(LEGS[limb], float)
        chain = [n for n in JOINTS if n.startswith(limb)][::-1]
        foot = self.shift[chain[0]]
        heights = [0, *(JOINTS[n][2] for n in chain)]
        moves = np.array([foot * (1, 1, 0), *(self.shift[n] for n in chain)])
        move = np.column_stack([np.interp(rows[:, 0], heights, m) for m in moves.T])
        centers = np.column_stack((rows[:, 1:3].mean(1), rows[:, 3:5].mean(1))) + move[:, :2]
        pad = np.array(PADS[limb], float) + foot[:2]
        middle = (pad.min(0) + pad.max(0)) / 2
        edge = polar(middle, pad)
        levels = [*-(rows[:, 0] + move[:, 2]), -40, 0]
        radii = [*(rounded(*row[1:]) for row in rows), edge * 1.03, edge * 0.98]
        return Loft(levels, np.vstack((centers, middle, middle)), radii)

    def loft_arm(self):
        shoulder, elbow = self.joints["fore_upper"], self.joints["fore_lower"]
        line = (elbow - shoulder) * (1, 0, 1)
        self.arm_length = np.linalg.norm(line)
        self.arm_line = line / self.arm_length
        self.arm_front = np.array([-self.arm_line[2], 0, self.arm_line[0]])
        rows = np.array(ARM, float)
        side = np.interp(rows[:, 0], (0, 1), (self.shift["fore_upper"][1], self.shift["fore_lower"][1]))
        centers = np.column_stack(((rows[:, 1] - rows[:, 2]) / 2, rows[:, 3:].mean(1) + side))
        self.arm = Loft(rows[:, 0] * self.arm_length, centers, [rounded(-r[2], r[1], r[3], r[4]) for r in rows])

    def leg(self, limb, p):
        """Distance from a left leg."""
        x, y, z = p.T
        d = self.legs[limb].distance(-z, x, y)
        for i, (tip, (c, s), loft, spread) in reversed(list(enumerate(self.toes[limb]))):
            along, across = (x - tip[0]) * c + (y - tip[1]) * s, (y - tip[1]) * c - (x - tip[0]) * s
            if limb == "hind" and i == 0:
                # The first toe stands behind the second. Without a gap in front of it the flesh would hide its hoof.
                behind, side, top = FIRST_TOE
                rise = np.maximum(0, z - top)
                gap = np.minimum(np.minimum(along + behind + 0.2 * rise, side - across - 0.3 * rise), 140 - rise)
                d = -join(-d, -gap, 30)
            d = join(d, loft.distance(along, across, z), spread)
        if limb == "fore":
            q = p - self.joints["fore_upper"]
            d = join(d, self.arm.distance(q @ self.arm_line, q @ self.arm_front, y), 110)
        return d

    def parts(self, p):
        """Distances from the trunk, the nearer foreleg and the nearer hind leg."""
        p = np.column_stack((p[:, 0], np.abs(p[:, 1]), p[:, 2]))
        return self.trunk.distance(*p.T), self.leg("fore", p), self.leg("hind", p)

    def core(self, p, limbs=None):
        """Distance from trunk, tail, neck and head. The neck ends inside the plate of the frill."""
        d = self.trunk.distance(p[:, 0], np.abs(p[:, 1]), p[:, 2]) if limbs is None else limbs
        front = p[:, 0] > self.joints["cervicals"][0] + 150
        q = self.head.inside(p[front])
        d[front] = np.maximum(join(d[front], self.head.distance(q), 80), self.head.frill.above(q))
        return d

    def distance(self, p):
        trunk, fore, hind = self.parts(p)
        return self.core(p, join(join(trunk, fore, 230), hind, 200))


class Frill:
    """A curved plate from the skull to the rim in the axes of the head, with low merged pieces along its edge."""

    def __init__(self):
        table = np.array(FRILL, float)
        table = np.vstack((table[:0:-1] * ([-1] + [1, -1, 1] * 6), table))
        surface = CubicSpline(table[:, 0], table[:, 1:].reshape(-1, 6, 3), axis=0)
        joints = [-j for j in FRILL_JOINTS[::-1]] + FRILL_JOINTS
        at, bulge = [-1602, -1590, -1560, -1530], [0, 0, 0, 0]
        for a, b in zip(joints, joints[1:]):
            t = np.linspace(0, 1, max(4, round((b - a) / 34)), endpoint=False)
            at, bulge = np.r_[at, a + (b - a) * t], np.r_[bulge, 1 - np.abs(2 * t - 1) ** 2.2]
        self.at, self.bulge = np.r_[at, 1500, 1530, 1560, 1590, 1602], np.r_[bulge, 0, 0, 0, 0, 0]
        share = [0, 0.25, 0.5, 0.75, 0.9, 1]
        self.sheet, self.slope = (PchipInterpolator(share, f(self.at), axis=1) for f in (surface, surface.derivative()))
        self.edge = np.interp(np.abs(self.at), (0, 600, 900), (30, 28, 15))
        self.thin = np.interp(np.abs(self.at), (1560, 1590, 1602), (1, 0.7, 0.25))
        rows = np.linspace(0, 1, 61)
        # Just behind the face the skin ends close under the outer side of the plate, farther back at its inner side.
        self.seam = np.concatenate([self.row(r, np.interp(r, (0, 0.08), (0.9, 0.15))) for r in rows])
        self.outward = np.concatenate([self.normal(r)[0] for r in rows])
        self.near = cKDTree(self.seam)

    def normal(self, r):
        """The outer normal of the plate and the direction to its rim."""
        along = self.sheet(r, 1)
        n = np.cross(self.slope(r), along)
        return n / np.linalg.norm(n, axis=1)[:, None], along / np.linalg.norm(along, axis=1)[:, None]

    def row(self, r, up, out=0, grow=0):
        """Points at a share of the way to the rim, on the outer side of the bone (up 1) or on the inner one (0)."""
        n, d = self.normal(max(r, 0))
        bone = np.interp(r, (0, 0.25, 0.5, 0.75, 0.9), (40, 22, 12, 12, 16)) * (1 - smooth((r - 0.85) / 0.15))
        bone = bone + self.edge * smooth((r - 0.85) / 0.15)
        lift = self.thin * (16 + bone) * (up - 0.5) - bone / 2 - (45 if r < -0.1 else 0) + grow * self.bulge
        return self.sheet(max(r, 0)) + (min(r, 0) * 680 + out * (18 * self.bulge - 8))[:, None] * d + lift[:, None] * n

    def above(self, q):
        """Distance of points from where the skin ends in the plate, positive outward and far below zero beside it."""
        i = self.near.query(q)[1]
        r = q - self.seam[i]
        up = np.einsum("ij,ij->i", r, self.outward[i])
        beside = np.sqrt(np.maximum(0, np.einsum("ij,ij->i", r, r) - up**2))
        return up - 1.5 * np.maximum(0, beside - 12)

    def meets(self, q, most):
        """How many degrees the head alone can be raised until the plate comes close to each point, at most this many."""
        angles = np.linspace(0, most, 19)
        c, s = np.cos(np.deg2rad(angles)), np.sin(np.deg2rad(angles))
        gap = np.array([-8 - self.above(q @ np.array([(a, 0, -b), (0, 1, 0), (b, 0, a)])) for a, b in zip(c, s)])
        i = np.where((gap <= 0).any(0), (gap <= 0).argmax(0), len(angles) - 1).clip(1)
        before, after = gap[i - 1, np.arange(len(q))], gap[i, np.arange(len(q))]
        share = np.clip(before / np.maximum(1e-6, before - after), 0, 1)
        return np.where((gap <= 0).any(0), angles[i - 1] + share * (angles[i] - angles[i - 1]), most)


class Head:
    """Skull, cheeks and closed jaws without the frill and the horns, in the axes of the head."""

    def __init__(self, position, tilt):
        c, s = np.cos(np.deg2rad(tilt)), np.sin(np.deg2rad(tilt))
        self.position, self.axes = position, np.array([(c, 0, s), (0, 1, 0), (-s, 0, c)])
        rows = np.array(HEAD, float)
        self.loft = Loft(*sections(rows), step=5)
        line = np.array(BROW_HORN, float)[:, :3]
        forward = line[1] - line[0]
        # The horn curves in one plane. Its section is an oval with the long axis in that plane.
        side = np.linalg.svd(line - line.mean(0))[2][2]
        self.horn = line[0], forward / np.linalg.norm(forward), side
        self.frill = Frill()

    def inside(self, p):
        return (p - self.position) @ self.axes

    def outside(self, q):
        return q @ self.axes.T + self.position

    def distance(self, q):
        x, y, z = q[:, 0], np.abs(q[:, 1]), q[:, 2]
        d = self.loft.distance(x, y, z)
        # The skin rises to the sheath of the brow horn and ends inside it.
        base, axis, side = self.horn
        r = np.column_stack((x, y, z)) - base
        up, oval = r @ axis, np.sqrt(1.18)
        radius = np.hypot(r @ np.cross(axis, side) / oval, r @ side * oval)
        stump = radius - np.interp(up, (-200, -60, -6, 12, 28), (104, 108, 102, 90, 78))
        d = join(d, np.maximum(stump, np.maximum(up - 28, -160 - up)), 70)
        for *center, a, b, c, rise in RELIEF:
            u, v, w = (x - center[0]) / a, (y - center[1]) / b, (z - center[2]) / c
            d = d - rise * np.exp(-u * u - v * v - w * w)
        return d


def triangles(quads):
    return [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]


def normals(points, faces):
    a, b, c = (points[faces[:, i]] for i in range(3))
    n = np.zeros_like(points)
    np.add.at(n, faces.ravel(), np.repeat(np.cross(b - a, c - a), 3, axis=0))
    return n / np.maximum(1e-9, np.linalg.norm(n, axis=1))[:, None]


class Hide:
    """The skin of trunk, tail, neck and legs as one closed net. The legs grow out of openings in the trunk's sides."""

    def __init__(self, body, pads):
        self.body, self.pads = body, pads
        self.count, self.points = 0, []
        self.trunk_rings()
        self.rows, self.bridge, self.turn = {}, {}, {}
        for limb in LEGS:
            self.grow(limb)
        self.points = np.concatenate(self.points)
        # The partner of each point on the other side of the animal.
        self.twin = np.arange(self.count)
        self.twin[self.index[self.index >= 0]] = self.index[:, -np.arange(SPOKES) % SPOKES][self.index >= 0]
        for limb in LEGS:
            left, right = self.rows["left", limb], self.rows["right", limb]
            self.twin[left], self.twin[right] = right, left
        self.settle()
        for (side, limb), rows in self.rows.items():
            low, sign = rows[self.bridge[limb] :].ravel(), (1, 1 if side == "left" else -1, 1)
            self.points[low] = clear(limb, self.points[low] * sign, pads) * sign
        self.normals = self.even(normals(self.points, np.array(triangles(self.quads))))

    def add(self, points):
        self.points.append(points)
        self.count += len(points)
        return np.arange(self.count - len(points), self.count)

    def even(self, values):
        """The mean of both sides, so that they mirror each other exactly."""
        return (values + values[self.twin] * (1, -1, 1)) / 2

    def trunk_rings(self):
        body, head = self.body, self.body.head
        x = np.concatenate([np.linspace(a, b, n, endpoint=False) for a, b, n in RINGS])
        x += body.carry(x)[:, 0]
        ends = np.cumsum([n for *_, n in RINGS])
        self.openings = {"hind": (ends[2], ends[3], 3, 14), "fore": (ends[4], ends[5], 4, 13)}
        centers = np.column_stack((x, 0 * x, body.trunk.center(x)[:, 1]))
        # The rings of the neck turn step by step into the plane across the head and go on under the face.
        first = RINGS[-1][1] + body.carry([RINGS[-1][1]])[0, 0]
        first = np.array([first, 0, body.trunk.center(np.array([first]))[0, 1]])
        last = head.outside(np.array([(0, 0, -45), (30, 0, -45), (85, 0, -45), (170, 0, -60)]))
        t = np.arange(NECK) / NECK
        self.border = len(x) + NECK
        centers = np.vstack((centers, first + t[:, None] * (last[0] - first), last))
        tilt = np.concatenate((0 * x, t, np.ones(4))) * np.arcsin(head.axes[0, 2])
        half = SPOKES // 2
        angle = np.linspace(-np.pi / 2, np.pi / 2, 241)
        rings, self.lengths, self.places = [], [], []
        for center, turn in zip(centers, tilt):
            ray = np.column_stack((np.sin(angle) * np.sin(turn), np.cos(angle), np.sin(angle) * np.cos(turn)))
            p = leave(body.core, np.tile(center, (241, 1)), ray, 1100, 12)
            length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            at = np.linspace(0, length[-1], half + 1)
            upper = length >= at[BEND]
            step = np.gradient(p[upper], axis=0)
            bend = np.unwrap(np.arctan2(step @ ray[-1], step[:, 1]))
            bend = np.maximum.accumulate(gaussian_filter1d(bend, 4))
            share = (length[upper] - at[BEND]) / (length[-1] - at[BEND]) + 0.8 * (bend - bend[0]) / (bend[-1] - bend[0])
            at[BEND:] = np.interp(np.linspace(0, share[-1], half + 1 - BEND), share, length[upper])
            left = np.column_stack([np.interp(at, length, q) for q in p.T])
            left[[0, -1], 1] = 0
            rings.append(np.concatenate((left, left[1:-1][::-1] * (1, -1, 1))))
            self.lengths.append(length)
            self.places.append(at)
        self.centers, self.ring_angles = centers, angle
        n = len(rings)
        hidden = np.zeros((n, SPOKES), bool)
        for i0, i1, k0, k1 in self.openings.values():
            hidden[i0 + 1 : i1, k0 + 1 : k1] = hidden[i0 + 1 : i1, SPOKES - k1 + 1 : SPOKES - k0] = True
        self.index = np.full((n, SPOKES), -1)
        self.index[~hidden] = self.add(np.array(rings)[~hidden])
        self.ring_of = np.repeat(np.arange(n), SPOKES).reshape(n, SPOKES)[~hidden]
        self.spoke_of = np.tile(np.arange(SPOKES), n).reshape(n, SPOKES)[~hidden]
        inner = [(i, k) for i0, i1, k0, k1 in self.openings.values() for i in range(i0, i1) for k in range(k0, k1)]
        inner = {*inner, *((i, SPOKES - 1 - k) for i, k in inner)}
        self.trunk = [
            [
                self.index[i, k],
                self.index[i, (k + 1) % SPOKES],
                self.index[i + 1, (k + 1) % SPOKES],
                self.index[i + 1, k],
            ]
            for i in range(n - 1)
            for k in range(SPOKES)
            if (i, k) not in inner
        ]

    def grow(self, limb):
        """Rows of points from the opening down to the sole."""
        body = self.body
        i0, i1, k0, k1 = self.openings[limb]
        path = [(i1, k) for k in range(k0, k1)] + [(i, k1) for i in range(i1, i0, -1)]
        path += [(i0, k) for k in range(k1, k0, -1)] + [(i, k0) for i in range(i0, i1)]
        sides = (k1 - k0, i1 - i0) * 2
        turn = np.concatenate([(q - 0.5 + np.arange(m) / m) * np.pi / 2 for q, m in enumerate(sides)])
        if limb == "hind":
            z = np.array(
                [950, 872, 794, 718, 646, 580, 522, 472, 426, 380, 334, 290, 248, 209, 173, 140, 109, 82, 58, 36, 18, 6]
            )
            path_xyz, tilt, bridge = np.column_stack((body.legs[limb].center(-z), z)), 0 * z, 10
        else:
            z = np.array(
                [830, 775, 725, 675, 620, 560, 500, 440, 384, 332, 284, 240, 202, 168, 138, 112, 89, 67, 45, 23, 6]
            )
            level = np.array([0.72, 0.84]) * body.arm_length
            across, y = body.arm.center(level).T
            upper = body.joints["fore_upper"] + level[:, None] * body.arm_line + across[:, None] * body.arm_front
            upper[:, 1] = y
            lower = np.column_stack((body.legs[limb].center(-z), z))
            path_xyz = np.vstack((upper, (upper[-1] + lower[0]) / 2, lower))
            slope = np.arctan2(-body.arm_front[2], body.arm_front[0])
            tilt, bridge = np.concatenate((slope * np.array([1, 0.85, 0.58, 0.3, 0.1]), np.zeros(len(z) - 2))), 7
        # Toward the foot more of the points gather at its front, where the toes are, and at the two outer fingers.
        way = np.linspace(0, np.pi, 181)
        crowd = np.cumsum(1 + 1.1 * np.exp(-(((way - 1.95) / 0.42) ** 2)) + 0.5 * np.exp(-(((way - 1.1) / 0.3) ** 2)))
        crowd = np.pi * (crowd - crowd[0]) / (crowd[-1] - crowd[0])
        rows = []
        for center, slope in zip(path_xyz, tilt):
            low = smooth((650 - center[2]) / 450)
            around = turn - 0.45 * low * np.sin(turn)
            if limb == "fore":
                outer = (around > 0) & (around < np.pi)
                around[outer] += low * (np.interp(around[outer], crowd, way) - around[outer])
            ray = np.outer(np.cos(around), (np.cos(slope), 0, -np.sin(slope))) + np.outer(np.sin(around), (0, 1, 0))
            rows.append(leave(lambda q: body.leg(limb, q), np.tile(center, (len(turn), 1)), ray, 700, 8))
        start = self.points[0][[self.index[i, k] for i, k in path]]
        rows = [start + (rows[0] - start) * t for t in np.arange(1, bridge) / bridge] + rows
        self.bridge[limb], self.turn[limb] = bridge, np.abs(turn)
        for side, sign in (("left", 1), ("right", -1)):
            loop = np.array([self.index[i, sign * k % SPOKES] for i, k in path])
            self.rows[side, limb] = np.array([loop] + [self.add(row * (1, sign, 1)) for row in rows])

    def leg_quads(self, side, limb, rows=None):
        t = self.rows[side, limb][: rows and rows + 1]
        a, b, c, d = np.roll(t[:-1], -1, 1), t[:-1], t[1:], np.roll(t[1:], -1, 1)
        quads = np.stack((a, b, c, d) if side == "left" else (d, c, b, a), axis=-1)
        return quads.reshape(-1, 4).tolist()

    def settle(self):
        """Bring the net onto the common surface and even it out where a leg leaves the trunk."""
        self.quads = self.trunk + [q for key in self.rows for q in self.leg_quads(*key)]
        q = np.array(self.quads)
        a, b = np.concatenate((q, np.roll(q, -1, 1))).ravel(), np.concatenate((np.roll(q, -1, 1), q)).ravel()
        net = coo_matrix((np.ones(len(a)), (a, b)), shape=(self.count, self.count)).tocsr()
        net.data[:] = 1
        self.net = net
        ease = np.zeros(self.count)
        for (_, limb), rows in self.rows.items():
            ease[rows[: self.bridge[limb] + 1]] = 1
        for _ in range(3):
            ease = np.maximum(ease, 0.75 * np.maximum.reduceat(ease[net.indices], net.indptr[:-1]))
        for rows in self.rows.values():
            ease[rows[-14:]] = 0
        ease[self.index[[0, -1]]] = 0
        p = onto(self.body.distance, self.points, 6)
        move = np.flatnonzero(ease > 0.01)
        for _ in range(25):
            mean = net @ p / np.asarray(net.sum(1))
            p += 0.6 * ease[:, None] * (mean - p)
            p[move] = onto(self.body.distance, p[move], 2)
            p = self.even(p)
        self.points = self.even(onto(self.body.distance, p, 3))

    def weights(self):
        """Share of each bone in every point. A joint bends the skin over a distance that grows with the limb."""
        p, j = self.points, self.body.joints
        x, side = p[:, 0], np.abs(p[:, 1])

        def step(distance, reach):
            return smooth(0.5 + distance / (2 * reach))

        steps = [step(x - j[bone][0], reach) for bone, reach in AXIAL_JOINTS.items()]
        # Skin that the frill would reach when the head is raised follows the head, the more the sooner it is reached.
        q = self.body.head.inside(p)
        near = np.flatnonzero((np.abs(q[:, 0] + 450) < 550) & (q[:, 2] > -400))
        follow = np.zeros(len(p))
        follow[near] = 1 - self.body.head.frill.meets(q[near], RAISED) / RAISED
        for _ in range(3):
            follow = np.maximum(follow, 0.6 * np.maximum.reduceat(follow[self.net.indices], self.net.indptr[:-1]))
        steps.append(np.maximum(smooth((q[:, 0] + 430) / 370), follow))
        shares, rest = {}, 1
        for bone, front in zip(("caudals_3", "caudals_2", "caudals_1", "trunk", "cervicals", "skull"), [*steps, 0]):
            shares[bone] = rest * (1 - front)
            rest = rest * front
        trunk, *legs = self.body.parts(p)
        mirrored = np.column_stack((x, side, p[:, 2]))
        leg = {}
        for limb, distance, other in zip(("fore", "hind"), legs, legs[::-1]):
            share = step(np.minimum(trunk, other) - distance, 260) * smooth(side / 150)
            upper, lower, foot = (j[n] for n in JOINTS if n.startswith(limb))
            bend = (lower - upper) / np.linalg.norm(lower - upper) + (foot - lower) / np.linalg.norm(foot - lower)
            knee = step((mirrored - lower) @ (bend / np.linalg.norm(bend)), 150 if limb == "fore" else 175)
            ankle = step(foot[2] - p[:, 2], 120 if limb == "fore" else 140)
            for bone, part in zip(
                ("upper", "lower", "manus" if limb == "fore" else "pes"), (1 - knee, knee * (1 - ankle), knee * ankle)
            ):
                for name, sign in (("left", 1), ("right", -1)):
                    leg[f"{name}_{limb}_{bone}"] = share * part * (sign * p[:, 1] > 0)
        legs = sum(leg.values())
        return {**{bone: share * (1 - legs) for bone, share in shares.items()}, **leg}

    def texture(self):
        """Unfold the trunk from belly to spine and each leg along its length, both to the scale of the hide."""
        p = self.points
        half = np.array([length[-1] for length in self.lengths])
        rings = np.arange(len(half))
        ring_x = self.centers[:, 0]
        at = np.interp(p[:, 0], ring_x, rings)
        trunk = len(self.ring_of)
        neck = self.ring_of > self.openings["fore"][1]
        at[:trunk][neck] = self.ring_of[neck]
        center = np.interp(at, rings, self.centers[:, 2])
        angle = np.arctan2(p[:, 2] - center, np.abs(p[:, 1]))
        table = np.array(
            [np.interp(self.ring_angles, self.ring_angles, length - length[-1] / 2) for length in self.lengths]
        )
        where = (at, (angle + np.pi / 2) / (self.ring_angles[1] - self.ring_angles[0]))
        up = map_coordinates(table, where, order=1, mode="nearest")
        ring, spoke = self.ring_of[neck], np.abs((self.spoke_of[neck] + SPOKES // 2) % SPOKES - SPOKES // 2)
        up[:trunk][neck] = np.array(self.places)[ring, spoke] - half[ring] / 2
        along = np.interp(at, rings, ring_x)
        for (_, limb), rows in self.rows.items():
            fore = limb == "fore"
            top, low = (1300, 720) if fore else (1750, 950)
            q = p[rows]
            # Height above the foot, and on its slope the length along the skin.
            down = top - q[..., 2]
            slope = np.linalg.norm(np.diff(q, axis=0, prepend=q[:1]), axis=2) - np.diff(down, axis=0, prepend=down[:1])
            down += gaussian_filter1d(np.cumsum(slope * (q[..., 2] < 400), axis=0), 2, axis=1, mode="wrap")
            # Length around the leg from the front backward on both sides.
            around = np.cumsum(np.linalg.norm(np.diff(q, axis=1, prepend=q[:, -1:]), axis=2), axis=1)
            girth = around[:, -1:]
            around = np.abs((around - around[:, [self.turn[limb].argmin()]] + girth / 2) % girth - girth / 2)
            across = girth / 4 - around
            middle = (q[..., 0].max(1) + q[..., 0].min(1))[:, None] / 2
            fade = (
                smooth((top - q[..., 2]) / (top - low)) * smooth(np.arange(len(q)) / (self.bridge[limb] + 2))[:, None]
            )
            sign = 1 if fore else -1
            along[rows] = (1 - fade) * along[rows] + fade * (middle + sign * down)
            up[rows] = (1 - fade) * up[rows] + fade * (sign * across - 200)
        return np.column_stack(texture(along, up))

    def cut(self, builder):
        """Fill the named skins. At a border each one goes on below its neighbor, so that both shade alike."""
        weights, uv = self.weights(), self.texture()
        opening = {key: rows[0] for key, rows in self.rows.items()}
        parts = {("axial", None): (self.trunk + [q for key in self.rows for q in self.leg_quads(*key, 2)], {})}
        for key, rows in self.rows.items():
            parts["axial", None][1].update({**dict.fromkeys(rows[1], 0.6), **dict.fromkeys(rows[2], 25)})
            near = {*opening[key]}
            once = [q for q in self.trunk if near.intersection(q)]
            ring = {i for q in once for i in q} - near
            twice = [q for q in self.trunk if ring.intersection(q) and q not in once]
            far = {i for q in twice for i in q} - near - ring
            parts[key] = once + twice + self.leg_quads(*key), {**dict.fromkeys(ring, 0.6), **dict.fromkeys(far, 25)}
        for i, depth in zip(range(1, 4), (0.6, 22, 45)):
            parts["axial", None][1].update(dict.fromkeys(self.index[self.border + i], depth))
        for (side, limb), (quads, depth) in parts.items():
            surface = builder.surface(side if limb is None else f"{side}_{limb}", "hide")
            faces = triangles(quads)
            ends = (
                [self.index[0][::-1], self.index[-1]]
                if limb is None
                else [self.rows[side, limb][-1][:: 1 if side == "right" else -1]]
            )
            used, faces = np.unique(faces, return_inverse=True)
            number = dict(zip(used, range(len(used))))
            sunk = np.array([depth.get(i, 0) for i in used])
            points, coordinates = self.points[used] - sunk[:, None] * self.normals[used], uv[used]
            shares = {bone: share[used] for bone, share in weights.items()}
            faces = [tuple(f) for f in faces.reshape(-1, 3)]
            for ring in ends:
                ring = np.array([number[i] for i in ring])
                if limb:
                    # The sole has points of its own, with the hide seen from below: its edge and a ring inside it.
                    edge, n = points[ring], len(ring)
                    inner = edge.mean(0) + 0.75 * (edge - edge.mean(0))
                    inner[:, 2] = clear(
                        limb, np.column_stack((inner[:, 0], np.abs(inner[:, 1]), np.full(n, 6))), self.pads
                    )[:, 2]
                    points = np.vstack((points, edge, inner))
                    x, y = points[-2 * n :, :2].T
                    coordinates = np.vstack((coordinates, np.column_stack(texture(x, np.abs(y) - 700))))
                    shares = {bone: np.concatenate((share, share[ring], share[ring])) for bone, share in shares.items()}
                    ring = np.arange(len(points) - n, len(points))
                    a, b = ring, np.roll(ring, -1)
                    faces += [*zip(a, a - n, b - n), *zip(a, b - n, b)]
                faces += [(len(points), a, b) for a, b in zip(ring, np.roll(ring, -1))]
                points = np.vstack((points, points[ring].mean(0)))
                coordinates = np.vstack((coordinates, coordinates[ring].mean(0)))
                shares = {bone: np.append(share, share[ring].mean()) for bone, share in shares.items()}
            surface.vertices = list((points + self.body.origin) / 1000)
            surface.texcoords, surface.faces = coordinates, faces
            for bone, share in shares.items():
                if share.max() > 1e-5:
                    surface.weights[bone] = [(i, w) for i, w in enumerate(share) if w > 1e-5]


def tube(rings, ends=None):
    """Points and faces of a closed body through rings of points. Both ends close at a point."""
    rings = np.asarray(rings, float)
    m, n = rings.shape[:2]
    points = np.vstack((rings.reshape(-1, 3), (rings[0].mean(0), rings[-1].mean(0)) if ends is None else ends))
    i, k = (index.ravel() for index in np.indices((m - 1, n)))
    a, b = i * n + k, i * n + (k + 1) % n
    one, two = np.arange(n), (np.arange(n) + 1) % n
    first, last = np.full(n, m * n), np.full(n, m * n + 1)
    faces = [(a, b, b + n), (a, b + n, a + n), (first, two, one), (last, one + (m - 1) * n, two + (m - 1) * n)]
    faces = np.vstack([np.column_stack(f) for f in faces])
    a, b, c = (points[faces[:, i]] for i in range(3))
    outward = np.einsum("ij,ij", a - points.mean(0), np.cross(b - points.mean(0), c - points.mean(0))) > 0
    return points, faces if outward else faces[:, ::-1]


def mirror(halves):
    """Complete half rings that start and end on the midline."""
    halves = np.array(halves, float)
    halves[:, [0, -1], 1] = 0
    return np.concatenate((halves, halves[:, -2:0:-1] * (1, -1, 1)), axis=1)


def points_along(line, shares):
    """Points at shares of the length of a line."""
    line = np.asarray(line, float)
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    return np.column_stack([np.interp(np.asarray(shares) * length[-1], length, c) for c in line.T])


class Face:
    """The rigid parts of the head in its own axes: face, lower jaw, beak, frill and horns."""

    def __init__(self, body, hide, jaw):
        self.head, self.hide, self.jaw = body.head, hide, jaw
        self.field = lambda q: body.core(self.head.outside(q))
        self.meshes = {}
        self.cheeks()
        self.beak("upper_beak", *UPPER_BEAK, 6)
        self.beak("predentary_sheath", *LOWER_BEAK, 3)
        self.frill()
        self.horns()

    def add(self, name, rings, ends=None, uv=None):
        points, faces = tube(rings, ends)
        if uv is not None:
            uv = np.asarray(uv)
            uv = np.column_stack(texture(*np.vstack((uv.reshape(-1, 2), uv[0].mean(0), uv[-1].mean(0))).T))
        self.meshes[name] = points, faces, uv

    def gaping(self, q, line):
        """Greatest distance from the skin of the closed face that points of the lower jaw reach while the mouth opens.

        It counts only as long as they are above the line of the mouth, where the face covers them."""
        far = []
        for angle in np.deg2rad(np.linspace(0, GAPE, 6)):
            c, s = np.cos(angle), np.sin(angle)
            p = (q - self.jaw) @ np.array([(c, 0, -s), (0, 1, 0), (s, 0, c)]) + self.jaw
            far.append(np.where(p[:, 2] > np.interp(p[:, 0], *line), self.field(p), -1000))
        return np.max(far, axis=0)

    def cheeks(self):
        """Face and lower jaw meet in the line of the mouth, where each goes on inside the other."""
        hide, head, half = self.hide, self.head, SPOKES // 2
        angle = np.linspace(-np.pi / 2, np.pi / 2, 241)
        ray = np.column_stack((0 * angle, np.cos(angle), np.sin(angle)))
        origin = hide.centers[hide.border, 0]
        faces, face_uv, jaws, jaw_uv = [], [], [], []
        # The first rings of both repeat those of the hide, with a point between each two of theirs.
        for i, depth in ((-2, 25), (-1, 1.5), (0, 0)):
            ids = hide.index[hide.border + i, : half + 1]
            ring, normal = head.inside(hide.points[ids]), hide.normals[ids] @ head.axes
            spokes, length = np.arange(half + 1), hide.lengths[hide.border + i][-1]
            upper = np.r_[np.arange(2 * half, 2 * CHEEK - 1, -1) / 2, CHEEK - 0.6, CHEEK - 0.9, CHEEK - 0.9]
            lower = np.r_[np.arange(2 * CHEEK + 1) / 2, CHEEK + 0.45, CHEEK + 0.6, CHEEK + 0.9, CHEEK + 1.2]
            for shares, sunk, rings, coordinates in (
                (upper, np.r_[0 * upper[:-3], 0.6, 25, 25], faces, face_uv),
                (lower, np.r_[0 * lower[:-4], 1, 14, 20, 26], jaws, jaw_uv),
            ):
                q = np.column_stack([np.interp(shares, spokes, c) for c in (ring - depth * normal).T])
                q -= sunk[:, None] * np.column_stack([np.interp(shares, spokes, c) for c in normal.T])
                uv = np.column_stack((0 * shares + hide.centers[hide.border + i, 0], (shares / half - 0.5) * length))
                if rings is jaws:
                    q, uv = np.vstack((q, q[-1] * (1, 0, 1))), np.vstack((uv, uv[-1]))
                rings.append(q)
                coordinates.append(uv)
        mouth = np.vstack((faces[-1][-4, ::2], MOUTH))

        def covered(q, depth=14):
            return onto(lambda q: np.maximum(self.field(q) + depth, self.gaping(q, mouth.T) + min(5, depth)), q, 12)

        for ring in jaws[1:]:
            ring[-4:-1] = covered(ring[-4:-1])
        lap = 24
        for x in FACE_RINGS:
            center = (x, 0, head.loft.center(np.array([x]))[0, 1])
            p = leave(self.field, np.tile(center, (241, 1)), ray, 700, 6)
            length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]

            def skin(s, depth):
                q = np.column_stack([np.interp(s, length, c) for c in p.T])
                return onto(self.field, q, 2, depth), np.column_stack((0 * s + origin + x, s - length[-1] / 2))

            line = np.interp(x, *mouth.T)
            height = np.maximum.accumulate(p[:, 2])
            lip = np.interp(line, height, length)
            groove = 7 * smooth((x - 540) / 70)
            s = np.r_[np.linspace(length[-1], lip, 2 * (half - CHEEK) + 1), lip - lap, lip - 1.6 * lap]
            under = groove + 11 * smooth((x - 748) / 20)
            q, uv = skin(s, np.r_[0 * s[:-3], under, under + 1, 22])
            faces.append(np.vstack((q, (x, 0, line + 12))))
            face_uv.append(np.vstack((uv, uv[-1])))
            if x > 945:
                continue
            # Behind the corner of the mouth the skin of the jaw reaches far enough up to close the opened cheek.
            reach = 60 + 0.38 * np.clip(x - 127, 0, 473) * (1 - smooth((x - 560) / 80))
            s = np.r_[
                np.linspace(0, lip - lap, 2 * CHEEK),
                lip,
                lip + lap,
                np.interp(line + 28 + (reach - 28) * np.array([0.2, 0.55, 1]), height, length),
            ]
            # Under the horn of the beak the skin lies deeper.
            z, border = np.interp(s, length, p[:, 2]), np.array(LOWER_BEAK[0][4:], float)
            horn = 14 * smooth((x - np.interp(-z, -border[:, 1], border[:, 0]) - 2) / 14)
            q, uv = skin(s, np.r_[0 * s[:-5], groove, groove + 1, 14, 18, 26] + horn)
            if x < 640:
                q[-4:-3], q[-3:] = covered(q[-4:-3], groove + 1), covered(q[-3:])
            jaws.append(np.vstack((q, (x, 0, q[-1, 2]))))
            jaw_uv.append(np.vstack((uv, uv[-1])))
        # Even out the net of the face around the sockets and the horns.
        faces, n = np.array(faces), 2 * (half - CHEEK)
        for _ in range(8):
            wide = np.concatenate((faces[:, 1:2] * (1, -1, 1), faces), axis=1)
            mean = (wide[2:-2, 1 : n + 1] + wide[4:, 1 : n + 1] + wide[3:-1, :n] + wide[3:-1, 2 : n + 2]) / 4
            moved = 0.4 * faces[3:-1, :n] + 0.6 * mean
            faces[3:-1, :n] = onto(self.field, moved.reshape(-1, 3), 1).reshape(moved.shape)
        for name, rings, uv in (("cranium", faces, face_uv), ("lower_jaw", jaws, jaw_uv)):
            uv = np.array(uv)
            uv = np.concatenate((uv, uv[:, -2:0:-1]), axis=1)
            # Both split their quadrilaterals like the hide, so that they agree along the common lines.
            order = slice(None, None, -1 if name == "cranium" else 1)
            self.add(name, mirror(rings)[order], uv=uv[order])

    def beak(self, name, border, keel, thickness):
        """A horn sheath between its border on the side of the head and its keel on the midline."""
        rows = np.linspace(0, 1, 21)
        upper = name == "upper_beak"
        border, keel = (np.insert(points_along(line, rows), 1, 0, axis=1) for line in (border, keel))
        if upper:
            keel = onto(self.field, keel, 6, -thickness)
        share = np.sin(np.linspace(np.pi / 2, 0, 9))[:, None]
        rings = []
        for edge, front in zip(border[1:-1], keel[1:-1]):
            start = edge + (front - edge) * share
            q = leave(lambda p: self.field(p) - thickness, start, np.tile((0.0, 1, 0), (len(share), 1)), 220, 3)
            if not upper:
                # The lower beak closes inside the upper one and ends in a rounded keel.
                q[:, 1] -= 13 * np.exp(-(((q[:, 2] + 200) / 32) ** 2))
                q[:, 1] *= np.sqrt(1 - share[:, 0] ** 4)
            inner = edge + 0.06 * (front - edge) + (0, max(3, q[-1, 1] - 15), 0)
            q = np.vstack((q, inner))
            q[0, 1] = 0
            rings.append(np.vstack((q, q[:0:-1] * (1, -1, 1))))
        self.add(name, rings, ends=keel[[0, -1]])

    def frill(self):
        frill, rows, coordinates = self.head.frill, [], []

        def row(r, *place):
            rows.append(frill.row(r, *place))
            turn, radius = np.abs(frill.at) / 1500, 840 + 600 * r
            shade = 260 * (1 - smooth(max(r, 0) / 0.6)) * np.sin(turn)
            coordinates.append(np.column_stack((1900 + radius * np.cos(turn), 850 - radius * np.sin(turn) + shade)))

        for r in (-0.16, -0.03, 0.1, 0.23, 0.37, 0.51, 0.65, 0.78, 0.88):
            row(r, 1)
        row(0.955, 1, 0.5, 6)
        row(1, 0.9, 1)
        row(1, 0.5, 1.4)
        row(1, 0.12, 1)
        for r in (0.92, 0.68, 0.45, 0.22, 0, -0.12):
            row(r, 0)
        rings = np.stack(rows, axis=1)
        # At the cheek the plate has a rounded corner and tapers to a straight edge, which closes without a fold.
        for i, share, length in ((0, 0.9, 0.82), (1, 0.5, 0.92), (2, 0, 0.975)):
            for ring in (rings[i], rings[-1 - i]):
                start, line = ring[0].copy(), ring[11] - ring[0]
                along = ((ring - start) @ line / (line @ line))[:, None] * line
                ring += share * (start + along - ring) + (length - 1) * along
        self.add("solid_frill", rings, uv=np.stack(coordinates, axis=1))

    def horns(self):
        turn = np.arange(20) * np.pi / 10
        table = np.array(BROW_HORN, float)
        axis = table[:, :3]
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(axis, axis=0), axis=1))]
        at = np.linspace(0, length[-1], 15)
        center = CubicSpline(length, axis, axis=0)
        width = PchipInterpolator(length, table[:, 3])(at) / 2
        # The oval section turns into a circle at the tip.
        side = self.head.horn[2]
        forward = center(at, 1) / np.linalg.norm(center(at, 1), axis=1)[:, None]
        oval = np.sqrt(np.linspace(1.18, 1, len(at)))
        a, b = np.cross(forward, side) * (width * oval)[:, None], side * (width / oval)[:, None]
        rings = center(at)[:, None] + a[:, None] * np.cos(turn)[:, None] + b[:, None] * np.sin(turn)[:, None]
        # The skin ends inside the sheath, whose lower edge lies on it.
        rings[0] = self.seat(rings[0], np.tile(forward[0], (20, 1)))
        rings, ends = self.rim(rings, center(length[-1]) + 7 * forward[-1])
        z, front, rear, half = np.array(NOSE_HORN, float).T[..., None]
        nose = np.stack(
            np.broadcast_arrays((front + rear) / 2 + (front - rear) / 2 * np.cos(turn), half * np.sin(turn), z), axis=-1
        )
        lift = self.seat(np.tile((770.0, 0, 110), (20, 1)), nose[0] - (770, 0, 110)) - nose[0]
        lift = (lift + lift[-np.arange(20)] * (1, -1, 1)) / 2
        nose += (np.linspace(1, 0, len(nose)) ** 1.5)[:, None, None] * lift
        (x, z), (wide, high), tip, widths = CHEEK_HORN
        # The footprint is widest near its upper end.
        foot = np.column_stack(
            (x + wide * np.cos(turn) * (0.9 + 0.3 * np.sin(turn)), 0 * turn, z + high * np.sin(turn))
        )
        foot = self.seat(foot, np.tile((0.0, 1, 0), (20, 1)))
        middle = foot.mean(0)
        cheek = np.array([middle + (tip - middle) * s + (foot - middle) * w for s, w in widths])
        self.add("nasal_core_profile", *self.rim(nose, (826, 0, 384)))
        for name, sign in (("left", (1, 1, 1)), ("right", (1, -1, 1))):
            self.add(name + "_brow_horn", rings * sign, ends=ends * sign)
            self.add(name + "_cheek_horn", *self.rim(cheek * sign, np.multiply(tip, sign)))

    def seat(self, points, rays, height=4):
        """Move points along rays until they lie a little above the skin of the face."""
        skin, faces, _ = self.meshes["cranium"]
        a, b, c = (skin[faces[:, i]] for i in range(3))
        moved = []
        for p, ray in zip(points, rays / np.linalg.norm(rays, axis=1)[:, None]):
            across, side = np.cross(ray, c - a), np.cross(p - a, b - a)
            area = np.einsum("ij,ij->i", b - a, across)
            area[np.abs(area) < 1e-6] = 1e-6
            u, v = np.einsum("ij,ij->i", p - a, across) / area, side @ ray / area
            hit = (u > -1e-6) & (v > -1e-6) & (u + v < 1 + 1e-6)
            moved.append(p + ((np.einsum("ij,ij->i", c - a, side) / area)[hit].max() + height) * ray)
        return np.array(moved)

    def rim(self, rings, tip):
        """Close the lower side of a horn. It turns inward below its edge."""
        middle = rings[0].mean(0)
        inner = middle + 0.8 * (rings[:1] - middle) + 0.15 * (middle - rings[1].mean(0))
        return np.concatenate((inner, rings)), np.array((inner[0].mean(0), tip))


def hoof(length, width, height):
    """A low wedge with a flat sole. Its tip lies at the origin."""
    turn = (np.arange(14) + 0.5) * np.pi / 7
    y, z = np.sign(np.cos(turn)) * np.abs(np.cos(turn)) ** 0.7, np.sign(np.sin(turn)) * np.abs(np.sin(turn)) ** 0.7
    rings = [
        np.column_stack(
            (0 * y + (at - 1) * length, y * half * width, ((low + high) / 2 + z * (high - low) / 2) * height)
        )
        for at, half, low, high in HOOF
    ]
    return tube(rings, ends=((-1.12 * length, 0, 0.6 * height), (0, 0, 0.15 * height)))


def asset(name, points, faces=None, uv=None):
    """A mesh of the model from millimeters. Without faces it is the convex hull of its points."""
    smooth = "" if faces is None else ' smoothnormal="true"'
    lines = [f'    <mesh name="{name}"{smooth} vertex="{format_rows(points / 1000, 6, format_vector)}"']
    if uv is not None:
        lines.append(f'texcoord="{format_rows(uv, 10, format_vector)}"')
    if faces is not None:
        lines.append(f'face="{format_rows(faces, 12, lambda f: " ".join(map(str, f)))}"')
    return "\n          ".join(lines) + "/>"


def corners(points):
    """Corners of the convex hull of points, one in each of 400 evenly spread directions."""
    i = np.arange(400) + 0.5
    x, turn = 1 - i / 200, i * np.pi * (3 - np.sqrt(5))
    directions = np.column_stack((x, np.sqrt(1 - x**2) * np.cos(turn), np.sqrt(1 - x**2) * np.sin(turn)))
    return points[np.unique((points @ directions.T).argmax(axis=0))]


def contact_shapes(builder, meshes, bones, axes):
    """The shapes that touch the ground: the convex hull of all that is visible on a body.

    Such a hull meets level ground exactly where the surface inside it does. The hide belongs to the bone that moves it
    most. Shapes on the midline are the same on both sides, and those of the right side mirror the left ones."""
    hide = {}
    for surface in builder.layers.values():
        shares = np.zeros((len(surface.weights), len(surface.vertices)))
        for row, pairs in zip(shares, surface.weights.values()):
            i, share = np.transpose(pairs)
            row[i.astype(int)] = share
        first = shares.argmax(axis=0)
        for i, bone in enumerate(surface.weights):
            hide.setdefault(bone, []).append(np.array(surface.vertices)[first == i] * 1000 - bones[bone])
    shapes = []
    for name, (bone, parts) in CONTACTS.items():
        points = [meshes[part] - (bones["dentary"] - bones["skull"]) * (bone == "dentary") for part in parts]
        if bone in hide:
            points += [p @ axes if bone == "skull" else p for p in hide[bone]]
        points = np.vstack(points)
        if name.startswith("left_"):
            points = corners(points)
            shapes += [(name, points), (name.replace("left_", "right_"), points * (1, -1, 1))]
        else:
            points = corners(np.vstack((points, points * (1, -1, 1))))
            shapes.append((name, np.unique(np.vstack((points, points * (1, -1, 1))).round(3), axis=0)))
    return shapes


def write_hide(path):
    # HMNS PV.1506 flank (Bell et al. 2022, fig. 9k): polygonal basement
    # scales surround >100 mm feature scales with smaller central prominences.
    # Extent of the patch, pigment and the tones suggesting relief are artistic.
    rng = np.random.default_rng(256878)
    h, w = 608, 1792
    row, col = np.indices((h, w), dtype=float)
    u, v = (col + 0.5) / w, (row + 0.5) / h
    ny, nx = 80, 171
    iy, ix = np.indices((ny, nx))
    centers = np.column_stack(((ix + 0.5 + 0.5 * (iy % 2)).ravel() / nx, (iy + 0.5).ravel() / ny))
    centers += rng.uniform(-0.22, 0.22, centers.shape) / [nx, ny]
    centers %= 1
    distance, nearest = cKDTree(centers * [w, h], boxsize=(w, h)).query(np.dstack((col, row)), k=2)
    edge = np.exp(-(((distance[:, :, 1] - distance[:, :, 0]) / 1.1) ** 2))

    def field(scale):
        f = gaussian_filter(rng.normal(size=(h, w)), scale, mode="wrap")
        return f / f.std()

    clouds = field((38, 64))
    shade = np.clip((v - 0.20) / 0.62 + 0.046 * clouds, 0, 1)
    shade = (shade**2 * (3 - 2 * shade))[:, :, None]
    belly, back = np.array((176, 145, 105)), np.array((99, 93, 72))
    color = belly + shade * (back - belly)
    celltone = rng.uniform(-3, 3, len(centers))[nearest[:, :, 0]]
    relief = 3.1 * clouds + 2.2 * field((5, 8)) + celltone - 8.5 * edge
    # Sparse, larger polygonal scales on the flanks, with a low raised
    # center suggested by a tonal gradient. No dorsal spikes or bristles.
    # The plate spans ~6 m along x. Keep the documented large scales on
    # the trunk flanks only; the head/frill/limb UVs sample ordinary hide.
    features = []
    for center in rng.uniform((0.58, 0.40), (0.77, 0.71), (280, 2)):
        if all(np.linalg.norm((center - other) * (6.03, 3.25)) > 0.17 for other in features):
            features.append(center)
    for a, b in features:
        dx, dy = (u - a) * 6.03, (v - b) * 3.25
        radius = rng.uniform(0.052, 0.068)
        hex_radius = np.maximum(abs(dy), abs(dx) * 0.866 + abs(dy) * 0.5) / radius
        inside = np.clip((1 - hex_radius) / 0.12, 0, 1)
        feature = 2.0 + 12.0 * np.exp(-((dx + 0.002) ** 2 + (dy - 0.003) ** 2) / (0.24 * radius) ** 2)
        relief = relief * (1 - inside) + feature * inside - 6 * np.exp(-(((hex_radius - 1) / 0.06) ** 2))
    pixels = np.uint8(np.clip(np.rint(color + relief[:, :, None]), 0, 255))
    Image.fromarray(pixels).save(path)


def rebuild(path=MODEL):
    xml = path.read_text()
    builder = SkinBuilder(xml)
    bones = builder.bind_positions
    tilt = float(re.search(r'<body name="skull"[^>]* euler="0 (\S+) 0"', xml)[1])
    body = Body(builder, Head(bones["skull"] - bones["left_hind_upper"] * (1, 0, 0), tilt))
    hide = Hide(body, contact_pads(xml, bones))
    hide.cut(builder)
    face = Face(body, hide, bones["dentary"] - bones["skull"]).meshes
    meshes = []
    for name, (points, faces, uv) in face.items():
        # The mandible and its beak turn with the body of the lower jaw.
        shift = bones["dentary"] - bones["skull"] if name in ("lower_jaw", "predentary_sheath") else 0
        meshes.append(asset(name, points - shift, faces, uv))
    for limb, toes in TOES.items():
        meshes += [
            asset(f"{limb}_ungual_{i}", *hoof(*size))
            for i, (*_, width, length, height) in enumerate(toes, 1)
            if (size := (length, width, height))[0]
        ]
    shapes = contact_shapes(builder, {name: mesh[0] for name, mesh in face.items()}, bones, body.head.axes)
    meshes += [asset(name, points) for name, points in shapes]
    skins = builder.xml({}, comment="Massless surfaces at the neutral skeleton.").replace('group="1"', 'group="2"')
    half = np.deg2rad(tilt) / 2
    turned = f'bindquat="{format_vector((np.cos(half), 0, np.sin(half), 0))}"'
    skins = re.sub(r'(<bone body="skull" bindpos="[^"]*" )bindquat="1 0 0 0"', rf"\1{turned}", skins)
    before, rest = xml.split(BEGIN)
    _, after = rest.split(END)
    path.write_text(before + "\n".join([BEGIN, skins, *meshes, END]) + after)
    write_hide(path.with_name("adult_hide.png"))


if __name__ == "__main__":
    rebuild()
