"""Visible octopus anatomy in millimetres, authored in the arms' straight bind pose."""

from math import cos, exp, floor, pi, sin
from xml.etree import ElementTree as ET

import numpy as np

from environments.shared.skin_builder import SkinBuilder

# A single gradient stores the local dark-to-light pigment mixture at each vertex.
# As in the dinosaur surfaces, all colour and skin weights travel inside the MJCF.
PALETTE = {
    "mantle": ((0.245, 0.092, 0.075), (0.89, 0.67, 0.52)),
    "cup": ((0.29, 0.115, 0.095), (0.96, 0.78, 0.67)),
    "iris": ((0.12, 0.076, 0.057), (0.76, 0.56, 0.30)),
    "eye": ((0.018, 0.015, 0.012), (0.14, 0.10, 0.087)),
}
# x, half width, lower z, upper z relative to the 10 mm high arm crown.
# The posterior sac tapers into a wide nuchal region, then the basal arm mass.
BODY_SECTIONS = (
    (-114, 0.1, 14.8, 15.2),
    (-111, 11, 5, 27),
    (-103, 22, -1.0, 34),
    (-88, 29, -4.0, 40),
    (-67, 31.5, -6.0, 42),
    (-49, 28.5, -6.5, 39),
    (-34, 23.4, -6.7, 31),
    (-24, 21.4, -7.2, 26),
    (-16, 21.7, -7.7, 23),
    (-8, 20.5, -7.5, 18.5),
    (0, 16.3, -6.3, 12),
    (7, 9.0, -4.8, 6.1),
    (11, 0.3, -0.2, 0.4),
)


def join_rings(surface, start, rings, count, *, cap=False):
    """Join circular cross sections, with optional end faces for a closed surface."""
    for row in range(rings - 1):
        for j in range(count):
            a = start + row * count + j
            b = start + row * count + (j + 1) % count
            surface.faces.extend(((a, b, b + count), (a, b + count, a + count)))
    if cap:
        end = start + (rings - 1) * count
        for j in range(1, count - 1):
            surface.faces.extend(((start, start + j + 1, start + j), (end, end + j, end + j + 1)))


def mottling(x, y, z, seed=0):
    """A warped field of broad reddish patches over finer broken chromatophore markings."""
    a = 0.12 * x + 1.40 * sin(0.11 * y + seed) + 0.65 * sin(0.21 * z)
    b = 0.16 * y + 0.065 * x + 1.15 * cos(0.17 * z + seed)
    return (
        0.14 * sin(a) * cos(b)
        + 0.085 * sin(1.9 * a + 1.3 * b) * sin(0.38 * z - a)
        + 0.045 * sin(0.61 * x + 0.46 * y + 1.4 * sin(0.37 * z)) * cos(0.51 * z - 0.31 * x)
        + 0.026 * sin(1.13 * x + 0.93 * y - 0.85 * z)
    )


def mantle(builder):
    surface = builder.surface("mantle_head_and_crown", "mantle")
    rows = np.array(BODY_SECTIONS, dtype=float)
    # Hermite interpolation uses derivatives with respect to axial distance rather
    # than section index so the transition into the head keeps its rounded profile.
    derivatives = np.gradient(rows[:, 1:], rows[:, 0], axis=0)
    derivatives[1:-1][np.diff(rows[:, 1:], axis=0)[1:] * np.diff(rows[:, 1:], axis=0)[:-1] <= 0] = 0
    sections = []
    for i in range(len(rows) - 1):
        x = rows[i, 0]
        span = rows[i + 1, 0] - x
        nsteps = max(2, round(span))
        for t in np.arange(nsteps) / nsteps:
            q = t * t * (3 - 2 * t)
            yz = (1 - q) * rows[i, 1:] + q * rows[i + 1, 1:]
            yz += span * t * (1 - t) * ((1 - t) * derivatives[i] - t * derivatives[i + 1])
            sections.append((x + t * span, *yz))
    sections.append(rows[-1])
    n = 120
    angles = np.arange(n) * (2 * pi / n)
    # Place irregular pigment patches in surface coordinates. The angular distance
    # wraps across the seam and is scaled by the local radius of the mantle.
    rng = np.random.default_rng(187)
    patch_x = rng.uniform(-113, 10, 1100)
    patch_angle = rng.uniform(0, 2 * pi, len(patch_x))
    patch_rx = rng.uniform(0.65, 2.3, len(patch_x))
    patch_ry = rng.uniform(0.6, 1.7, len(patch_x))
    patch_tone = rng.choice([-0.21, -0.15, 0.12, 0.19], len(patch_x))
    anchor = builder.bind_positions["arm_crown"]
    for x, width, bottom, top in sections:
        height = (top - bottom) / 2
        pigment = np.zeros(n)
        for j in np.flatnonzero(abs(x - patch_x) < 2 * patch_rx):
            arc = (angles - patch_angle[j] + pi) % (2 * pi) - pi
            d2 = ((x - patch_x[j]) / patch_rx[j]) ** 2 + (arc * width / patch_ry[j]) ** 2
            pigment += patch_tone[j] * np.exp(-1.4 * d2)
        for angle, speckles in zip(angles, pigment):
            c, s = cos(angle), sin(angle)
            y, z = width * c, height * s + (top + bottom) / 2
            tone = mottling(x, y, z)
            # Shallow mantle surface relief and the low fleshy ridge over each eye.
            dorsal = max(0, s)
            roughness = 0.20 * dorsal * sin(0.31 * x + 0.58 * y) * sin(0.52 * z + c)
            brow = 2.8 * exp(-(((x + 16) / 7.8) ** 2) - ((s - 0.62) / 0.23) ** 2)
            y += c * (roughness + brow)
            z += s * (roughness + brow)
            shade = 0.54 - 0.18 * s + (tone + speckles) * (0.50 + 0.50 * dorsal)
            builder.add_point(surface, anchor + [x, y, z], {"arm_crown": 1}, shade)
    join_rings(surface, 0, len(sections), n, cap=True)


def rings_feature(builder, region, mat, origin, u, v, normal, profile, weights, *, spokes=22):
    """A shallow radial surface. Each row sets its ellipse, relief and pigment."""
    surface = builder.surface(region, mat)
    start = len(surface.vertices)
    for rx, ry, relief, tone in profile:
        for j in range(spokes):
            a = 2 * pi * j / spokes
            p = origin + u * (rx * cos(a)) + v * (ry * sin(a)) + normal * relief
            if region == "orbital_folds":
                p += normal * (0.80 * max(0.0, sin(a)) ** 2)
            shade = tone + (0.16 if mat == "iris" else 0.025) * sin(9 * a + 0.3 * cos(5 * a))
            builder.add_point(surface, p, weights, shade)
    join_rings(surface, start, len(profile), spokes)


def eyes(builder):
    anchor = builder.bind_positions["arm_crown"]
    for side in (-1, 1):
        # Orient the aperture laterally and a little dorsally. The outer ridge
        # sinks into the head while the iris and narrow pupil share its axis.
        u = np.array([-side, 0, 0])
        normal = np.array([0, side * 0.855, 0.519])
        v = np.cross(normal, u)
        origin = anchor + [-16.5, side * 17.8, 17.6]
        weights = {"arm_crown": 1}
        rings_feature(
            builder,
            "orbital_folds",
            "mantle",
            origin,
            u,
            v,
            normal,
            [
                (9.7, 6.9, -2.8, 0.47),
                (7.8, 5.3, 0.9, 0.36),
                (6.0, 3.6, 2.2, 0.49),
                (5.1, 2.9, 1.9, 0.18),
                (4.9, 2.65, 1.6, 0.12),
            ],
            weights,
            spokes=36,
        )
        rings_feature(
            builder,
            "irises",
            "iris",
            origin,
            u,
            v,
            normal,
            [(5.0, 2.72, 1.76, 0.23), (4.6, 2.36, 2.1, 0.72), (3.0, 1.28, 2.38, 0.49), (0.01, 0.01, 2.4, 0.52)],
            weights,
            spokes=36,
        )
        rings_feature(
            builder,
            "horizontal_pupils",
            "eye",
            origin,
            u,
            v,
            normal,
            [(4.10, 0.78, 2.20, 0.22), (3.30, 0.70, 2.46, 0.10), (0.01, 0.01, 2.55, 0.15)],
            weights,
            spokes=24,
        )


def funnel(builder):
    # A short ventrolateral exhalant funnel follows living octopus anatomy.
    # The slight leftward turn shows its aperture clear of the tabletop.
    surface = builder.surface("funnel", "mantle")
    anchor = builder.bind_positions["arm_crown"]
    rings = [
        (-35, -11, 4.0, 7.4, 4.5, 0.50),
        (-32, -14, 3.1, 7.0, 4.3, 0.46),
        (-28, -17, 2.5, 6.0, 3.8, 0.50),
        (-23, -19, 1.4, 4.8, 3.4, 0.51),
        (-18, -21, 0.4, 3.6, 2.8, 0.57),
        (-14.6, -22.5, 0.2, 3.2, 2.6, 0.64),
        (-14, -22.8, 0.2, 2.9, 2.3, 0.74),
        (-14.4, -22.6, 0.2, 2.4, 1.8, 0.28),
        (-18, -21.0, 0.4, 1.8, 1.0, 0.09),
        (-19.5, -20.4, 0.7, 0.1, 0.1, 0.06),
    ]
    spokes = 24
    for x, y, z, ry, rz, shade in rings:
        for j in range(spokes):
            a = 2 * pi * j / spokes
            p = anchor + [x + 0.40 * ry * cos(a), y + 0.92 * ry * cos(a), z + rz * sin(a)]
            builder.add_point(surface, p, {"arm_crown": 1}, shade + 0.04 * cos(5 * a))
    join_rings(surface, 0, len(rings), spokes, cap=True)


def arm_weights(x, arm, count, link_length):
    # Adjacent bones share the skin around each hinge. At each segment centre
    # all the weight belongs to the segment itself.
    t = float(np.clip(x / link_length - 0.5, 0, count - 1))
    i = floor(t)
    if i == count - 1:
        return {f"arm{arm}_{i}": 1}
    return {f"arm{arm}_{i}": 1 - (t - i), f"arm{arm}_{i + 1}": t - i}


def arm_surface(builder, arm, count, link_length, radius):
    length = count * link_length
    anchor = builder.bind_positions[f"arm{arm}_0"]
    surface = builder.surface(f"arm{arm}", "mantle")
    # Twisting the flattened oral face along a curled arm makes the paired rows
    # visible from different angles. The active straight arm stays flat for the trial.
    roll = 0 if arm == 0 else 0.64 * (-1) ** arm
    spokes = 18
    stations = np.r_[-9.0, -7.0, -5.0, -3.0, -1.0, np.linspace(0, length, 104)]
    for x in stations:
        fraction = x / length
        r = radius * (1 - 0.90 * fraction)
        if x > length - 0.8:
            r *= max(0.05, (length - x) / 0.8)
        # A buried shoulder flows from the crown into the physical arm base.
        root_flare = 1.9 * exp(-(((x + 3) / 8) ** 2))
        twist = roll * sin(pi * fraction)
        weights = arm_weights(x, arm, count, link_length)
        for j in range(spokes):
            a = 2 * pi * j / spokes
            y = (r + root_flare) * cos(a)
            z = (r + root_flare) * (0.90 if sin(a) < 0 else 1.03) * sin(a) + root_flare * 0.6
            point = anchor + [x, y * cos(twist) - z * sin(twist), y * sin(twist) + z * cos(twist)]
            shade = 0.49 - 0.20 * sin(a) + 0.70 * mottling(x, y, z, arm * 0.41)
            builder.add_point(surface, point, weights, shade)
    join_rings(surface, 0, len(stations), spokes, cap=True)

    # Paired, non-alternating rows after the holotype. The calibre decreases
    # distally; the cup is a raised muscular rim around a recessed centre.
    distance = 6.0
    while distance < length - 1.8:
        f = distance / length
        r = radius * (1 - 0.90 * f)
        twist = roll * sin(pi * f)
        weights = arm_weights(distance, arm, count, link_length)
        for side in (-1, 1):
            a = -pi / 2 + side * 0.62 + twist
            normal = np.array([0, cos(a), sin(a)])
            u = np.array([1.0, 0, 0])
            v = np.cross(normal, u)
            center = anchor + [distance, 0.86 * r * normal[1], 0.76 * r * normal[2]]
            cup_radius = 0.50 * r
            rings = [
                (cup_radius * w, cup_radius * w, cup_radius * h, shade)
                for w, h, shade in (
                    (0.59, -0.02, 0.36),
                    (1.0, 0.24, 0.70),
                    (0.91, 0.50, 0.93),
                    (0.58, 0.47, 0.82),
                    (0.31, 0.20, 0.40),
                    (0.06, 0.17, 0.28),
                )
            ]
            rings_feature(builder, f"arm{arm}_suckers", "cup", center, u, v, normal, rings, weights, spokes=10)
        distance += 1.50 * r + 0.60


def add_integument(root, arm_count, links, link_length, root_radius):
    builder = SkinBuilder(ET.tostring(root, encoding="unicode"))
    mantle(builder)
    eyes(builder)
    funnel(builder)
    for arm in range(arm_count):
        arm_surface(builder, arm, links, link_length, root_radius)
    for layer in builder.layers.values():
        # MuJoCo's 2D gradient is radial. Use its dark centre to pale edge
        # along a single radius, giving pigmentation a monotonic colour ramp.
        layer.texcoords = [(0.5, 0.50 + 0.49 * shade) for _, shade in layer.texcoords]
    asset = root.find("asset")
    assert asset is not None
    asset.extend(ET.fromstring("<assets>" + builder.xml(PALETTE) + "</assets>"))
