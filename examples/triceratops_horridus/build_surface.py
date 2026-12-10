"""Rebuild the adult reference model's massless soft tissues and hide texture.

Run python -m examples.triceratops_horridus.build_surface with the test extras.
Station dimensions are in millimetres in the neutral rig. Pose, contacts and
inertias are authored independently in anatomical.xml.
"""

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from environments.shared.skin_builder import SkinBuilder, format_rows, format_vector
from environments.triceratops_horridus.anatomical import MODEL_PATH as MODEL

BEGIN = "    <!-- Begin adult soft tissues (build_surface.py). -->"
END = "    <!-- End adult soft tissues. -->"
SPOKES = 40

# x, half-width, belly and dorsal height relative to the trunk origin. The
# outer hide follows the deep rib basket and narrows into the caudal muscles
# behind the pelvis. Soft-tissue sections are estimates, not fossil dimensions.
AXIS = [
    (-4084, 8, -108, -92),
    (-3780, 57, -97, 10),
    (-3500, 104, -89, 112),
    (-3220, 153, -80, 204),
    (-2800, 220, -89, 329),
    (-2356, 294, -110, 452),
    (-2060, 364, -188, 563),
    (-1760, 460, -328, 695),
    (-1510, 571, -461, 831),
    (-1250, 650, -573, 936),
    (-960, 713, -665, 985),
    (-650, 757, -718, 974),
    (-245, 790, -770, 925),
    (145, 786, -808, 883),
    (400, 778, -819, 853),
    (735, 733, -794, 818),
    (995, 662, -728, 772),
    (1215, 575, -606, 723),
    (1430, 485, -399, 657),
    (1610, 419, -221, 591),
    (1770, 367, -144, 523),
    (1860, 275, -86, 472),
]

# The elongated low rostrum and short epinasal follow T. horridus-grade
# specimens in Scannella et al. (2014), fig. 1G,J. The basal dimensions,
# soft cheek depth, horn sheaths and stance belong to the adult model.
CRANIUM = [
    (-340, 265, -206, 324),
    (-225, 361, -264, 414),
    (-93, 426, -294, 472),
    (62, 449, -292, 500),
    (188, 447, -278, 502),
    (298, 434, -290, 467),
    (388, 400, -284, 423),
    (476, 365, -278, 375),
    (575, 322, -272, 320),
    (699, 292, -259, 250),
    (831, 249, -239, 196),
    (938, 215, -217, 157),
    (1041, 184, -201, 113),
    (1125, 145, -188, 62),
    (1175, 98, -167, 10),
]
JAW = [
    (-75, 188, -139, 112),
    (48, 285, -205, 136),
    (200, 339, -246, 135),
    (412, 326, -255, 125),
    (615, 288, -244, 100),
    (823, 211, -215, 67),
    (975, 151, -167, 30),
    (1060, 104, -136, -8),
    (1100, 66, -112, -24),
]
# Upper rhamphotheca bends over the separate predentary. Overlap and length
# of the keratin beyond the bony rostral are reconstruction choices.
BEAK = [
    (-32, 144, -110, 112),
    (34, 156, -114, 125),
    (93, 144, -125, 112),
    (155, 115, -148, 76),
    (212, 82, -174, 17),
    (248, 47, -193, -59),
    (275, 7, -198, -146),
]
PREDENTARY = [(0, 125, -123, 22), (52, 128, -113, 29), (107, 94, -102, 17), (171, 31, -81, -11), (187, 4, -69, -31)]


def stations(rows):
    return [(x, 0, (low + high) / 2, width, (high - low) / 2) for x, width, low, high in rows]


def blend(position, transitions):
    for pivot, half_width, rear, front in transitions:
        t = (position - pivot + half_width) / (2 * half_width)
        if t <= 0:
            return {rear: 1}
        if t < 1:
            t = t * t * (3 - 2 * t)
            return {rear: 1 - t, front: t}
    return {transitions[-1][-1]: 1}


def axial_skin(builder):
    root = builder.bind_positions["trunk"]
    chain = ["caudals_3", "caudals_2", "caudals_1", "trunk", "cervicals"]
    transitions = []
    for rear, front, half_width in zip(chain, chain[1:], (185, 210, 350, 270)):
        pivot = builder.bind_positions[rear if rear.startswith("caudals") else front][0] - root[0]
        transitions.append((pivot, half_width, rear, front))
    builder.tube(
        "axial",
        "hide",
        stations(AXIS),
        "trunk",
        axial=True,
        weights=lambda p: blend(p[0], transitions),
        spokes=SPOKES,
        subdivisions=4,
    )
    surface = builder.layers["axial", "hide"]
    # Unfold both flanks from belly to spine; a coordinate varying with the
    # section radius avoids giant scales on the rib basket or pinched tails.
    rings = np.asarray(surface.vertices).reshape(-1, SPOKES, 3)
    angles = 2 * np.pi * np.arange(SPOKES) / SPOKES
    surface.texcoords = [
        (
            (ring[0, 0] + 4.12) / 6.03,
            0.52 + np.clip(np.ptp(ring[:, 2]) / 2, 0.04, 0.97) * 0.29 * np.arcsin(np.sin(theta)),
        )
        for ring in rings
        for theta in angles
    ]


def limb_skin(builder, side, limb):
    prefix = f"{side}_{limb}"
    fore = limb == "fore"
    upper, lower = prefix + "_upper", prefix + "_lower"
    foot = prefix + ("_manus" if fore else "_pes")
    origin = builder.bind_positions[upper]
    joint = builder.bind_positions[lower] - origin
    ankle = builder.bind_positions[foot] - origin
    sign = 1 if side == "left" else -1
    w, d = (227, 313) if fore else (287, 361)
    proximal = np.array([45 if fore else -108, -sign * 125, 455])
    sections = [
        (proximal + (0, -sign * 60, 0), 70, 96),
        (0.53 * proximal + (0, -sign * 30, 0), 0.82 * w, 0.87 * d),
        ((0, -sign * 44, 0), w, d),
        (0.32 * joint, 0.94 * w, 0.91 * d),
        (0.70 * joint, 0.75 * w, 0.67 * d),
        (joint, 0.67 * w, 0.60 * d),
        (joint + 0.27 * (ankle - joint), 0.73 * w, 0.61 * d),
        (joint + 0.69 * (ankle - joint), 0.57 * w, 0.49 * d),
        (ankle, 0.50 * w, 0.40 * d),
    ]
    yaw = np.deg2rad(sign * (22 if fore else 5))
    # Continue the limb through the outward-turned metapodium into the
    # plantar cushion. Horizontal sections keep its broad sole above the
    # pressure pads. The individual digits extend beyond the final rings.
    footprint = (
        [
            (48, 4, 113, 119),
            (161, 24, 132, 147),
            (240, 72, 157, 194),
            (275, 94, 160, 200),
            (302, 95, 139, 166),
            (311, 83, 108, 123),
        ]
        if fore
        else [
            (48, 3, 122, 124),
            (155, 18, 142, 145),
            (242, 56, 170, 201),
            (306, 105, 197, 245),
            (337, 117, 180, 226),
            (354, 102, 139, 169),
        ]
    )
    for down, forward, width, depth in footprint:
        sections.append((ankle + (np.cos(yaw) * forward, np.sin(yaw) * forward, -down), width, depth))

    transitions = [(0, 204, "trunk", upper), (-joint[2], 175, upper, lower), (-ankle[2], 144, lower, foot)]
    # Build across horizontal planes by sampling along -z, then rotating
    # back into the reference body frame. Thus a turning wrist can retain
    # its elliptical cross section and still follow the outward-facing rays.
    builder.tube(
        prefix,
        "hide",
        [(-z, y, x, width, depth) for (x, y, z), width, depth in sections],
        upper,
        axial=True,
        weights=lambda p: blend(p[0], transitions),
        spokes=28,
        subdivisions=3,
    )
    surface = builder.layers[prefix, "hide"]
    rings = (np.asarray(surface.vertices).reshape(-1, 28, 3) * 1000 - origin)[:, :, [2, 1, 0]]
    rings[:, :, 2] *= -1
    for ring in rings:
        turn = yaw * np.clip((ankle[2] - ring[0, 2] + 80) / 210, 0, 1)
        xy = ring[:, :2]
        center = xy.mean(0)
        xy[:] = center + (xy - center) @ np.array([[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]])
    surface.vertices = list((rings.reshape(-1, 3) + origin) / 1000)
    # Match the local flank pigment at the insertion, then darken gradually
    # down the limb. Ordinary hide outside the fossil flank patch is sampled.
    outline = np.asarray(AXIS)

    def uv(point, ring, theta):
        x, y, z = point
        lo, hi = (np.interp(x * 1000, outline[:, 0], outline[:, col]) / 1000 for col in (2, 3))
        rz = (hi - lo) / 2
        relative_z = z - builder.bind_positions["trunk"][2] / 1000
        flank = 0.52 + 0.29 * rz * np.arcsin(np.clip((relative_z - (hi + lo) / 2) / rz, -1, 1))
        insertion = np.clip((z - origin[2] / 1000 + 0.36) / 0.45, 0, 1)
        # Down the limb, map the length and perimeter of each ring to
        # orthogonal texture axes. The same small polygon remains legible
        # at the ankle as at the knee instead of stretching along the shin.
        depth = np.ptp(ring[:, 0]) / 2000
        ventral = 0.52 + 0.31 * depth * np.arcsin(np.cos(theta))
        # The large flank patch lies between the girdles. Unwrap the
        # foreleg towards the muzzle end of the texture and the hindleg
        # towards the tail; both stay in areas painted with small scales.
        length = (z - origin[2] / 1000) * (-1 if fore else 1)
        return ((x + 4.12 + (1 - insertion) * length) / 6.03, insertion * flank + (1 - insertion) * ventral)

    surface.texcoords = [
        uv((v + origin) / 1000, ring, k * 2 * np.pi / 28) for ring in rings for k, v in enumerate(ring)
    ]


def mesh(builder, name, rows, deform=None):
    # Reuse the smooth sections, cap winding and metre conversion of SkinBuilder
    # for rigid visual meshes as well. Local coordinates keep the jaw articulated.
    layer = builder.surface(name, "mesh")
    builder.tube(name, "mesh", stations(rows), "trunk", axial=True, spokes=48, subdivisions=3, exponent=0.82)
    vertices = np.asarray(layer.vertices) - builder.bind_positions["trunk"] / 1000
    if deform:
        deform(vertices)
    rings = vertices.reshape(-1, 48, 3)
    angles = np.arange(48) * 2 * np.pi / 48
    texcoords = [
        (0.87 + p[0] / 6.03, 0.55 + 0.32 * np.ptp(ring[:, 2]) / 2 * np.arcsin(np.sin(a)))
        for ring in rings
        for p, a in zip(ring, angles)
    ]
    verts = format_rows(vertices, 6, format_vector)
    faces = format_rows(layer.faces, 12, lambda f: " ".join(map(str, f)))
    uv = format_rows(texcoords, 10, format_vector)
    del builder.layers[name, "mesh"]
    return f'    <mesh name="{name}" smoothnormal="true" vertex="{verts}"\n          texcoord="{uv}"\n          face="{faces}"/>'


def face_relief(vertices):
    # Model the jugal and supraorbital margins within the lateral surface.
    # A shallow orbit seats the eye below the horn base. The narrowing
    # toward the tooth row is fleshed, without a discrete cheek-pad cap.
    x, y, z = vertices.T
    upper = np.exp(-(((x - 0.245) / 0.22) ** 2) - ((z - 0.33) / 0.12) ** 2)
    orbit = np.exp(-(((x - 0.375) / 0.083) ** 2) - ((z - 0.17) / 0.076) ** 2)
    jugal = np.exp(-(((x - 0.035) / 0.22) ** 2) - ((z + 0.14) / 0.14) ** 2)
    y += np.sign(y) * (0.103 * upper - 0.039 * orbit + 0.122 * jugal)
    z -= 0.052 * jugal * np.clip(np.abs(y) / 0.45, 0, 1)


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
    # centre suggested by a tonal gradient. No dorsal spikes or bristles.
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
    axial_skin(builder)
    for side in ("left", "right"):
        for limb in ("fore", "hind"):
            limb_skin(builder, side, limb)
    nasal = [
        (-25, 56, -46, 46),
        (7, 84, -68, 68),
        (39, 86, -66, 66),
        (86, 70, -53, 53),
        (122, 52, -40, 40),
        (151, 32, -25, 25),
        (164, 11, -12, 12),
    ]
    meshes = [
        mesh(builder, "nasal_core_profile", nasal),
        mesh(builder, "cranium", CRANIUM, face_relief),
        mesh(builder, "lower_jaw", JAW),
        mesh(builder, "upper_beak", BEAK),
        mesh(builder, "predentary_sheath", PREDENTARY),
    ]
    skins = builder.xml({}, comment="Massless surfaces at the neutral skeleton.").replace('group="1"', 'group="2"')
    before, body = xml.split(BEGIN)
    _, after = body.split(END)
    path.write_text(before + "\n".join([BEGIN, skins, *meshes, END]) + after)
    write_hide(path.with_name("adult_hide.png"))


if __name__ == "__main__":
    rebuild()
