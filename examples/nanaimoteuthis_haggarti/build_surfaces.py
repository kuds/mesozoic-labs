"""Generate the giant's visual skins on the neutral pose of its existing simulation skeleton.

Coordinates are in meters. The SKN bone bind poses come from MuJoCo.
Install the test and viz extras to regenerate the assets.
"""

import struct
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import CubicSpline, PchipInterpolator

from environments.shared.skin_builder import Surface

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "visual"
TAU = 2 * np.pi
# Counterclockwise from the animal's left, 45 degrees apart, the first one 22.5 degrees above the horizontal.
ARMS = ("left_2", "left_1", "right_1", "right_2", "right_3", "right_4", "left_4", "left_3")


def unit(vector):
    return vector / np.linalg.norm(vector)


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


class Skin:
    """Indexed triangles and blend weights using the repo's render-surface representation."""

    def __init__(self):
        self.surface = Surface()

    def point(self, xyz, uv, weights):
        s = self.surface
        idx = len(s.vertices)
        s.vertices.append(xyz)
        s.texcoords.append(uv)
        for name, weight in weights.items():
            if weight > 1e-7:
                s.weights[name].append((idx, weight))
        return idx

    def strip(self, a, b, closed=True, reverse=False):
        for i in range(len(a) if closed else len(a) - 1):
            j = (i + 1) % len(a)
            faces = [(a[i], a[j], b[j]), (a[i], b[j], b[i])]
            self.surface.faces.extend(face[::-1] if reverse else face for face in faces)

    def write(self, path, data):
        s = self.surface
        with path.open("wb") as f:
            f.write(struct.pack("<4i", len(s.vertices), len(s.texcoords), len(s.faces), len(s.weights)))
            for values, dtype in ((s.vertices, "<f4"), (s.texcoords, "<f4"), (s.faces, "<i4")):
                f.write(np.asarray(values, dtype=dtype).tobytes())
            for name, weights in s.weights.items():
                bone = data.body(name)
                f.write(struct.pack("<40s7fi", name.encode(), *bone.xpos, *bone.xquat, len(weights)))
                ids, amounts = zip(*weights)
                f.write(np.asarray(ids, dtype="<i4").tobytes())
                f.write(np.asarray(amounts, dtype="<f4").tobytes())


def pigment():
    # A tile of tiny chromatophore-like spots over a dorsal-to-oral color ramp.
    rng = np.random.default_rng(6739)
    size = 512
    v, u = np.mgrid[0 : 1 : complex(size), 0 : 1 : complex(size)]
    # Image row zero is the top of the atlas; MuJoCo samples V upward.
    base = 0.52 - 0.27 * np.sin(TAU * v)
    tone = np.clip(base + 0.045 * np.sin(TAU * (3 * u + v)) + 0.03 * np.cos(TAU * (7 * u - 2 * v)), 0, 1)
    stops = [0, 0.32, 0.64, 1]
    colors = np.array([[75, 43, 47], [133, 64, 51], [190, 101, 68], [220, 162, 127]])
    pixels = np.stack([np.interp(tone, stops, channel) for channel in colors.T], axis=-1)
    image = Image.fromarray(pixels.round().astype(np.uint8))
    draw = ImageDraw.Draw(image, "RGBA")
    for _ in range(6800):
        x, y = rng.uniform(0, size, 2)
        r = rng.uniform(0.45, 2.2)
        fill = (74, 32, 36, 44) if rng.random() < 0.75 else (244, 181, 136, 53)
        for offset in (0, size if x < 3 else -size):
            draw.ellipse((x - r + offset, y - r, x + r + offset, y + r), fill=fill)
    image.save(OUTPUT / "pigment.png", optimize=True)
    # Faint fan-shaped muscle lines spread from the fin insertion toward its outer margin.
    rays = (0.5 + 0.5 * np.cos(TAU * (9 * u / (0.75 + 0.25 * v) + 0.42 * v))) ** 6
    tone = 0.48 + 0.17 * v - 0.065 * rays + 0.025 * np.cos(TAU * (4 * u - v)) + rng.normal(0, 0.012, (size, size))
    pixels = np.stack([np.interp(tone, stops, channel) for channel in colors.T], axis=-1)
    Image.fromarray(pixels.round().astype(np.uint8)).save(OUTPUT / "membrane.png", optimize=True)


def fixed(name):
    return {name: 1.0}


def circumference(n):
    return np.arange(n) * TAU / n


def sweep(skin, rings, spokes, weights, shade, *, uv_seam=False):
    """Tube of elliptical sections; basis (U, V) is wound around the tangent."""
    last = None
    for k, (center, across, up) in enumerate(rings):
        row = []
        for angle in np.linspace(0, TAU, spokes + int(uv_seam), endpoint=uv_seam):
            p = center + across * np.cos(angle) + up * np.sin(angle)
            row.append(skin.point(p, shade(k, angle), weights(k)))
        if last is not None:
            skin.strip(last, row, closed=not uv_seam)
        last = row


def body(skins):
    # One mantle/head/crown envelope. Narrow collar, arched dorsal mantle and round tail tip.
    profile = np.array(
        [
            (-0.68, 0.018, -0.02, 0.02),
            (-0.60, 0.28, -0.27, 0.24),
            (-0.42, 0.43, -0.36, 0.37),
            (-0.18, 0.46, -0.39, 0.43),
            (0, 0.43, -0.36, 0.40),
            (0.15, 0.39, -0.33, 0.35),
            (0.24, 0.405, -0.365, 0.42),
            (0.43, 0.49, -0.43, 0.50),
            (0.81, 0.575, -0.47, 0.56),
            (1.16, 0.54, -0.46, 0.54),
            (1.48, 0.435, -0.37, 0.45),
            (1.73, 0.31, -0.25, 0.33),
            (1.90, 0.16, -0.10, 0.20),
            (1.942, 0.055, 0.013, 0.094),
            (1.95, 0.002, 0.052, 0.056),
        ]
    )
    stations = np.linspace(profile[0, 0], profile[-1, 0], 74)
    dims = PchipInterpolator(profile[:, 0], profile[:, 1:], axis=0)(stations)
    rings = [
        (np.array([x, 0, (high + low) / 2]), np.array([0, w, 0]), np.array([0, 0, (high - low) / 2]))
        for x, (w, low, high) in zip(stations, dims)
    ]

    def tone(k, a):
        x = stations[k]
        return (x * 0.50, a / TAU)

    sweep(skins["mantle"], rings, 44, lambda k: fixed("mantle"), tone, uv_seam=True)
    # The arm crown surrounds a fleshy oral disk with a small, pigmented beak in the opening.
    # Its plates and hook are illustrative; no external soft tissue is preserved with the fossil jaws.
    for tissue, sections in (
        (
            "cups",
            [
                (-0.59, 0.215, 0.19, 0.43),
                (-0.655, 0.153, 0.137, 0.62),
                (-0.690, 0.086, 0.071, 0.55),
                (-0.674, 0.057, 0.044, 0.33),
            ],
        ),
        ("oral", [(-0.674, 0.059, 0.046, 0.30), (-0.665, 0.031, 0.025, 0.27), (-0.66, 0.0001, 0.0001, 0.26)]),
    ):
        previous = None
        for x, ry, rz, v in sections:
            row = [
                skins[tissue].point((x, ry * np.cos(a), -rz * np.sin(a)), (0.5, v), fixed("mantle"))
                for a in circumference(34)
            ]
            if previous:
                skins[tissue].strip(previous, row)
            previous = row
    for side in (-1, 1):
        beak = []
        for t in np.linspace(0, 1, 10):
            radius = 0.024 * (1 - t) ** 0.62 + 0.001
            beak.append(
                (
                    np.array([-0.673 - 0.036 * t, 0, side * (0.016 - 0.020 * t * t)]),
                    np.array([0, radius, 0]),
                    np.array([0, 0, -radius * 0.42]),
                )
            )
        sweep(skins["oral"], beak, 14, lambda k: fixed("mantle"), lambda k, a: (0.5, 0.44))
    # Fine raised eyelids and a layered eye, with the pupil tangent to the curved head.
    eye_parts = [
        ("mantle", (-0.238, 0.419, 0.123), (0.189, 0.071, 0.137), 0.29),
        ("eye", (-0.238, 0.465, 0.133), (0.122, 0.045, 0.085), 0.45),
        ("iris", (-0.238, 0.489, 0.133), (0.116, 0.033, 0.074), 0.4),
        ("eye", (-0.245, 0.516, 0.134), (0.070, 0.011, 0.025), 0.42),
        ("glint", (-0.271, 0.525, 0.151), (0.011, 0.003, 0.006), 0.5),
    ]
    for side in (-1, 1):
        for material, center, radii, shade in eye_parts:
            x, y, z = center
            rx, ry, rz = radii
            rings = []
            for phi in np.linspace(-np.pi / 2 + 0.007, np.pi / 2 - 0.007, 15):
                rings.append(
                    (
                        np.array([x + rx * np.sin(phi), side * y, z]),
                        np.array([0, ry * np.cos(phi), 0]),
                        np.array([0, 0, rz * np.cos(phi)]),
                    )
                )
            sweep(
                skins[material],
                rings,
                28,
                lambda k: fixed("mantle"),
                lambda k, a, shade=shade: (k * 0.08, shade + 0.10 * np.sin(a)),
            )
        for upper in [True, False]:
            lids = []
            for t in np.linspace(0, 1, 24):
                arch = np.sin(np.pi * t) ** 0.76
                x = -0.238 + 0.305 * (t - 0.5)
                z = 0.133 + (0.064 if upper else -0.067) * arch + 0.019 * (t - 0.5)
                y = 0.430 + 0.078 * arch
                radius = 0.001 + (0.028 if upper else 0.021) * arch
                lids.append((np.array([x, side * y, z]), np.array([0, 0.80 * radius, 0]), np.array([0, 0, radius])))
            sweep(
                skins["mantle"],
                lids,
                16,
                lambda k: fixed("mantle"),
                lambda k, a: (0.14 + k * 0.006, 0.48 + 0.045 * np.sin(a)),
            )
    # Short ventral funnel with a recessed opening, visible from below.
    funnel_stations = [
        (0.37, -0.31, 0.063),
        (0.29, -0.35, 0.082),
        (0.16, -0.39, 0.073),
        (0.01, -0.40, 0.061),
        (-0.14, -0.40, 0.054),
        (-0.172, -0.40, 0.049),
    ]
    rings = [(np.array([x, 0, z]), np.array([0, r, 0]), np.array([0, 0, -0.8 * r])) for x, z, r in funnel_stations]
    sweep(skins["mantle"], rings, 22, lambda k: fixed("mantle"), lambda k, a: (0.13 * k, 0.69 + 0.13 * np.cos(a)))
    last = None
    for x, r in [(-0.173, 0.049), (-0.173, 0.036), (-0.12, 0.026), (-0.10, 0.001)]:
        row = [
            skins["oral"].point([x, r * np.cos(a), -0.40 - 0.8 * r * np.sin(a)], (0.5, 0.36), fixed("mantle"))
            for a in circumference(22)
        ]
        if last:
            skins["oral"].strip(last, row)
        last = row


def fins(skins, hinge):
    # Fan-shaped lobes with a cambered leading edge, a thin trailing edge and swept tips.
    # The skin blends onto the mantle at the insertion; hinge and water foil remain independent.
    profile = np.array(
        [
            [0, -0.24, 0.30, 0.047],
            [0.15, -0.37, 0.36, 0.060],
            [0.34, -0.45, 0.40, 0.064],
            [0.57, -0.48, 0.37, 0.055],
            [0.76, -0.46, 0.29, 0.045],
            [0.91, -0.40, 0.18, 0.032],
            [1.02, -0.26, 0.085, 0.019],
            [1.07, -0.12, -0.10, 0.005],
        ]
    )
    dis = np.linspace(0, 1.07, 28)
    dims = PchipInterpolator(profile[:, 0], profile[:, 1:], axis=0)(dis)
    for side, bone in [(1, "left_fin"), (-1, "right_fin")]:
        last = None
        for d, (rear, front, h) in zip(dis, dims):
            row = []
            bend = float(smooth((d - 0.005) / 0.18))
            weights = {"mantle": 1 - bend, bone: bend}
            for a in circumference(28):
                chord = (1 + np.cos(a)) / 2
                x = hinge[0] + rear + (front - rear) * chord
                camber = 0.045 * np.sin(np.pi * d / 1.07) - 0.048 * chord * d * (front - rear)
                z = hinge[2] + camber + np.sin(a) * h * (0.54 + 0.8 * chord)
                p = (x, side * (hinge[1] + d), z)
                row.append(
                    skins["fin"].point(
                        p,
                        (0.03 + 0.94 * chord, 0.03 + 0.94 * d / 1.07),
                        weights,
                    )
                )
            if last:
                skins["fin"].strip(last, row, reverse=side > 0)
            last = row


class Arm:
    def __init__(self, data, number):
        side, pair = ARMS[number].split("_")
        self.bones = [f"{side}_arm_{pair}_section_{i}" for i in range(1, 5)]
        centers = [data.body(x).xpos.copy() for x in self.bones]
        centers.append(data.site(f"arm_tip_{side}_{pair}").xpos.copy())
        self.angle = (number + 0.5) * TAU / 8
        self.number = number
        self.radial = np.array([0, np.cos(self.angle), np.sin(self.angle)])
        self.side = np.array([0, -np.sin(self.angle), np.cos(self.angle)])
        self.joints = np.r_[0, np.cumsum(np.linalg.norm(np.diff(centers, axis=0), axis=1))]
        self.length = self.joints[-1]
        # Smooth the silhouette between bones, adding small independent lateral bows at the tips.
        self.curve = CubicSpline(self.joints, centers, axis=0, bc_type="natural")
        self.radius = PchipInterpolator(
            [0, 0.18, 0.51, 0.7, 1.5, 2.65, 3.9, 4.8, 5.45, self.length],
            [0.032, 0.132, 0.200, 0.203, 0.173, 0.139, 0.100, 0.073, 0.036, 0.003],
        )

    def center(self, s):
        t = s / self.length
        return (
            self.curve(s)
            + (np.array([0.21, 0, 0]) - 0.08 * self.radial) * (1 - smooth(s / 0.69))
            + self.side * (0.23 * np.sin(2.4 * np.pi * t + 0.73 * self.number) * t**1.8)
            + self.radial * (0.13 * np.sin(4 * np.pi * t + self.number) * t**2)
        )

    def frame(self, s):
        c = self.center(s)
        axis = unit(self.center(min(s + 0.001, self.length)) - self.center(max(s - 0.001, 0)))
        out = unit(self.radial - axis * np.dot(self.radial, axis))
        cross = np.cross(axis, out)
        return c, axis, out, cross

    def weights(self, s):
        for idx, position in enumerate(self.joints[1:-1]):
            blend = 0.43
            if s < position + blend:
                w = float(smooth((s - position + blend) / (2 * blend)))
                return {self.bones[idx]: 1 - w, self.bones[idx + 1]: w}
        return fixed(self.bones[-1])


def arms_and_suckers(skins, arms):
    for arm in arms:
        samples = np.linspace(0, arm.length, 70)
        rings = []
        for s in samples:
            c, axis, out, cross = arm.frame(s)
            r = arm.radius(s)
            rings.append((c, out * r, cross * 1.05 * r))

        def shade(k, a):
            q = samples[k]
            return (q * 0.83 + 0.16 * arm.number, a / TAU + 0.25)

        sweep(skins["arms"], rings, 20, lambda k: arm.weights(samples[k]), shade, uv_seam=True)
        for s in np.linspace(0.34, arm.length - 0.22, 27):
            c, axis, out, cross = arm.frame(s)
            r = arm.radius(s)
            w = arm.weights(s)
            foot = c - out * (r * 1.025)
            cup = r * 0.58
            previous = None
            # A single median sucker row. The lip projects beyond the recessed central well.
            for radius, height, v in [
                (0.97, 0, 0.54),
                (1, 0.19, 0.61),
                (0.8, 0.29, 0.88),
                (0.60, 0.23, 0.71),
                (0.42, 0.02, 0.36),
                (0.045, -0.05, 0.23),
            ]:
                row = [
                    skins["cups"].point(
                        foot + cup * (radius * (axis * np.cos(a) + cross * np.sin(a)) - out * height), (0.47, v), w
                    )
                    for a in circumference(12)
                ]
                if previous:
                    skins["cups"].strip(previous, row)
                previous = row
            # Two small cirri beside each sucker, curving away from the oral surface.
            for sign in (-1, 1):
                start = c - out * (0.73 * r) + cross * (sign * 0.64 * r)
                direction = unit(-out * 0.80 + cross * sign * 0.36 + axis * 0.37)
                u = unit(np.cross(direction, axis))
                v = np.cross(direction, u)
                rings = []
                for t, rad in [(0, 0.115), (0.28, 0.102), (0.66, 0.057), (1, 0.006)]:
                    center = start + r * (direction * t * 0.55 + axis * 0.30 * t * t)
                    rings.append((center, u * r * rad, v * r * rad))
                sweep(skins["cirri"], rings, 6, lambda k, w=w: w, lambda k, a: (0.5, 0.55 + k * 0.073))


def web(skin, arms):
    # The scalloped membrane follows adjacent arms through independent blends on the two margins.
    for i, a in enumerate(arms):
        b = arms[(i + 1) % len(arms)]
        for inner in [False, True]:
            last = None
            for reach in np.linspace(0.025, 1, 22):
                row = []
                for u in np.linspace(0, 1, 19):
                    # Side seams reach down the arms; the mid-lobe retreats toward the head.
                    s = reach * (2.22 - 0.93 * np.sin(np.pi * u) ** 0.78)
                    ca, cb = a.center(s), b.center(s)
                    offset = unit((1 - u) * a.radial + u * b.radial)
                    margin = (1 - u) * a.radius(s) + u * b.radius(s)
                    ripple = 0.045 * np.sin(np.pi * reach) * np.sin(u * TAU * 2) ** 2
                    thick = (0.042 * (1 - 0.65 * reach)) * (-1 if inner else 1)
                    p = (1 - u) * ca + u * cb + offset * ((margin * 0.50 + ripple) * np.sin(np.pi * u) + thick)
                    w = defaultdict(float)
                    for arm, amount in [(a, 1 - u), (b, u)]:
                        for name, value in arm.weights(s).items():
                            w[name] += amount * value
                    row.append(skin.point(p, (0.03 + 0.94 * u, 0.03 + 0.94 * reach), w))
                if last:
                    skin.strip(last, row, closed=False, reverse=not inner)
                last = row


def generate():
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
    surfaces = defaultdict(Skin)
    body(surfaces)
    fins(surfaces, data.body("left_fin").xpos)
    arms = [Arm(data, n) for n in range(8)]
    arms_and_suckers(surfaces, arms)
    web(surfaces["web"], arms)
    OUTPUT.mkdir(exist_ok=True)
    pigment()
    for name, skin in surfaces.items():
        skin.write(OUTPUT / f"{name}.skn", data)


if __name__ == "__main__":
    generate()
