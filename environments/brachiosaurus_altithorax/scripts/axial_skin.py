"""Make a single weighted MuJoCo skin from the caudal tip to the muzzle."""

import math

import numpy as np
from scipy.interpolate import CubicSpline

from environments.shared.skin_builder import SkinBuilder

# At the widest rib station the maximum error of a transverse chord is under
# 1.2 mm. The texture and the face landmarks use the same axial coordinates.
SPOKES = 48


def _smooth_axial_outline(vertices, root, sections, proximal_tail, upper_neck):
    """Round the dorsal and ventral outlines directly across the back and neck."""
    x, z, _, depth = np.asarray(sections).T
    upper = z + depth
    # The proximal caudal soft tissues taper into the sacrum. An independent
    # cap on that link creates an unsupported second peak behind the hips.
    i = proximal_tail
    upper[i] = np.interp(x[i], x[[i - 1, i + 1]], upper[[i - 1, i + 1]])
    station = vertices[:, 0, 0] - root[0] / 1000
    curve = CubicSpline(x, np.column_stack((z - depth, upper)), bc_type="natural")
    bottom, top = curve(station).T
    height = vertices[:, :, 2]
    lo = height.min(axis=1)
    span = np.ptp(height, axis=1)
    fraction = (height - lo[:, None]) / span[:, None]
    fitted = root[2] / 1000 + bottom[:, None] + fraction * (top - bottom)[:, None]
    # Leave the terminal tail and cranial outlines attached to their authored
    # forms. A smooth blend across each end keeps their surface tangents.
    blend = np.clip((station - x[0]) / (x[2] - x[0]), 0, 1)
    blend *= np.clip((upper_neck - station) / 0.35, 0, 1)
    blend = blend**2 * (3 - 2 * blend)
    height += blend[:, None] * (fitted - height)


def axial_skin(xml, trunk, neck, tail, skull):
    """Use vertical cross sections and the unrotated MJCF skeleton's bind pose."""
    skin = SkinBuilder(xml)
    root = skin.bind_positions["torso"]

    def origin(body):
        x, _, z = (skin.bind_positions[body] - root) / 1000
        return x, z

    # At rest the long caudal and cervical links incline relative to horizontal.
    # An upright section of a sloping tube is deeper by 1/cos(inclination).
    sections = []
    for index in range(len(tail) - 1, -1, -1):
        dx, dz, _, _, width, depth = tail[index]
        x, z = origin(f"tail_{index + 1}")
        sections.append((x + dx, z + dz, width, depth * math.hypot(dx, dz) / abs(dx)))
    sections.extend(trunk)
    for index, (dx, dz, _, _, width, depth) in enumerate(neck[:-1], 1):
        x, z = origin(f"neck_{index}")
        sections.append((x + dx, z + dz, width, depth * math.hypot(dx, dz) / dx))
    x, z = origin("head")
    sections.append((x - 0.115, z - 0.082, 0.058, 0.073))
    sections.append((x - 0.065, z - 0.043, 0.047, 0.061))
    sections.append((x - 0.010, z - 0.009, 0.039, 0.049))
    sections.extend((x + dx, z + dz, width, depth) for dx, dz, width, depth in skull)

    # Blend adjacent rigid transforms in a band on either side of each hinge.
    # End the final blend behind the orbit so the skin stays on the eyes and jaw.
    spans = []
    for index in range(len(tail), 0, -1):
        body = f"tail_{index}"
        next_body = f"tail_{index - 1}" if index > 1 else "torso"
        spans.append((origin(body)[0], 0.16, body, next_body))
    for index in range(1, len(neck) + 1):
        body = f"neck_{index}"
        prev_body = f"neck_{index - 1}" if index > 1 else "torso"
        spans.append((origin(body)[0], 0.14, prev_body, body))
    spans.append((x - 0.050, 0.064, f"neck_{len(neck)}", "head"))

    def weights(point):
        position = point[0] / 1000
        for pivot, half, rear, front in spans:
            if position <= pivot - half:
                return {rear: 1.0}
            if position < pivot + half:
                fraction = (position - pivot + half) / (2 * half)
                blend = fraction**2 * (3 - 2 * fraction)
                return {rear: 1 - blend, front: blend}
        return {"head": 1.0}

    rings = [(1000 * x, 0, 1000 * z, 1000 * width, 1000 * depth) for x, z, width, depth in sections]

    def cross_section(point):
        # The anterior tooth-bearing part of the muzzle is broad and blunt.
        # A rounded rectangle gives it fuller corners than the neck's ellipse.
        return 1.0 - 0.28 * np.clip((point[0] / 1000 - x - 0.12) / 0.09, 0, 1)

    skin.tube(
        "axial",
        "hide",
        rings,
        "torso",
        axial=True,
        weights=weights,
        spokes=SPOKES,
        subdivisions=8,
        exponent=cross_section,
    )
    surface = skin.layers[("axial", "hide")]
    vertices = np.asarray(surface.vertices).reshape(-1, SPOKES, 3)
    _smooth_axial_outline(vertices, root, sections, len(tail) - 1, origin("neck_4")[0] + 0.15)
    # Surround the eye with soft tissue below the cranial roof. Shallow
    # relief leaves the lateral face closed over the underlying openings.
    for point in vertices.reshape(-1, 3):
        u = point[0] - root[0] / 1000 - x
        v = point[2] - root[2] / 1000 - z
        brow = math.exp(-(((u - 0.069) / 0.025) ** 2) - ((v - 0.069) / 0.012) ** 2)
        orbit = math.exp(-(((u - 0.069) / 0.020) ** 2) - ((v - 0.051) / 0.012) ** 2)
        point[1] += np.sign(point[1]) * (0.0045 * brow - 0.002 * orbit)
    surface.vertices = list(vertices.reshape(-1, 3))

    # Unfold both flanks from belly to back. Measuring U along the centreline
    # keeps the same texture density on the inclined neck and horizontal trunk.
    centres = vertices.mean(axis=1)
    distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(centres, axis=0), axis=1))]
    distances -= np.interp(0, centres[:, 0] - root[0] / 1000, distances)
    angles = np.arange(SPOKES) * math.tau / SPOKES
    radius = np.ptp(vertices[:, :, 2], axis=1) / 2
    tangent = np.gradient(centres, axis=0)
    normal_depth = radius * tangent[:, 0] / np.linalg.norm(tangent, axis=1)
    surface.texcoords = [
        (distance / 1.35, 0.52 + 0.55 * depth * math.asin(math.sin(angle)))
        for distance, depth in zip(distances, normal_depth)
        for angle in angles
    ]
    return skin.xml({}, comment="Continuous tail, trunk, neck and head surface at the skeleton bind pose.").replace(
        'material="skin_hide"', 'material="body_mat"'
    )
