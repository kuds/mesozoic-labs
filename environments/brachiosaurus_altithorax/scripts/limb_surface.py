"""Soft-tissue sections for the Brachiosaurus limbs, in simulation metres."""

import math

# Each row gives distance down the limb, forward offset, half-width and
# fore-aft radius. A 90-degree rotation maps the mesh's X to the limb's -Z.
# Sections overlap the adjacent link across a joint, allowing it to flex.
LONG_BONES = {
    "arm": [
        (-0.21, 0.023, 0.059, 0.092),
        (-0.14, 0.014, 0.138, 0.166),
        (-0.035, 0.009, 0.159, 0.185),
        (0.10, 0.004, 0.147, 0.163),
        (0.23, 0.001, 0.118, 0.134),
        (0.38, -0.012, 0.088, 0.107),
        (0.49, -0.008, 0.087, 0.092),
        (0.55, -0.004, 0.083, 0.086),
        (0.612, 0, 0.027, 0.032),
    ],
    "thigh": [
        (-0.26, -0.014, 0.060, 0.095),
        (-0.165, -0.008, 0.153, 0.195),
        (-0.024, 0.012, 0.173, 0.211),
        (0.115, 0.023, 0.155, 0.183),
        (0.255, 0.024, 0.112, 0.142),
        (0.405, 0.013, 0.098, 0.109),
        (0.500, 0.008, 0.092, 0.100),
        (0.555, 0, 0.086, 0.086),
        (0.608, -0.005, 0.025, 0.032),
    ],
    "forearm": [
        (-0.07, -0.009, 0.029, 0.032),
        (-0.025, -0.012, 0.079, 0.084),
        (0.05, -0.014, 0.084, 0.090),
        (0.13, -0.010, 0.078, 0.083),
        (0.259, -0.003, 0.065, 0.068),
        (0.338, 0, 0.064, 0.064),
        (0.374, 0, 0.058, 0.054),
        (0.405, 0, 0.026, 0.022),
    ],
    "shank": [
        (-0.067, 0.008, 0.032, 0.038),
        (-0.017, 0.01, 0.079, 0.083),
        (0.071, -0.004, 0.080, 0.093),
        (0.13, -0.014, 0.076, 0.090),
        (0.218, -0.014, 0.064, 0.073),
        (0.288, -0.006, 0.061, 0.065),
        (0.329, -0.006, 0.060, 0.063),
        (0.363, -0.005, 0.028, 0.033),
    ],
    "carpus": [
        (-0.04, 0, 0.036, 0.039),
        (-0.012, 0, 0.060, 0.059),
        (0.043, 0.001, 0.064, 0.064),
        (0.098, 0.003, 0.072, 0.065),
        (0.146, 0.006, 0.084, 0.071),
        (0.176, 0.003, 0.080, 0.064),
        (0.19, 0, 0.039, 0.033),
    ],
    "tarsus": [
        (-0.044, -0.004, 0.024, 0.033),
        (-0.015, -0.003, 0.057, 0.059),
        (0.022, 0.008, 0.061, 0.061),
        (0.059, 0.027, 0.066, 0.073),
        (0.087, 0.048, 0.077, 0.085),
        (0.117, 0.050, 0.075, 0.080),
        (0.137, 0.051, 0.036, 0.045),
    ],
}

# Foot sections run heel to toe. The short manus flares under vertical
# metacarpals; the pes extends a plantar cushion behind the sloping metatarsus.
FEET = {
    "manus": [
        (-0.088, -0.035, 0.035, 0.015),
        (-0.077, -0.022, 0.068, 0.042),
        (-0.048, -0.014, 0.088, 0.061),
        (-0.014, -0.013, 0.102, 0.068),
        (0.028, -0.018, 0.103, 0.063),
        (0.061, -0.026, 0.086, 0.050),
        (0.082, -0.032, 0.061, 0.035),
        (0.091, -0.033, 0.026, 0.021),
    ],
    "pes": [
        (-0.175, -0.024, 0.030, 0.018),
        (-0.16, -0.014, 0.059, 0.041),
        (-0.129, 0.001, 0.085, 0.065),
        (-0.086, 0.010, 0.102, 0.086),
        (-0.040, 0.006, 0.111, 0.086),
        (0.010, -0.001, 0.115, 0.079),
        (0.065, -0.014, 0.103, 0.064),
        (0.100, -0.027, 0.087, 0.046),
        (0.120, -0.034, 0.056, 0.030),
        (0.133, -0.038, 0.022, 0.014),
    ],
}


def manus_hollow(x, y, z):
    """Indent the middle of the palmar margin behind the metacarpal arch."""
    hollow = max(-x, 0) * math.exp(-((y / 0.049) ** 2))
    return x + 0.68 * hollow, y, z + 0.16 * hollow


def limb_surfaces(mesh):
    surfaces = [mesh(f"{name}_surface", sections) for name, sections in LONG_BONES.items()]

    def pad_uv(x, depth, angle):
        return x / 1.35, 0.48 + 0.55 * depth * math.asin(math.sin(angle))

    surfaces.append(mesh("manus_surface", FEET["manus"], point_map=manus_hollow, uv_map=pad_uv))
    surfaces.append(mesh("pes_surface", FEET["pes"], uv_map=pad_uv))
    return surfaces


def limb_skins(xml, sides):
    """Continuous muscle envelopes bound across each shoulder, elbow and wrist."""
    import numpy as np

    from environments.shared.skin_builder import SkinBuilder

    skin = SkinBuilder(xml)
    for leg in ("fr", "fl", "rr", "rl"):
        fore = leg.startswith("f")
        anchor = f"{leg}_thigh"
        origin = skin.bind_positions[anchor]
        mirror = 1 if leg.endswith("l") else -1
        profiles = ("arm", "forearm", "carpus") if fore else ("thigh", "shank", "tarsus")
        bones = [f"{leg}_{part}" for part in ("thigh", "shin", "meta", "foot")]
        joints = [(skin.bind_positions[bone] - origin) / 1000 for bone in bones]
        stations = []
        for segment, profile in enumerate(profiles):
            bx, _, bz = joints[segment]
            length = bz - joints[segment + 1][2]
            for down, offset, width, radius in LONG_BONES[profile]:
                # Keep the flesh between joints. Each transition now has one
                # shared cross-section rather than two interpenetrating caps.
                if (segment and down < 0) or down >= length:
                    continue
                # The proximal cap starts underneath the ribcage. Its smooth
                # exit at the shoulder/hip follows the moving upper limb.
                inset = 0 if segment else 0.09 * np.clip((0.44 - down) / 0.6, 0, 1)
                if not segment:
                    # Flatten the proximal muscles against the side of the
                    # thorax. Broaden the attachment in the fore-aft direction.
                    taper = np.clip((0.42 - down) / 0.47, 0, 1)
                    width *= 1 - 0.29 * taper
                    radius *= 1 + 0.24 * taper
                stations.append((bx + offset, -mirror * inset, bz - down, width, radius))
        fx, _, fz = joints[-1]
        stations.extend([(fx, 0, fz, 0.076, 0.068), (fx, 0, fz - 0.039, 0.065, 0.053)])
        rings = np.asarray(stations) * 1000

        def weights(point):
            height = point[2] / 1000
            for pivot, upper, lower, half_width in zip(
                joints, ["torso", *bones[:-1]], bones, [0.165, 0.11, 0.055, 0.035]
            ):
                if height > pivot[2] + half_width:
                    return {upper: 1}
                if height > pivot[2] - half_width:
                    t = (pivot[2] + half_width - height) / (2 * half_width)
                    t = t * t * (3 - 2 * t)
                    return {upper: 1 - t, lower: t}
            return {bones[-1]: 1}

        skin.tube(leg, "hide", rings, anchor, weights=weights, spokes=sides, subdivisions=3)
        surface = skin.layers[(leg, "hide")]
        vertices = np.asarray(surface.vertices)
        x, _, z = ((vertices * 1000 - origin) / 1000).T
        down = -z
        # At the girdle, continue the trunk's fore-aft pigment field and match
        # its ventral shade. Farther down, unwrap the skin along the weight-bearing column.
        longitude = x + origin[0] / 1000 + np.maximum(down, 0)
        radius = np.repeat(np.ptp(vertices[:, 0].reshape(-1, sides), axis=1) / 2, sides)
        arc = radius * np.tile(np.arcsin(np.sin(np.arange(sides) * math.tau / sides)), len(radius) // sides)
        root_z = skin.bind_positions["torso"][2] / 1000
        upper = 0.61 + 0.33 * (vertices[:, 2] - root_z)
        lower = 0.48 + 0.55 * arc
        blend = np.clip((down + 0.02) / 0.37, 0, 1)
        surface.texcoords = list(zip(longitude / 1.35, (1 - blend) * upper + blend * lower))
    return skin.xml({}, comment="Limb skin bridges the shoulder, elbow and wrist or hip, knee and ankle.").replace(
        'material="skin_hide"', 'material="body_mat"'
    )
