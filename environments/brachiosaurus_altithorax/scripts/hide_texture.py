"""Paint the Brachiosaurus hide for the anatomical MJCF (rebuild with axial_surface).

The irregular, non-overlapping scales draw on other sauropods' skin impressions
(Pittman et al., 2022, doi:10.1038/s42003-022-03062-z). Colour, contrast and
placement are paleoart choices. The pattern tiles along the length of the animal.
"""

import numpy as np
from PIL import Image


def write_hide(path):
    rng = np.random.default_rng(25107)
    width, height = 1024, 1024
    rows, cols = np.indices((height, width), dtype=float)
    u = (cols + 0.5) / width
    # MuJoCo uploads row zero at OpenGL v=0.
    v = (rows + 0.5) / height

    # Bend the sample grid around the flanks to keep pigment boundaries organic.
    warp_x = (u + 0.055 * np.sin(2 * np.pi * (u + 2 * v)) + 0.027 * np.sin(2 * np.pi * (3 * u - v))) % 1
    warp_y = np.clip(v + 0.04 * np.sin(2 * np.pi * (2 * u - v)), 0, 1 - 1e-9)

    def pigment_field(across, down):
        """Smooth variation with matching samples across the texture's repeat."""
        knots = rng.uniform(-1, 1, (down + 1, across))
        x, y = warp_x * across, warp_y * down
        col, row = x.astype(int), y.astype(int)
        tx, ty = x - col, y - row
        tx, ty = tx * tx * (3 - 2 * tx), ty * ty * (3 - 2 * ty)
        left = knots[row, col] * (1 - ty) + knots[row + 1, col] * ty
        right = knots[row, (col + 1) % across] * (1 - ty) + knots[row + 1, (col + 1) % across] * ty
        return left * (1 - tx) + right * tx

    # Distances to two neighbouring cell centres pick out the narrow grooves
    # between convex scales. Vary their tone slightly across the surface.
    across, down = 180, 242
    x, y = u * across, v * down
    col, row = x.astype(int), y.astype(int)
    centres = rng.uniform(0.13, 0.87, (down, across, 2))
    tones = rng.uniform(-3.5, 3.5, (down, across))
    nearest = np.full_like(u, np.inf)
    second = nearest.copy()
    scale_tone = np.zeros_like(u)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            i, j = (row + dy) % down, (col + dx) % across
            dist = np.hypot(col + dx + centres[i, j, 0] - x, row + dy + centres[i, j, 1] - y)
            second = np.minimum(second, np.maximum(nearest, dist))
            scale_tone = np.where(dist < nearest, tones[i, j], scale_tone)
            nearest = np.minimum(nearest, dist)
    groove = np.exp(-(((second - nearest) / 0.105) ** 2))

    clouds = pigment_field(5, 4)
    flecks = pigment_field(22, 12)
    shade = np.clip((v - 0.18) / 0.62 + 0.20 * clouds + 0.07 * flecks, 0, 1)
    shade = (shade * shade * (3 - 2 * shade))[..., None]
    belly, back = np.array([190, 166, 133]), np.array([114, 101, 82])
    colour = belly + shade * (back - belly)
    # Broken patches soften the dorsal midtone. Fade them into the underside.
    marbling = pigment_field(10, 6) + 0.55 * clouds + 0.22 * flecks
    patch = (0.5 + 0.5 * np.tanh(2.3 * marbling)) * np.clip((v - 0.22) * 3, 0, 1)
    colour -= patch[..., None] * [25, 21, 14]
    relief = 8 * clouds + 6 * flecks + scale_tone - 12 * groove - 4 * nearest
    pixels = np.clip(np.rint(colour + relief[..., None]), 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)
