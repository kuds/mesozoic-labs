"""Paint the skin: scales, creases, pattern and dirt, computed on the surface and stored in images.

Three images come out: the color of the skin itself, its fine relief in millimetres, and a copy of the
color with the relief's shading baked in for MuJoCo, whose renderer has no bump maps.
"""

import numpy as np
from numba import njit, prange
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.spatial import cKDTree

import arms
import mesh
from rigging import step


@njit(cache=True, parallel=True)
def _rasterize(uv, size, face, bary):
    """The triangle under each pixel center and the weights of its last two corners. Row 0 is the image top."""
    for f in prange(len(uv)):
        x0, y0 = uv[f, 0, 0] * size - 0.5, (1 - uv[f, 0, 1]) * size - 0.5
        x1, y1 = uv[f, 1, 0] * size - 0.5, (1 - uv[f, 1, 1]) * size - 0.5
        x2, y2 = uv[f, 2, 0] * size - 0.5, (1 - uv[f, 2, 1]) * size - 0.5
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-9:
            continue
        for y in range(max(int(np.ceil(min(y0, y1, y2))), 0), min(int(max(y0, y1, y2)), size - 1) + 1):
            for x in range(max(int(np.ceil(min(x0, x1, x2))), 0), min(int(max(x0, x1, x2)), size - 1) + 1):
                b = ((x1 - x) * (y2 - y) - (x2 - x) * (y1 - y)) / area
                c = ((x2 - x) * (y0 - y) - (x0 - x) * (y2 - y)) / area
                if b >= -1e-6 and c >= -1e-6 and b + c <= 1 + 1e-6:
                    face[y, x] = f
                    bary[y, x, 0], bary[y, x, 1] = c, 1 - b - c


@njit(cache=True)
def _hash(i, j, k, seed):
    h = (i * 374761393 + j * 668265263 + k * 1274126177 + seed * 951274213) & 0x7FFFFFFF
    h = ((h ^ (h >> 13)) * 1103515245 + 12345) & 0x7FFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFF) / 32767.5 - 1.0


@njit(cache=True, parallel=True, fastmath=True)
def _noise(p, seed):
    out = np.empty(len(p), np.float32)
    for n in prange(len(p)):
        x, y, z = p[n, 0], p[n, 1], p[n, 2]
        i, j, k = int(np.floor(x)), int(np.floor(y)), int(np.floor(z))
        u, v, w = x - i, y - j, z - k
        a, b, c = (
            u * u * u * (u * (u * 6 - 15) + 10),
            v * v * v * (v * (v * 6 - 15) + 10),
            w * w * w * (w * (w * 6 - 15) + 10),
        )
        total = 0.0
        for dk in range(2):
            for dj in range(2):
                for di in range(2):
                    share = (a if di else 1 - a) * (b if dj else 1 - b) * (c if dk else 1 - c)
                    total += share * _hash(i + di, j + dj, k + dk, seed)
        out[n] = total
    return out


def noise(p, size, octaves=1, seed=0, stretch=(1, 1, 1)):
    """Smooth random values around 0, about -0.7 to 0.7, with features of the given size in mm."""
    q = np.asarray(p, np.float32) / (np.asarray(stretch, np.float32) * size)
    total, weight = np.zeros(len(q), np.float32), 0.0
    for o in range(octaves):
        total += _noise(q * 2.0**o + 17.3 * o, seed + 101 * o) * 0.5**o
        weight += 0.5**o
    return total / weight


@njit(cache=True, parallel=True, fastmath=True)
def _along(p, path):
    """Distance along a polyline and distance from it."""
    at = np.empty(len(p), np.float32)
    off = np.empty(len(p), np.float32)
    run = np.zeros(len(path))
    for i in range(1, len(path)):
        run[i] = run[i - 1] + np.sqrt(((path[i] - path[i - 1]) ** 2).sum())
    for n in prange(len(p)):
        best = 1e30
        for i in range(len(path) - 1):
            dx, dy, dz = path[i + 1, 0] - path[i, 0], path[i + 1, 1] - path[i, 1], path[i + 1, 2] - path[i, 2]
            ax, ay, az = p[n, 0] - path[i, 0], p[n, 1] - path[i, 1], p[n, 2] - path[i, 2]
            length = dx * dx + dy * dy + dz * dz + 1e-9
            t = min(max((ax * dx + ay * dy + az * dz) / length, 0.0), 1.0)
            q = (ax - t * dx) ** 2 + (ay - t * dy) ** 2 + (az - t * dz) ** 2
            if q < best:
                best = q
                at[n] = run[i] + t * np.sqrt(length)
        off[n] = np.sqrt(best)
    return at, off


def muzzle(p):
    """1 on the coarse skin in front of a line from the brow boss down behind the eye to the corner of the mouth."""
    return step(p[:, 0] + 0.10 * (p[:, 2] - 1300), 890, 918) * (p[:, 2] > 1080)


def scale_size(p, marks):
    """Scale width in mm of the sculpt, which is about a quarter of life size, at points p of the sculpt.

    The known body scales of T. rex are 1 mm across or less in life and grow in clusters about 7 mm wide with creases
    between them. One scale here stands for a cluster. The flat scales of the muzzle are guesses from its bone texture.
    """
    size = np.full(len(p), 1.9)
    x, z = p[:, 0], p[:, 2]
    face = muzzle(p)
    size += face * (1.3 + 1.7 * step(x, 930, 1010))
    size -= 1.2 * step(-np.hypot(x - marks["eye"][0][0], z - marks["eye"][0][2]), -34, -16) * face
    # Finest where the skin moves most: the hands, the nostril and the corner of the mouth.
    size -= (size - 1.7) * arms.mask(p)
    for place in (marks["naris"], marks["lip"][-1]):
        size -= (size - 2.0) * (1 - step(np.hypot(x - place[0], z - place[2]), 9, 22)) * face
    return size * (1 + 0.18 * noise(p, 40, 2, 5) + 0.42 * noise(p, 9, 1, 6))


def grow_scales(v, g, f, marks, rng, rounds=14):
    """Spread scale centers evenly over the grown surface g at the spacing that the sculpt v asks for."""
    size = scale_size(v[f].mean(1), marks)
    corner = g[f]
    area = np.linalg.norm(np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]), axis=1) / 2
    share = area / (0.87 * size**2)
    count = int(share.sum())
    pick = rng.choice(len(f), count, p=share / share.sum())
    a, b = rng.random(count), rng.random(count)
    flip = a + b > 1
    a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
    p, old = (
        (1 - a - b)[:, None] * c[pick, 0] + a[:, None] * c[pick, 1] + b[:, None] * c[pick, 2] for c in (corner, v[f])
    )
    ground, normal = cKDTree(g), mesh.normals(g, f)
    size = scale_size(old, marks)
    for _ in range(rounds):
        distance, near = cKDTree(p).query(p, k=8, workers=-1)
        push = p[:, None] - p[near[:, 1:]]
        gap = np.maximum(distance[:, 1:, None], 1e-6)
        p = p + 0.32 * (push / gap * np.maximum(1.15 * size[:, None, None] - gap, 0)).sum(1) / 2
        _, foot = ground.query(p, workers=-1)
        p -= ((p - g[foot]) * normal[foot]).sum(1, keepdims=True) * normal[foot]
    return p, size


def cavities(v, f):
    """How hollow (positive) or raised (negative) the surface is, in mm, at a fine and a broad scale."""
    graph, normal = mesh.neighbors(f, len(v)), mesh.normals(v, f)
    out, smooth = [], v.copy()
    for rounds in (4, 40):
        for _ in range(rounds):
            smooth = graph @ smooth
        out.append(((smooth - v) * normal).sum(1))
    return normal, *out


def shelter(field, v, normal, reach=(4, 9, 20, 45, 90)):
    """How open the surface is to light, from 0 (deep fold) to 1, judged by nearby surfaces."""
    closed = np.zeros(len(v))
    for i, h in enumerate(reach):
        closed += 0.62**i * np.clip(1 - field(v + h * normal) / h, 0, 1)
    return np.clip(1 - closed / 1.5, 0, 1)


def mix(a, b, t):
    return a + (np.asarray(b, np.float32) - a) * t[:, None]


def paint(p, g, n, hollow, broad, rows, scales, marks):
    """Color (sRGB, 0 to 1) and relief (mm) at points p of the sculpt with normals n.

    g holds the same points on the grown animal. The fine texture is laid out there, so that nothing stretches it.
    """
    x, y, z = p[:, 0], np.abs(p[:, 1]), p[:, 2]
    head = step(x, 780, 860) * (z > 1060)
    foot = step(-z, -250, -120)
    arm = arms.mask(p, top=0.0, edge=2.3, fade=1.4)

    # Scales: domes on a cracked-mud mosaic, each a little different from its neighbors.
    centers, size, tree = scales
    distance, near = tree.query(g, k=3, workers=-1)
    c0, c1, c2 = (centers[near[:, i]] for i in range(3))
    coarse = muzzle(p)
    edge = np.minimum(
        (distance[:, 1] ** 2 - distance[:, 0] ** 2) / (2 * np.linalg.norm(c1 - c0, axis=1) + 1e-6),
        (distance[:, 2] ** 2 - distance[:, 0] ** 2) / (2 * np.linalg.norm(c2 - c0, axis=1) + 1e-6),
    )
    width = size[near[:, 0]]
    from_edge = np.clip(edge / width, 0, 0.5) * 2
    dome = 0.35 * step(from_edge, 0.0, 0.4) + 0.65 * (1 - (1 - from_edge) ** 2)
    dome += (step(from_edge, 0.0, 0.35) - dome) * 0.75 * coarse  # The muzzle has flat scales between cracks.
    own = (np.sin(near[:, 0] * 12.9898) * 43758.5453) % 1.0  # A fixed random number for each scale.
    strength = 0.85 + 0.35 * noise(p, 90, 2, 11) + 0.20 * coarse
    relief = (0.075 - 0.030 * coarse) * width * strength * (dome - 1) + 0.05 * width * (own - 0.5) * dome
    groove = (1 - step(from_edge, 0.0, 0.32)) * np.clip(strength, 0.3, 1.3)

    # A smooth horn plate over the boss behind each eye.
    horn, rings = np.zeros(len(p), np.float32), np.zeros(len(p), np.float32)
    for center, _ in marks["bosses"]:
        if abs(center[1]) > 100:
            q = np.sqrt(
                ((x - center[0]) / 21) ** 2
                + ((z - center[2] + 0.15 * (x - center[0])) / 9.5) ** 2
                + ((y - center[1]) / 16) ** 2
            )
            q += 0.16 * noise(g, 8, 2, 94)
            horn = np.maximum(horn, (1 - step(q, 0.74, 1.04)) * head)
            # Growth lines around the plate, as on the horn of living reptiles and birds, and a seam at its edge.
            lines = 0.5 + 0.5 * np.sin(2 * np.pi * 5 * (q + 0.22 * noise(g, 4.5, 2, 99)))
            rings = np.maximum(
                rings,
                np.maximum(0.6 * lines**2 * step(q, 0.2, 0.6), np.exp(-(((q - 0.97) / 0.06) ** 2))) * (q < 1.1) * head,
            )
    relief += horn * (0.16 + 0.06 * noise(g, 6, 2, 95) - relief) - 0.035 * rings
    groove *= 1 - 0.95 * horn
    own += (0.5 - own) * horn

    # Broad scales across the toe tops, as living birds have them, and a row along each lip.
    plate = np.zeros(len(p), np.float32)
    for path, axis, spacing, reach, height, seam, fade in rows:
        sided = np.column_stack([x, y, z]) if path[:, 1].min() >= 0 else p
        close = np.flatnonzero(((sided > path.min(0) - reach - 8) & (sided < path.max(0) + reach + 8)).all(1))
        if not len(close):
            continue
        # Count plates along the smooth axis, so bumps in the skin cannot break them up.
        at, _ = _along(sided[close].astype(np.float64), axis.astype(np.float64))
        _, off = _along(sided[close].astype(np.float64), path.astype(np.float64))
        # Each plate bows and varies a little, but stays whole.
        wobble = at + 0.30 * spacing * noise(sided[close], 34, 1, 23) + 0.32 * spacing * (off / reach) ** 2
        phase = (wobble / spacing) % 1.0
        run = np.linalg.norm(np.diff(axis, axis=0), axis=1).sum()
        body = (1 - step(off, 0.5 * reach, reach)) * step(np.minimum(at, run - at), 0.0, fade * spacing)
        cut = 1 - step(np.minimum(phase, 1 - phase) * spacing, 0.0, seam)
        lift = height * (0.4 + 0.6 * np.sin(np.pi * np.clip(phase, 0, 1)) ** 0.5) * (1 - cut)
        relief[close] = relief[close] * (1 - 0.85 * body) + body * (lift - height)
        groove[close] = groove[close] * (1 - 0.85 * body) + body * cut
        plate[close] = np.maximum(plate[close], body)
        own[close] = np.where(body > 0.5, (np.sin(np.floor(wobble / spacing) * 78.233) * 43758.5453) % 1.0, own[close])

    # Fine wrinkles, across the direction the skin stretches in.
    warp = np.column_stack([noise(p, 110, 2, s) for s in (31, 32, 33)]) * 14
    ring = 1 - np.abs(noise(g + warp, 7.5, 2, 41, stretch=(1.0, 3.5, 3.5))) * 3.2
    level = 1 - np.abs(noise(g + warp, 6.0, 2, 42, stretch=(6, 6, 0.8))) * 3.2
    flex_ring = step(x, 480, 620) * (1 - head) + 0.30
    joints = (
        np.exp(-(((z - 560) / 70) ** 2))
        + 0.9 * np.exp(-(((z - 235) / 42) ** 2))
        + 0.5 * np.exp(-(((z - 70) / 34) ** 2))
    )
    limb = (1 - step(z, 680, 760)) * np.clip(joints + 0.15, 0, 1)
    wrinkle = (
        np.clip(ring, 0, 1) ** 3 * np.clip(flex_ring, 0, 1) * step(z, 600, 760) * (1 - 0.65 * head)
        + np.clip(level, 0, 1) ** 3 * limb
    )
    wrinkle *= (1 - plate) * (1 - horn) * np.clip(0.6 + noise(p, 120, 2, 44) * 1.6, 0, 1)
    relief -= 0.42 * wrinkle
    relief += 0.12 * (1 - 0.7 * horn) * noise(g, 1.4, 2, 47)

    # Countershading, from the way the skin faces and how high it sits on the animal.
    middle = np.interp(
        x, [-1650, -1100, -500, -100, 250, 550, 750, 900, 1200], [950, 940, 945, 950, 950, 1070, 1240, 1262, 1245]
    )
    half = np.interp(
        x, [-1650, -1100, -500, -100, 250, 550, 750, 900, 1200], [10, 60, 140, 230, 250, 180, 130, 110, 70]
    )
    rise = np.clip((z - middle) / half, -1.2, 1.2)
    limb_tone = 0.02 + 0.22 * np.sign(p[:, 1]) * n[:, 1] + 0.10 * n[:, 0]
    leg = step(x, -330, -190) * (1 - step(x, 110, 200)) * step(y, 50, 110)
    high_leg = step(z, 560, 640) * (1 - leg) + step(z, 800, 1040) * leg
    rise = limb_tone + (rise - limb_tone) * high_leg
    rise += (0.05 - rise) * arm
    up = 0.34 * n[:, 2] + 0.66 * rise + 0.34 * noise(p, 190, 3, 61) + 0.20 * noise(g, 28, 2, 62)
    tone = step(up, -0.85, 0.85)
    belly, flank, back = (
        np.array([0.690, 0.615, 0.500]),
        np.array([0.455, 0.388, 0.300]),
        np.array([0.258, 0.224, 0.184]),
    )
    color = np.where(
        tone[:, None] < 0.5,
        belly + (flank - belly) * (2 * tone)[:, None],
        flank + (back - flank) * (2 * tone - 1)[:, None],
    )
    color = color.astype(np.float32)

    # Broken, low-contrast bars on the back and tail.
    bend = p + np.column_stack([noise(p, 170, 2, s) for s in (71, 72, 73)]) * 95
    bar = noise(bend, 74, 2, 74, stretch=(0.75, 2.6, 2.6)) + 0.35 * noise(g, 26, 2, 75)
    bars = step(bar, 0.10, 0.36) * step(rise, -0.35, 0.45) * (1 - 0.75 * head) * step(z, 600, 760)
    color *= (1 - 0.30 * bars)[:, None]
    pale = step(-bar, 0.18, 0.5) * step(rise, -0.5, 0.2) * (1 - head)
    color *= (1 + 0.14 * pale)[:, None]

    # Mottling at several sizes, then every scale a slightly different shade.
    color *= (1 + 0.12 * noise(g, 48, 3, 81) + 0.18 * noise(g, 12, 2, 82))[:, None]
    warm = noise(p, 95, 3, 83)
    color *= np.column_stack([1 + 0.06 * warm, 1 + 0.01 * warm, 1 - 0.07 * warm])
    color *= (1 + 0.13 * (own - 0.5) + 0.07 * (own > 0.93))[:, None]

    # The face: darker mask through the eye, dull red keratin on the bosses, darker lips.
    if head.any():
        eye, eyeball = np.asarray(marks["eye"][0], float), marks["eye"][1]
        from_eye = np.sqrt((x - eye[0]) ** 2 + (y - eye[1]) ** 2 + (z - eye[2]) ** 2)
        color = mix(color, [0.150, 0.118, 0.095], 0.62 * np.exp(-((from_eye / 27) ** 2)) * head)
        # Dark, moist lid edges hide the join with the eyeball.
        color = mix(color, [0.040, 0.028, 0.026], 0.80 * (1 - step(from_eye, eyeball + 0.4, eyeball + 2.4)) * head)
        streak = (
            np.exp(-(((z - eye[2] + 0.30 * (eye[0] - x)) / 17) ** 2))
            * step(eye[0] - x, -10, 25)
            * (1 - step(eye[0] - x, 60, 150))
        )
        color *= (1 - 0.32 * streak * head * (0.8 + noise(p, 18, 2, 91)))[:, None]
        for center, radius in marks["bosses"]:
            q = np.sqrt((x - center[0]) ** 2 + (y - abs(center[1])) ** 2 + (z - center[2]) ** 2) / radius
            keratin = (1 - step(q + 0.5 * noise(p, 10, 2, 92), 0.55, 1.15)) * head * (abs(center[1]) < 100)
            color = mix(color, [0.300, 0.225, 0.175], 0.28 * keratin)
            relief += 0.5 * keratin * noise(p, 5, 3, 93)
        color = mix(
            color,
            np.array([0.225, 0.190, 0.156]) * ((1 + 0.40 * noise(g, 7, 3, 98)) * (1 - 0.12 * rings))[:, None],
            0.70 * horn,
        )
        run, lip = _along(np.column_stack([x, y, z]).astype(np.float64), np.asarray(marks["lip"], np.float64))
        seam = 1 - 0.65 * step(run, 265, 331)  # The mouth line fades toward its corner.
        color = mix(color, [0.215, 0.150, 0.125], 0.32 * seam * np.exp(-((lip / 6.5) ** 2)))
        color = mix(color, [0.050, 0.034, 0.030], 0.80 * seam * np.exp(-((lip / 1.2) ** 2)))
        for opening, reach in ((marks["naris"], 6.0), (marks["ear"], 2.8)):
            inside = np.sqrt((x - opening[0]) ** 2 + (y - opening[1]) ** 2 + (z - opening[2]) ** 2)
            color = mix(color, [0.040, 0.028, 0.026], 0.92 * np.exp(-((inside / reach) ** 2)) * step(hollow, 0.0, 0.8))

    # Feet and hands are darker and tougher, soles darker still.
    color = mix(color, color * [0.80, 0.77, 0.75], np.maximum(foot, 0.7 * arm))
    color = mix(color, [0.17, 0.145, 0.12], 0.75 * step(-n[:, 2], 0.45, 0.8) * (z < 22))

    # Dirt gathers in hollows and grooves; raised skin wears paler.
    deep = np.clip(hollow / 1.2, 0, 1) * 0.35 + np.clip(broad / 7.0, 0, 1) * 0.10
    color *= (1 - 0.40 * deep)[:, None]
    color *= (1 + 0.16 * np.clip(-hollow / 1.0, 0, 1) + 0.06 * np.clip(-broad / 8.0, 0, 1))[:, None]
    color *= (1 - 0.22 * np.clip(groove, 0, 1) - 0.13 * np.clip(wrinkle, 0, 1))[:, None]
    dust = step(n[:, 2], 0.35, 0.95) * np.clip(0.42 + noise(p, 60, 3, 95), 0, 1)
    color = mix(color, [0.560, 0.500, 0.405], 0.26 * dust * (1 - 0.5 * groove))
    mud = step(-z + 55 * noise(p, 45, 3, 96), -175, -25) * np.clip(
        0.55 + 1.3 * noise(p, 16, 3, 97) + 0.35 * groove, 0, 1
    )
    color = mix(color, [0.400, 0.335, 0.255], 0.62 * mud)
    return np.clip(color, 0.015, 0.95), relief.astype(np.float32)


def rows_of_plates(marks, v):
    """Paths that carry one row of large scales.

    Each has points, smooth axis, spacing, half width, thickness and seam width in mm, and plates to fade out over.
    """
    ground = cKDTree(v)

    def on_skin(path):
        """The path lifted to the skin above it and sampled every 2 mm, so distances along it run smoothly."""
        path = np.asarray(path, float)
        length = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
        even = np.linspace(0, length[-1], int(length[-1] / 2) + 2)
        path = np.column_stack([np.interp(even, length, path[:, i]) for i in range(3)])
        top = v[ground.query(path + [0, 0, 6], k=6)[1]].mean(1)
        return [np.column_stack([gaussian_filter1d(top[:, i], s, mode="nearest") for i in range(3)]) for s in (6, 24)]

    # Toe rows start on the level toe: projected onto the steep instep, plates smear.
    rows = [(*on_skin(path[3:]), 5.5, 20.0, 0.16, 1.0, 2) for path in marks["toes"].values()]
    lip = np.asarray(marks["lip"], float)
    rows.append((lip + [0, 0, 4.6], lip, 8.5, 5.4, 0.3, 0.8, 1))
    rows.append((lip - [0, 0, 4.6], lip, 8.5, 5.4, 0.3, 0.8, 1))
    return rows


def bake(v, g, f, uv, marks, size, openness, seed=7, chunk=2_000_000, log=print):
    """Return color (H, W, 3 bytes), relief in mm (H, W) and the MuJoCo color.

    v is the sculpt, which has the landmarks. g is the same surface with the adult's proportions at the sculpt's scale.

    openness comes from shelter(). Only the MuJoCo color uses it: Blender works shadows out itself.
    """
    face = np.full((size, size), -1, np.int32)
    bary = np.zeros((size, size, 2), np.float32)
    _rasterize(uv.astype(np.float64), size, face, bary)
    normal, hollow, broad = cavities(v, f)
    centers, width = grow_scales(v, g, f, marks, np.random.default_rng(seed))
    scales = centers, width, cKDTree(centers)
    log(f"{len(centers):,} scales")
    where = np.flatnonzero(face.ravel() >= 0)
    color = np.zeros((size * size, 3), np.float32)
    relief = np.zeros(size * size, np.float32)
    rows = rows_of_plates(marks, v)
    for start in range(0, len(where), chunk):
        index = where[start : start + chunk]
        tri = f[face.ravel()[index]]
        b = bary.reshape(-1, 2)[index]
        share = np.column_stack([1 - b.sum(1), b]).astype(np.float32)

        def at(values, tri=tri, share=share):
            return (values[tri] * (share[..., None] if values.ndim == 2 else share)).sum(1)

        n = at(normal.astype(np.float32))
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        color[index], relief[index] = paint(
            at(v.astype(np.float32)), at(g.astype(np.float32)), n, at(hollow), at(broad), rows, scales, marks
        )
    # Fill the gaps between charts from the nearest painted pixel.
    _, (iy, ix) = distance_transform_edt(face < 0, return_indices=True)
    color, relief = color.reshape(size, size, 3)[iy, ix], relief.reshape(size, size)[iy, ix]

    # Tilt the normal by the relief and compare the light it catches with the smooth skin's.
    e1, e2 = g[f[:, 1]] - g[f[:, 0]], g[f[:, 2]] - g[f[:, 0]]
    d1, d2 = (uv[:, 1] - uv[:, 0]) * size, (uv[:, 2] - uv[:, 0]) * size
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    det = np.where(np.abs(det) < 1e-9, 1e-9, det)[:, None]
    tu, tv = (e1 * d2[:, 1:] - e2 * d1[:, 1:]) / det, (e2 * d1[:, :1] - e1 * d2[:, :1]) / det
    guu, gvv, guv = (tu * tu).sum(1), (tv * tv).sum(1), (tu * tv).sum(1)
    scale = np.maximum(guu * gvv - guv**2, 1e-9)[:, None]
    gu, gv = (tu * gvv[:, None] - tv * guv[:, None]) / scale, (tv * guu[:, None] - tu * guv[:, None]) / scale
    slope_u = np.zeros_like(relief)
    slope_v = np.zeros_like(relief)
    slope_u[:, 1:-1] = (relief[:, 2:] - relief[:, :-2]) / 2
    slope_v[1:-1] = (relief[:-2] - relief[2:]) / 2
    light = np.array([0.35, 0.0, 0.94], np.float32)
    shade = np.ones(size * size, np.float32)
    openness = openness.astype(np.float32)
    for start in range(0, len(where), chunk):
        index = where[start : start + chunk]
        t = face.ravel()[index]
        lean = gu[t] * slope_u.ravel()[index, None] + gv[t] * slope_v.ravel()[index, None]
        lean *= np.minimum(1, 1.2 / np.maximum(np.linalg.norm(lean, axis=1, keepdims=True), 1e-6))
        b = bary.reshape(-1, 2)[index]
        lit = (openness[f[t]] * np.column_stack([1 - b.sum(1), b])).sum(1)
        shade[index] = np.clip(1 - 0.55 * (lean @ light), 0.55, 1.4) * (0.62 + 0.38 * lit)
    shade = shade.reshape(size, size)[iy, ix][..., None]

    def as_bytes(image):
        return (np.clip(image, 0, 1) * 255 + 0.5).astype(np.uint8)

    return as_bytes(color), relief, as_bytes(color * shade)
