"""Eyes and claws: their shapes on the skeleton, and their colors."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import mesh
import paint
import unwrap
from rigging import step

#: Angles from the line of sight, in degrees. The lids hide everything outside the iris.
PUPIL, IRIS, CORNEA = 17, 46, 52


def eyeballs(center, radius, axis, rings=48, around=96):
    """Both eyes as one mesh, bulging at the cornea, with the image spread around the line of sight."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    side = np.cross([0, 0, 1], axis)
    side /= np.linalg.norm(side)
    up = np.cross(axis, side)
    away = np.pi * np.linspace(0, 1, rings + 1)[1:] ** 1.35
    turn = np.linspace(0, 2 * np.pi, around, endpoint=False)
    a, t = (g.ravel() for g in np.meshgrid(away, turn, indexing="ij"))
    a, t = np.concatenate([[0], a]), np.concatenate([[0], t])
    direction = np.cos(a)[:, None] * axis + np.sin(a)[:, None] * (np.cos(t)[:, None] * side + np.sin(t)[:, None] * up)
    bulge = 1 + 0.055 * (1 - step(np.rad2deg(a), 0.35 * CORNEA, 1.25 * CORNEA))
    v = np.asarray(center, float) + radius * bulge[:, None] * direction
    uv = 0.5 + 0.5 * (a / np.pi)[:, None] * np.column_stack([np.cos(t), np.sin(t)])
    i, j = (g.ravel() for g in np.meshgrid(np.arange(rings - 1), np.arange(around), indexing="ij"))

    def ring(i, j):
        return 1 + i * around + j % around

    f = np.vstack(
        [
            np.column_stack([np.zeros(around, int), ring(0, np.arange(around)), ring(0, np.arange(around) + 1)]),
            np.column_stack([ring(i, j), ring(i + 1, j), ring(i + 1, j + 1)]),
            np.column_stack([ring(i, j), ring(i + 1, j + 1), ring(i, j + 1)]),
        ]
    )
    other = v * (1, -1, 1)
    return np.vstack([v, other]), np.vstack([f, f[:, ::-1] + len(v)]), np.vstack([uv, uv])


def eye_image(size=1024, seed=5):
    """A round pupil in an amber iris with radial fibers and a dark rim."""
    y, x = np.mgrid[0:size, 0:size]
    x, y = (x + 0.5) / size * 2 - 1, 1 - (y + 0.5) / size * 2
    away, turn = np.rad2deg(np.pi * np.hypot(x, y)), np.arctan2(y, x)
    p = np.column_stack([np.cos(turn).ravel(), np.sin(turn).ravel(), np.zeros(size * size)])

    def n(scale, depth, s):
        q = p * scale + np.array([0, 0, 1]) * (away.ravel() / depth)[:, None]
        return paint.noise(q, 1, 3, s).reshape(size, size)

    fibers = n(26, 14, seed) + 0.5 * n(60, 9, seed + 1)
    patches = n(3, 14, seed + 2)
    t = np.clip((away - PUPIL) / (IRIS - PUPIL), 0, 1)
    inner, outer = np.array([0.46, 0.33, 0.17]), np.array([0.25, 0.165, 0.085])
    color = inner + (outer - inner) * step(t, 0.15, 0.95)[..., None]
    color = color * (1 + 0.65 * fibers + 0.35 * patches)[..., None]
    color = color * (1 - 0.80 * step(t, 0.72, 1.0))[..., None]
    color = color * (0.45 + 0.55 * step(t, 0.0, 0.14))[..., None]
    color = color * (1 - 0.35 * step(y * 180 / IRIS, 0.2, 1.1))[..., None]  # The brow shades the top of the iris.
    pupil = 1 - step(away + 0.6 * fibers, PUPIL - 1, PUPIL + 1)
    color = color * (1 - pupil)[..., None] + 0.012 * pupil[..., None]
    beyond = step(away, IRIS - 2, IRIS + 3)[..., None]
    color = color * (1 - beyond) + np.array([0.085, 0.06, 0.045]) * beyond
    return (np.clip(color, 0, 1) * 255 + 0.5).astype(np.uint8)


def pieces(f, count):
    graph = coo_matrix((np.ones(2 * len(f)), (f[:, [0, 1]].ravel(), f[:, [1, 2]].ravel())), shape=(count, count))
    return connected_components(graph, directed=False)


def claw_weights(v, f, hide, hide_weights):
    """Each claw is rigid and moves with the body whose skin it grows from."""
    total, which = pieces(f, len(v))
    distance, near = cKDTree(hide).query(v)
    out = np.zeros((len(v), hide_weights.shape[1]))
    for piece in range(total):
        own = np.flatnonzero(which == piece)
        root = near[own[np.argsort(distance[own])[: max(len(own) // 5, 1)]]]
        out[own, hide_weights[root].sum(0).argmax()] = 1
    return out


def paint_claws(v, f, bases, size=1024):
    """Unwrap the claws and paint horn: dark at the root, streaked along the length, worn pale at the tip."""
    total, which = pieces(f, len(v))
    normal = mesh.normals(v, f)
    bases = np.vstack([np.asarray(bases, float), np.asarray(bases, float) * (1, -1, 1)])
    along, label = np.zeros(len(v)), np.zeros(len(f), int)
    for piece in range(total):
        own = which == piece
        p = v[own]
        root = bases[np.linalg.norm(bases - p.mean(0), axis=1).argmin()]
        reach = np.linalg.norm(p - root, axis=1)
        tip = p[reach.argmax()]
        axis = (tip - root) / np.linalg.norm(tip - root)
        along[own] = np.clip((p - root) @ axis / ((tip - root) @ axis), -0.3, 1)
        flat = np.linalg.svd(p - p.mean(0), full_matrices=False)[2][2]
        own_faces = own[f[:, 0]]
        lean = normal[f[own_faces]].mean(1) @ flat > 0
        label[own_faces] = 2 * piece + lean
    label = tidy_halves(f, label, len(v))
    uv = unwrap.unwrap(v / 1000, f, label, margin=0.006)
    face = np.full((size, size), -1, np.int32)
    bary = np.zeros((size, size, 2), np.float32)
    paint._rasterize(uv.astype(np.float64), size, face, bary)
    where = np.flatnonzero(face.ravel() >= 0)
    b = bary.reshape(-1, 2)[where]
    share = np.column_stack([1 - b.sum(1), b])
    tri = f[face.ravel()[where]]
    p, t = (v[tri] * share[..., None]).sum(1), (along[tri] * share).sum(1)
    n = (normal[tri] * share[..., None]).sum(1)
    base, middle, tip = (
        np.array([0.150, 0.126, 0.104]),
        np.array([0.270, 0.228, 0.183]),
        np.array([0.490, 0.430, 0.345]),
    )
    color = base + (middle - base) * step(t, 0.0, 0.55)[:, None]
    color += (tip - color) * (0.75 * step(t + 0.35 * paint.noise(p, 7, 2, 7), 0.55, 1.05))[:, None]
    streak = paint.noise(np.column_stack([p[:, 0] * 0.12, p[:, 1], p[:, 2]]), 1.7, 3, 8)
    color *= (1 + 0.45 * streak + 0.25 * paint.noise(p, 9, 2, 9))[:, None]
    dirt = np.clip(0.30 + 0.9 * paint.noise(p, 5, 3, 10), 0, 1) * step(-p[:, 2], -45, -5) + 0.55 * (
        1 - step(t, -0.05, 0.16)
    )
    color += (np.array([0.33, 0.275, 0.205]) - color) * (0.55 * np.clip(dirt, 0, 1))[:, None]
    color *= (0.86 + 0.14 * n[:, 2])[:, None]
    out = np.zeros((size * size, 3))
    out[where] = color
    _, (iy, ix) = paint.distance_transform_edt(face < 0, return_indices=True)
    out = out.reshape(size, size, 3)[iy, ix]
    return uv, (np.clip(out, 0.01, 1) * 255 + 0.5).astype(np.uint8)


def tidy_halves(f, label, count, rounds=12):
    """Straighten the line between the two halves of each claw by majority vote."""
    edges = np.sort(np.stack([f, np.roll(f, -1, 1)], -1).reshape(-1, 2), 1)
    key = edges[:, 0] * count + edges[:, 1]
    order = np.argsort(key, kind="stable")
    same = np.flatnonzero(key[order][1:] == key[order][:-1])
    a, b = order[same] // 3, order[same + 1] // 3
    side = (label % 2) * 2.0 - 1
    score = side.copy()
    for _ in range(rounds):
        score = 0.5 * score + (np.bincount(a, score[b], len(f)) + np.bincount(b, score[a], len(f))) / 6
    return label // 2 * 2 + (score > 0)
