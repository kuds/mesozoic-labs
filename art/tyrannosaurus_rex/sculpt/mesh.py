"""Turn a Field into an even triangle mesh, finer where asked."""

import numpy as np
from numba import njit
from scipy.sparse import coo_matrix
from skimage.measure import marching_cubes


def extract(field, low, high, voxel):
    """Marching cubes that evaluates the field finely only near the surface."""
    low, high = np.asarray(low, float), np.asarray(high, float)
    ratio = 4
    coarse = voxel * ratio
    blocks = np.ceil((high - low) / coarse).astype(int)
    axes = [low[a] + coarse * np.arange(blocks[a] + 1) for a in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    rough = field(grid.reshape(-1, 3)).reshape(grid.shape[:3]).astype(np.float32)
    fine = np.repeat(np.repeat(np.repeat(rough, ratio, 0), ratio, 1), ratio, 2)[
        : blocks[0] * ratio + 1, : blocks[1] * ratio + 1, : blocks[2] * ratio + 1
    ]
    near = np.abs(rough[:-1, :-1, :-1]) < 2.4 * coarse
    for shift in np.ndindex(2, 2, 2):
        near |= np.abs(rough[tuple(slice(s, n + s) for s, n in zip(shift, blocks))]) < 2.4 * coarse
    offsets = np.stack(np.meshgrid(*[np.arange(ratio + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    cells = np.argwhere(near) * ratio
    for chunk in np.array_split(cells, max(len(cells) // 40000, 1)):
        index = (chunk[:, None] + offsets).reshape(-1, 3)
        fine[index[:, 0], index[:, 1], index[:, 2]] = field(low + voxel * index)
    vertices, faces, _, _ = marching_cubes(fine, 0.0)  # Already winds so that normals point outward.
    return low + voxel * vertices, faces.astype(np.int64)


def largest(vertices, faces):
    """Drop loose crumbs."""
    from scipy.sparse.csgraph import connected_components

    n = len(vertices)
    graph = coo_matrix((np.ones(len(faces) * 2), (faces[:, [0, 1]].ravel(), faces[:, [1, 2]].ravel())), shape=(n, n))
    _, label = connected_components(graph, directed=False)
    keep = label == np.bincount(label).argmax()
    renumber = np.cumsum(keep) - 1
    return vertices[keep], renumber[faces[keep[faces[:, 0]]]]


def normals(vertices, faces):
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    n = np.cross(b - a, c - a)
    out = np.zeros_like(vertices)
    for i in range(3):
        for axis in range(3):
            out[:, axis] += np.bincount(faces[:, i], n[:, axis], len(vertices))
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def neighbors(faces, count):
    """Row-normalized vertex adjacency."""
    i = np.concatenate([faces[:, a] for a in (0, 1, 2, 1, 2, 0)])
    j = np.concatenate([faces[:, a] for a in (1, 2, 0, 0, 1, 2)])
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(count, count)).tocsr()
    graph.data[:] = 1
    degree = np.asarray(graph.sum(1)).ravel()
    graph.data /= np.repeat(degree, np.diff(graph.indptr))
    return graph


def _folded(vertices, faces, direction, limit=0.35):
    """Triangles that face away from the true surface direction at their corners."""
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    n = np.cross(b - a, c - a)
    true = direction[faces].sum(1)
    return (n * true).sum(1) < limit * np.linalg.norm(n, axis=1) * np.linalg.norm(true, axis=1)


def relax(field, vertices, faces, rounds=6, settle=2):
    """Even out the triangles without leaving the surface, undoing any move that folds one over."""
    graph = neighbors(faces, len(vertices))
    for turn in range(rounds + settle):
        n = field.gradient(vertices)
        steep = np.linalg.norm(n, axis=1, keepdims=True)
        n /= np.maximum(steep, 1e-9)
        step = np.clip(field(vertices) / np.maximum(steep[:, 0], 0.3), -2, 2)[:, None] * -n
        if turn < rounds:
            pull = graph @ vertices - vertices
            step += 0.5 * (pull - (pull * n).sum(1, keepdims=True) * n)
        trial = vertices + step
        for _ in range(6):
            bad = _folded(trial, faces, n)
            if not bad.any():
                break
            stuck = np.zeros(len(vertices), bool)
            stuck[faces[bad].ravel()] = True
            trial[stuck] = 0.5 * (trial[stuck] + vertices[stuck])
        vertices = trial
    return vertices


@njit(cache=True)
def _split(faces, marks, count):
    """Split every marked edge, closing the mesh with 1, 2 or 3 cuts per triangle."""
    middle = {}
    pairs, out = [], []
    for f in range(len(faces)):
        tri = faces[f]
        mid = np.full(3, -1)
        for e in range(3):
            if marks[f, e]:
                a, b = tri[e], tri[(e + 1) % 3]
                key = (min(a, b), max(a, b))
                if key not in middle:
                    middle[key] = count + len(pairs)
                    pairs.append(key)
                mid[e] = middle[key]
        cuts = (mid >= 0).sum()
        if cuts == 0:
            out.append((tri[0], tri[1], tri[2]))
        elif cuts == 3:
            out.append((tri[0], mid[0], mid[2]))
            out.append((mid[0], tri[1], mid[1]))
            out.append((mid[2], mid[1], tri[2]))
            out.append((mid[0], mid[1], mid[2]))
        elif cuts == 1:
            e = np.argmax(mid)
            a, b, c = tri[e], tri[(e + 1) % 3], tri[(e + 2) % 3]
            out.append((a, mid[e], c))
            out.append((mid[e], b, c))
        else:
            e = np.argmin(mid)
            a, b, c = tri[e], tri[(e + 1) % 3], tri[(e + 2) % 3]
            m, k = mid[(e + 1) % 3], mid[(e + 2) % 3]
            out.append((c, k, m))
            out.append((a, b, m))
            out.append((a, m, k))
    return pairs, out


def refine(field, vertices, faces, target, rounds=2):
    """Split edges longer than target(points) and pull the new vertices onto the surface."""
    for _ in range(rounds):
        ends = np.stack([faces, np.roll(faces, -1, axis=1)], -1)
        middle = vertices[ends].mean(2)
        length = np.linalg.norm(vertices[ends[..., 0]] - vertices[ends[..., 1]], axis=2)
        marks = length > 1.4 * target(middle.reshape(-1, 3)).reshape(-1, 3)
        if not marks.any():
            break
        # Shared edges have to agree.
        key = np.sort(ends, -1).reshape(-1, 2)
        key = key[:, 0] * len(vertices) + key[:, 1]
        marked = np.unique(key[marks.ravel()])
        marks = np.isin(key, marked).reshape(-1, 3)
        pairs, out = _split(faces, marks, len(vertices))
        vertices = np.vstack([vertices, vertices[np.array(pairs)].mean(1)])
        faces = np.array(out)
        vertices = relax(field, vertices, faces, rounds=3, settle=1)
    return vertices, faces
