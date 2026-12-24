"""One closed hide over several parts of an animal, in millimeters.

Each part is a loft: superelliptic cross sections strung along a line. A loft is sampled densely, and the distance of
any point from its surface follows from the nearest samples. A smooth minimum of these distances joins the parts, so
that a thigh grows out of the flank without a crease, and a surface net turns the joined surface into triangles of even
size. The hide is open where the box it was measured in cuts it, and ``bridge`` closes the gap to a ring of a tube.
"""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree


def unit(vectors):
    vectors = np.asarray(vectors, float)
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


def ease(value):
    """A step from 0 to 1 without corners."""
    t = np.clip(value, 0, 1)
    return t * t * (3 - 2 * t)


def section(low, high, half_width, exponent=2.0):
    """A cross section given in side view by its lower and its upper point (x, z)."""
    low, high = np.array([low[0], 0, low[1]]), np.array([high[0], 0, high[1]])
    return np.r_[(low + high) / 2, (high - low) / 2, (0.0, half_width, 0.0), exponent]


def strand(path, half_widths, half_depths, side=(0, 1, 0), exponent=2.0):
    """Cross sections square to a path. Widths run along ``side``, depths square to it and to the path."""
    path = np.array(path, float)
    forward = unit(np.gradient(path, axis=0))
    deep = unit(np.cross(forward, side))
    wide = np.cross(deep, forward)
    size = (len(path), 1)
    return np.hstack(
        [
            path,
            deep * np.broadcast_to(half_depths, len(path)).reshape(size),
            wide * np.broadcast_to(half_widths, len(path)).reshape(size),
            np.broadcast_to(np.asarray(exponent, float), len(path)).reshape(size),
        ]
    )


class Samples:
    """A surface known by points on it and by the outward directions there."""

    def __init__(self, points, normals):
        self.points, self.normals = points, normals
        self.tree = cKDTree(points, balanced_tree=False, compact_nodes=False)

    def nearest(self, points):
        """The four nearest samples of each point and their shares."""
        gap, index = self.tree.query(points, 4)
        weight = 1 / (gap + 1e-3) ** 2
        return index, weight / weight.sum(axis=1, keepdims=True)

    def distance(self, points):
        """Distance from the surface, negative inside."""
        index, weight = self.nearest(points)
        offset = np.sum((points[:, None, :] - self.points[index]) * self.normals[index], axis=2)
        return np.sum(weight * offset, axis=1)


class Loft:
    """Cross sections along a line. A row holds a center, a half-depth vector, a half-width vector and an exponent."""

    def __init__(self, rows):
        rows = np.array(rows, float)
        # Distances along the line are the mean of those along its middle, its upper and its lower contour.
        contours = [rows[:, :3], rows[:, :3] + rows[:, 3:6], rows[:, :3] - rows[:, 3:6]]
        steps = np.mean([np.linalg.norm(np.diff(c, axis=0), axis=1) for c in contours], axis=0)
        self.stations = np.r_[0, np.cumsum(steps)]
        self.length = self.stations[-1]
        self.row_at = PchipInterpolator(self.stations, rows, axis=0)
        self._samples: Samples | None = None

    def points(self, stations, angles):
        """Surface points, one ring for each station. Angle 0 is the half-width's side, a quarter turn the top."""
        rows = self.row_at(np.asarray(stations, float))[:, None, :]
        cosine, sine = (
            f(np.broadcast_to(angles, (len(rows), np.shape(angles)[-1])))[..., None] for f in (np.cos, np.sin)
        )
        power = 2 / rows[..., 9:]
        return (
            rows[..., :3]
            + rows[..., 6:9] * np.sign(cosine) * np.abs(cosine) ** power
            + rows[..., 3:6] * np.sign(sine) * np.abs(sine) ** power
        )

    def station_at(self, axis, value):
        """Where the middle of the loft reaches a coordinate."""
        stations = np.linspace(0, self.length, 4000)
        middle = self.row_at(stations)[:, axis]
        order = np.argsort(middle, kind="stable")
        return np.interp(value, middle[order], stations[order])

    @property
    def samples(self):
        if self._samples is None:
            step = 3.0
            stations = np.linspace(0, self.length, int(self.length / step) + 1)
            girth = np.max(np.linalg.norm(self.row_at(stations)[:, 3:9].reshape(-1, 2, 3), axis=2))
            angles = np.arange(0, 2 * np.pi, step / girth) + 1e-3
            ring = self.points(stations, angles)
            normals = np.cross(np.gradient(ring, axis=0), np.roll(ring, -1, axis=1) - np.roll(ring, 1, axis=1))
            size = np.linalg.norm(normals, axis=2)
            outward = np.sign(np.sum(normals * (ring - ring.mean(axis=1, keepdims=True)), axis=(1, 2)))
            keep = size > 1e-9
            normals = normals * outward[:, None, None] / np.maximum(size, 1e-9)[..., None]
            self._samples = Samples(ring[keep], normals[keep])
            self._places = np.repeat(stations[:, None], len(angles), axis=1)[keep]
        return self._samples

    def distance(self, points):
        """Distance from the surface, negative inside."""
        return self.samples.distance(points)

    def station(self, points):
        """The place along the loft of the surface nearest to each point."""
        index, weight = self.samples.nearest(points)
        return np.sum(weight * self._places[index], axis=1)


def join(a, b, reach):
    """The smaller of two distances, rounded off where they differ by less than ``reach``."""
    overlap = np.clip(reach - np.abs(a - b), 0, None) / reach
    return np.minimum(a, b) - overlap**2 * reach / 4


def slope(distance, points, step=0.4):
    offsets = step * np.eye(3)
    return np.stack([distance(points + o) - distance(points - o) for o in offsets], axis=1) / (2 * step)


def settle(distance, points, steps=3, hold=None):
    """Move points onto the surface along its slope. ``hold`` marks coordinates that stay as they are."""
    points = np.array(points, float)
    for _ in range(steps):
        steepest = slope(distance, points)
        if hold is not None:
            steepest[hold] = 0
        points -= distance(points)[:, None] * steepest / np.maximum(np.sum(steepest**2, axis=1), 0.05)[:, None]
    return points


def surface_net(distance, low, high, step, rounds=8):
    """Triangles of even size on the surface inside a box, and the rims where the box cuts it."""
    axes = [np.linspace(a, b, int(round((b - a) / step)) + 1) for a, b in zip(low, high, strict=True)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    value = distance(grid.reshape(-1, 3)).reshape(grid.shape[:3])
    cells = tuple(n - 1 for n in value.shape)
    # One point in each cell that the surface crosses: the middle of its crossings with the cell's edges.
    total, count, crossings = np.zeros((*cells, 3)), np.zeros(cells, int), []
    for axis in range(3):
        near, far = [slice(None)] * 3, [slice(None)] * 3
        near[axis], far[axis] = slice(None, -1), slice(1, None)
        a, b = value[tuple(near)], value[tuple(far)]
        crossed = (a < 0) != (b < 0)
        share = np.where(crossed, a / np.where(crossed, a - b, 1), 0)[..., None]
        place = grid[tuple(near)] * (1 - share) + grid[tuple(far)] * share
        crossings.append((crossed, a < 0))
        for shift in np.ndindex(2, 2):
            window = [slice(None)] * 3
            for other, offset in zip([k for k in range(3) if k != axis], shift, strict=True):
                window[other] = slice(offset, offset + cells[other])
            hit = crossed[tuple(window)]
            total += place[tuple(window)] * hit[..., None]
            count += hit
    active = count > 0
    number = np.full(cells, -1)
    number[active] = np.arange(active.sum())
    points = total[active] / count[active][:, None]
    # One four-sided face around each crossed edge, through the points of the four cells that share it.
    sheets = []
    for axis, (crossed, leaving) in enumerate(crossings):
        others = [k for k in range(3) if k != axis]
        inner = np.zeros_like(crossed)
        window = [slice(None)] * 3
        for other in others:
            window[other] = slice(1, crossed.shape[other] - 1)
        inner[tuple(window)] = True
        edges = np.argwhere(crossed & inner)
        corners = []
        for shift in ((-1, -1), (0, -1), (0, 0), (-1, 0)):
            cell = edges.copy()
            for other, offset in zip(others, shift, strict=True):
                cell[:, other] += offset
            corners.append(number[tuple(cell.T)])
        ring = np.stack(corners, axis=1)
        outward = leaving[tuple(edges.T)] ^ (axis == 1)
        sheets.append(np.where(outward[:, None], ring, ring[:, ::-1]))
    quads = np.concatenate(sheets)
    # The points of a rim stay in the wall of the box that cuts the surface.
    hold = np.zeros_like(points, bool)
    walls = np.stack([np.abs(points - low), np.abs(points - high)])
    for rim in rims(quads):
        end, axis = np.unravel_index(np.argmin(walls[:, rim].max(axis=1)), (2, 3))
        hold[rim, axis] = True
        points[rim, axis] = (low, high)[end][axis]
    points = settle(distance, points, 3, hold)
    # Even out the spacing: move each point toward the middle of its neighbors, then back onto the surface.
    border = hold.any(axis=1)
    pairs = np.concatenate([quads[:, [k, (k + 1) % 4]] for k in range(4)])
    pairs = np.concatenate([pairs, pairs[:, ::-1]])
    pairs = np.unique(pairs[~border[pairs[:, 0]] | border[pairs[:, 1]]], axis=0)
    ties = np.bincount(pairs[:, 0], minlength=len(points))[:, None]
    for _ in range(rounds):
        middle = np.zeros_like(points)
        np.add.at(middle, pairs[:, 0], points[pairs[:, 1]])
        move = 0.6 * (middle / ties - points)
        move[hold] = 0
        points = settle(distance, points + move, 1, hold)
    a, b, c, d = quads.T
    short = np.linalg.norm(points[a] - points[c], axis=1) <= np.linalg.norm(points[b] - points[d], axis=1)
    halves = [np.stack(corners, axis=1) for corners in ((a, b, c), (a, c, d), (a, b, d), (b, c, d))]
    faces = np.concatenate([halves[0][short], halves[1][short], halves[2][~short], halves[3][~short]])
    return points, faces, rims(faces)


def mesh_normals(points, faces):
    """Outward directions at the points of a mesh, weighted by the size of the faces around them."""
    corners = points[faces]
    square = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    total = np.zeros_like(points)
    for k in range(3):
        np.add.at(total, faces[:, k], square)
    return unit(total)


def rims(faces):
    """The open edges of a surface as rings of points: edges that belong to one face only."""
    sides = faces.shape[1]
    edges = np.concatenate([faces[:, [k, (k + 1) % sides]] for k in range(sides)]).tolist()
    known = {(a, b) for a, b in edges}
    after = {a: b for a, b in edges if (b, a) not in known}
    rings = []
    while after:
        start, step = after.popitem()
        ring = [start]
        while step != start:
            ring.append(step)
            step = after.pop(step)
        rings.append(np.array(ring))
    return rings


def bridge(points, rim, ring, axis):
    """Close the gap between the rim of a surface and a ring around the same line with one band of triangles."""
    across = unit(np.cross(axis, (0.0, 1.0, 0.0) if abs(axis[1]) < 0.9 else (1.0, 0.0, 0.0)))
    upward = np.cross(axis, across)
    sorted_rings, directions = [], []
    for loop in (np.asarray(rim), np.asarray(ring)):
        arm = points[loop] - points[loop].mean(axis=0)
        turn = np.arctan2(arm @ upward, arm @ across)
        order = np.argsort(turn)
        sorted_rings.append((loop[order], np.r_[turn[order], turn[order][0] + 2 * np.pi]))
        turns = np.diff(np.r_[turn, turn[0]])
        directions.append(np.sum((turns + np.pi) % (2 * np.pi) - np.pi) > 0)
    (a, turn_a), (b, turn_b) = sorted_rings
    faces, i, j = [], 0, 0
    while i < len(a) or j < len(b):
        ahead = i < len(a) and (j == len(b) or turn_a[i + 1] <= turn_b[j + 1])
        faces.append([a[i % len(a)], b[j % len(b)], a[(i + 1) % len(a)] if ahead else b[(j + 1) % len(b)]])
        i, j = (i + 1, j) if ahead else (i, j + 1)
    # The band faces the same way as the surface whose rim it continues.
    return np.array(faces)[:, :: 1 if directions[0] else -1]
