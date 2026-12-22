"""A small sculpting kit: shapes blended into one distance field, then meshed.

Units are millimetres in the MuJoCo rest frame: +x forward, +y the animal's left, +z up, floor at
z = 0. Every shape is mirrored to the other side unless side=1 (left) or side=-1 (right) is given.
Shapes apply in the order they are added.
"""

import numpy as np
from numba import njit, prange
from scipy.interpolate import PchipInterpolator, splev, splprep

ELLIPSOID, TUBE, LOFT, BUMP, CREASE, FLOOR = range(6)
_WIDTH = 32


@njit(cache=True, fastmath=True)
def _smin(a, b, k):
    if k <= 0:
        return min(a, b)
    h = max(k - abs(a - b), 0.0) / k
    return min(a, b) - h * h * k * 0.25


@njit(cache=True, fastmath=True)
def _on_path(x, y, z, pool, start, count):
    """Closest point of a polyline: offset vector, blended radius pair and distance squared."""
    best = 1e30
    ox = oy = oz = r = s = 0.0
    for i in range(start, start + count - 1):
        ax, ay, az, bx, by, bz = pool[i, 0], pool[i, 1], pool[i, 2], pool[i + 1, 0], pool[i + 1, 1], pool[i + 1, 2]
        dx, dy, dz = bx - ax, by - ay, bz - az
        length = dx * dx + dy * dy + dz * dz + 1e-12
        t = min(max(((x - ax) * dx + (y - ay) * dy + (z - az) * dz) / length, 0.0), 1.0)
        px, py, pz = x - ax - t * dx, y - ay - t * dy, z - az - t * dz
        q = px * px + py * py + pz * pz
        if q < best:
            best, ox, oy, oz = q, px, py, pz
            r = pool[i, 3] + t * (pool[i + 1, 3] - pool[i, 3])
            s = pool[i, 4] + t * (pool[i + 1, 4] - pool[i, 4])
    return ox, oy, oz, r, s, best


@njit(cache=True, fastmath=True)
def _apply(d, x, y, z, op, pool):
    kind = int(op[0])
    k = op[1]
    dx, dy, dz = x - op[2], y - op[3], z - op[4]
    away = np.sqrt(dx * dx + dy * dy + dz * dz) - op[5]
    if kind <= LOFT and op[6] > 0 and away > d + abs(k) and away > 0:
        return d
    if kind in (BUMP, CREASE) and away > 0:
        return d
    if kind == ELLIPSOID:
        u = (op[7] * dx + op[8] * dy + op[9] * dz) / op[16]
        v = (op[10] * dx + op[11] * dy + op[12] * dz) / op[17]
        w = (op[13] * dx + op[14] * dy + op[15] * dz) / op[18]
        k0 = np.sqrt(u * u + v * v + w * w)
        u, v, w = u / op[16], v / op[17], w / op[18]
        k1 = np.sqrt(u * u + v * v + w * w)
        e = k0 * (k0 - 1) / k1 if k1 > 1e-9 else -min(op[16], op[17], op[18])
    elif kind == TUBE:
        ox, oy, oz, r, s, _ = _on_path(x, y, z, pool, int(op[19]), int(op[20]))
        # The second radius applies along the flattening direction.
        along = ox * op[7] + oy * op[8] + oz * op[9]
        f = along * (r / max(s, 1e-6) - 1)
        ox, oy, oz = ox + f * op[7], oy + f * op[8], oz + f * op[9]
        stretched = np.sqrt(ox * ox + oy * oy + oz * oz)
        e = (stretched - r) * (min(1.0, s / max(r, 1e-6)) if s < r else 1.0)
    elif kind == LOFT:
        start, count = int(op[19]), int(op[20])
        # Vertical sections: x, center z, half width, half height up, half height down, exponent.
        x0, x1 = pool[start, 0], pool[start + count - 1, 0]
        cx = min(max(x, x0), x1)
        i = start + min(int((cx - x0) / (x1 - x0) * (count - 1)), count - 2)
        t = (cx - pool[i, 0]) / (pool[i + 1, 0] - pool[i, 0])
        c = pool[i, 1] + t * (pool[i + 1, 1] - pool[i, 1])
        a = pool[i, 2] + t * (pool[i + 1, 2] - pool[i, 2])
        up = pool[i, 3] + t * (pool[i + 1, 3] - pool[i, 3])
        down = pool[i, 4] + t * (pool[i + 1, 4] - pool[i, 4])
        n = pool[i, 5] + t * (pool[i + 1, 5] - pool[i, 5])
        h = z - c
        b = up if h > 0 else down
        rho = ((abs(y) / a) ** n + (abs(h) / b) ** n) ** (1 / n)
        radius = np.sqrt(y * y + h * h)
        e = radius * (1 - 1 / rho) if rho > 1e-4 else -min(a, b)
        e = e if e > 0 else max(e, -min(a, b))
        if x != cx:
            e = np.sqrt(max(e, 0.0) ** 2 + (x - cx) ** 2)
    elif kind == BUMP:
        u = (op[7] * dx + op[8] * dy + op[9] * dz) / op[16]
        v = (op[10] * dx + op[11] * dy + op[12] * dz) / op[17]
        w = (op[13] * dx + op[14] * dy + op[15] * dz) / op[18]
        return d - op[21] * np.exp(-(u * u + v * v + w * w))
    elif kind == CREASE:
        _, _, _, width, depth, q = _on_path(x, y, z, pool, int(op[19]), int(op[20]))
        return d + depth * np.exp(-q / (width * width))
    else:
        e = op[21] - z  # Below the plane is outside.
        return -_smin(-d, -e, k)
    if op[6] > 0:
        return _smin(d, e, k)
    return -_smin(-d, e, k)


@njit(cache=True, parallel=True, fastmath=True)
def _evaluate(points, ops, pool):
    out = np.empty(len(points))
    size = 64
    for b in prange((len(points) + size - 1) // size):
        block = points[b * size : (b + 1) * size]
        # Follow the block's center through the shapes, and leave out those too far away to change any of its points.
        x, y, z = block[:, 0].mean(), block[:, 1].mean(), block[:, 2].mean()
        spread = np.sqrt(((block[:, 0] - x) ** 2 + (block[:, 1] - y) ** 2 + (block[:, 2] - z) ** 2).max())
        use = np.ones((len(ops), 2), np.bool_)
        middle = 1e4
        for j in range(len(ops)):
            for m, side in ((0, y), (1, -y)):
                if (m == 0 and ops[j, 22] < 0) or (m == 1 and (ops[j, 22] > 0 or ops[j, 23] == 0)):
                    use[j, m] = False
                elif ops[j, 0] == BUMP or ops[j, 0] == CREASE:
                    away = (x - ops[j, 2]) ** 2 + (side - ops[j, 3]) ** 2 + (z - ops[j, 4]) ** 2
                    use[j, m] = away <= (ops[j, 5] + spread) ** 2
                elif ops[j, 0] != FLOOR and middle < 1e3:
                    worst = middle + (3.5 if ops[j, 6] > 0 else -3.5) * spread
                    use[j, m] = _apply(worst, x, side, z, ops[j], pool) != worst
                if use[j, m]:
                    middle = _apply(middle, x, side, z, ops[j], pool)
        for i in range(len(block)):
            d = 1e4
            for j in range(len(ops)):
                if use[j, 0]:
                    d = _apply(d, block[i, 0], block[i, 1], block[i, 2], ops[j], pool)
                if use[j, 1]:
                    d = _apply(d, block[i, 0], -block[i, 1], block[i, 2], ops[j], pool)
            out[b * size + i] = d
    return out


def rotation(yaw=0.0, pitch=0.0, roll=0.0):
    """Rows are the local x, y and z axes. Degrees. Positive pitch raises the local x axis."""
    a, b, c = np.deg2rad([yaw, -pitch, roll])
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rx = np.array([[1, 0, 0], [0, np.cos(c), -np.sin(c)], [0, np.sin(c), np.cos(c)]])
    return (rz @ ry @ rx).T


def smooth_path(points, values, step=6.0):
    """A spline through the points, with the per-point values interpolated without overshoot."""
    points, values = np.asarray(points, float), np.asarray(values, float)
    if len(points) == 2:
        return points, values
    chord = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    tck, _ = splprep(points.T, u=chord, s=0, k=min(3, len(points) - 1))
    t = np.linspace(0, chord[-1], max(int(chord[-1] / step), len(points)) + 1)
    return np.array(splev(t, tck)).T, PchipInterpolator(chord, values)(t)


class Field:
    """An ordered list of shapes."""

    def __init__(self):
        self.rows, self.pools, self.used = [], [], 0

    def _row(self, kind, blend, center, reach, add, side, mirror):
        row = np.zeros(_WIDTH)
        row[0], row[1], row[2:5], row[5], row[6] = kind, blend, center, reach, 1 if add else -1
        # side: 0 mirrored pair, 1 left only, -1 right only.
        row[22], row[23] = (0, 1) if side == 0 and mirror else (1, 0) if side >= 0 else (-1, 1)
        self.rows.append(row)
        return row

    def _pool(self, table):
        padded = np.zeros((len(table), 6))
        padded[:, : table.shape[1]] = table
        self.pools.append(padded)
        self.used += len(table)
        return self.used - len(table), len(table)

    def ellipsoid(self, center, radii, blend=20.0, yaw=0, pitch=0, roll=0, cut=False, side=0):
        """A muscle belly or boss. cut=True carves it out instead."""
        mirror = abs(center[1]) > 1e-6 or yaw or roll
        row = self._row(ELLIPSOID, blend, center, max(radii), not cut, side, mirror)
        row[7:16], row[16:19] = rotation(yaw, pitch, roll).ravel(), radii
        return self

    def tube(self, points, radii, blend=20.0, flat=None, flat_axis=(0, 1, 0), cut=False, side=0, step=6.0):
        """A tapering round cord through the points. flat gives a second set of radii along flat_axis."""
        points = np.asarray(points, float)
        both = np.column_stack(
            [np.broadcast_to(radii, len(points)), np.broadcast_to(radii if flat is None else flat, len(points))]
        )
        path, both = smooth_path(points, both, step)
        center = (path.min(0) + path.max(0)) / 2
        reach = (np.linalg.norm(path - center, axis=1) + both.max(1)).max()
        # A flattened cord blends from farther away along its thin side.
        reach += blend * max((both[:, 0] / both[:, 1]).max() - 1, 0)
        row = self._row(TUBE, blend, center, reach, not cut, side, np.abs(path[:, 1]).max() > 1e-6)
        row[7:10] = np.asarray(flat_axis, float) / np.linalg.norm(flat_axis)
        row[19:21] = self._pool(np.column_stack([path, both]))
        return self

    def loft(self, sections, blend=20.0, step=6.0):
        """A midline body from vertical sections: x, half width, bottom z, top z, widest z, squareness."""
        s = np.asarray(sorted(sections), float)
        x = np.linspace(s[0, 0], s[-1, 0], int((s[-1, 0] - s[0, 0]) / step) + 2)
        width, low, high, wide, n = (PchipInterpolator(s[:, 0], s[:, c])(x) for c in range(1, 6))
        table = np.column_stack([x, wide, width, high - wide, wide - low, n])
        center = np.array([(x[0] + x[-1]) / 2, 0, (low.min() + high.max()) / 2])
        reach = np.linalg.norm([(x[-1] - x[0]) / 2, width.max(), (high.max() - low.min()) / 2])
        row = self._row(LOFT, blend, center, reach, True, 0, False)
        row[19:21] = self._pool(table)
        return self

    def bump(self, center, radii, height, yaw=0, pitch=0, roll=0, side=0):
        """Swell (or, with a negative height, hollow) the surface near a point by a soft mound."""
        mirror = abs(center[1]) > 1e-6 or yaw or roll
        row = self._row(BUMP, 0, center, 3 * max(radii), True, side, mirror)
        row[7:16], row[16:19], row[21] = rotation(yaw, pitch, roll).ravel(), radii, height
        return self

    def crease(self, points, width, depth, side=0, step=4.0):
        """A groove along a path; per-point width and depth. A negative depth raises a ridge."""
        points = np.asarray(points, float)
        both = np.column_stack([np.broadcast_to(width, len(points)), np.broadcast_to(depth, len(points))])
        path, both = smooth_path(points, both, step)
        center = (path.min(0) + path.max(0)) / 2
        reach = (np.linalg.norm(path - center, axis=1) + 3 * both[:, 0]).max()
        row = self._row(CREASE, 0, center, reach, True, side, np.abs(path[:, 1]).max() > 1e-6)
        row[19:21] = self._pool(np.column_stack([path, both]))
        return self

    def floor(self, z, blend=4.0):
        """Flatten everything below z, as weight does to a sole."""
        self._row(FLOOR, blend, (0, 0, 0), 1e9, True, 1, False)[21] = z
        return self

    def __call__(self, points):
        ops = np.array(self.rows)
        pool = np.vstack(self.pools) if self.pools else np.zeros((1, 6))
        points = np.ascontiguousarray(points, dtype=np.float64)
        if len(points) < 1000:
            return _evaluate(points, ops, pool)
        # Keep neighbors together, so that each block needs only a few of the shapes.
        cell = np.floor(points / 25).astype(np.int64)
        order = np.lexsort(cell.T)
        out = np.empty(len(points))
        out[order] = _evaluate(points[order], ops, pool)
        return out

    def gradient(self, points, step=0.5):
        """Four samples at the corners of a tetrahedron."""
        total = np.zeros((len(points), 3))
        for corner in ((1, -1, -1), (-1, -1, 1), (-1, 1, -1), (1, 1, 1)):
            corner = np.array(corner, float)
            total += self(points + step * corner)[:, None] * corner
        return total / (4 * step)

    def project(self, points, rounds=4, limit=4.0):
        """Slide points onto the surface along the gradient."""
        points = points.copy()
        for _ in range(rounds):
            d, g = self(points), self.gradient(points)
            move = (d / np.maximum((g * g).sum(1), 0.05))[:, None] * g
            length = np.linalg.norm(move, axis=1, keepdims=True)
            points -= move * np.minimum(1, limit / np.maximum(length, 1e-9))
        return points

    def edge(self, point, direction, reach=400.0):
        """The outermost surface point met when looking back along direction, for placing details."""
        return self.trace([point], direction, reach=reach)[0]

    def trace(self, points, direction, sink=0.0, reach=400.0):
        """Drop a path onto the surface along a direction (one, or one per point), optionally sinking it below."""
        points = np.asarray(points, float)
        direction = np.broadcast_to(np.asarray(direction, float), points.shape)
        direction = direction / np.linalg.norm(direction, axis=1, keepdims=True)
        # March inward in coarse steps, then again in fine steps across the first crossing.
        t = np.broadcast_to(np.arange(reach, -reach, -4.0), (len(points), int(reach / 2)))
        for fine in (False, True):
            inside = self((points[:, None] + t[..., None] * direction[:, None]).reshape(-1, 3)).reshape(t.shape) < 0
            if not inside.any(1).all():
                raise ValueError(f"No surface along {direction[0]} from {points[~inside.any(1)][0]}")
            first = np.take_along_axis(t, inside.argmax(1)[:, None], 1)
            if not fine:
                t = first + np.linspace(4, 0, 41)
        return points + (first - sink) * direction
