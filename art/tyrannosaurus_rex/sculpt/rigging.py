"""Bone weights for the sculpted skin, and the charts its textures are laid out in."""

import numpy as np
from scipy.sparse import coo_matrix, identity
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import bicgstab

import arms
import legs
from mesh import neighbors

#: Half-width in mm over which each joint along the spine bends, from tail to head.
SPINE = [
    ("tail_5", -1350, 70),
    ("tail_4", -1100, 90),
    ("tail_3", -800, 110),
    ("tail_2", -500, 130),
    ("tail_1", -200, 140),
]
NECK_BASE, NECK_HALF = np.array([550, 0, 1130.0]), 110
SKULL, SKULL_HALF = np.array([778, 0, 1300.0]), 48


def step(x, low, high):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


#: How far along each toe its front part takes over, in mm of the sculpt from the toe's hinge.
BEND = {"d2": 79, "d3": 89, "d4": 94}


def weights(v, f, bodies, loose=True):
    """One row per vertex, one column per body, summing to 1.

    loose lets the skin behind the knee and around the hip share the movement more widely, as it must when the leg
    bends. adult.py needs the tighter version, which says where each segment is.
    """
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    w = {name: np.zeros(len(v)) for name in bodies}
    # Along the spine each joint hands over from the segment behind to the one in front.
    claimed = 1.0
    for name, joint, half in SPINE:
        ahead = step(x, joint - half, joint + half)
        w[name] = (1 - ahead) * claimed
        claimed = claimed * ahead
    along = np.array([0.79, 0, 0.61])
    neck = step((v - NECK_BASE) @ along, -NECK_HALF, NECK_HALF)
    # The jaw hangs below the neck, so the skull takes over along a plane that is nearly upright.
    skull = step((v - SKULL) @ np.array([0.995, 0, 0.10]), -SKULL_HALF, SKULL_HALF)
    w["pelvis"] = claimed * (1 - neck)
    w["neck"] = claimed * neck * (1 - skull)
    w["skull"] = claimed * neck * skull

    for side, sign in (("l", 1), ("r", -1)):
        out = sign * y
        # The thigh takes the leg column, fading into the hip above and the flank in front and behind.
        reach = 105 + 0.25 * np.clip(z - 700, 0, 400)
        leg = (1 - step(z, 800, 1090)) * (1 - step(np.abs(x + 40), reach, reach + 110)) * step(out, 25, 105)
        below = 1 - step(z, 620, 740)
        leg = leg + ((out > 0) * (np.abs(x) < 330) - leg) * below
        # The calf bunches softly behind the knee.
        soft = 55 + (95 if loose else 45) * step(-(x + 26), 0, 90)
        shin = 1 - step(z + 0.25 * (x + 26), 563 - soft, 563 + soft)
        foot = 1 - step(z - 0.35 * (x + 61), 230 - 30, 230 + 30)
        # The toes start at their hinge. The heel pad goes with them, because it stays on the ground. The first toe does not.
        toes = step(x + 0.35 * (z - 28), 19 - 13, 19 + 17) * (1 - step(z, 50, 125))
        if loose:
            first = np.min(
                [np.linalg.norm(v * (1, sign, 1) - p, axis=1) for p in legs.HALLUX + legs.HALLUX_CLAW], axis=0
            )
            toes = np.maximum(toes, (1 - step(z, 26, 72)) * step(first, 14, 26))
        # Each toe owns the skin nearest its own capsule.
        tips = {"d2": ((19, 115), (147, 87)), "d3": ((19, 140), (209, 140)), "d4": ((19, 165), (166, 200))}
        distance, front = [], []
        for name, (a, b) in tips.items():
            a, b = np.array(a, float), np.array(b, float)
            p = np.column_stack([x, out]) - a
            t = np.clip(p @ (b - a) / ((b - a) @ (b - a)), 0, 1.4)
            distance.append(np.linalg.norm(p - t[:, None] * (b - a), axis=1))
            front.append(step(p @ (b - a) / np.linalg.norm(b - a), BEND[name] - 20, BEND[name] + 20))
        share = np.exp(-np.square(np.array(distance) / 14) + np.square(np.min(distance, axis=0) / 14))
        share /= share.sum(0)
        for name in w:
            if name[:2] not in ("l_", "r_"):
                w[name] = w[name] * (1 - leg)
        w[f"{side}_thigh"] = leg * (1 - shin)
        w[f"{side}_tibia"] = leg * shin * (1 - foot)
        w[f"{side}_metatarsus"] = leg * shin * foot * (1 - toes)
        for i, name in enumerate(tips):
            w[f"{side}_toe_{name}"] = leg * shin * foot * toes * share[i] * (1 - front[i])
            w[f"{side}_tip_{name}"] = leg * shin * foot * toes * share[i] * front[i]
        # The arms are fixed to the trunk, so these two only record which skin is which.
        arm = step(arms.mask(v), 0.4, 0.6) * (out > 0)
        fore = arms.beyond_elbow(v)
        w["pelvis"] = w["pelvis"] * (1 - arm)
        w[f"{side}_arm"], w[f"{side}_forearm"] = arm * (1 - fore), arm * fore
    table = np.column_stack([w[name] for name in bodies])
    table /= table.sum(1, keepdims=True)

    # Let the skin share movement with its surroundings: wide at the hips, tight at the toes.
    graph = neighbors(f, len(v))
    hip = step(z, 600, 700) * (1 - step(z, 1100, 1200)) * (1 - step(np.abs(x), 400, 480))
    amount = np.where(
        z < 330, 1.5 + 6.5 * step(z, 40, 70) * (1 - step(z, 120, 150)), 6.0 + (150.0 if loose else 24.0) * hip
    )
    if loose:
        amount += 20.0 * step(z, 440, 500) * (1 - step(z, 620, 700))
    system = (
        identity(len(v), format="csr").multiply((1 + amount)[:, None]).tocsr() - graph.multiply(amount[:, None]).tocsr()
    )
    used = table.max(0) > 0
    for column in np.flatnonzero(used):
        table[:, column], _ = bicgstab(system, table[:, column], x0=table[:, column], rtol=1e-4, maxiter=200)
    table = np.clip(table, 0, None)
    table[table < 2e-3] = 0
    return table / table.sum(1, keepdims=True)


def charts(v, f, w, bodies):
    """A chart number per triangle: each region split in two halves that open flat."""
    c = v[f].mean(1)
    side = c[:, 1] > 0
    region = np.zeros(len(v), int)
    column = {name: i for i, name in enumerate(bodies)}
    group = np.zeros(len(bodies), int)
    for i, names in enumerate((["skull"], ["pelvis", "neck"], ["tail_1", "tail_2", "tail_3", "tail_4", "tail_5"])):
        for name in names:
            group[column[name]] = i
    for s in "lr":
        for name in (f"{s}_thigh", f"{s}_tibia", f"{s}_metatarsus"):
            group[column[name]] = 3
        for i, name in enumerate(("d2", "d3", "d4")):
            group[column[f"{s}_toe_{name}"]] = group[column[f"{s}_tip_{name}"]] = 4 + i
        for name in (f"{s}_arm", f"{s}_forearm"):
            group[column[name]] = 7
    mass = np.zeros((len(v), 8))
    for i in range(len(bodies)):
        mass[:, group[i]] += w[:, i]
    region = mass[f].sum(1).argmax(1)
    y, z = np.abs(c[:, 1]), c[:, 2]
    arm = arms.mask(c, top=0.1, edge=2.1) > 0.5  # From the armpit down.
    region[arm] = 7
    half = side.astype(int)
    # Limbs also split into an outer and an inner sheet, toes and soles into top and bottom.
    normal = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    lean = np.sign(c[:, 1]) * normal[:, 1]
    second = np.zeros(len(f), int)
    second[region == 3] = y[region == 3] > 143
    toe = (region >= 4) & (region <= 6)
    second[toe] = z[toe] > 20
    sole = (region == 3) & (z < 12)
    second[sole] = 2
    second[region == 7] = lean[region == 7] > 0
    return region * 6 + half * 3 + second


def tidy(f, label, count, rounds=30):
    """Let stray triangles join the chart around them."""
    edges = np.sort(np.stack([f, np.roll(f, -1, 1)], -1).reshape(-1, 2), 1)
    key = edges[:, 0] * count + edges[:, 1]
    order = np.argsort(key, kind="stable")
    same = np.flatnonzero(key[order][1:] == key[order][:-1])
    a, b = order[same] // 3, order[same + 1] // 3
    label = label.copy()
    for _ in range(rounds):
        keep = label[a] == label[b]
        n, piece = connected_components(
            coo_matrix((np.ones(keep.sum()), (a[keep], b[keep])), shape=(len(f), len(f))), directed=False
        )
        size = np.bincount(piece)
        small = size[piece] < 1500
        biggest = np.zeros(label.max() + 1, int)
        np.maximum.at(biggest, label, size[piece])
        small |= size[piece] < 0.08 * biggest[label]
        if not small.any():
            break
        edge = ~keep
        for p, q in ((a[edge], b[edge]), (b[edge], a[edge])):
            take = small[p] & ~small[q]
            label[p[take]] = label[q[take]]
    return label
