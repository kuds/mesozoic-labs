"""Assemble the parts and mesh them.

python animal.py out.npz                          the whole animal, final quality
python animal.py out.npz --region head            one region only, for a quick look
python animal.py out.npz --region torso --voxel 8 coarser and faster
"""

import argparse
import time

import numpy as np

import arms
import head
import legs
import mesh
import torso
from field import Field

LOW, HIGH = (-1662, -264, -2), (1215, 264, 1424)
#: Left-side or whole boxes for previews, with a voxel size that shows the detail there.
REGIONS = {
    "all": (LOW, HIGH, 6.0),
    "head": ((690, -160, 1080), (1215, 160, 1424), 3.0),
    "neck": ((420, -250, 760), (1215, 250, 1424), 5.0),
    "torso": ((-760, -264, 600), (800, 264, 1424), 7.0),
    "leg": ((-260, 20, -2), (330, 264, 1000), 5.0),
    "foot": ((-130, 40, -2), (290, 250, 260), 2.5),
    "arm": ((340, 60, 620), (560, 264, 1040), 2.5),
}


def form():
    f = Field()
    torso.add(f)
    legs.add(f)
    f.floor(1.0, blend=13.0)  # The edges of the heel and pads stay round.
    arms.add(f)
    head.add(f)
    torso.add_folds(f)
    return f


def spacing(points):
    """Target edge length: fine on the face, feet and hands."""
    x, z = points[:, 0], points[:, 2]
    size = np.full(len(points), 7.0)
    size[(x > 560) & (z > 1000)] = 4.5
    size[(x > 760) & (z > 1100)] = 2.6
    size[(z < 700) & (np.abs(x) < 260)] = 5.0
    size[z < 260] = 3.6
    size[arms.mask(points) > 0.05] = 2.4
    return size


def build(field, low, high, voxel, detail):
    v, f = mesh.largest(*mesh.extract(field, low, high, voxel))
    v = mesh.relax(field, v, f, rounds=8 if detail else 3)
    if detail:
        v, f = mesh.refine(field, v, f, spacing)
    return v, f


def extras(low, high, voxel=None):
    """Claws, teeth and eyes: separate meshes that overlap the box. Each part returns {name: [(Field, low, high, voxel)]}."""
    out = {}
    for part in (head, legs, arms):
        for name, items in getattr(part, "extras", dict)().items():
            for field, a, b, size in items:
                if np.any(np.asarray(b) < low) or np.any(np.asarray(a) > high):
                    continue
                v, f = mesh.extract(field, a, b, size)
                v = mesh.relax(field, v, f, rounds=3)
                old_v, old_f = out.get(name, (np.zeros((0, 3)), np.zeros((0, 3), int)))
                out[name] = np.vstack([old_v, v]), np.vstack([old_f, f + len(old_v)])
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out")
    parser.add_argument("--region", choices=REGIONS)
    parser.add_argument("--voxel", type=float)
    parser.add_argument("--fine", action="store_true", help="refine a region as the final whole-animal mesh is")
    args = parser.parse_args()
    start = time.time()
    low, high, voxel = REGIONS[args.region or "all"]
    v, f = build(form(), low, high, args.voxel or voxel, detail=args.fine or args.region is None)
    parts = {f"{name}_{k}": a for name, m in extras(low, high).items() for k, a in zip("vf", m)}
    np.savez(args.out, v=v, f=f, **parts)
    print(f"{len(v):,} vertices, {len(f):,} triangles, {time.time() - start:.1f} s")
