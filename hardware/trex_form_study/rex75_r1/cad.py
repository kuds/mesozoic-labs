"""Export and audit the home-pose leg envelopes. Run 'python cad.py' next to rex75.xml.

Dependencies: cadquery 2.7, mujoco 3.10, numpy. Output dimensions are mm.
The solids represent unmachined stock or keep-out volumes, not production parts.
"""

import hashlib
import json
from itertools import combinations
from pathlib import Path

import cadquery as cq
import mujoco as mj
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "rex75.xml"
STEP = HERE / "rex75.step"
REPORT = HERE / "cad.json"
MIN_OVERLAP_MM3 = 0.5


def selected(body, name):
    if not name.startswith("hw_"):
        return False
    if body == "trunk":
        return name.startswith("hw_pelvis_plate_") or name.endswith("_hip_roll_motor") or "_hip_roll_support_" in name
    if "_ankle_horn_" in name or "_ankle_base_" in name:
        return True
    side, _, segment = body.partition("_")
    return side in ("left", "right") and segment in ("roll", "thigh", "femur", "shank", "ankle")


def color(name):
    if "motor" in name:
        if "knee" in name:
            return cq.Color(0.93, 0.48, 0.11)
        return cq.Color(0.21, 0.28, 0.37)
    if "_rod_" in name:
        return cq.Color(0.85, 0.34, 0.16)
    if any(s in name for s in ("adapter", "seat", "idler", "output", "tie", "ujoint")):
        return cq.Color(0.93, 0.71, 0.33)
    if "pelvis" in name:
        return cq.Color(0.51, 0.58, 0.67)
    if any(s in name for s in ("hip_bracket", "thigh", "femur")):
        return cq.Color(0.25, 0.59, 0.73)
    return cq.Color(0.065, 0.58, 0.53)


def stock(kind, size):
    x, y, z = map(float, size * 1000.0)
    if kind == mj.mjtGeom.mjGEOM_BOX:
        return cq.Solid.makeBox(2 * x, 2 * y, 2 * z, (-x, -y, -z))
    if kind in (mj.mjtGeom.mjGEOM_CYLINDER, mj.mjtGeom.mjGEOM_CAPSULE):
        part = cq.Solid.makeCylinder(x, 2 * y, (0, 0, -y))
        if kind == mj.mjtGeom.mjGEOM_CAPSULE:
            # MuJoCo's half-length ends at the centers of the spherical caps.
            part = part.fuse(
                cq.Solid.makeSphere(x, (0, 0, y)),
                cq.Solid.makeSphere(x, (0, 0, -y), angleDegrees1=-90, angleDegrees2=0),
            )
        return part
    raise ValueError("Unsupported primitive " + str(kind))


def export():
    xml = SOURCE.read_bytes()
    m = mj.MjModel.from_xml_string(xml.decode())
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, m.key("home").id)
    mj.mj_forward(m, d)
    assembly = cq.Assembly(name="Rex75_home_envelopes")
    groups, parts = {}, {}
    for i in range(m.ngeom):
        body = m.body(m.geom_bodyid[i]).name
        name = m.geom(i).name
        if not selected(body, name):
            continue
        p = d.geom_xpos[i] * 1000.0
        axes = d.geom_xmat[i].reshape(3, 3)
        frame = cq.Plane(tuple(p), xDir=tuple(axes[:, 0]), normal=tuple(axes[:, 2]))
        shape = stock(m.geom_type[i], m.geom_size[i])
        loc = cq.Location(frame)
        if body not in groups:
            groups[body] = cq.Assembly(name=body)
        groups[body].add(shape, loc=loc, name=name, color=color(name))
        parts[name] = shape.moved(loc)
    for group in groups.values():
        assembly.add(group)
    assembly.export(str(STEP), exportType="STEP", mode="default")
    return hashlib.sha256(xml).hexdigest(), parts


def bounds(shape):
    box = shape.BoundingBox()
    return np.array([[box.xmin, box.ymin, box.zmin], [box.xmax, box.ymax, box.zmax]])


def validate(parts):
    loaded = cq.Assembly.importStep(str(STEP))
    solids = {}
    errors = []
    for shape, path, loc, _ in loaded:
        name = path.split("/")[-1]
        if name.endswith("_part"):
            name = name[:-5]
        if name not in parts or name in solids:
            raise ValueError("Unexpected STEP part name " + path)
        absolute = shape.moved(loc)
        if not absolute.isValid() or len(absolute.Solids()) != 1:
            raise ValueError("Invalid STEP solid " + name)
        solids[name] = absolute
        original = parts[name]
        if not np.isclose(original.Volume(), absolute.Volume(), rtol=1e-6, atol=0.001):
            raise ValueError("Volume mismatch " + name)
        errors.append(float(np.max(np.abs(bounds(original) - bounds(absolute)))))
    if set(parts) != set(solids) or max(errors) > 0.001:
        raise ValueError("STEP round trip failed. Check solid count or placement")
    return solids, max(errors)


def audit(solids):
    boxes = {name: bounds(shape) for name, shape in solids.items()}
    overlaps, minor = [], []
    tested = 0
    for a, b in combinations(solids, 2):
        lo = np.maximum(boxes[a][0], boxes[b][0])
        hi = np.minimum(boxes[a][1], boxes[b][1])
        if np.any(hi <= lo):
            continue
        tested += 1
        common = solids[a].intersect(solids[b])
        volume = sum(body.Volume() for body in common.Solids())
        if volume > 1e-7:
            row = dict(a=a, b=b, volume_mm3=round(volume, 7))
            (overlaps if volume > MIN_OVERLAP_MM3 else minor).append(row)
    return dict(
        total_pairs=len(solids) * (len(solids) - 1) // 2,
        pairs_with_overlapping_bounds=tested,
        threshold_mm3=MIN_OVERLAP_MM3,
        overlaps=overlaps,
        small_residuals=minor,
    )


def main():
    digest, parts = export()
    solids, error = validate(parts)
    results = audit(solids)
    report = dict(
        xml_sha256=digest,
        step_sha256=hashlib.sha256(STEP.read_bytes()).hexdigest(),
        step_file=STEP.name,
        units="mm",
        pose="home",
        scope="Trunk roll motors and pelvis plates, left and right roll through ankle hardware. Ankle horns and bases included. Remaining feet, electronics, fairings and other trunk parts omitted.",
        meaning="Packing envelopes only. Nominal dimensions, stock before machining. Solid intersection is checked on reimported home-pose shapes, including interfaces. No motion, tolerance or fastening analysis.",
        method="OpenCascade bounding boxes followed by pairwise boolean common solids. Intersections up to 0.5 mm³ are reported separately to allow for rounding of XML coordinates.",
        cadquery=cq.__version__,
        mujoco=mj.__version__,
        valid_solids=len(solids),
        max_step_bounds_error_mm=error,
        **results,
        parts=sorted(solids),
    )
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"{STEP.name} verified, {len(solids)} valid solids, {len(results['overlaps'])} overlap(s) above {MIN_OVERLAP_MM3} mm³"
    )
    for row in results["overlaps"]:
        print(row)


if __name__ == "__main__":
    main()
